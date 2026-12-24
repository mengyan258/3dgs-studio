//! GA-P2-01: Deterministic multi-plane RANSAC ground candidate detection.
//!
//! - Uses voxel-grid downsampling so dense local patches / nearby walls do not dominate sampling.
//! - Uses an adaptive distance threshold derived from robust scene radius.
//! - Evaluates up to `MAX_PLANES` candidates and scores each using camera-up agreement,
//!   fraction of cameras above the plane, plane height clearance, inlier span, and inlier ratio
//!   — deliberately avoiding "most points = ground" so dominant walls and ceilings are excluded.
//! - Never modifies or deletes any point cloud data.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::large_scene::colmap_observations::ColmapObservationModel;
use crate::large_scene::geometry_frame::{camera_center_world, quat_to_rot_matrix};
use crate::reconstruction::alignment::{
    add3, angle_between_deg, cross3, dot3, identity_mat3, norm3, normalize3, rotation_from_to,
    scale3, sub3, AlignmentConfidence, Mat3, Vec3, TARGET_DATA_UP,
};

const MAX_CANDIDATE_PLANES: usize = 6;
const RANSAC_ITERATIONS: usize = 600;
const MAX_VOXEL_POINTS: usize = 4_000;

/// Classification label explaining why a RANSAC plane was ranked or rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneClassification {
    GroundCandidate,
    WallSuspected,
    CeilingSuspected,
    SlopeSuspected,
    LowSupport,
}

/// Single RANSAC plane candidate evaluated against camera geometry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundPlaneCandidate {
    pub id: String,
    pub normal: Vec3,
    pub center: Vec3,
    pub inlier_count: usize,
    pub sampled_point_count: usize,
    pub inlier_ratio: f64,
    /// Angle between oriented plane normal and camera-up consensus (degrees).
    pub angle_to_camera_up_deg: Option<f64>,
    /// Fraction of cameras lying on the `+normal` (above plane) side.
    pub cameras_above_ratio: f64,
    /// In-plane footprint span relative to scene radius.
    pub span_ratio: f64,
    /// Combined ranking score (0..=1).
    pub score: f64,
    pub classification: PlaneClassification,
    pub confidence: AlignmentConfidence,
    pub auto_rotation: Mat3,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundPlaneDetectionReport {
    pub total_points: usize,
    pub downsampled_points: usize,
    pub distance_threshold: f64,
    pub scene_radius: f64,
    pub candidates: Vec<GroundPlaneCandidate>,
    pub best_ground_index: Option<usize>,
    pub warnings: Vec<String>,
}

/// Simple deterministic xorshift64* PRNG (no external dependency needed).
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn robust_scene_center_and_radius(points: &[Vec3]) -> (Vec3, f64) {
    let mut xs: Vec<f64> = points.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = points.iter().map(|p| p[1]).collect();
    let mut zs: Vec<f64> = points.iter().map(|p| p[2]).collect();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    zs.sort_by(f64::total_cmp);
    let center = [median_sorted(&xs), median_sorted(&ys), median_sorted(&zs)];
    let mut radii: Vec<f64> = points.iter().map(|p| norm3(sub3(*p, center))).collect();
    radii.sort_by(f64::total_cmp);
    // 90th percentile avoids extreme outliers inflating threshold.
    let idx = ((radii.len() as f64) * 0.90).floor() as usize;
    let radius = radii.get(idx.min(radii.len().saturating_sub(1))).copied().unwrap_or(1.0);
    (center, radius.max(1e-4))
}

/// Voxel-grid centroid downsampling capped around `MAX_VOXEL_POINTS` for balanced plane sampling.
fn voxel_downsample(points: &[Vec3], center: Vec3, radius: f64) -> Vec<Vec3> {
    if points.len() <= 200 {
        return points.to_vec();
    }
    let mut voxel_size = (radius / 28.0).max(1e-5);
    let mut result = Vec::new();
    for _ in 0..6 {
        let mut cells: BTreeMap<(i64, i64, i64), ([f64; 3], usize)> = BTreeMap::new();
        for &p in points {
            let d = sub3(p, center);
            // Skip extreme outliers (> 3x P90 radius).
            if norm3(d) > radius * 3.0 {
                continue;
            }
            let key = (
                (d[0] / voxel_size).floor() as i64,
                (d[1] / voxel_size).floor() as i64,
                (d[2] / voxel_size).floor() as i64,
            );
            let entry = cells.entry(key).or_insert(([0.0; 3], 0));
            entry.0 = add3(entry.0, p);
            entry.1 += 1;
        }
        result.clear();
        result.reserve(cells.len());
        for (sum, cnt) in cells.into_values() {
            result.push(scale3(sum, 1.0 / (cnt as f64)));
        }
        if result.len() <= MAX_VOXEL_POINTS {
            break;
        }
        voxel_size *= 1.45;
    }
    result
}

/// Refine plane normal and centroid via covariance smallest eigenvector (3x3 Jacobi).
fn refine_plane_normal(inliers: &[Vec3], fallback: Vec3) -> (Vec3, Vec3) {
    if inliers.len() < 3 {
        return (fallback, inliers.first().copied().unwrap_or([0.0; 3]));
    }
    let n = inliers.len() as f64;
    let mut mean = [0.0f64; 3];
    for &p in inliers {
        mean = add3(mean, p);
    }
    mean = scale3(mean, 1.0 / n);

    let mut cov: Mat3 = [[0.0; 3]; 3];
    for &p in inliers {
        let d = sub3(p, mean);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    // 3x3 Jacobi
    let mut v = identity_mat3();
    for _ in 0..32 {
        let mut max_val = 0.0f64;
        let (mut p, mut q) = (0usize, 1usize);
        for i in 0..3 {
            for j in (i + 1)..3 {
                if cov[i][j].abs() > max_val {
                    max_val = cov[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_val <= 1e-14 {
            break;
        }
        let app = cov[p][p];
        let aqq = cov[q][q];
        let apq = cov[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = 0.0;
        cov[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = cov[r][p];
                let arq = cov[r][q];
                cov[r][p] = c * arp - s * arq;
                cov[p][r] = cov[r][p];
                cov[r][q] = s * arp + c * arq;
                cov[q][r] = cov[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    let min_col = (0..3)
        .min_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b]))
        .unwrap_or(0);
    let mut normal = normalize3([v[0][min_col], v[1][min_col], v[2][min_col]]).unwrap_or(fallback);
    if dot3(normal, fallback) < 0.0 {
        normal = scale3(normal, -1.0);
    }
    (normal, mean)
}

fn plane_footprint_span(inliers: &[Vec3], center: Vec3, normal: Vec3) -> f64 {
    if inliers.len() < 3 {
        return 0.0;
    }
    let seed = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let Some(t1) = normalize3(cross3(normal, seed)) else {
        return 0.0;
    };
    let t2 = cross3(normal, t1);
    let mut min1 = f64::INFINITY;
    let mut max1 = f64::NEG_INFINITY;
    let mut min2 = f64::INFINITY;
    let mut max2 = f64::NEG_INFINITY;
    for &p in inliers {
        let d = sub3(p, center);
        let u = dot3(d, t1);
        let v = dot3(d, t2);
        min1 = min1.min(u);
        max1 = max1.max(u);
        min2 = min2.min(v);
        max2 = max2.max(v);
    }
    ((max1 - min1).max(0.0)).hypot((max2 - min2).max(0.0))
}

/// Detect and rank candidate ground planes from raw 3D points + camera poses.
pub fn detect_ground_plane_candidates(
    model: &ColmapObservationModel,
    camera_up_hint: Option<Vec3>,
) -> GroundPlaneDetectionReport {
    let raw_pts: Vec<Vec3> = model
        .points3d
        .iter()
        .filter(|p| p.xyz.iter().all(|v| v.is_finite()))
        .map(|p| p.xyz)
        .collect();
    let total_points = raw_pts.len();

    if total_points < 24 {
        return GroundPlaneDetectionReport {
            total_points,
            downsampled_points: total_points,
            distance_threshold: 0.0,
            scene_radius: 0.0,
            candidates: Vec::new(),
            best_ground_index: None,
            warnings: vec!["稀疏点云少于 24 个点，无法进行可靠的多平面 RANSAC 地面拟合".to_string()],
        };
    }

    let (scene_center, scene_radius) = robust_scene_center_and_radius(&raw_pts);
    let sampled = voxel_downsample(&raw_pts, scene_center, scene_radius);
    let sampled_total = sampled.len();
    let dist_thresh = (scene_radius * 0.018).max(1e-4);

    let mut cam_centers = Vec::with_capacity(model.images.len());
    let mut cam_up_sum = [0.0f64; 3];
    for img in &model.images {
        if let Ok(c) = camera_center_world(img.qvec, img.tvec) {
            if c.iter().all(|v| v.is_finite()) {
                cam_centers.push(c);
            }
        }
        if let Ok(r) = quat_to_rot_matrix(img.qvec) {
            cam_up_sum = add3(cam_up_sum, [-r[1][0], -r[1][1], -r[1][2]]);
        }
    }
    let up_ref = camera_up_hint
        .and_then(normalize3)
        .or_else(|| normalize3(cam_up_sum));

    let min_inliers = ((sampled_total as f64) * 0.07).ceil().max(12.0) as usize;
    let mut active: Vec<bool> = vec![true; sampled_total];
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15 ^ (sampled_total as u64));
    let mut candidates = Vec::new();
    let mut warnings = Vec::new();

    for plane_idx in 0..MAX_CANDIDATE_PLANES {
        let pool: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        if pool.len() < min_inliers {
            break;
        }

        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_normal: Option<Vec3> = None;

        for _ in 0..RANSAC_ITERATIONS {
            let i0 = pool[rng.next_usize(pool.len())];
            let i1 = pool[rng.next_usize(pool.len())];
            let i2 = pool[rng.next_usize(pool.len())];
            if i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let p0 = sampled[i0];
            let e1 = sub3(sampled[i1], p0);
            let e2 = sub3(sampled[i2], p0);
            let Some(n) = normalize3(cross3(e1, e2)) else {
                continue;
            };
            let d = -dot3(n, p0);

            let mut count = 0usize;
            for &idx in &pool {
                if (dot3(n, sampled[idx]) + d).abs() <= dist_thresh {
                    count += 1;
                }
            }
            if count > best_inliers.len() {
                best_normal = Some(n);
                best_inliers.clear();
                best_inliers.reserve(count);
                for &idx in &pool {
                    if (dot3(n, sampled[idx]) + d).abs() <= dist_thresh {
                        best_inliers.push(idx);
                    }
                }
            }
        }

        if best_inliers.len() < min_inliers {
            break;
        }
        let Some(init_n) = best_normal else {
            break;
        };

        let inlier_pts: Vec<Vec3> = best_inliers.iter().map(|&i| sampled[i]).collect();
        let (mut normal, center) = refine_plane_normal(&inlier_pts, init_n);

        // Re-collect inliers around refined plane so residual count is accurate.
        let refined_d = -dot3(normal, center);
        let final_inliers: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|&i| (dot3(normal, sampled[i]) + refined_d).abs() <= dist_thresh)
            .collect();
        if final_inliers.len() < min_inliers {
            break;
        }
        for &i in &final_inliers {
            active[i] = false;
        }
        let final_pts: Vec<Vec3> = final_inliers.iter().map(|&i| sampled[i]).collect();

        // Orient plane normal toward camera-up hint if strong, else toward the side with most cameras.
        let mut cam_pos_count = 0usize;
        for &c in &cam_centers {
            if dot3(sub3(c, center), normal) >= 0.0 {
                cam_pos_count += 1;
            }
        }
        let flip = if let Some(u) = up_ref {
            let align = dot3(normal, u);
            if align.abs() > 0.25 {
                align < 0.0
            } else if !cam_centers.is_empty() {
                cam_pos_count * 2 < cam_centers.len()
            } else {
                false
            }
        } else if !cam_centers.is_empty() {
            cam_pos_count * 2 < cam_centers.len()
        } else {
            false
        };
        if flip {
            normal = scale3(normal, -1.0);
            cam_pos_count = cam_centers.len().saturating_sub(cam_pos_count);
        }

        let cameras_above_ratio = if !cam_centers.is_empty() {
            cam_pos_count as f64 / (cam_centers.len() as f64)
        } else {
            0.5
        };

        let angle_to_up = up_ref.and_then(|u| angle_between_deg(normal, u));
        let inlier_ratio = final_inliers.len() as f64 / (sampled_total as f64);
        let span_ratio = (plane_footprint_span(&final_pts, center, normal) / (scene_radius * 2.0)).clamp(0.0, 1.5);

        // Classify plane explicitly (ground vs wall vs ceiling vs slope vs low support).
        let (classification, up_score, note) = match angle_to_up {
            Some(ang) if ang >= 60.0 => (
                PlaneClassification::WallSuspected,
                0.0,
                format!("与相机上方向夹角 {ang:.1}°，近似竖直（疑似墙面），已降权"),
            ),
            Some(ang) if cameras_above_ratio < 0.25 && ang <= 45.0 => (
                PlaneClassification::CeilingSuspected,
                0.15,
                format!("仅 {:.0}% 相机位于平面上方（疑似天花板或头顶结构），已降权", cameras_above_ratio * 100.0),
            ),
            Some(ang) if ang > 28.0 && ang < 60.0 => (
                PlaneClassification::SlopeSuspected,
                (1.0 - ang / 90.0).max(0.0) * 0.6,
                format!("相对相机上方向倾斜 {ang:.1}°（疑似坡面或倾斜拍摄），请人工核对"),
            ),
            Some(ang) => (
                PlaneClassification::GroundCandidate,
                (1.0 - ang / 45.0).clamp(0.0, 1.0),
                format!("符合水平地面先验（与上方向夹角 {ang:.1}°，{:.0}% 相机在上方）", cameras_above_ratio * 100.0),
            ),
            None => (
                PlaneClassification::LowSupport,
                0.4,
                "缺少相机上方向先验，仅按空间覆盖与相机位置排序".to_string(),
            ),
        };

        let cam_score = if !cam_centers.is_empty() {
            if cameras_above_ratio >= 0.75 {
                1.0
            } else if cameras_above_ratio >= 0.5 {
                0.6
            } else {
                0.1
            }
        } else {
            0.4
        };
        let span_score = (span_ratio / 0.6).clamp(0.0, 1.0);
        let inlier_score = (inlier_ratio / 0.35).clamp(0.0, 1.0);

        let raw_score = 0.45 * up_score + 0.30 * cam_score + 0.15 * span_score + 0.10 * inlier_score;
        let score = if matches!(
            classification,
            PlaneClassification::WallSuspected | PlaneClassification::CeilingSuspected
        ) {
            raw_score * 0.25
        } else {
            raw_score
        };

        let confidence = match classification {
            PlaneClassification::GroundCandidate if score >= 0.72 && cameras_above_ratio >= 0.8 => {
                AlignmentConfidence::High
            }
            PlaneClassification::GroundCandidate | PlaneClassification::SlopeSuspected if score >= 0.48 => {
                AlignmentConfidence::Medium
            }
            _ => AlignmentConfidence::Low,
        };

        let auto_rotation = rotation_from_to(normal, TARGET_DATA_UP).unwrap_or_else(|_| identity_mat3());

        candidates.push(GroundPlaneCandidate {
            id: format!("plane_{}", plane_idx + 1),
            normal,
            center,
            inlier_count: final_inliers.len(),
            sampled_point_count: sampled_total,
            inlier_ratio,
            angle_to_camera_up_deg: angle_to_up,
            cameras_above_ratio,
            span_ratio,
            score,
            classification,
            confidence,
            auto_rotation,
            note,
        });
    }

    // Sort highest score first (so ground candidates come before walls/ceilings).
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

    let best_ground_index = candidates.iter().position(|c| {
        matches!(c.classification, PlaneClassification::GroundCandidate)
            && matches!(c.confidence, AlignmentConfidence::High | AlignmentConfidence::Medium)
    });

    if candidates.is_empty() {
        warnings.push("未拟合出满足最小内点比例的平面，建议改用相机朝向、三点选面或手动微调".to_string());
    } else if best_ground_index.is_none() {
        warnings.push("检测到候选平面但均不符合可靠地面先验（可能为墙面/坡面/无地面场景），已禁止自动采纳".to_string());
    }

    GroundPlaneDetectionReport {
        total_points,
        downsampled_points: sampled_total,
        distance_threshold: dist_thresh,
        scene_radius,
        candidates,
        best_ground_index,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        ColmapCamera, ColmapCameraModel, ColmapImage, ColmapModelFormat,
        ColmapObservationDiagnostics, ColmapPoint3D,
    };
    use crate::reconstruction::alignment::{euler_xyz_fixed_deg_to_mat3, mat3_mul_vec, mat3_transpose};

    fn empty_diag() -> ColmapObservationDiagnostics {
        ColmapObservationDiagnostics {
            camera_count: 1,
            image_count: 0,
            point3d_count: 0,
            total_feature_count: 0,
            unmatched_feature_count: 0,
            matched_feature_count: 0,
            total_track_entries: 0,
            valid_bidirectional_count: 0,
            reliable_covisibility_available: true,
            missing_camera_refs: Vec::new(),
            missing_point3d_refs: Vec::new(),
            missing_image_refs_in_tracks: Vec::new(),
            out_of_bounds_point2d_refs: Vec::new(),
            bidirectional_mismatches: Vec::new(),
            unsupported_camera_models: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn make_level_cameras(n: usize, y_cam: f64) -> Vec<ColmapImage> {
        // Cameras looking horizontally along +Z with Y-down (up = -Y).
        (0..n)
            .map(|i| {
                let x = (i as f64 - (n as f64 - 1.0) * 0.5) * 0.8;
                ColmapImage {
                    image_id: (i + 1) as u32,
                    camera_id: 1,
                    name: format!("c_{i:02}.jpg"),
                    qvec: [1.0, 0.0, 0.0, 0.0],
                    tvec: [-x, -y_cam, 0.0],
                    points2d: Vec::new(),
                }
            })
            .collect()
    }

    #[test]
    fn ga_p2_01_wall_dominant_scene_picks_ground_not_wall() {
        let mut pts = Vec::new();
        let mut pid = 1u64;
        // Dominant vertical wall at z = 5.0 with 300 points (3x more than ground!)
        for ix in 0..20 {
            for iy in 0..15 {
                pts.push(ColmapPoint3D {
                    point3d_id: pid,
                    xyz: [(ix as f64 - 10.0) * 0.4, (iy as f64 - 12.0) * 0.3, 5.0],
                    rgb: [180, 180, 180],
                    error: 0.1,
                    track: Vec::new(),
                });
                pid += 1;
            }
        }
        // Horizontal ground at y = +2.0 (below cameras at y = 0.0 in Y-down!) with 100 points.
        for ix in 0..10 {
            for iz in 0..10 {
                pts.push(ColmapPoint3D {
                    point3d_id: pid,
                    xyz: [(ix as f64 - 5.0) * 0.8, 2.0, iz as f64 * 0.7 - 1.0],
                    rgb: [120, 140, 120],
                    error: 0.1,
                    track: Vec::new(),
                });
                pid += 1;
            }
        }

        let model = ColmapObservationModel {
            format: ColmapModelFormat::Binary,
            cameras: vec![ColmapCamera {
                camera_id: 1,
                model: ColmapCameraModel::Pinhole,
                width: 640,
                height: 480,
                params: vec![500.0, 500.0, 320.0, 240.0],
            }],
            images: make_level_cameras(6, 0.0),
            points3d: pts,
            valid_observations: Vec::new(),
            diagnostics: empty_diag(),
        };

        let report = detect_ground_plane_candidates(&model, Some(TARGET_DATA_UP));
        let best_idx = report.best_ground_index.expect("should identify ground despite wall having 3x points");
        assert_eq!(best_idx, 0);
        let best = &report.candidates[best_idx];
        assert_eq!(best.classification, PlaneClassification::GroundCandidate);
        let ang = angle_between_deg(best.normal, TARGET_DATA_UP).unwrap();
        assert!(ang < 2.0, "expected ground normal near (0,-1,0), got ang={ang} deg");

        // Wall must be present and explicitly labeled WallSuspected!
        assert!(report
            .candidates
            .iter()
            .any(|c| c.classification == PlaneClassification::WallSuspected));
    }

    #[test]
    fn ga_p2_01_ceiling_excluded_and_no_ground_refuses_auto_pick() {
        let mut pts = Vec::new();
        let mut pid = 1u64;
        // Floor at y = +2.0, ceiling at y = -2.0 (cameras at y = 0.0).
        for ix in 0..10 {
            for iz in 0..10 {
                pts.push(ColmapPoint3D {
                    point3d_id: pid,
                    xyz: [(ix as f64 - 5.0) * 0.7, 2.0, iz as f64 * 0.7],
                    rgb: [100, 120, 100],
                    error: 0.1,
                    track: Vec::new(),
                });
                pid += 1;
                pts.push(ColmapPoint3D {
                    point3d_id: pid,
                    xyz: [(ix as f64 - 5.0) * 0.7, -2.0, iz as f64 * 0.7],
                    rgb: [220, 220, 220],
                    error: 0.1,
                    track: Vec::new(),
                });
                pid += 1;
            }
        }
        let model = ColmapObservationModel {
            format: ColmapModelFormat::Binary,
            cameras: vec![],
            images: make_level_cameras(6, 0.0),
            points3d: pts,
            valid_observations: Vec::new(),
            diagnostics: empty_diag(),
        };
        let rep = detect_ground_plane_candidates(&model, Some(TARGET_DATA_UP));
        let best = &rep.candidates[rep.best_ground_index.expect("floor should win over ceiling")];
        assert!(best.cameras_above_ratio > 0.9);
        assert!(rep
            .candidates
            .iter()
            .any(|c| c.classification == PlaneClassification::CeilingSuspected));

        // Now wall-only scene (no horizontal ground) must NOT produce best_ground_index!
        let mut wall_only = Vec::new();
        let mut wpid = 1u64;
        for ix in 0..15 {
            for iy in 0..10 {
                wall_only.push(ColmapPoint3D {
                    point3d_id: wpid,
                    xyz: [(ix as f64 - 7.0) * 0.4, (iy as f64 - 5.0) * 0.4, 4.0],
                    rgb: [150, 150, 150],
                    error: 0.1,
                    track: Vec::new(),
                });
                wpid += 1;
            }
        }
        let wall_model = ColmapObservationModel {
            format: ColmapModelFormat::Binary,
            cameras: vec![],
            images: make_level_cameras(5, 0.0),
            points3d: wall_only,
            valid_observations: Vec::new(),
            diagnostics: empty_diag(),
        };
        let wall_rep = detect_ground_plane_candidates(&wall_model, Some(TARGET_DATA_UP));
        assert!(wall_rep.best_ground_index.is_none());
        assert!(!wall_rep.warnings.is_empty());

        // Slope plane (38° tilt relative to camera up) should be classified as SlopeSuspected!
        let slope_r = euler_xyz_fixed_deg_to_mat3([38.0, 0.0, 0.0]).unwrap();
        let mut slope_pts = Vec::new();
        let mut spid = 1u64;
        for ix in 0..10 {
            for iz in 0..10 {
                let p = mat3_mul_vec(slope_r, [(ix as f64 - 5.0) * 0.5, 1.5, (iz as f64 - 5.0) * 0.5]);
                slope_pts.push(ColmapPoint3D {
                    point3d_id: spid,
                    xyz: p,
                    rgb: [140, 140, 100],
                    error: 0.1,
                    track: Vec::new(),
                });
                spid += 1;
            }
        }
        let slope_model = ColmapObservationModel {
            format: ColmapModelFormat::Binary,
            cameras: vec![],
            images: make_level_cameras(5, 0.0),
            points3d: slope_pts,
            valid_observations: Vec::new(),
            diagnostics: empty_diag(),
        };
        let slope_rep = detect_ground_plane_candidates(&slope_model, Some(TARGET_DATA_UP));
        assert!(slope_rep
            .candidates
            .iter()
            .any(|c| c.classification == PlaneClassification::SlopeSuspected));
        let _ = mat3_transpose(slope_r);
    }
}
