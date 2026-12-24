//! LS-P0-02: Double-precision projection self-check, camera pose math,
//! spatial frame estimation, and reversible local-origin transforms.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::colmap_observations::{
    ColmapCamera, ColmapCameraModel, ColmapImage, ColmapObservationModel,
};

/// Result of projecting a 3D world point into an image's pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedPixel {
    pub u: f64,
    pub v: f64,
    pub depth: f64,
    pub in_image_bounds: bool,
}

/// Reason why a 3D point could not be projected into a camera.
#[derive(Debug, Clone, PartialEq)]
pub enum ProjectionFailure {
    NonPositiveDepth { depth: f64 },
    UnsupportedCameraModel { model: String, reason: String },
    InvalidProjectionParameters { reason: String },
}

/// Convert COLMAP world-to-camera unit quaternion `[qw, qx, qy, qz]` into a 3x3 rotation matrix.
pub fn quat_to_rot_matrix(qvec: [f64; 4]) -> Result<[[f64; 3]; 3], String> {
    let norm = (qvec[0] * qvec[0] + qvec[1] * qvec[1] + qvec[2] * qvec[2] + qvec[3] * qvec[3]).sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err("四元数模长无效，无法构建旋转矩阵".to_string());
    }
    let w = qvec[0] / norm;
    let x = qvec[1] / norm;
    let y = qvec[2] / norm;
    let z = qvec[3] / norm;

    Ok([
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ])
}

/// Transform a 3D world coordinate into camera coordinates (`R * X + t`).
pub fn world_to_camera_point(
    qvec: [f64; 4],
    tvec: [f64; 3],
    world_xyz: [f64; 3],
) -> Result<[f64; 3], String> {
    let r = quat_to_rot_matrix(qvec)?;
    Ok([
        r[0][0] * world_xyz[0] + r[0][1] * world_xyz[1] + r[0][2] * world_xyz[2] + tvec[0],
        r[1][0] * world_xyz[0] + r[1][1] * world_xyz[1] + r[1][2] * world_xyz[2] + tvec[1],
        r[2][0] * world_xyz[0] + r[2][1] * world_xyz[1] + r[2][2] * world_xyz[2] + tvec[2],
    ])
}

/// Compute camera center in world coordinates: `C = -R^T * t`.
pub fn camera_center_world(qvec: [f64; 4], tvec: [f64; 3]) -> Result<[f64; 3], String> {
    let r = quat_to_rot_matrix(qvec)?;
    Ok([
        -(r[0][0] * tvec[0] + r[1][0] * tvec[1] + r[2][0] * tvec[2]),
        -(r[0][1] * tvec[0] + r[1][1] * tvec[1] + r[2][1] * tvec[2]),
        -(r[0][2] * tvec[0] + r[1][2] * tvec[1] + r[2][2] * tvec[2]),
    ])
}

/// Compute unit viewing forward vector (`R^T * [0, 0, 1]`, third row of `R`).
pub fn camera_forward_world(qvec: [f64; 4]) -> Result<[f64; 3], String> {
    let r = quat_to_rot_matrix(qvec)?;
    Ok(r[2])
}

/// Project a world 3D point into pixel coordinates using the camera's exact intrinsic/distortion model.
///
/// Supports `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, and `FULL_OPENCV`.
/// Other models return `ProjectionFailure::UnsupportedCameraModel` rather than guessing pinhole.
pub fn project_world_point(
    camera: &ColmapCamera,
    qvec: [f64; 4],
    tvec: [f64; 3],
    world_xyz: [f64; 3],
) -> Result<ProjectedPixel, ProjectionFailure> {
    let cam_pt = world_to_camera_point(qvec, tvec, world_xyz).map_err(|reason| {
        ProjectionFailure::InvalidProjectionParameters { reason }
    })?;
    let depth = cam_pt[2];
    if !depth.is_finite() || depth <= 1e-12 {
        return Err(ProjectionFailure::NonPositiveDepth { depth });
    }

    let xn = cam_pt[0] / depth;
    let yn = cam_pt[1] / depth;

    let (u, v) = match camera.model {
        ColmapCameraModel::SimplePinhole => {
            let [f, cx, cy] = [camera.params[0], camera.params[1], camera.params[2]];
            (f * xn + cx, f * yn + cy)
        }
        ColmapCameraModel::Pinhole => {
            let [fx, fy, cx, cy] = [
                camera.params[0],
                camera.params[1],
                camera.params[2],
                camera.params[3],
            ];
            (fx * xn + cx, fy * yn + cy)
        }
        ColmapCameraModel::SimpleRadial => {
            let [f, cx, cy, k] = [
                camera.params[0],
                camera.params[1],
                camera.params[2],
                camera.params[3],
            ];
            let r2 = xn * xn + yn * yn;
            let radial = 1.0 + k * r2;
            (f * xn * radial + cx, f * yn * radial + cy)
        }
        ColmapCameraModel::Radial => {
            let [f, cx, cy, k1, k2] = [
                camera.params[0],
                camera.params[1],
                camera.params[2],
                camera.params[3],
                camera.params[4],
            ];
            let r2 = xn * xn + yn * yn;
            let radial = 1.0 + k1 * r2 + k2 * r2 * r2;
            (f * xn * radial + cx, f * yn * radial + cy)
        }
        ColmapCameraModel::OpenCv | ColmapCameraModel::FullOpenCv => {
            let [fx, fy, cx, cy, k1, k2, p1, p2] = [
                camera.params[0],
                camera.params[1],
                camera.params[2],
                camera.params[3],
                camera.params[4],
                camera.params[5],
                camera.params[6],
                camera.params[7],
            ];
            let r2 = xn * xn + yn * yn;
            let r4 = r2 * r2;
            let mut radial = 1.0 + k1 * r2 + k2 * r4;
            if camera.model == ColmapCameraModel::FullOpenCv {
                let r6 = r4 * r2;
                let denom = 1.0 + camera.params[9] * r2 + camera.params[10] * r4 + camera.params[11] * r6;
                if denom.abs() < 1e-12 {
                    return Err(ProjectionFailure::InvalidProjectionParameters {
                        reason: "FULL_OPENCV 径向畸变分母接近零".into(),
                    });
                }
                radial = (radial + camera.params[8] * r6) / denom;
            }
            let dx = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
            let dy = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
            let xd = xn * radial + dx;
            let yd = yn * radial + dy;
            (fx * xd + cx, fy * yd + cy)
        }
        other => {
            return Err(ProjectionFailure::UnsupportedCameraModel {
                model: other.as_str().to_string(),
                reason: format!(
                    "投影自检暂不支持相机模型 {}，已禁止按针孔静默估算",
                    other.as_str()
                ),
            });
        }
    };

    if !u.is_finite() || !v.is_finite() {
        return Err(ProjectionFailure::InvalidProjectionParameters {
            reason: format!("投影像素出现非有限值: ({u}, {v})"),
        });
    }

    let in_image_bounds =
        u >= 0.0 && u < camera.width as f64 && v >= 0.0 && v < camera.height as f64;
    Ok(ProjectedPixel {
        u,
        v,
        depth,
        in_image_bounds,
    })
}

/// Per-camera projection quality metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraProjectionStats {
    pub camera_id: u32,
    pub model: String,
    pub supported: bool,
    pub total_observations: usize,
    pub valid_projected: usize,
    pub non_positive_depth_count: usize,
    pub out_of_bounds_count: usize,
    pub unsupported_model_count: usize,
    pub valid_observation_rate: f64,
    pub median_error_px: Option<f64>,
    pub p95_error_px: Option<f64>,
    pub mean_error_px: Option<f64>,
    pub max_error_px: Option<f64>,
}

/// Overall projection self-check report across cameras and connected submodels.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionSelfCheckReport {
    pub per_camera: Vec<CameraProjectionStats>,
    pub connected_components: Vec<Vec<u32>>,
    pub global_median_error_px: Option<f64>,
    pub global_p95_error_px: Option<f64>,
    pub systematic_bias_suspected: bool,
    pub passed: bool,
    pub warnings: Vec<String>,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    if sorted.len() == 1 {
        return Some(sorted[0]);
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Some(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

fn compute_connected_components(model: &ColmapObservationModel) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    for img in &model.images {
        adj.entry(img.image_id).or_default();
    }

    let mut images_by_point: HashMap<u64, Vec<u32>> = HashMap::new();
    for obs in &model.valid_observations {
        images_by_point.entry(obs.point3d_id).or_default().push(obs.image_id);
    }
    for mut imgs in images_by_point.into_values() {
        imgs.sort_unstable();
        imgs.dedup();
        if let Some(&first) = imgs.first() {
            for &other in &imgs[1..] {
                adj.entry(first).or_default().insert(other);
                adj.entry(other).or_default().insert(first);
            }
        }
    }

    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    let mut all_ids: Vec<u32> = model.images.iter().map(|i| i.image_id).collect();
    all_ids.sort_unstable();

    for start in all_ids {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(cur) = stack.pop() {
            comp.push(cur);
            if let Some(neighbors) = adj.get(&cur) {
                for &n in neighbors {
                    if visited.insert(n) {
                        stack.push(n);
                    }
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

/// Run projection self-check over verified bidirectional observations (`model.valid_observations`).
pub fn run_projection_self_check(model: &ColmapObservationModel) -> ProjectionSelfCheckReport {
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        model.cameras.iter().map(|c| (c.camera_id, c)).collect();
    let img_by_id: HashMap<u32, &ColmapImage> =
        model.images.iter().map(|i| (i.image_id, i)).collect();
    let pt_by_id: HashMap<u64, [f64; 3]> = model
        .points3d
        .iter()
        .map(|p| (p.point3d_id, p.xyz))
        .collect();

    #[derive(Default)]
    struct CamAccum {
        total: usize,
        valid_projected: usize,
        non_pos_depth: usize,
        out_of_bounds: usize,
        unsupported: usize,
        errors: Vec<f64>,
    }

    let mut by_cam: BTreeMap<u32, CamAccum> = model
        .cameras
        .iter()
        .map(|c| (c.camera_id, CamAccum::default()))
        .collect();
    let mut all_errors = Vec::new();
    let mut warnings = Vec::new();

    if !model.diagnostics.missing_camera_refs.is_empty() {
        warnings.push(format!(
            "存在 {} 张图像引用了未知 camera_id",
            model.diagnostics.missing_camera_refs.len()
        ));
    }

    for obs in &model.valid_observations {
        let Some(img) = img_by_id.get(&obs.image_id) else {
            continue;
        };
        let Some(cam) = cam_by_id.get(&img.camera_id) else {
            continue;
        };
        let Some(&xyz) = pt_by_id.get(&obs.point3d_id) else {
            continue;
        };
        let pt2d = &img.points2d[obs.point2d_idx as usize];
        let acc = by_cam.entry(cam.camera_id).or_default();
        acc.total += 1;

        match project_world_point(cam, img.qvec, img.tvec, xyz) {
            Ok(proj) => {
                if !proj.in_image_bounds {
                    acc.out_of_bounds += 1;
                } else {
                    acc.valid_projected += 1;
                }
                let err = (proj.u - pt2d.x).hypot(proj.v - pt2d.y);
                acc.errors.push(err);
                all_errors.push(err);
            }
            Err(ProjectionFailure::NonPositiveDepth { .. }) => {
                acc.non_pos_depth += 1;
            }
            Err(ProjectionFailure::UnsupportedCameraModel { .. }) => {
                acc.unsupported += 1;
            }
            Err(ProjectionFailure::InvalidProjectionParameters { .. }) => {
                acc.non_pos_depth += 1;
            }
        }
    }

    let mut per_camera = Vec::with_capacity(model.cameras.len());
    let mut has_unsupported_with_obs = false;

    for cam in &model.cameras {
        let mut acc = by_cam.remove(&cam.camera_id).unwrap_or_default();
        acc.errors.sort_by(f64::total_cmp);
        let supported = acc.unsupported == 0
            && matches!(
                cam.model,
                ColmapCameraModel::SimplePinhole
                    | ColmapCameraModel::Pinhole
                    | ColmapCameraModel::SimpleRadial
                    | ColmapCameraModel::Radial
                    | ColmapCameraModel::OpenCv
                    | ColmapCameraModel::FullOpenCv
            );
        if acc.unsupported > 0 {
            has_unsupported_with_obs = true;
            warnings.push(format!(
                "相机 {} ({}) 暂不支持当前投影自检，涉及 {} 条观测",
                cam.camera_id,
                cam.model.as_str(),
                acc.unsupported
            ));
        }

        let rate = if acc.total > 0 {
            acc.valid_projected as f64 / acc.total as f64
        } else {
            0.0
        };
        let mean_error_px = if !acc.errors.is_empty() {
            Some(acc.errors.iter().sum::<f64>() / acc.errors.len() as f64)
        } else {
            None
        };
        let max_error_px = acc.errors.last().copied();
        let median_error_px = percentile_sorted(&acc.errors, 0.5);
        let p95_error_px = percentile_sorted(&acc.errors, 0.95);

        if acc.non_pos_depth > 0 {
            warnings.push(format!(
                "相机 {} 有 {} 条观测深度非正（位于相机后方）",
                cam.camera_id, acc.non_pos_depth
            ));
        }
        if acc.out_of_bounds > 0 {
            warnings.push(format!(
                "相机 {} 有 {} 条投影落在图像边界之外",
                cam.camera_id, acc.out_of_bounds
            ));
        }

        per_camera.push(CameraProjectionStats {
            camera_id: cam.camera_id,
            model: cam.model.as_str().to_string(),
            supported,
            total_observations: acc.total,
            valid_projected: acc.valid_projected,
            non_positive_depth_count: acc.non_pos_depth,
            out_of_bounds_count: acc.out_of_bounds,
            unsupported_model_count: acc.unsupported,
            valid_observation_rate: rate,
            median_error_px,
            p95_error_px,
            mean_error_px,
            max_error_px,
        });
    }

    all_errors.sort_by(f64::total_cmp);
    let global_median_error_px = percentile_sorted(&all_errors, 0.5);
    let global_p95_error_px = percentile_sorted(&all_errors, 0.95);

    let connected_components = compute_connected_components(model);
    if connected_components.len() > 1 {
        warnings.push(format!(
            "检测到 {} 个未连通的相机观测子模型，禁止直接自动融合",
            connected_components.len()
        ));
    }

    let total_valid: usize = per_camera.iter().map(|c| c.valid_projected).sum();
    let total_obs: usize = per_camera.iter().map(|c| c.total_observations).sum();
    let systematic_bias_suspected = global_median_error_px.is_some_and(|m| m > 4.0)
        || (total_obs > 0 && (total_valid as f64 / total_obs as f64) < 0.75);
    if systematic_bias_suspected {
        warnings.push("投影自检发现系统性偏差或有效观测率过低，请核对内参/去畸变/姿态约定".to_string());
    }

    let passed = total_valid > 0
        && model.diagnostics.missing_camera_refs.is_empty()
        && !has_unsupported_with_obs
        && connected_components.len() <= 1
        && !systematic_bias_suspected;

    ProjectionSelfCheckReport {
        per_camera,
        connected_components,
        global_median_error_px,
        global_p95_error_px,
        systematic_bias_suspected,
        passed,
        warnings,
    }
}

/// Source of spatial scale for the global coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleSource {
    SceneUnits,
    CalibratedMetric,
}

/// Source of ground-plane orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundAxisSource {
    ExplicitGravity,
    EstimatedFromTrajectory,
    DefaultColmapAxes,
}

/// Global double-precision spatial reference frame shared across all blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialFrame {
    pub origin: [f64; 3],
    /// Orthonormal basis `[right, forward, up]` in world coordinates.
    pub axes: [[f64; 3]; 3],
    pub scale_source: ScaleSource,
    pub units_per_meter: Option<f64>,
    pub ground_source: GroundAxisSource,
}

impl Default for SpatialFrame {
    fn default() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            scale_source: ScaleSource::SceneUnits,
            units_per_meter: None,
            ground_source: GroundAxisSource::DefaultColmapAxes,
        }
    }
}

/// Estimate a consistent global spatial reference frame from gravity or camera trajectory.
pub fn estimate_spatial_frame(
    model: &ColmapObservationModel,
    gravity_up: Option<[f64; 3]>,
    units_per_meter: Option<f64>,
) -> Result<SpatialFrame, String> {
    let (scale_source, units) = match units_per_meter {
        Some(u) if u.is_finite() && u > 0.0 => (ScaleSource::CalibratedMetric, Some(u)),
        Some(u) => return Err(format!("非法尺度比例 units_per_meter: {u}")),
        None => (ScaleSource::SceneUnits, None),
    };

    if let Some(up_raw) = gravity_up {
        let up = normalize3(up_raw).ok_or_else(|| "重力方向向量模长为零或非有限".to_string())?;
        let axes = orthonormal_basis_from_up(up);
        return Ok(SpatialFrame {
            origin: [0.0, 0.0, 0.0],
            axes,
            scale_source,
            units_per_meter: units,
            ground_source: GroundAxisSource::ExplicitGravity,
        });
    }

    // Without explicit gravity, keep standard COLMAP axes unless trajectory provides camera-up cues.
    if model.images.is_empty() {
        return Ok(SpatialFrame {
            scale_source,
            units_per_meter: units,
            ..SpatialFrame::default()
        });
    }

    let mut sum_up = [0.0f64; 3];
    for img in &model.images {
        let r = quat_to_rot_matrix(img.qvec)?;
        // COLMAP camera +Y points down, so world up estimate from camera is -R^T * [0, 1, 0] = -r[1].
        sum_up[0] -= r[1][0];
        sum_up[1] -= r[1][1];
        sum_up[2] -= r[1][2];
    }
    if let Some(up) = normalize3(sum_up) {
        Ok(SpatialFrame {
            origin: [0.0, 0.0, 0.0],
            axes: orthonormal_basis_from_up(up),
            scale_source,
            units_per_meter: units,
            ground_source: GroundAxisSource::EstimatedFromTrajectory,
        })
    } else {
        Ok(SpatialFrame {
            scale_source,
            units_per_meter: units,
            ..SpatialFrame::default()
        })
    }
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    if !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm <= 1e-12 {
        None
    } else {
        Some([v[0] / norm, v[1] / norm, v[2] / norm])
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn orthonormal_basis_from_up(up: [f64; 3]) -> [[f64; 3]; 3] {
    let ref_x = if up[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let forward = normalize3(cross3(up, ref_x)).unwrap_or([0.0, 0.0, 1.0]);
    let right = normalize3(cross3(forward, up)).unwrap_or([1.0, 0.0, 0.0]);
    [right, forward, up]
}

/// Reversible pure-translation shift between global world coordinates and block-local coordinates.
///
/// Only subtracts `local_origin` when entering a block and adds it back on export/merge,
/// keeping axes and scale strictly invariant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOriginTransform {
    pub local_origin: [f64; 3],
}

impl LocalOriginTransform {
    pub fn new(local_origin: [f64; 3]) -> Result<Self, String> {
        if !local_origin.iter().all(|v| v.is_finite()) {
            return Err("局部原点包含非有限值".to_string());
        }
        Ok(Self { local_origin })
    }

    pub fn world_to_local_point(&self, world_xyz: [f64; 3]) -> [f64; 3] {
        [
            world_xyz[0] - self.local_origin[0],
            world_xyz[1] - self.local_origin[1],
            world_xyz[2] - self.local_origin[2],
        ]
    }

    pub fn local_to_world_point(&self, local_xyz: [f64; 3]) -> [f64; 3] {
        [
            local_xyz[0] + self.local_origin[0],
            local_xyz[1] + self.local_origin[1],
            local_xyz[2] + self.local_origin[2],
        ]
    }

    /// Shift `tvec` so camera center translates by `-local_origin`:
    /// `t_local = t_world + R * O`, giving `C_local = -R^T * t_local = C_world - O`.
    pub fn world_to_local_tvec(&self, qvec: [f64; 4], t_world: [f64; 3]) -> Result<[f64; 3], String> {
        let r = quat_to_rot_matrix(qvec)?;
        let o = self.local_origin;
        Ok([
            t_world[0] + r[0][0] * o[0] + r[0][1] * o[1] + r[0][2] * o[2],
            t_world[1] + r[1][0] * o[0] + r[1][1] * o[1] + r[1][2] * o[2],
            t_world[2] + r[2][0] * o[0] + r[2][1] * o[1] + r[2][2] * o[2],
        ])
    }

    /// Inverse of `world_to_local_tvec`: `t_world = t_local - R * O`.
    pub fn local_to_world_tvec(&self, qvec: [f64; 4], t_local: [f64; 3]) -> Result<[f64; 3], String> {
        let r = quat_to_rot_matrix(qvec)?;
        let o = self.local_origin;
        Ok([
            t_local[0] - (r[0][0] * o[0] + r[0][1] * o[1] + r[0][2] * o[2]),
            t_local[1] - (r[1][0] * o[0] + r[1][1] * o[1] + r[1][2] * o[2]),
            t_local[2] - (r[2][0] * o[0] + r[2][1] * o[1] + r[2][2] * o[2]),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        parse_colmap_model_dir, ColmapFormatPreference,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("3dgs_ls_p0_02_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_f1_model(dir: &std::path::Path) {
        std::fs::write(dir.join("cameras.txt"), "7 PINHOLE 640 480 400 400 320 240\n").unwrap();
        std::fs::write(
            dir.join("images.txt"),
            concat!(
                "11 1 0 0 0 0.5 0 0 7 left.png\n",
                "270 240 101 10 10 -1 370 240 305 470 240 9001\n",
                "42 1 0 0 0 -0.5 0 0 7 right.png\n",
                "170 240 101 270 240 305 370 240 9001\n",
                "87 1 0 0 0 0 0 0 7 center.png\n",
                "220 240 101 320 240 305 420 240 9001\n",
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("points3D.txt"),
            concat!(
                "101 -1 0 4 255 0 0 0 11 0 42 0 87 0\n",
                "305 0 0 4 0 255 0 0 11 2 42 1 87 1\n",
                "9001 1 0 4 0 0 255 0 11 3 42 2 87 2\n",
            ),
        )
        .unwrap();
    }

    #[test]
    fn ls_p0_02_f1_projection_negative_depth_and_local_origin_roundtrip() {
        let dir = temp_dir("f1");
        write_f1_model(&dir);
        let model = parse_colmap_model_dir(&dir, ColmapFormatPreference::Text).unwrap();

        let img11 = model.images.iter().find(|i| i.image_id == 11).unwrap();
        let center11 = camera_center_world(img11.qvec, img11.tvec).unwrap();
        assert!((center11[0] + 0.5).abs() < 1e-12);
        assert!(center11[1].abs() < 1e-12);
        assert!(center11[2].abs() < 1e-12);

        let report = run_projection_self_check(&model);
        assert!(report.passed, "warnings: {:?}", report.warnings);
        assert_eq!(report.connected_components.len(), 1);
        assert_eq!(report.per_camera.len(), 1);
        let cam_stats = &report.per_camera[0];
        assert_eq!(cam_stats.total_observations, 9);
        assert_eq!(cam_stats.valid_projected, 9);
        assert!((cam_stats.valid_observation_rate - 1.0).abs() < 1e-12);
        assert!(cam_stats.median_error_px.unwrap() <= 1e-6);
        assert!(cam_stats.p95_error_px.unwrap() <= 1e-6);

        // Negative depth point (0, 0, -1) must be rejected as out of view.
        let cam7 = &model.cameras[0];
        let neg = project_world_point(cam7, img11.qvec, img11.tvec, [0.0, 0.0, -1.0]);
        assert!(matches!(
            neg,
            Err(ProjectionFailure::NonPositiveDepth { depth }) if depth < 0.0
        ));

        // Local origin round-trip on point 305 (0, 0, 4) and image 11 pose.
        let xform = LocalOriginTransform::new([10.0, -2.0, 3.0]).unwrap();
        let p305 = model.points3d.iter().find(|p| p.point3d_id == 305).unwrap();
        let p305_local = xform.world_to_local_point(p305.xyz);
        assert_eq!(p305_local, [-10.0, 2.0, 1.0]);
        assert_eq!(xform.local_to_world_point(p305_local), p305.xyz);

        // Verify rotated pose local shift preserves projection and camera center round-trip.
        let q_rot = [0.9238795325112867, 0.0, 0.3826834323650898, 0.0]; // 45 deg around Y
        let t_rot = [1.25, -0.5, 2.0];
        let t_local = xform.world_to_local_tvec(q_rot, t_rot).unwrap();
        let c_world = camera_center_world(q_rot, t_rot).unwrap();
        let c_local = camera_center_world(q_rot, t_local).unwrap();
        let c_expected = xform.world_to_local_point(c_world);
        for axis in 0..3 {
            assert!((c_local[axis] - c_expected[axis]).abs() < 1e-12);
        }
        let t_restored = xform.local_to_world_tvec(q_rot, t_local).unwrap();
        for axis in 0..3 {
            assert!((t_restored[axis] - t_rot[axis]).abs() < 1e-12);
        }
        let proj_world = project_world_point(cam7, q_rot, t_rot, p305.xyz).unwrap();
        let proj_local = project_world_point(cam7, q_rot, t_local, p305_local).unwrap();
        assert!((proj_world.u - proj_local.u).abs() < 1e-9);
        assert!((proj_world.v - proj_local.v).abs() < 1e-9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn full_opencv_projects_the_third_radial_term_and_rational_denominator() {
        let mut cam = ColmapCamera {
            camera_id: 1, model: ColmapCameraModel::FullOpenCv, width: 640, height: 480,
            params: vec![100.0, 110.0, 320.0, 240.0, 0.0, 0.0, 0.01, -0.02, 0.2, 0.5, 0.0, 0.0],
        };
        let project = |c: &ColmapCamera| project_world_point(c, [1.0, 0.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 1.0]);
        let point = project(&cam).unwrap();
        assert!((point.u - 394.0).abs() < 1e-9);
        assert!((point.v - 241.1).abs() < 1e-9);
        cam.params[9] = -1.0;
        assert!(matches!(project(&cam), Err(ProjectionFailure::InvalidProjectionParameters { .. })));
    }

    #[test]
    fn ls_p0_02_reports_opencv_errors_disconnected_submodels_and_unsupported_models() {
        // Real distortion model (OPENCV) with small noise -> reports median & P95 per camera.
        let dir = temp_dir("opencv");
        std::fs::write(
            dir.join("cameras.txt"),
            "1 OPENCV 640 480 400 400 320 240 -0.1 0.02 0.001 -0.001\n2 OPENCV_FISHEYE 640 480 400 400 320 240 0.1 0.0 0.0 0.0\n",
        )
        .unwrap();
        let cam1 = ColmapCamera {
            camera_id: 1,
            model: ColmapCameraModel::OpenCv,
            width: 640,
            height: 480,
            params: vec![400.0, 400.0, 320.0, 240.0, -0.1, 0.02, 0.001, -0.001],
        };
        let p_obs1 = project_world_point(&cam1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.25, 4.0]).unwrap();
        let p_obs2 = project_world_point(&cam1, [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.4, -0.2, 4.0]).unwrap();

        // Image 1 & 2 share points; Image 3 uses unsupported OPENCV_FISHEYE on separate point (disconnected).
        std::fs::write(
            dir.join("images.txt"),
            format!(
                "1 1 0 0 0 0 0 0 1 a.png\n{:.6} {:.6} 10 {:.6} {:.6} 11\n2 1 0 0 0 0.1 0 0 2 b.png\n320 240 12\n",
                p_obs1.u + 0.5,
                p_obs1.v,
                p_obs2.u,
                p_obs2.v + 1.5
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("points3D.txt"),
            "10 0.5 0.25 4 255 0 0 0.5 1 0\n11 -0.4 -0.2 4 0 255 0 1.5 1 1\n12 0 0 4 0 0 255 0 2 0\n",
        )
        .unwrap();

        let model = parse_colmap_model_dir(&dir, ColmapFormatPreference::Text).unwrap();
        let report = run_projection_self_check(&model);
        assert!(!report.passed);
        assert_eq!(report.connected_components.len(), 2);
        let stat1 = report.per_camera.iter().find(|c| c.camera_id == 1).unwrap();
        assert!(stat1.supported);
        assert!((stat1.median_error_px.unwrap() - 1.0).abs() < 1e-4);
        assert!(stat1.p95_error_px.unwrap() >= 1.4);

        let stat2 = report.per_camera.iter().find(|c| c.camera_id == 2).unwrap();
        assert!(!stat2.supported);
        assert_eq!(stat2.unsupported_model_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
