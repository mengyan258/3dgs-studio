//! GA-P1-01: Trajectory and sparse point-cloud diagnostics.
//!
//! - Groups registered cameras by capture `batch_id` (no cross-batch links).
//! - Prefers original `frame_index` or `timestamp_secs` from `input-manifest.json`
//!   so dropped/unregistered frame gaps are normalized by span instead of treated
//!   as instantaneous jumps. Falls back cleanly to filename reference ordering when
//!   manifest or sequence metadata is missing (legacy / unordered photos).
//! - Computes per-group median step length, legacy 6x spike comparison, adjacent
//!   relative rotation angle, per-image valid observation count, and per-image
//!   median reprojection residual (strictly via supported camera models).
//! - Separates suspicious segment count from distinct involved camera count.
//! - Reports sparse point-cloud outlier candidates (non-destructive; never deletes).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::large_scene::colmap_observations::{
    parse_colmap_model_dir, ColmapCamera, ColmapFormatPreference, ColmapImage,
    ColmapObservationModel,
};
use crate::large_scene::geometry_frame::{
    camera_center_world, project_world_point, quat_to_rot_matrix, ProjectionFailure,
};
use crate::project_store::get_recon_run;
use crate::reconstruction::alignment::{angle_between_deg, dot3, mat3_mul, mat3_transpose, norm3, sub3};
use crate::reconstruction::artifact::{resolve_sparse_model_files, InputManifest, InputManifestImage};
use crate::reconstruction::resolve_dataset_dir_for_run;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrajectoryOrderingMode {
    FrameIndex,
    Timestamp,
    FilenameReference,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageDiagnosticMetric {
    pub image_id: u32,
    pub name: String,
    pub original_file_name: String,
    pub image_path: String,
    pub batch_id: String,
    pub frame_index: Option<i64>,
    pub timestamp_secs: Option<f64>,
    pub valid_observations: usize,
    pub median_reproj_error_px: Option<f64>,
    pub reproj_available: bool,
    pub camera_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrajectorySegmentDiagnostic {
    pub segment_id: String,
    pub batch_id: String,
    pub ordering_mode: TrajectoryOrderingMode,
    pub from_image_id: u32,
    pub to_image_id: u32,
    pub from_name: String,
    pub to_name: String,
    pub from_original_name: String,
    pub to_original_name: String,
    pub from_image_path: String,
    pub to_image_path: String,
    pub from_frame_index: Option<i64>,
    pub to_frame_index: Option<i64>,
    pub from_timestamp_secs: Option<f64>,
    pub to_timestamp_secs: Option<f64>,
    /// Span in frames (if `frame_index` ordered) or seconds (if `timestamp` ordered).
    pub gap_value: Option<f64>,
    pub gap_unit: Option<String>, // "frames" | "s"
    pub is_gapped: bool,
    /// Raw Euclidean distance between camera centers in world units.
    pub distance: f64,
    /// Distance normalized by frame/time span when sequence metadata is available.
    pub normalized_step: Option<f64>,
    /// Ratio to group's median normalized step (or raw distance in filename mode).
    pub step_ratio_to_median: Option<f64>,
    /// Relative camera orientation change between consecutive views (degrees).
    pub rotation_angle_deg: Option<f64>,
    pub from_valid_observations: usize,
    pub to_valid_observations: usize,
    pub from_median_reproj_px: Option<f64>,
    pub to_median_reproj_px: Option<f64>,
    pub is_legacy_spike: bool,
    pub is_suspicious: bool,
    /// "normal" | "single" | "multi"
    pub severity: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryBatchSummary {
    pub batch_id: String,
    pub ordering_mode: TrajectoryOrderingMode,
    pub camera_count: usize,
    pub segment_count: usize,
    pub median_step: Option<f64>,
    pub legacy_median_distance: Option<f64>,
    pub legacy_spike_segments: usize,
    pub suspicious_segments: usize,
    pub involved_cameras: usize,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PointCloudOutlierSummary {
    pub total_points: usize,
    pub outlier_count: usize,
    pub outlier_ratio: f64,
    pub median_radius: f64,
    pub mad_radius: f64,
    pub threshold_radius: f64,
    pub center: [f64; 3],
    pub method: String,
    pub sample_point_ids: Vec<u64>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryDiagnosticsReport {
    pub geometry_run_id: String,
    pub has_input_manifest: bool,
    pub total_cameras: usize,
    pub total_segments: usize,
    pub legacy_spike_segments: usize,
    pub legacy_median_distance: Option<f64>,
    pub suspicious_segments: usize,
    pub suspicious_involved_cameras: usize,
    pub multi_anomaly_segments: usize,
    pub reproj_available: bool,
    pub reproj_note: String,
    pub batches: Vec<TrajectoryBatchSummary>,
    pub segments: Vec<TrajectorySegmentDiagnostic>,
    pub images: Vec<ImageDiagnosticMetric>,
    pub point_outliers: PointCloudOutlierSummary,
    pub warnings: Vec<String>,
}

fn median_sorted(sorted: &[f64]) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let n = sorted.len();
    Some(if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    })
}

fn relative_rotation_deg(q1: [f64; 4], q2: [f64; 4]) -> Option<f64> {
    let r1 = quat_to_rot_matrix(q1).ok()?;
    let r2 = quat_to_rot_matrix(q2).ok()?;
    // R_rel = R2 * R1ᵀ; trace = 1 + 2 cos(theta)
    let rel = mat3_mul(r2, mat3_transpose(r1));
    let trace = rel[0][0] + rel[1][1] + rel[2][2];
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let deg = cos_t.acos().to_degrees();
    deg.is_finite().then_some(deg)
}

fn compute_image_metrics(
    model: &ColmapObservationModel,
    dataset_images_dir: &Path,
    manifest_map: &HashMap<String, &InputManifestImage>,
) -> (HashMap<u32, ImageDiagnosticMetric>, bool, String) {
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        model.cameras.iter().map(|c| (c.camera_id, c)).collect();
    let img_by_id: HashMap<u32, &ColmapImage> =
        model.images.iter().map(|i| (i.image_id, i)).collect();
    let pt_by_id: HashMap<u64, [f64; 3]> = model
        .points3d
        .iter()
        .map(|p| (p.point3d_id, p.xyz))
        .collect();

    let mut obs_counts: HashMap<u32, usize> = HashMap::new();
    let mut errors_by_img: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut any_supported = false;
    let mut any_unsupported = false;

    for obs in &model.valid_observations {
        *obs_counts.entry(obs.image_id).or_default() += 1;
        let Some(img) = img_by_id.get(&obs.image_id) else {
            continue;
        };
        let Some(cam) = cam_by_id.get(&img.camera_id) else {
            continue;
        };
        let Some(&xyz) = pt_by_id.get(&obs.point3d_id) else {
            continue;
        };
        let Some(pt2d) = img.points2d.get(obs.point2d_idx as usize) else {
            continue;
        };
        match project_world_point(cam, img.qvec, img.tvec, xyz) {
            Ok(proj) => {
                any_supported = true;
                let err = (proj.u - pt2d.x).hypot(proj.v - pt2d.y);
                if err.is_finite() {
                    errors_by_img.entry(img.image_id).or_default().push(err);
                }
            }
            Err(ProjectionFailure::UnsupportedCameraModel { .. }) => {
                any_unsupported = true;
            }
            _ => {}
        }
    }

    let mut metrics = HashMap::with_capacity(model.images.len());
    for img in &model.images {
        let m_opt = manifest_map.get(&img.name.to_ascii_lowercase()).copied();
        let cam_model = cam_by_id
            .get(&img.camera_id)
            .map(|c| c.model.as_str().to_string())
            .unwrap_or_else(|| "UNKNOWN".to_string());
        let mut errs = errors_by_img.remove(&img.image_id).unwrap_or_default();
        errs.sort_by(f64::total_cmp);
        let median_err = median_sorted(&errs);
        let valid_observations = obs_counts.get(&img.image_id).copied().unwrap_or(0);
        let batch_id = m_opt
            .map(|m| m.batch_id.clone())
            .unwrap_or_else(|| "default".to_string());
        let original_file_name = m_opt
            .map(|m| m.original_file_name.clone())
            .unwrap_or_else(|| img.name.clone());
        let image_path = dataset_images_dir
            .join(&img.name)
            .to_string_lossy()
            .to_string();

        metrics.insert(
            img.image_id,
            ImageDiagnosticMetric {
                image_id: img.image_id,
                name: img.name.clone(),
                original_file_name,
                image_path,
                batch_id,
                frame_index: m_opt.and_then(|m| m.frame_index),
                timestamp_secs: m_opt.and_then(|m| m.timestamp_secs),
                valid_observations,
                median_reproj_error_px: median_err,
                reproj_available: median_err.is_some(),
                camera_model: cam_model,
            },
        );
    }

    let reproj_note = if any_supported && !any_unsupported {
        "逐图重投影中位残差基于完整双向观测计算".to_string()
    } else if any_supported && any_unsupported {
        "部分相机模型支持逐图重投影残差，其余模型显示「不可用」".to_string()
    } else if any_unsupported {
        "当前相机模型暂不支持逐图重投影计算，显示「不可用」".to_string()
    } else {
        "无有效双向观测可用于逐图重投影计算".to_string()
    };

    (metrics, any_supported, reproj_note)
}

fn compute_point_outliers(model: &ColmapObservationModel) -> PointCloudOutlierSummary {
    let total = model.points3d.len();
    if total < 8 {
        return PointCloudOutlierSummary {
            total_points: total,
            outlier_count: 0,
            outlier_ratio: 0.0,
            median_radius: 0.0,
            mad_radius: 0.0,
            threshold_radius: 0.0,
            center: [0.0, 0.0, 0.0],
            method: "radial_mad".to_string(),
            sample_point_ids: Vec::new(),
            note: "稀疏点数少于 8 个，跳过离群点统计".to_string(),
        };
    }

    let mut xs: Vec<f64> = Vec::with_capacity(total);
    let mut ys: Vec<f64> = Vec::with_capacity(total);
    let mut zs: Vec<f64> = Vec::with_capacity(total);
    for pt in &model.points3d {
        if pt.xyz.iter().all(|v| v.is_finite()) {
            xs.push(pt.xyz[0]);
            ys.push(pt.xyz[1]);
            zs.push(pt.xyz[2]);
        }
    }
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    zs.sort_by(f64::total_cmp);
    let center = [
        median_sorted(&xs).unwrap_or(0.0),
        median_sorted(&ys).unwrap_or(0.0),
        median_sorted(&zs).unwrap_or(0.0),
    ];

    let mut radii: Vec<f64> = model
        .points3d
        .iter()
        .filter(|pt| pt.xyz.iter().all(|v| v.is_finite()))
        .map(|pt| norm3(sub3(pt.xyz, center)))
        .collect();
    radii.sort_by(f64::total_cmp);
    let med_r = median_sorted(&radii).unwrap_or(0.0);

    let mut devs: Vec<f64> = radii.iter().map(|r| (r - med_r).abs()).collect();
    devs.sort_by(f64::total_cmp);
    let mad = median_sorted(&devs).unwrap_or(0.0);
    // Robust 3σ equivalent via 1.4826 * MAD, using generous 5.5x factor for outdoor/large scenes.
    let robust_sigma = 1.4826 * mad;
    let threshold = if robust_sigma > 1e-9 {
        med_r + 5.5 * robust_sigma
    } else {
        med_r * 5.0 + 1e-6
    };

    let mut outlier_count = 0usize;
    let mut sample_ids = Vec::new();
    for pt in &model.points3d {
        if pt.xyz.iter().all(|v| v.is_finite()) && norm3(sub3(pt.xyz, center)) > threshold {
            outlier_count += 1;
            if sample_ids.len() < 20 {
                sample_ids.push(pt.point3d_id);
            }
        }
    }

    let ratio = outlier_count as f64 / (total as f64);
    let note = if outlier_count > 0 {
        format!(
            "发现 {outlier_count} 个候选离群点（{:.2}%，距中位中心 > {threshold:.2}）；默认保留全部数据不自动删除",
            ratio * 100.0
        )
    } else {
        "未发现明显径向离群点（默认保留全部数据）".to_string()
    };

    PointCloudOutlierSummary {
        total_points: total,
        outlier_count,
        outlier_ratio: ratio,
        median_radius: med_r,
        mad_radius: mad,
        threshold_radius: threshold,
        center,
        method: "radial_mad_5.5".to_string(),
        sample_point_ids: sample_ids,
        note,
    }
}

/// Core pure computation (easy to test with synthetic models & manifests, invariant under rigid transforms).
pub fn analyze_geometry_diagnostics(
    geometry_run_id: &str,
    model: &ColmapObservationModel,
    dataset_images_dir: &Path,
    manifest: Option<&InputManifest>,
) -> GeometryDiagnosticsReport {
    let manifest_map: HashMap<String, &InputManifestImage> = manifest
        .map(|m| {
            m.images
                .iter()
                .map(|img| (img.dataset_file_name.to_ascii_lowercase(), img))
                .collect()
        })
        .unwrap_or_default();

    let (img_metrics, reproj_available, reproj_note) =
        compute_image_metrics(model, dataset_images_dir, &manifest_map);

    let center_by_id: HashMap<u32, [f64; 3]> = model
        .images
        .iter()
        .filter_map(|img| camera_center_world(img.qvec, img.tvec).ok().map(|c| (img.image_id, c)))
        .collect();
    let img_by_id: HashMap<u32, &ColmapImage> =
        model.images.iter().map(|i| (i.image_id, i)).collect();

    // Legacy global filename-sorted 6x baseline (kept strictly for comparison).
    let mut legacy_sorted: Vec<&ColmapImage> = model.images.iter().collect();
    legacy_sorted.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.image_id.cmp(&b.image_id)));
    let mut legacy_dists: Vec<f64> = Vec::new();
    let mut legacy_pair_dist: HashMap<(u32, u32), f64> = HashMap::new();
    for w in legacy_sorted.windows(2) {
        if let (Some(&c0), Some(&c1)) = (center_by_id.get(&w[0].image_id), center_by_id.get(&w[1].image_id)) {
            let d = norm3(sub3(c1, c0));
            legacy_dists.push(d);
            legacy_pair_dist.insert((w[0].image_id, w[1].image_id), d);
        }
    }
    let mut legacy_dists_sorted = legacy_dists.clone();
    legacy_dists_sorted.sort_by(f64::total_cmp);
    let legacy_median = median_sorted(&legacy_dists_sorted);
    let mut legacy_spike_pairs: BTreeSet<(u32, u32)> = BTreeSet::new();
    if let Some(med) = legacy_median {
        if med > 1e-7 {
            for (&pair, &d) in &legacy_pair_dist {
                if d > med * 6.0 {
                    legacy_spike_pairs.insert(pair);
                }
            }
        }
    }

    // Group cameras by batch_id (cross-batch links are never created).
    let mut groups: BTreeMap<String, Vec<&ImageDiagnosticMetric>> = BTreeMap::new();
    for m in img_metrics.values() {
        groups.entry(m.batch_id.clone()).or_default().push(m);
    }

    let mut global_warnings = Vec::new();
    if manifest.is_none() {
        global_warnings.push(
            "未找到 input-manifest.json（旧版运行），已退回按文件名参考排序，不推断瞬时速度"
                .to_string(),
        );
    }

    let mut obs_sorted: Vec<f64> = img_metrics.values().map(|m| m.valid_observations as f64).collect();
    obs_sorted.sort_by(f64::total_cmp);
    let med_obs = median_sorted(&obs_sorted).unwrap_or(0.0);

    let mut batches = Vec::with_capacity(groups.len());
    let mut all_segments = Vec::new();
    let mut all_involved_cams: BTreeSet<u32> = BTreeSet::new();
    let mut multi_anomaly_segments = 0usize;

    for (batch_id, mut cams) in groups {
        let has_all_frames = cams.len() >= 2 && cams.iter().all(|c| c.frame_index.is_some());
        let has_all_ts = cams.len() >= 2 && cams.iter().all(|c| c.timestamp_secs.is_some());
        let ordering_mode = if has_all_frames {
            cams.sort_by_key(|c| (c.frame_index.unwrap(), c.image_id));
            TrajectoryOrderingMode::FrameIndex
        } else if has_all_ts {
            cams.sort_by(|a, b| {
                a.timestamp_secs
                    .unwrap()
                    .total_cmp(&b.timestamp_secs.unwrap())
                    .then_with(|| a.image_id.cmp(&b.image_id))
            });
            TrajectoryOrderingMode::Timestamp
        } else {
            cams.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.image_id.cmp(&b.image_id)));
            TrajectoryOrderingMode::FilenameReference
        };

        let mut raw_steps = Vec::new();
        let mut norm_steps = Vec::new();
        let mut rot_angles = Vec::new();

        struct DraftSeg {
            from_id: u32,
            to_id: u32,
            gap_value: Option<f64>,
            gap_unit: Option<String>,
            is_gapped: bool,
            distance: f64,
            normalized_step: Option<f64>,
            rot_deg: Option<f64>,
            is_legacy_spike: bool,
        }

        let mut draft_segs: Vec<DraftSeg> = Vec::with_capacity(cams.len().saturating_sub(1));
        for w in cams.windows(2) {
            let a = w[0];
            let b = w[1];
            let (Some(&ca), Some(&cb)) = (center_by_id.get(&a.image_id), center_by_id.get(&b.image_id)) else {
                continue;
            };
            let dist = norm3(sub3(cb, ca));
            raw_steps.push(dist);

            let (gap_value, gap_unit, is_gapped, normalized_step) = match ordering_mode {
                TrajectoryOrderingMode::FrameIndex => {
                    let df = (b.frame_index.unwrap() - a.frame_index.unwrap()).max(1) as f64;
                    let gapped = df > 1.5;
                    (Some(df), Some("frames".to_string()), gapped, Some(dist / df))
                }
                TrajectoryOrderingMode::Timestamp => {
                    let dt = (b.timestamp_secs.unwrap() - a.timestamp_secs.unwrap()).max(0.0);
                    if dt > 1e-6 {
                        (Some(dt), Some("s".to_string()), false, Some(dist / dt))
                    } else {
                        (Some(dt), Some("s".to_string()), false, None)
                    }
                }
                TrajectoryOrderingMode::FilenameReference => (None, None, false, None),
            };
            if let Some(ns) = normalized_step {
                norm_steps.push(ns);
            }

            let rot_deg = match (img_by_id.get(&a.image_id), img_by_id.get(&b.image_id)) {
                (Some(ia), Some(ib)) => relative_rotation_deg(ia.qvec, ib.qvec),
                _ => None,
            };
            if let Some(rd) = rot_deg {
                rot_angles.push(rd);
            }
            let is_legacy_spike = legacy_spike_pairs.contains(&(a.image_id, b.image_id))
                || legacy_spike_pairs.contains(&(b.image_id, a.image_id));

            draft_segs.push(DraftSeg {
                from_id: a.image_id,
                to_id: b.image_id,
                gap_value,
                gap_unit,
                is_gapped,
                distance: dist,
                normalized_step,
                rot_deg,
                is_legacy_spike,
            });
        }

        // For Timestamp mode, mark intervals > 2.5x median dt as gapped.
        if ordering_mode == TrajectoryOrderingMode::Timestamp && draft_segs.len() >= 3 {
            let mut dts: Vec<f64> = draft_segs.iter().filter_map(|s| s.gap_value).collect();
            dts.sort_by(f64::total_cmp);
            if let Some(med_dt) = median_sorted(&dts) {
                if med_dt > 1e-6 {
                    for s in &mut draft_segs {
                        if s.gap_value.is_some_and(|dt| dt > med_dt * 2.5) {
                            s.is_gapped = true;
                        }
                    }
                }
            }
        }

        let mut sorted_norm = norm_steps.clone();
        sorted_norm.sort_by(f64::total_cmp);
        let mut sorted_raw = raw_steps.clone();
        sorted_raw.sort_by(f64::total_cmp);
        let med_raw = median_sorted(&sorted_raw);
        let med_step = if !sorted_norm.is_empty() {
            median_sorted(&sorted_norm)
        } else {
            med_raw
        };
        let mut sorted_rot = rot_angles;
        sorted_rot.sort_by(f64::total_cmp);
        let med_rot = median_sorted(&sorted_rot);

        let mut batch_notes = Vec::new();
        if ordering_mode == TrajectoryOrderingMode::FilenameReference {
            batch_notes.push("缺少完整帧号/时间戳，仅按文件名参考连线（不推断瞬时速度）".to_string());
        }
        if draft_segs.len() < 3 {
            batch_notes.push("相邻段少于 3 段，统计中位数仅供参考".to_string());
        } else if med_step.is_some_and(|m| m <= 1e-7) {
            batch_notes.push("中位步长接近零（可能存在静止帧或纯旋转）".to_string());
        }

        let mut batch_suspicious = 0usize;
        let mut batch_legacy_spikes = 0usize;
        let mut batch_involved: BTreeSet<u32> = BTreeSet::new();

        for (idx, ds) in draft_segs.into_iter().enumerate() {
            let ma = &img_metrics[&ds.from_id];
            let mb = &img_metrics[&ds.to_id];
            let mut reasons = Vec::new();
            let mut anomaly_flags = 0usize;

            let metric_val = ds.normalized_step.unwrap_or(ds.distance);
            let ratio = med_step
                .filter(|&m| m > 1e-7)
                .map(|m| metric_val / m);

            if ds.is_gapped {
                if let (Some(gv), Some(gu)) = (ds.gap_value, ds.gap_unit.as_deref()) {
                    let unit_label = if gu == "frames" { "帧" } else { "s" };
                    reasons.push(format!("存在间隔（跨度 {gv:.1} {unit_label}）"));
                }
            }

            let step_spike = ratio.is_some_and(|r| r > 6.0 && draft_segs_len_ok(raw_steps.len()));
            if step_spike {
                let kind = if ds.normalized_step.is_some() {
                    "归一化步长"
                } else {
                    "参考间距"
                };
                reasons.push(format!(
                    "{kind}为中位数的 {:.1} 倍",
                    ratio.unwrap_or(0.0)
                ));
                anomaly_flags += 1;
            }

            if let Some(rd) = ds.rot_deg {
                let rot_thresh = med_rot.map(|m| (m * 4.5).max(45.0)).unwrap_or(60.0);
                if rd > rot_thresh && raw_steps.len() >= 3 {
                    reasons.push(format!("相邻旋转突变 {rd:.1}°"));
                    anomaly_flags += 1;
                }
            }

            if med_obs > 20.0
                && ((ma.valid_observations as f64) < med_obs * 0.25
                    || (mb.valid_observations as f64) < med_obs * 0.25)
            {
                reasons.push(format!(
                    "有效观测偏少 ({} / {})",
                    ma.valid_observations, mb.valid_observations
                ));
                anomaly_flags += 1;
            }

            if let Some(ea) = ma.median_reproj_error_px {
                if ea > 3.0 {
                    reasons.push(format!("起点重投影残差偏高 ({ea:.2} px)"));
                    anomaly_flags += 1;
                }
            }
            if let Some(eb) = mb.median_reproj_error_px {
                if eb > 3.0 {
                    reasons.push(format!("终点重投影残差偏高 ({eb:.2} px)"));
                    anomaly_flags += 1;
                }
            }

            if ds.is_legacy_spike {
                batch_legacy_spikes += 1;
            }
            let is_suspicious = anomaly_flags > 0;
            let severity = if anomaly_flags >= 2 {
                multi_anomaly_segments += 1;
                "multi"
            } else if anomaly_flags == 1 {
                "single"
            } else {
                "normal"
            };
            if is_suspicious {
                batch_suspicious += 1;
                batch_involved.insert(ds.from_id);
                batch_involved.insert(ds.to_id);
                all_involved_cams.insert(ds.from_id);
                all_involved_cams.insert(ds.to_id);
            }

            all_segments.push(TrajectorySegmentDiagnostic {
                segment_id: format!("{batch_id}:{idx}"),
                batch_id: batch_id.clone(),
                ordering_mode,
                from_image_id: ds.from_id,
                to_image_id: ds.to_id,
                from_name: ma.name.clone(),
                to_name: mb.name.clone(),
                from_original_name: ma.original_file_name.clone(),
                to_original_name: mb.original_file_name.clone(),
                from_image_path: ma.image_path.clone(),
                to_image_path: mb.image_path.clone(),
                from_frame_index: ma.frame_index,
                to_frame_index: mb.frame_index,
                from_timestamp_secs: ma.timestamp_secs,
                to_timestamp_secs: mb.timestamp_secs,
                gap_value: ds.gap_value,
                gap_unit: ds.gap_unit,
                is_gapped: ds.is_gapped,
                distance: ds.distance,
                normalized_step: ds.normalized_step,
                step_ratio_to_median: ratio,
                rotation_angle_deg: ds.rot_deg,
                from_valid_observations: ma.valid_observations,
                to_valid_observations: mb.valid_observations,
                from_median_reproj_px: ma.median_reproj_error_px,
                to_median_reproj_px: mb.median_reproj_error_px,
                is_legacy_spike: ds.is_legacy_spike,
                is_suspicious,
                severity: severity.to_string(),
                reasons,
            });
        }

        batches.push(TrajectoryBatchSummary {
            batch_id,
            ordering_mode,
            camera_count: cams.len(),
            segment_count: raw_steps.len(),
            median_step: med_step,
            legacy_median_distance: med_raw,
            legacy_spike_segments: batch_legacy_spikes,
            suspicious_segments: batch_suspicious,
            involved_cameras: batch_involved.len(),
            notes: batch_notes,
        });
    }

    let mut images_vec: Vec<ImageDiagnosticMetric> = img_metrics.into_values().collect();
    images_vec.sort_by(|a, b| a.batch_id.cmp(&b.batch_id).then_with(|| a.name.cmp(&b.name)));

    let point_outliers = compute_point_outliers(model);
    let _ = dot3;
    let _ = angle_between_deg;

    let total_segments = all_segments.len();
    let suspicious_segments = all_segments.iter().filter(|s| s.is_suspicious).count();
    let legacy_spike_segments = legacy_spike_pairs.len();

    GeometryDiagnosticsReport {
        geometry_run_id: geometry_run_id.to_string(),
        has_input_manifest: manifest.is_some(),
        total_cameras: model.images.len(),
        total_segments,
        legacy_spike_segments,
        legacy_median_distance: legacy_median,
        suspicious_segments,
        suspicious_involved_cameras: all_involved_cams.len(),
        multi_anomaly_segments,
        reproj_available,
        reproj_note,
        batches,
        segments: all_segments,
        images: images_vec,
        point_outliers,
        warnings: global_warnings,
    }
}

fn draft_segs_len_ok(n: usize) -> bool {
    n >= 3
}

/// Load a geometry run's sparse model & optional `input-manifest.json`, and run diagnostics.
pub fn load_geometry_diagnostics(
    project_dir: &Path,
    run_id: &str,
) -> Result<GeometryDiagnosticsReport, String> {
    let run = get_recon_run(project_dir, run_id)?;
    if run.status != "completed" {
        return Err(format!("几何版本 {} 尚未完成（状态: {}）", run.id, run.status));
    }
    let run_root = PathBuf::from(&run.output_dir);
    let dataset_dir = resolve_dataset_dir_for_run(&run)?;
    let (sparse_dir, is_bin) = resolve_sparse_model_files(&dataset_dir)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;

    let manifest_path = run_root.join("input-manifest.json");
    let manifest: Option<InputManifest> = if manifest_path.is_file() {
        std::fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<InputManifest>(&s).ok())
    } else {
        None
    };

    Ok(analyze_geometry_diagnostics(
        run_id,
        &model,
        &dataset_dir.join("images"),
        manifest.as_ref(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        ColmapCameraModel, ColmapModelFormat, ColmapObservationDiagnostics, ColmapPoint3D,
    };
    use crate::reconstruction::alignment::{
        compose_alignment_transform, euler_xyz_fixed_deg_to_mat3, transform_colmap_pose,
        transform_point,
    };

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

    fn make_img(id: u32, name: &str, x: f64, y: f64, z: f64) -> ColmapImage {
        ColmapImage {
            image_id: id,
            camera_id: 1,
            name: name.to_string(),
            qvec: [1.0, 0.0, 0.0, 0.0],
            tvec: [-x, -y, -z],
            points2d: Vec::new(),
        }
    }

    fn make_manifest_img(id: i64, batch: &str, name: &str, frame: Option<i64>) -> InputManifestImage {
        InputManifestImage {
            media_id: id,
            batch_id: batch.to_string(),
            original_file_name: name.to_string(),
            dataset_file_name: name.to_string(),
            dataset_stem: name.to_string(),
            source_path: name.to_string(),
            frame_index: frame,
            timestamp_secs: None,
            width: 640,
            height: 480,
            sha256: String::new(),
            sharpness_score: None,
            dhash: None,
        }
    }

    #[test]
    fn ga_p1_01_cross_batch_gap_normalization_and_rigid_invariance() {
        let cam = ColmapCamera {
            camera_id: 1,
            model: ColmapCameraModel::Pinhole,
            width: 640,
            height: 480,
            params: vec![500.0, 500.0, 320.0, 240.0],
        };
        // Batch A: frames 0,1,2,3 then dropped gap to frame 13 (distance 10.0 -> normalized 1.0!).
        // Batch B: frames 0,1,2 far away at x=100..102 (must NOT link to Batch A!).
        // One outlier camera in Batch A at frame 4 jumps to y=20!
        let images = vec![
            make_img(1, "a_00.jpg", 0.0, 0.0, 0.0),
            make_img(2, "a_01.jpg", 1.0, 0.0, 0.0),
            make_img(3, "a_02.jpg", 2.0, 0.0, 0.0),
            make_img(4, "a_03.jpg", 3.0, 0.0, 0.0),
            make_img(5, "a_13.jpg", 13.0, 0.0, 0.0), // gap of 10 frames, distance 10 => normal normalized step!
            make_img(6, "a_14.jpg", 14.0, 20.0, 0.0), // real jump!
            make_img(7, "b_00.jpg", 100.0, 0.0, 0.0),
            make_img(8, "b_01.jpg", 101.0, 0.0, 0.0),
            make_img(9, "b_02.jpg", 102.0, 0.0, 0.0),
        ];
        let mut points3d = Vec::new();
        for i in 0..20 {
            points3d.push(ColmapPoint3D {
                point3d_id: (i + 1) as u64,
                xyz: [i as f64 * 0.1, 0.0, 2.0],
                rgb: [120, 120, 120],
                error: 0.1,
                track: Vec::new(),
            });
        }
        // Add 1 clear radial outlier point.
        points3d.push(ColmapPoint3D {
            point3d_id: 999,
            xyz: [500.0, 500.0, 500.0],
            rgb: [255, 0, 0],
            error: 0.1,
            track: Vec::new(),
        });

        let model = ColmapObservationModel {
            format: ColmapModelFormat::Binary,
            cameras: vec![cam],
            images,
            points3d,
            valid_observations: Vec::new(),
            diagnostics: empty_diag(),
        };
        let manifest = InputManifest {
            schema_version: 1,
            run_id: "r1".to_string(),
            created_at: String::new(),
            image_count: 9,
            manifest_sha256: String::new(),
            images: vec![
                make_manifest_img(1, "batch_a", "a_00.jpg", Some(0)),
                make_manifest_img(2, "batch_a", "a_01.jpg", Some(1)),
                make_manifest_img(3, "batch_a", "a_02.jpg", Some(2)),
                make_manifest_img(4, "batch_a", "a_03.jpg", Some(3)),
                make_manifest_img(5, "batch_a", "a_13.jpg", Some(13)),
                make_manifest_img(6, "batch_a", "a_14.jpg", Some(14)),
                make_manifest_img(7, "batch_b", "b_00.jpg", Some(0)),
                make_manifest_img(8, "batch_b", "b_01.jpg", Some(1)),
                make_manifest_img(9, "batch_b", "b_02.jpg", Some(2)),
            ],
        };

        let rep = analyze_geometry_diagnostics("r1", &model, Path::new("images"), Some(&manifest));
        assert_eq!(rep.batches.len(), 2);
        // 5 segments in batch_a + 2 segments in batch_b = 7 (NO cross-batch segment!).
        assert_eq!(rep.total_segments, 7);
        // The gapped 10-frame segment (3->13) has normalized step = 1.0, so it is gapped but NOT a step spike!
        let gapped = rep
            .segments
            .iter()
            .find(|s| s.from_image_id == 4 && s.to_image_id == 5)
            .unwrap();
        assert!(gapped.is_gapped);
        assert!(!gapped.is_suspicious);
        assert!(gapped.is_legacy_spike); // legacy 6x rule falsely flags the gap!
        // The real jump (13->14) IS flagged!
        let jump = rep
            .segments
            .iter()
            .find(|s| s.from_image_id == 5 && s.to_image_id == 6)
            .unwrap();
        assert!(jump.is_suspicious);
        assert_eq!(rep.suspicious_segments, 1);
        assert_eq!(rep.suspicious_involved_cameras, 2);
        assert_eq!(rep.point_outliers.outlier_count, 1);

        // Apply arbitrary rigid transform and verify ALL distances & alerts match identically!
        let auto_r = euler_xyz_fixed_deg_to_mat3([23.0, -41.0, 17.0]).unwrap();
        let (q, b, _, _) = compose_alignment_transform(auto_r, [11.0, -7.0, 3.0], [5.0, -2.0, 1.0]).unwrap();
        let mut xformed = model.clone();
        for img in &mut xformed.images {
            let (nq, nt) = transform_colmap_pose(img.qvec, img.tvec, q, b).unwrap();
            img.qvec = nq;
            img.tvec = nt;
        }
        for pt in &mut xformed.points3d {
            pt.xyz = transform_point(pt.xyz, q, b);
        }
        let rep2 = analyze_geometry_diagnostics("r1", &xformed, Path::new("images"), Some(&manifest));
        assert_eq!(rep2.suspicious_segments, rep.suspicious_segments);
        assert_eq!(rep2.legacy_spike_segments, rep.legacy_spike_segments);
        assert_eq!(rep2.suspicious_involved_cameras, rep.suspicious_involved_cameras);
        for (s1, s2) in rep.segments.iter().zip(rep2.segments.iter()) {
            assert!((s1.distance - s2.distance).abs() < 1e-9);
            assert_eq!(s1.is_suspicious, s2.is_suspicious);
        }

        // Without manifest, falls back cleanly to filename reference ordering.
        let rep_nom = analyze_geometry_diagnostics("r1", &model, Path::new("images"), None);
        assert!(!rep_nom.has_input_manifest);
        assert_eq!(rep_nom.batches[0].ordering_mode, TrajectoryOrderingMode::FilenameReference);
        assert!(!rep_nom.warnings.is_empty());
    }
}
