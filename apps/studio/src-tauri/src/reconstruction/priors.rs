//! CAP-P1-05: Camera calibration and focal prior groups for COLMAP.
//!
//! Consumes optional `focalLengthPx` values stored inside project-local
//! capture package provenance (`assets/captures/<importId>/manifest.json` +
//! `capture_frames`), adjusts them for actual image dimensions/rotation,
//! rejects aspect-ratio crops or out-of-range values, avoids blind sharing
//! across mixed lenses/zooms, and keeps ordinary images/videos untouched.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::project_store::capture::CaptureFramePrior;
use crate::reconstruction::artifact::{sha256_bytes, InputManifest, InputManifestImage};

pub const PRIOR_PLAN_SCHEMA_VERSION: u32 = 2;
pub const PRIOR_PLAN_FILE_NAME: &str = "prior-plan.json";
/// Relative focal spread threshold above which frames in the same session are
/// treated as mixed lenses/zoom rather than sharing a single camera.
const MAX_SHARED_FOCAL_SPREAD: f64 = 0.02;
/// Relative aspect-ratio tolerance between reference and actual dimensions.
const MAX_ASPECT_DIFF_RATIO: f64 = 0.01;
const MIN_FOCAL_FACTOR: f64 = 0.1;
const MAX_FOCAL_FACTOR: f64 = 20.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CameraFeatureGroup {
    pub group_id: String,
    pub camera_model: String,
    pub single_camera: bool,
    pub camera_params: Option<String>,
    pub image_names: Vec<String>,
    pub source: String,
    pub focal_length_px: Option<f64>,
    pub dimensions: Option<(u32, u32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PriorDecision {
    pub media_id: i64,
    pub dataset_file_name: String,
    pub batch_id: String,
    pub capture_project_id: Option<String>,
    pub capture_session_id: Option<String>,
    pub capture_frame_id: Option<String>,
    /// `"applied"` | `"skipped"` | `"ordinary"`
    pub status: String,
    pub source: String,
    pub reason: String,
    pub raw_focal_px: Option<f64>,
    pub effective_focal_px: Option<f64>,
    pub scale_factor: Option<f64>,
    pub ref_dimensions: Option<(u32, u32)>,
    pub actual_dimensions: (u32, u32),
    pub group_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PriorPlan {
    pub schema_version: u32,
    pub enabled: bool,
    pub camera_type: String,
    pub camera_model: String,
    pub applied_count: usize,
    pub skipped_count: usize,
    pub ordinary_count: usize,
    pub config_signature: String,
    pub groups: Vec<CameraFeatureGroup>,
    pub decisions: Vec<PriorDecision>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PriorSummary {
    pub enabled: bool,
    pub applied_count: usize,
    pub skipped_count: usize,
    pub ordinary_count: usize,
    pub group_count: usize,
    pub config_signature: String,
}

impl PriorPlan {
    pub fn summary(&self) -> PriorSummary {
        PriorSummary {
            enabled: self.enabled,
            applied_count: self.applied_count,
            skipped_count: self.skipped_count,
            ordinary_count: self.ordinary_count,
            group_count: self.groups.len(),
            config_signature: self.config_signature.clone(),
        }
    }

    /// Filter the plan down to only the provided `subset_names` (used for
    /// incremental runs so cached images are not re-extracted).
    pub fn for_image_subset(&self, subset_names: &[String]) -> Vec<CameraFeatureGroup> {
        use std::collections::HashSet;
        let allowed: HashSet<&str> = subset_names.iter().map(String::as_str).collect();
        self.groups
            .iter()
            .filter_map(|g| {
                let image_names: Vec<String> = g
                    .image_names
                    .iter()
                    .filter(|n| allowed.contains(n.as_str()))
                    .cloned()
                    .collect();
                if image_names.is_empty() {
                    None
                } else {
                    let mut sub = g.clone();
                    sub.image_names = image_names;
                    // When only one image is extracted from a group, single_camera
                    // is irrelevant; keep it consistent with the planned group.
                    Some(sub)
                }
            })
            .collect()
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn format_opencv_params(focal_px: f64, width: u32, height: u32) -> String {
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    format!("{focal_px:.2},{focal_px:.2},{cx:.2},{cy:.2},0,0,0,0")
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Calibration {
    model: &'static str,
    params: String,
    source: &'static str,
}

/// Camera2 LENS_DISTORTION is defined in normalized sensor coordinates. It is
/// transferable only for an uncorrected buffer with the same optical frame.
fn raw_distortion(g: &capture_format::FrameGeometry, k: [f64; 4]) -> Option<[f32; 5]> {
    let m = g.metadata.as_ref()?;
    if m.distortion_correction_mode != Some(0) || m.estimated_intrinsics == Some(true)
        || g.arcore_pose.is_some()
    {
        return None;
    }
    let [fx, fy, cx, cy, skew] = m.sensor_intrinsics?;
    let [sx, b, tx, d, sy, ty, u, v, w] = m.sensor_to_buffer?;
    if skew.abs() > 0.001 || sx <= 0.0 || sy <= 0.0
        || [b, d, u, v, w - 1.0].iter().any(|x| x.abs() > 1e-6)
    {
        return None;
    }
    let projected = [sx * fx, sy * fy, sx * cx + tx, sy * cy + ty];
    if projected.iter().zip(k).any(|(&a, b)| (f64::from(a) - b).abs() > 0.5) {
        return None;
    }
    let coeffs = m.distortion?;
    // Reject implausible metadata before it can destabilize the initial model.
    (coeffs[..3].iter().all(|x| x.abs() <= 2.0)
        && coeffs[3..].iter().all(|x| x.abs() <= 0.1)).then_some(coeffs)
}

/// The phone exporter rotates JPEG pixels clockwise and strips the EXIF
/// orientation. Frame geometry (including gravity) remains in the raw axes.
pub(super) fn exported_dimensions(g: &capture_format::FrameGeometry) -> (u32, u32) {
    match g.rotation_degrees {
        90 | 270 => (g.height, g.width),
        _ => (g.width, g.height),
    }
}

pub(super) fn rotate_to_exported<T: std::ops::Neg<Output = T>>(
    x: T, y: T, rotation: u16,
) -> (T, T) {
    match rotation {
        90 => (-y, x),
        180 => (-x, -y),
        270 => (y, -x),
        _ => (x, y),
    }
}

fn capture_calibration(
    img: &InputManifestImage,
    prior: &CaptureFramePrior,
) -> Option<(Calibration, f64)> {
    let g = prior.geometry.as_ref().filter(|g| g.is_valid())?;
    if img.sha256 != prior.sha256 || img.sha256.is_empty()
        || (img.width, img.height) != exported_dimensions(g)
        || (prior.ref_width, prior.ref_height) != exported_dimensions(g)
    {
        return None;
    }
    let k @ [fx, fy, cx, cy] = g.intrinsics_fx_fy_cx_cy?;
    let max_dim = f64::from(g.width.max(g.height));
    if [fx, fy].iter().any(|f| !(MIN_FOCAL_FACTOR..=MAX_FOCAL_FACTOR).contains(&(f / max_dim)))
        || !(0.8..=1.25).contains(&(fx / fy))
    {
        return None;
    }
    // COLMAP uses pixel-corner coordinates, i.e. the principal point at
    // image center is (width/2, height/2) both before and after rotation.
    let (w, h) = (f64::from(g.width), f64::from(g.height));
    let [fx, fy, cx, cy] = match g.rotation_degrees {
        90 => [fy, fx, h - cy, cx],
        180 => [fx, fy, w - cx, h - cy],
        270 => [fy, fx, cy, w - cx],
        _ => k,
    };
    let prefix = format!("{fx:.3},{fy:.3},{cx:.3},{cy:.3}");
    let (model, params, source) = match raw_distortion(g, k) {
        Some([k1, k2, k3, p1, p2]) => {
            // The Brown-Conrady tangential offset vector is (p2, p1).
            let (p2, p1) = rotate_to_exported(p2, p1, g.rotation_degrees);
            (
                "FULL_OPENCV",
                format!("{prefix},{k1},{k2},{p1},{p2},{k3},0,0,0"),
                "capture_raw_calibration",
            )
        }
        None => {
            let estimated = g.metadata.as_ref().and_then(|m| m.estimated_intrinsics) == Some(true);
            let source = if estimated { "capture_estimated_intrinsics" } else { "capture_intrinsics" };
            ("OPENCV", format!("{prefix},0,0,0,0"), source)
        }
    };
    Some((Calibration { model, params, source }, (fx + fy) * 0.5))
}

/// Adjusts a focal length prior from `(ref_w, ref_h)` to `(actual_w, actual_h)`.
/// Returns `Ok((effective_focal_px, scale_factor, transform_note))` or `Err(skip_reason)`.
pub fn adapt_focal_to_dimensions(
    raw_focal_px: f64,
    ref_w: u32,
    ref_h: u32,
    actual_w: u32,
    actual_h: u32,
) -> Result<(f64, f64, &'static str), &'static str> {
    if !raw_focal_px.is_finite() || raw_focal_px <= 0.0 {
        return Err("invalid_focal_value");
    }
    if actual_w == 0 || actual_h == 0 {
        return Err("zero_actual_dimensions");
    }
    if ref_w == 0 || ref_h == 0 {
        return Err("zero_reference_dimensions");
    }

    let (scale, note) = if (actual_w, actual_h) == (ref_w, ref_h) {
        (1.0, "exact_match")
    } else if (actual_w, actual_h) == (ref_h, ref_w) {
        // 90°/270° rotation preserves max dimension and focal length in pixels.
        (1.0, "rotated_90")
    } else {
        // Compare aspect ratios in canonical orientation (handles resize + 90° rotate).
        let (r_long, r_short) = (ref_w.max(ref_h) as f64, ref_w.min(ref_h) as f64);
        let (a_long, a_short) = (actual_w.max(actual_h) as f64, actual_w.min(actual_h) as f64);
        let sx = a_long / r_long;
        let sy = a_short / r_short;
        let max_s = sx.max(sy);
        let rel_diff = (sx - sy).abs() / max_s;
        if rel_diff > MAX_ASPECT_DIFF_RATIO {
            return Err("aspect_ratio_mismatch");
        }
        (0.5 * (sx + sy), "uniform_scaled")
    };

    let effective = raw_focal_px * scale;
    let max_dim = actual_w.max(actual_h) as f64;
    if !effective.is_finite()
        || effective < max_dim * MIN_FOCAL_FACTOR
        || effective > max_dim * MAX_FOCAL_FACTOR
    {
        return Err("focal_out_of_range");
    }
    Ok((effective, scale, note))
}

/// Computes the camera grouping & focal prior plan for a COLMAP run.
pub fn build_prior_plan(
    manifest: &InputManifest,
    priors_by_media: &HashMap<i64, CaptureFramePrior>,
    camera_type: &str,
    enabled: bool,
    is_incremental: bool,
) -> PriorPlan {
    let camera_model = match camera_type {
        "fisheye" => "OPENCV_FISHEYE",
        _ => "OPENCV",
    };
    let mut warnings: Vec<String> = Vec::new();

    // Helper for the legacy non-prior behavior so disabled mode and ordinary
    // photos behave identically to before CAP-P1-05.
    if !enabled {
        let mut decisions = Vec::with_capacity(manifest.images.len());
        let mut ord = 0usize;
        let mut skipped = 0usize;
        for img in &manifest.images {
            if let Some(p) = priors_by_media.get(&img.media_id) {
                skipped += 1;
                decisions.push(PriorDecision {
                    media_id: img.media_id,
                    dataset_file_name: img.dataset_file_name.clone(),
                    batch_id: img.batch_id.clone(),
                    capture_project_id: Some(p.project_id.clone()),
                    capture_session_id: Some(p.session_id.clone()),
                    capture_frame_id: Some(p.frame_id.clone()),
                    status: "skipped".to_string(),
                    source: "disabled".to_string(),
                    reason: "user_disabled".to_string(),
                    raw_focal_px: p.focal_length_px,
                    effective_focal_px: None,
                    scale_factor: None,
                    ref_dimensions: Some((p.ref_width, p.ref_height)),
                    actual_dimensions: (img.width, img.height),
                    group_id: "default_0".to_string(),
                });
            } else {
                ord += 1;
                decisions.push(PriorDecision {
                    media_id: img.media_id,
                    dataset_file_name: img.dataset_file_name.clone(),
                    batch_id: img.batch_id.clone(),
                    capture_project_id: None,
                    capture_session_id: None,
                    capture_frame_id: None,
                    status: "ordinary".to_string(),
                    source: "ordinary_media".to_string(),
                    reason: "not_from_capture_package".to_string(),
                    raw_focal_px: None,
                    effective_focal_px: None,
                    scale_factor: None,
                    ref_dimensions: None,
                    actual_dimensions: (img.width, img.height),
                    group_id: "default_0".to_string(),
                });
            }
        }
        let uniform = !is_incremental && all_same_dimensions(&manifest.images);
        let group = CameraFeatureGroup {
            group_id: "default_0".to_string(),
            camera_model: camera_model.to_string(),
            single_camera: uniform,
            camera_params: None,
            image_names: manifest
                .images
                .iter()
                .map(|i| i.dataset_file_name.clone())
                .collect(),
            source: if uniform {
                "default_auto_dimensions".to_string()
            } else {
                "default_auto_mixed".to_string()
            },
            focal_length_px: None,
            dimensions: manifest.images.first().filter(|_| uniform).map(|i| (i.width, i.height)),
        };
        let config_signature = compute_signature(enabled, camera_model, &decisions, std::slice::from_ref(&group));
        return PriorPlan {
            schema_version: PRIOR_PLAN_SCHEMA_VERSION,
            enabled,
            camera_type: camera_type.to_string(),
            camera_model: camera_model.to_string(),
            applied_count: 0,
            skipped_count: skipped,
            ordinary_count: ord,
            config_signature,
            groups: vec![group],
            decisions,
            warnings,
        };
    }

    // Different principal points or distortion coefficients must not share a camera.
    struct Candidate<'a> {
        img: &'a InputManifestImage,
        prior: &'a CaptureFramePrior,
        effective_focal_px: f64,
        scale_factor: f64,
        note: &'static str,
    }

    type Bucket = (String, String, u32, u32, Option<Calibration>);
    let mut candidate_buckets: BTreeMap<Bucket, Vec<Candidate<'_>>> =
        BTreeMap::new();
    let mut fallback_images: Vec<&InputManifestImage> = Vec::new();
    let mut decisions: Vec<PriorDecision> = Vec::with_capacity(manifest.images.len());
    let mut applied_count = 0usize;
    let mut skipped_count = 0usize;
    let mut ordinary_count = 0usize;

    let mut warned_imports: std::collections::HashSet<String> = std::collections::HashSet::new();

    for img in &manifest.images {
        let Some(prior) = priors_by_media.get(&img.media_id) else {
            ordinary_count += 1;
            fallback_images.push(img);
            decisions.push(PriorDecision {
                media_id: img.media_id,
                dataset_file_name: img.dataset_file_name.clone(),
                batch_id: img.batch_id.clone(),
                capture_project_id: None,
                capture_session_id: None,
                capture_frame_id: None,
                status: "ordinary".to_string(),
                source: "ordinary_media".to_string(),
                reason: "not_from_capture_package".to_string(),
                raw_focal_px: None,
                effective_focal_px: None,
                scale_factor: None,
                ref_dimensions: None,
                actual_dimensions: (img.width, img.height),
                group_id: String::new(),
            });
            continue;
        };

        if let Some(ref w) = prior.warning {
            if warned_imports.insert(format!("{}:{}", prior.import_id, w)) {
                warnings.push(w.clone());
            }
        }

        if camera_type == "fisheye" {
            skipped_count += 1;
            fallback_images.push(img);
            decisions.push(PriorDecision {
                media_id: img.media_id,
                dataset_file_name: img.dataset_file_name.clone(),
                batch_id: img.batch_id.clone(),
                capture_project_id: Some(prior.project_id.clone()),
                capture_session_id: Some(prior.session_id.clone()),
                capture_frame_id: Some(prior.frame_id.clone()),
                status: "skipped".to_string(),
                source: prior.source.clone(),
                reason: "fisheye_focal_only_unsupported".to_string(),
                raw_focal_px: prior.focal_length_px,
                effective_focal_px: None,
                scale_factor: None,
                ref_dimensions: Some((prior.ref_width, prior.ref_height)),
                actual_dimensions: (img.width, img.height),
                group_id: String::new(),
            });
            continue;
        }

        let calibration = capture_calibration(img, prior);
        let Some(raw_f) = calibration.as_ref().map(|(_, f)| *f).or(prior.focal_length_px) else {
            skipped_count += 1;
            fallback_images.push(img);
            decisions.push(PriorDecision {
                media_id: img.media_id,
                dataset_file_name: img.dataset_file_name.clone(),
                batch_id: img.batch_id.clone(),
                capture_project_id: Some(prior.project_id.clone()),
                capture_session_id: Some(prior.session_id.clone()),
                capture_frame_id: Some(prior.frame_id.clone()),
                status: "skipped".to_string(),
                source: prior.source.clone(),
                reason: "missing_focal_length_px".to_string(),
                raw_focal_px: None,
                effective_focal_px: None,
                scale_factor: None,
                ref_dimensions: Some((prior.ref_width, prior.ref_height)),
                actual_dimensions: (img.width, img.height),
                group_id: String::new(),
            });
            continue;
        };

        match adapt_focal_to_dimensions(
            raw_f,
            prior.ref_width,
            prior.ref_height,
            img.width,
            img.height,
        ) {
            Ok((eff_f, scale, note)) => {
                candidate_buckets
                    .entry((
                        prior.project_id.clone(),
                        prior.session_id.clone(),
                        img.width,
                        img.height,
                        calibration.map(|(k, _)| k),
                    ))
                    .or_default()
                    .push(Candidate {
                        img,
                        prior,
                        effective_focal_px: eff_f,
                        scale_factor: scale,
                        note,
                    });
            }
            Err(reason) => {
                skipped_count += 1;
                fallback_images.push(img);
                warnings.push(format!(
                    "帧 {}/{} ({}) 跳过焦距先验：{}",
                    prior.session_id, prior.frame_id, img.original_file_name, reason
                ));
                decisions.push(PriorDecision {
                    media_id: img.media_id,
                    dataset_file_name: img.dataset_file_name.clone(),
                    batch_id: img.batch_id.clone(),
                    capture_project_id: Some(prior.project_id.clone()),
                    capture_session_id: Some(prior.session_id.clone()),
                    capture_frame_id: Some(prior.frame_id.clone()),
                    status: "skipped".to_string(),
                    source: prior.source.clone(),
                    reason: reason.to_string(),
                    raw_focal_px: Some(raw_f),
                    effective_focal_px: None,
                    scale_factor: None,
                    ref_dimensions: Some((prior.ref_width, prior.ref_height)),
                    actual_dimensions: (img.width, img.height),
                    group_id: String::new(),
                });
            }
        }
    }

    if camera_type == "fisheye" && skipped_count > 0 {
        warnings.push("鱼眼模型暂不应用仅含焦距的针孔先验，已回退至 COLMAP 自估".to_string());
    }

    let mut groups: Vec<CameraFeatureGroup> = Vec::new();
    let mut media_group_map: HashMap<i64, String> = HashMap::new();

    for ((proj_id, sess_id, w, h, calibration), cands) in candidate_buckets {
        let focals: Vec<f64> = cands.iter().map(|c| c.effective_focal_px).collect();
        let med_f = median(focals.clone());
        let min_f = focals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_f = focals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let spread = if med_f > 0.0 {
            (max_f - min_f) / med_f
        } else {
            f64::INFINITY
        };

        if spread <= MAX_SHARED_FOCAL_SPREAD {
            let calibrated = calibration.is_some();
            let calibration = calibration.unwrap_or_else(|| Calibration {
                model: camera_model,
                params: format_opencv_params(med_f, w, h),
                source: "capture_focal_prior_group",
            });
            // Homogeneous session & dimensions & focal length: safe to share one camera.
            let group_id = format!("cap_prior_{}", groups.len());
            let image_names: Vec<String> = cands
                .iter()
                .map(|c| c.img.dataset_file_name.clone())
                .collect();
            groups.push(CameraFeatureGroup {
                group_id: group_id.clone(),
                camera_model: calibration.model.to_string(),
                single_camera: !is_incremental,
                camera_params: Some(calibration.params),
                image_names,
                source: calibration.source.to_string(),
                focal_length_px: Some((med_f * 100.0).round() / 100.0),
                dimensions: Some((w, h)),
            });
            for c in cands {
                applied_count += 1;
                media_group_map.insert(c.img.media_id, group_id.clone());
                decisions.push(PriorDecision {
                    media_id: c.img.media_id,
                    dataset_file_name: c.img.dataset_file_name.clone(),
                    batch_id: c.img.batch_id.clone(),
                    capture_project_id: Some(proj_id.clone()),
                    capture_session_id: Some(sess_id.clone()),
                    capture_frame_id: Some(c.prior.frame_id.clone()),
                    status: "applied".to_string(),
                    source: if calibrated { calibration.source.to_string() } else { c.prior.source.clone() },
                    reason: c.note.to_string(),
                    raw_focal_px: Some(c.prior.focal_length_px.unwrap_or(c.effective_focal_px)),
                    effective_focal_px: Some((med_f * 100.0).round() / 100.0),
                    scale_factor: Some(c.scale_factor),
                    ref_dimensions: Some((c.prior.ref_width, c.prior.ref_height)),
                    actual_dimensions: (w, h),
                    group_id: group_id.clone(),
                });
            }
        } else {
            // Mixed focal lengths (zoom / lens switch): NEVER share a single camera
            // or blindly pick the first frame. Group identical rounded focals cleanly.
            warnings.push(format!(
                "会话 {sess_id}（{w}×{h}）内检测到焦距变化（{min_f:.1}–{max_f:.1} px），已按独立焦距拆分相机组，禁止盲目共用首帧参数"
            ));
            for c in cands {
                let group_id = format!("cap_prior_single_{}", groups.len());
                let eff_rounded = (c.effective_focal_px * 100.0).round() / 100.0;
                groups.push(CameraFeatureGroup {
                    group_id: group_id.clone(),
                    camera_model: camera_model.to_string(),
                    single_camera: false,
                    camera_params: Some(format_opencv_params(c.effective_focal_px, w, h)),
                    image_names: vec![c.img.dataset_file_name.clone()],
                    source: "capture_focal_prior_single".to_string(),
                    focal_length_px: Some(eff_rounded),
                    dimensions: Some((w, h)),
                });
                applied_count += 1;
                media_group_map.insert(c.img.media_id, group_id.clone());
                decisions.push(PriorDecision {
                    media_id: c.img.media_id,
                    dataset_file_name: c.img.dataset_file_name.clone(),
                    batch_id: c.img.batch_id.clone(),
                    capture_project_id: Some(proj_id.clone()),
                    capture_session_id: Some(sess_id.clone()),
                    capture_frame_id: Some(c.prior.frame_id.clone()),
                    status: "applied".to_string(),
                    source: c.prior.source.clone(),
                    reason: format!("{}_split_mixed_focal", c.note),
                    raw_focal_px: Some(c.prior.focal_length_px.unwrap_or(c.effective_focal_px)),
                    effective_focal_px: Some(eff_rounded),
                    scale_factor: Some(c.scale_factor),
                    ref_dimensions: Some((c.prior.ref_width, c.prior.ref_height)),
                    actual_dimensions: (w, h),
                    group_id,
                });
            }
        }
    }

    if !fallback_images.is_empty() {
        let uniform_fallback = !is_incremental
            && applied_count == 0
            && all_same_dimensions_slice(&fallback_images);
        let group_id = format!("default_auto_{}", groups.len());
        let names: Vec<String> = fallback_images
            .iter()
            .map(|i| i.dataset_file_name.clone())
            .collect();
        for img in &fallback_images {
            media_group_map.insert(img.media_id, group_id.clone());
        }
        groups.push(CameraFeatureGroup {
            group_id: group_id.clone(),
            camera_model: camera_model.to_string(),
            single_camera: uniform_fallback,
            camera_params: None,
            image_names: names,
            source: if uniform_fallback {
                "default_auto_dimensions".to_string()
            } else {
                "default_auto_mixed".to_string()
            },
            focal_length_px: None,
            dimensions: fallback_images
                .first()
                .filter(|_| uniform_fallback)
                .map(|i| (i.width, i.height)),
        });
    }

    for d in &mut decisions {
        if d.group_id.is_empty() {
            if let Some(gid) = media_group_map.get(&d.media_id) {
                d.group_id = gid.clone();
            }
        }
    }
    decisions.sort_by_key(|d| d.media_id);

    let config_signature = compute_signature(enabled, camera_model, &decisions, &groups);
    PriorPlan {
        schema_version: PRIOR_PLAN_SCHEMA_VERSION,
        enabled,
        camera_type: camera_type.to_string(),
        camera_model: camera_model.to_string(),
        applied_count,
        skipped_count,
        ordinary_count,
        config_signature,
        groups,
        decisions,
        warnings,
    }
}

fn all_same_dimensions(images: &[InputManifestImage]) -> bool {
    let Some(first) = images.first() else {
        return false;
    };
    first.width > 0
        && first.height > 0
        && images
            .iter()
            .all(|i| i.width == first.width && i.height == first.height)
}

fn all_same_dimensions_slice(images: &[&InputManifestImage]) -> bool {
    let Some(first) = images.first() else {
        return false;
    };
    first.width > 0
        && first.height > 0
        && images
            .iter()
            .all(|i| i.width == first.width && i.height == first.height)
}

fn calibration_keys(groups: &[CameraFeatureGroup]) -> HashMap<&str, (&str, &str)> {
    groups.iter().filter_map(|group| {
        if !matches!(group.source.as_str(),
            "capture_intrinsics" | "capture_estimated_intrinsics" | "capture_raw_calibration")
        {
            return None;
        }
        Some((group.group_id.as_str(), (group.camera_model.as_str(), group.camera_params.as_deref()?)))
    }).collect()
}

fn compute_signature(enabled: bool, camera_model: &str, decisions: &[PriorDecision], groups: &[CameraFeatureGroup]) -> String {
    let keys = calibration_keys(groups);
    let mut sorted: Vec<&PriorDecision> = decisions.iter().collect();
    sorted.sort_by_key(|d| d.media_id);
    let mut text = format!("v{PRIOR_PLAN_SCHEMA_VERSION}|enabled={enabled}|model={camera_model}\n");
    for d in sorted {
        let f_str = d
            .effective_focal_px
            .map(|f| format!("{f:.2}"))
            .unwrap_or_else(|| "none".to_string());
        text.push_str(&format!(
            "{}:{}x{}:{}:{}\n",
            d.media_id, d.actual_dimensions.0, d.actual_dimensions.1, d.status, f_str
        ));
        if let Some((model, params)) = keys.get(d.group_id.as_str()) {
            text.push_str(&format!("{model}:{params}\n"));
        }
    }
    sha256_bytes(text.as_bytes())
}

pub fn load_prior_plan(run_root: &Path) -> Option<PriorPlan> {
    let path = run_root.join(PRIOR_PLAN_FILE_NAME);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub fn save_prior_plan(run_root: &Path, plan: &PriorPlan) -> Result<(), String> {
    let path = run_root.join(PRIOR_PLAN_FILE_NAME);
    let text = serde_json::to_string_pretty(plan)
        .map_err(|e| format!("序列化 prior-plan.json 失败: {e}"))?;
    std::fs::write(path, text).map_err(|e| format!("写入 prior-plan.json 失败: {e}"))
}

/// Checks whether retained images from `base_run_root` can safely reuse their
/// cached COLMAP database entries under `new_plan`. If prior status or focal
/// value changed materially for any cached image, returns a clear error telling
/// the user to start a fresh geometry version instead of corrupting the cache.
pub fn check_incremental_prior_compatibility(
    base_run_root: &Path,
    new_plan: &PriorPlan,
    retained_media_ids: &std::collections::HashSet<i64>,
) -> Result<(), String> {
    let Some(base_plan) = load_prior_plan(base_run_root) else {
        // Base run pre-dates CAP-P1-05 (auto-estimated without priors).
        let changed = new_plan.decisions.iter().any(|d| {
            retained_media_ids.contains(&d.media_id) && d.status == "applied"
        });
        if changed {
            return Err(
                "基础几何版本未使用采集包焦距先验，而当前启用了先验；为避免特征库与相机分组不一致，请改用「新建重建」"
                    .to_string(),
            );
        }
        return Ok(());
    };

    if base_plan.camera_model != new_plan.camera_model {
        return Err(format!(
            "基础几何版本相机模型为 {}，当前为 {}，请改用「新建重建」",
            base_plan.camera_model, new_plan.camera_model
        ));
    }

    let base_by_id: HashMap<i64, &PriorDecision> = base_plan
        .decisions
        .iter()
        .map(|d| (d.media_id, d))
        .collect();
    let old_calibrations = calibration_keys(&base_plan.groups);
    let new_calibrations = calibration_keys(&new_plan.groups);
    for d in &new_plan.decisions {
        if !retained_media_ids.contains(&d.media_id) {
            continue;
        }
        let Some(old) = base_by_id.get(&d.media_id) else {
            continue;
        };
        let status_changed = (old.status == "applied") != (d.status == "applied");
        let focal_changed = match (old.effective_focal_px, d.effective_focal_px) {
            (Some(a), Some(b)) => (a - b).abs() > 0.5,
            (None, None) => false,
            _ => true,
        };
        let calibration_changed = old_calibrations.get(old.group_id.as_str())
            != new_calibrations.get(d.group_id.as_str());
        if status_changed || focal_changed || calibration_changed {
            return Err(format!(
                "已缓存照片（media_id={}）的相机先验与基础版本不一致，请改用「新建重建」",
                d.media_id
            ));
        }
    }
    Ok(())
}

/// Add long-range matches to sequential reconstruction. ARCore world space is
/// local to one tracking segment. Never replace COLMAP's geometric checks.
pub fn capture_match_pairs(
    manifest: &InputManifest,
    priors: &HashMap<i64, CaptureFramePrior>,
) -> Vec<String> {
    type Entry<'a> = (&'a str, &'a capture_format::ArCorePose);
    let mut groups: BTreeMap<_, Vec<Entry<'_>>> = BTreeMap::new();
    let mut names = HashMap::new();
    let mut links = Vec::new();
    let mut pairs = std::collections::BTreeSet::new();
    for image in &manifest.images {
        let Some(p) = priors.get(&image.media_id) else { continue };
        let Some(g) = p.geometry.as_ref().filter(|g| g.is_valid()) else { continue };
        let name = image.dataset_file_name.as_str();
        if name.contains(char::is_whitespace) || name.is_empty() || image.sha256 != p.sha256 {
            continue;
        }
        let key = (p.project_id.as_str(), p.session_id.as_str());
        names.insert((key, p.frame_id.as_str()), name);
        if let Some(link) = g.metadata.as_ref().and_then(|m| m.route.as_ref())
            .and_then(|r| r.link_frame_id.as_deref()) {
            links.push((key, link, name));
        }
        if let Some(pose) = &g.arcore_pose {
            groups.entry((key, pose.tracking_segment)).or_default().push((name, pose));
        }
    }
    for (key, id, name) in links {
        if let Some(&other) = names.get(&(key, id)) {
            if other != name { pairs.insert((name.min(other), name.max(other))); }
        }
    }
    // Compare camera optical axes, independent of device roll.
    let axis = |[w,x,y,z]: [f64;4]| [2.0*(x*z+w*y), 2.0*(y*z-w*x), 1.0-2.0*(x*x+y*y)];
    for group in groups.values() {
        for (i, &(name, pose)) in group.iter().enumerate() {
            let a = axis(pose.quaternion_wxyz);
            let mut nearby = Vec::new();
            for &(other, candidate) in &group[..i.saturating_sub(10)] {
                let b = axis(candidate.quaternion_wxyz);
                if (0..3).map(|k| a[k]*b[k]).sum::<f64>() < 0.7 { continue; }
                let dist = (0..3).map(|k| (pose.translation_m[k] - candidate.translation_m[k]).powi(2)).sum::<f64>();
                if (0.0004..=4.0).contains(&dist) { nearby.push((dist, other)); }
            }
            nearby.sort_unstable_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
            for (_, other) in nearby.into_iter().take(4) {
                pairs.insert((name.min(other), name.max(other)));
            }
        }
    }
    pairs.into_iter().map(|(a,b)| format!("{a} {b}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(id: i64, name: &str, batch: &str, w: u32, h: u32) -> InputManifestImage {
        InputManifestImage {
            media_id: id,
            batch_id: batch.to_string(),
            original_file_name: name.to_string(),
            dataset_file_name: format!("{batch}_{name}"),
            dataset_stem: format!("{batch}_{id}"),
            source_path: format!("/tmp/{name}"),
            frame_index: Some(id),
            timestamp_secs: Some(id as f64 * 0.5),
            width: w,
            height: h,
            sha256: format!("hash_{id}"),
            sharpness_score: None,
            dhash: None,
        }
    }

    fn prior(
        id: i64,
        session: &str,
        frame: &str,
        f: Option<f64>,
        rw: u32,
        rh: u32,
    ) -> CaptureFramePrior {
        CaptureFramePrior {
            media_id: id,
            import_id: "cap_001".to_string(),
            project_id: "proj_a".to_string(),
            session_id: session.to_string(),
            frame_id: frame.to_string(),
            focal_length_px: f,
            geometry: None,
            ref_width: rw,
            ref_height: rh,
            sha256: format!("hash_{id}"),
            source: "capture_manifest_focal_length_px".to_string(),
            warning: None,
        }
    }

    #[test]
    fn pose_pairs_do_not_cross_tracking_resets_or_sessions() {
        let manifest = manifest_of((0..12).map(|id| img(id, &format!("{id}.jpg"), "a", 640, 480)).collect());
        let mut priors = HashMap::new();
        for id in 0..12 {
            let mut p = prior(id, "s", &id.to_string(), None, 640, 480);
            p.geometry = Some(serde_json::from_value(serde_json::json!({
                "width": 640, "height": 480, "timestampNs": id+1, "rotationDegrees": 0,
                "intrinsicsFxFyCxCy": [500,500,320,240],
                "arcorePose": {"trackingSegment":1, "translationM":[id as f64 / 10.0,0,0],
                    "quaternionWxyz":[1,0,0,0]}
            })).unwrap());
            priors.insert(id, p);
        }
        assert_eq!(capture_match_pairs(&manifest, &priors), vec!["a_0.jpg a_11.jpg"]);
        let last = priors.get_mut(&11).unwrap();
        last.geometry.as_mut().unwrap().arcore_pose.as_mut().unwrap().tracking_segment = 2;
        assert!(capture_match_pairs(&manifest, &priors).is_empty());
        let last = priors.get_mut(&11).unwrap();
        last.geometry.as_mut().unwrap().arcore_pose.as_mut().unwrap().tracking_segment = 1;
        last.session_id = "other".into();
        assert!(capture_match_pairs(&manifest, &priors).is_empty());
    }

    fn manifest_of(images: Vec<InputManifestImage>) -> InputManifest {
        InputManifest {
            schema_version: 1,
            run_id: "geo_001_colmap".to_string(),
            created_at: "2026-12-22T00:00:00Z".to_string(),
            image_count: images.len(),
            manifest_sha256: "abc".to_string(),
            images,
        }
    }

    fn calibrated_prior(id: i64) -> CaptureFramePrior {
        let mut p = prior(id, "s", &id.to_string(), None, 800, 600);
        p.geometry = Some(serde_json::from_value(serde_json::json!({
            "width": 800, "height": 600, "timestampNs": 101, "rotationDegrees": 0,
            "intrinsicsFxFyCxCy": [510, 520, 390, 312],
            "metadata": {
                "sensorIntrinsics": [1020, 1040, 780, 624, 0],
                "sensorToBuffer": [0.5,0,0,0,0.5,0,0,0,1],
                "distortion": [0.1, 0.02, 0.003, -0.004, 0.005],
                "distortionCorrectionMode": 0
            }
        })).unwrap());
        p
    }

    #[test]
    fn camera2_distortion_requires_uncorrected_normalized_coordinates() {
        let frame = img(1, "raw.jpg", "a", 800, 600);
        let mut p = calibrated_prior(1);
        let (c, f) = capture_calibration(&frame, &p).unwrap();
        assert_eq!(c.model, "FULL_OPENCV");
        assert_eq!(f, 515.0);
        assert_eq!(c.params, "510.000,520.000,390.000,312.000,0.1,0.02,-0.004,0.005,0.003,0,0,0");
        let g = p.geometry.as_mut().unwrap();
        g.metadata.as_mut().unwrap().distortion_correction_mode = Some(1);
        let (corrected, _) = capture_calibration(&frame, &p).unwrap();
        assert_eq!(corrected.model, "OPENCV");
        assert_eq!(corrected.params, "510.000,520.000,390.000,312.000,0,0,0,0");
        let m = p.geometry.as_mut().unwrap().metadata.as_mut().unwrap();
        m.distortion_correction_mode = Some(0);
        m.sensor_to_buffer.as_mut().unwrap()[0] = 1.0;
        assert_eq!(capture_calibration(&frame, &p).unwrap().0.model, "OPENCV");
        p.sha256 = "different".into();
        assert!(capture_calibration(&frame, &p).is_none());
    }

    #[test]
    fn physically_rotated_jpeg_rotates_intrinsics_and_tangential_coefficients() {
        for (rotation, w, h, params) in [
            (90, 600, 800, "520.000,510.000,288.000,390.000,0.1,0.02,0.005,0.004,0.003,0,0,0"),
            (180, 800, 600, "510.000,520.000,410.000,288.000,0.1,0.02,0.004,-0.005,0.003,0,0,0"),
            (270, 600, 800, "520.000,510.000,312.000,410.000,0.1,0.02,-0.005,-0.004,0.003,0,0,0"),
        ] {
            let frame = img(1, "rotated.jpg", "a", w, h);
            let mut p = calibrated_prior(1);
            p.geometry.as_mut().unwrap().rotation_degrees = rotation;
            (p.ref_width, p.ref_height) = (w, h);
            assert_eq!(capture_calibration(&frame, &p).unwrap().0.params, params);
        }
    }

    #[test]
    fn principal_point_changes_split_camera_groups_and_invalidate_cached_calibration() {
        let m = manifest_of(vec![
            img(1, "one.jpg", "a", 800, 600),
            img(2, "two.jpg", "a", 800, 600),
        ]);
        let mut p = HashMap::from([(1, calibrated_prior(1)), (2, calibrated_prior(2))]);
        let initial = build_prior_plan(&m, &p, "perspective", true, false);
        assert_eq!(initial.applied_count, 2);
        assert_eq!(initial.groups.len(), 1);
        let g = p.get_mut(&1).unwrap().geometry.as_mut().unwrap();
        g.intrinsics_fx_fy_cx_cy.as_mut().unwrap()[2] += 5.0;
        g.metadata.as_mut().unwrap().sensor_to_buffer.as_mut().unwrap()[2] += 5.0;
        let changed = build_prior_plan(&m, &p, "perspective", true, true);
        assert_eq!(changed.groups.len(), 2);
        assert_ne!(initial.config_signature, changed.config_signature);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("3dgs_calibration_{}_{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        save_prior_plan(&dir, &initial).unwrap();
        assert!(check_incremental_prior_compatibility(&dir, &changed, &[1].into()).is_err());
        assert!(check_incremental_prior_compatibility(&dir, &changed, &[2].into()).is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn uniform_capture_session_shares_single_camera_with_focal_prior() {
        let m = manifest_of(vec![
            img(1, "000001.jpg", "batch_001", 4000, 3000),
            img(2, "000002.jpg", "batch_001", 4000, 3000),
        ]);
        let mut p = HashMap::new();
        p.insert(1, prior(1, "s01", "000001", Some(3000.0), 4000, 3000));
        p.insert(2, prior(2, "s01", "000002", Some(3010.0), 4000, 3000));

        let plan = build_prior_plan(&m, &p, "perspective", true, false);
        assert_eq!(plan.applied_count, 2);
        assert_eq!(plan.skipped_count, 0);
        assert_eq!(plan.groups.len(), 1);
        assert!(plan.groups[0].single_camera);
        assert_eq!(
            plan.groups[0].camera_params.as_deref(),
            Some("3005.00,3005.00,2000.00,1500.00,0,0,0,0")
        );
    }

    #[test]
    fn mixed_focal_lengths_never_share_first_frame_params() {
        let m = manifest_of(vec![
            img(1, "000001.jpg", "batch_001", 4000, 3000),
            img(2, "000002.jpg", "batch_001", 4000, 3000),
        ]);
        let mut p = HashMap::new();
        p.insert(1, prior(1, "s01", "000001", Some(2600.0), 4000, 3000));
        p.insert(2, prior(2, "s01", "000002", Some(5200.0), 4000, 3000));

        let plan = build_prior_plan(&m, &p, "perspective", true, false);
        assert_eq!(plan.applied_count, 2);
        assert_eq!(plan.groups.len(), 2);
        assert!(!plan.groups[0].single_camera);
        assert!(!plan.groups[1].single_camera);
        assert!(!plan.warnings.is_empty());
    }

    #[test]
    fn rotation_scaling_and_crop_rejection() {
        // 90° rotation preserves focal length in px
        let (f_rot, s_rot, n_rot) =
            adapt_focal_to_dimensions(3000.0, 4000, 3000, 3000, 4000).unwrap();
        assert!((f_rot - 3000.0).abs() < 1e-6);
        assert!((s_rot - 1.0).abs() < 1e-6);
        assert_eq!(n_rot, "rotated_90");

        // Uniform 0.5x resize scales focal length by 0.5
        let (f_half, s_half, n_half) =
            adapt_focal_to_dimensions(3000.0, 4000, 3000, 2000, 1500).unwrap();
        assert!((f_half - 1500.0).abs() < 1e-6);
        assert!((s_half - 0.5).abs() < 1e-6);
        assert_eq!(n_half, "uniform_scaled");

        // Aspect ratio crop rejected cleanly
        assert_eq!(
            adapt_focal_to_dimensions(3000.0, 4000, 3000, 3000, 3000).unwrap_err(),
            "aspect_ratio_mismatch"
        );
        // Out of range focal rejected cleanly
        assert_eq!(
            adapt_focal_to_dimensions(50.0, 4000, 3000, 4000, 3000).unwrap_err(),
            "focal_out_of_range"
        );
    }

    #[test]
    fn ordinary_and_missing_focal_frames_never_inherit_capture_priors() {
        let m = manifest_of(vec![
            img(1, "000001.jpg", "batch_001", 4000, 3000),
            img(2, "000001.jpg", "batch_002", 4000, 3000),
            img(3, "photo.jpg", "batch_003", 4000, 3000),
        ]);
        let mut p = HashMap::new();
        p.insert(1, prior(1, "s01", "000001", Some(3100.0), 4000, 3000));
        p.insert(2, prior(2, "s02", "000001", None, 4000, 3000));

        let plan = build_prior_plan(&m, &p, "perspective", true, false);
        assert_eq!(plan.applied_count, 1);
        assert_eq!(plan.skipped_count, 1);
        assert_eq!(plan.ordinary_count, 1);
        assert_eq!(plan.groups.len(), 2);
        let prior_group = plan
            .groups
            .iter()
            .find(|g| g.focal_length_px.is_some())
            .unwrap();
        assert_eq!(prior_group.image_names, vec!["batch_001_000001.jpg"]);
        let fallback_group = plan
            .groups
            .iter()
            .find(|g| g.focal_length_px.is_none())
            .unwrap();
        assert_eq!(fallback_group.image_names.len(), 2);
    }

    #[test]
    fn disabled_mode_and_fisheye_skip_priors() {
        let m = manifest_of(vec![img(1, "000001.jpg", "batch_001", 4000, 3000)]);
        let mut p = HashMap::new();
        p.insert(1, prior(1, "s01", "000001", Some(3000.0), 4000, 3000));

        let dis = build_prior_plan(&m, &p, "perspective", false, false);
        assert_eq!(dis.applied_count, 0);
        assert_eq!(dis.skipped_count, 1);
        assert!(dis.groups[0].camera_params.is_none());

        let fish = build_prior_plan(&m, &p, "fisheye", true, false);
        assert_eq!(fish.applied_count, 0);
        assert_eq!(fish.skipped_count, 1);
        assert!(fish.groups[0].camera_params.is_none());
    }

    #[test]
    fn incremental_compatibility_rejects_prior_change_on_cached_images() {
        let m = manifest_of(vec![img(1, "000001.jpg", "batch_001", 4000, 3000)]);
        let mut p = HashMap::new();
        p.insert(1, prior(1, "s01", "000001", Some(3000.0), 4000, 3000));
        let base_plan = build_prior_plan(&m, &p, "perspective", false, false);
        let new_plan = build_prior_plan(&m, &p, "perspective", true, true);
        let dir = std::env::temp_dir().join(format!("3dgs_prior_compat_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        save_prior_plan(&dir, &base_plan).unwrap();

        let retained: std::collections::HashSet<i64> = [1].into_iter().collect();
        assert!(check_incremental_prior_compatibility(&dir, &new_plan, &retained).is_err());
        assert!(check_incremental_prior_compatibility(&dir, &base_plan, &retained).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
