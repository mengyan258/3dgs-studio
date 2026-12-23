//! Shared types and capability contracts for the 3DGS Capture native plugin.
//!
//! Native implementations live under:
//! * `android/src/main/kotlin/com/cxkf/capture/plugin/CapturePlugin.kt` (CameraX / Camera2 + runtime ARCore check)
//! * `ios/Sources/CapturePlugin.swift` (AVFoundation + runtime ARKit/LiDAR check)
//!
//! On platforms without native camera hooks, [`fallback_capabilities`] returns
//! an honest report explaining why capture is unavailable instead of faking
//! frames.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

#[cfg(target_os = "android")]
pub fn init<R: tauri::Runtime>() -> tauri::plugin::TauriPlugin<R> {
    use tauri::Manager;
    tauri::plugin::Builder::new("capture")
        .setup(|app, api| {
            let camera = api.register_android_plugin("com.cxkf.capture.plugin", "CapturePlugin")?;
            app.manage(Camera(camera));
            Ok(())
        })
        .build()
}

#[cfg(target_os = "android")]
pub struct Camera<R: tauri::Runtime>(pub tauri::plugin::PluginHandle<R>);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum PermissionState {
    Granted,
    Denied,
    NotDetermined,
    Restricted,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum CaptureTier {
    /// Basic offline JPEG photo capture only (minimum baseline).
    PhotoOnly,
    /// Camera + validated video capture.
    VideoCapable,
    /// Spatial tracking verified on hardware (ARKit/ARCore).
    SpatialVerified,
    /// Unavailable on current host/device.
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CapabilityItem {
    pub available: bool,
    pub reason: Option<String>,
}

impl CapabilityItem {
    pub fn yes() -> Self {
        Self {
            available: true,
            reason: None,
        }
    }

    pub fn no(reason: impl Into<String>) -> Self {
        Self {
            available: false,
            reason: Some(reason.into()),
        }
    }
}

/// Detailed hardware lens capability exposed for CAP-P3-01 / CAP-P3-07.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LensInfo {
    pub camera_id: String,
    pub facing: String, // "back" | "front" | "external" | "unknown"
    pub hardware_level: String,
    #[serde(default)]
    pub focal_lengths_mm: Vec<f32>,
    #[serde(default)]
    pub sensor_width_mm: Option<f32>,
    #[serde(default)]
    pub sensor_height_mm: Option<f32>,
    #[serde(default)]
    pub active_array_width: Option<u32>,
    #[serde(default)]
    pub active_array_height: Option<u32>,
    #[serde(default)]
    pub ae_lock_available: bool,
    #[serde(default)]
    pub awb_lock_available: bool,
    #[serde(default)]
    pub depth_output_supported: bool,
    #[serde(default)]
    pub is_logical_multi_camera: bool,
}

/// Runtime hardware probe summary (Android Camera2 / SensorManager / ARCore check).
/// Never asserts `hardware_verified = true` until verified on physical device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CameraHardwareProfile {
    #[serde(default)]
    pub lenses: Vec<LensInfo>,
    #[serde(default)]
    pub has_accelerometer: bool,
    #[serde(default)]
    pub has_gyroscope: bool,
    #[serde(default)]
    pub has_rotation_vector: bool,
    #[serde(default)]
    pub arcore_class_present: bool,
    #[serde(default)]
    pub arcore_availability: Option<String>,
    #[serde(default)]
    pub arcore_depth_status: String,
    #[serde(default)]
    pub preview_analysis_supported: bool,
}

/// Per-frame non-sensitive imaging metadata (CAP-P3-07).
/// Unreadable fields remain `None` / `"unknown"` — never fabricated.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FrameCaptureMetadata {
    #[serde(default)]
    pub lens_id: Option<String>,
    #[serde(default)]
    pub facing: Option<String>,
    #[serde(default)]
    pub focal_length_mm: Option<f64>,
    #[serde(default)]
    pub focal_length_px: Option<f64>,
    #[serde(default = "unknown_str")]
    pub focal_source: String,
    #[serde(default)]
    pub sensor_width_mm: Option<f64>,
    #[serde(default)]
    pub active_array_width: Option<u32>,
    #[serde(default)]
    pub active_array_height: Option<u32>,
    #[serde(default)]
    pub crop_rect: Option<[u32; 4]>,
    #[serde(default)]
    pub output_width: Option<u32>,
    #[serde(default)]
    pub output_height: Option<u32>,
    #[serde(default)]
    pub rotation_degrees: i32,
    #[serde(default)]
    pub exposure_time_ns: Option<u64>,
    #[serde(default)]
    pub iso: Option<u32>,
    #[serde(default)]
    pub ae_locked: Option<bool>,
    #[serde(default)]
    pub awb_locked: Option<bool>,
    #[serde(default = "unknown_str")]
    pub clock_domain: String,
    #[serde(default)]
    pub timestamp_ns: Option<u64>,
    #[serde(default)]
    pub capture_request_t_us: Option<u64>,
    #[serde(default = "unknown_str")]
    pub confidence: String,
}

fn unknown_str() -> String {
    "unknown".to_string()
}

/// Verification result produced by comparing native metadata against the saved JPEG.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FrameMetadataVerification {
    pub valid: bool,
    pub focal_px_estimate: Option<f64>,
    pub focal_source: String,
    pub confidence: String,
    pub lens_changed_from_prev: bool,
    pub time_mismatch_ms: Option<f64>,
    pub dimension_mismatch: bool,
    pub warnings: Vec<String>,
}

/// Validates native frame metadata against the actual decoded JPEG dimensions,
/// optional EXIF focal length estimate, and the previous frame's metadata.
pub fn verify_frame_metadata(
    meta: Option<&FrameCaptureMetadata>,
    actual_w: u32,
    actual_h: u32,
    exif_focal_px: Option<f64>,
    prev_meta: Option<&FrameCaptureMetadata>,
) -> FrameMetadataVerification {
    let mut warnings: Vec<String> = Vec::new();
    let max_dim = actual_w.max(actual_h) as f64;
    let sane_focal = |v: f64| v.is_finite() && v > 0.0 && max_dim > 0.0 && v >= max_dim * 0.1 && v <= max_dim * 20.0;

    let Some(m) = meta else {
        let (f, src, conf) = match exif_focal_px.filter(|v| sane_focal(*v)) {
            Some(px) => (Some(px), "exif_derived".to_string(), "medium".to_string()),
            None => (None, "unknown".to_string(), "unknown".to_string()),
        };
        return FrameMetadataVerification {
            valid: true,
            focal_px_estimate: f,
            focal_source: src,
            confidence: conf,
            lens_changed_from_prev: false,
            time_mismatch_ms: None,
            dimension_mismatch: false,
            warnings,
        };
    };

    let mut dimension_mismatch = false;
    if let (Some(ow), Some(oh)) = (m.output_width, m.output_height) {
        let exact = (ow, oh) == (actual_w, actual_h);
        let rotated = (ow, oh) == (actual_h, actual_w);
        if !exact && !rotated {
            dimension_mismatch = true;
            warnings.push(format!(
                "原生输出尺寸 {ow}×{oh} 与实际 JPEG 尺寸 {actual_w}×{actual_h} 不一致（可能发生额外裁切/缩放）"
            ));
        }
    }

    let lens_changed_from_prev = match (prev_meta.and_then(|p| p.lens_id.as_deref()), m.lens_id.as_deref()) {
        (Some(prev_id), Some(cur_id)) if prev_id != cur_id => {
            warnings.push(format!("检测到物理镜头切换（{prev_id} → {cur_id}），建议重新建立参照组"));
            true
        }
        _ => false,
    };

    let time_mismatch_ms = match (m.timestamp_ns, m.capture_request_t_us) {
        (Some(ts_ns), Some(req_us)) if m.clock_domain == "elapsed_realtime" => {
            let diff_ms = ((ts_ns as f64 / 1_000.0) - req_us as f64).abs() / 1_000.0;
            if diff_ms > 500.0 {
                warnings.push(format!("成像时间戳与请求时刻偏差较大（{diff_ms:.1} ms）"));
            }
            Some(diff_ms)
        }
        _ => None,
    };

    // Derive focal length in px from Camera2 characteristics when available & consistent.
    let camera2_px = match (m.focal_length_px, m.focal_length_mm, m.sensor_width_mm) {
        (Some(px), _, _) if sane_focal(px) => Some(px),
        (_, Some(f_mm), Some(sw_mm)) if f_mm > 0.0 && sw_mm > 0.0 && max_dim > 0.0 => {
            let est = f_mm / sw_mm * max_dim;
            sane_focal(est).then_some(est)
        }
        _ => None,
    };

    let (focal_px_estimate, focal_source, confidence) = match (camera2_px, exif_focal_px.filter(|v| sane_focal(*v))) {
        (Some(c2), Some(ex)) => {
            let rel = (c2 - ex).abs() / c2.max(ex);
            if rel > 0.12 {
                warnings.push(format!(
                    "Camera2 焦距估算 ({c2:.1} px) 与 EXIF 焦距 ({ex:.1} px) 差异 {:.1}%，已降低可信度",
                    rel * 100.0
                ));
                (Some(ex), "exif_vs_camera2_conflict".to_string(), "low".to_string())
            } else if dimension_mismatch {
                (Some(ex), "exif_dimension_fallback".to_string(), "low".to_string())
            } else {
                (Some(c2), "camera2_and_exif_consistent".to_string(), "high".to_string())
            }
        }
        (Some(c2), None) => (
            Some(c2),
            "camera2_characteristics".to_string(),
            if dimension_mismatch { "low" } else { "medium" }.to_string(),
        ),
        (None, Some(ex)) => (Some(ex), "exif_derived".to_string(), "medium".to_string()),
        (None, None) => (None, "unknown".to_string(), "unknown".to_string()),
    };

    if let (Some(prev_f), Some(cur_f)) = (prev_meta.and_then(|p| p.focal_length_mm), m.focal_length_mm) {
        if prev_f > 0.0 && (cur_f - prev_f).abs() / prev_f > 0.05 {
            warnings.push(format!("焦距发生变化（{prev_f:.2} mm → {cur_f:.2} mm），建议重新分组"));
        }
    }

    FrameMetadataVerification {
        valid: !dimension_mismatch,
        focal_px_estimate,
        focal_source,
        confidence,
        lens_changed_from_prev,
        time_mismatch_ms,
        dimension_mismatch,
        warnings,
    }
}

/// Optional ARCore / ARKit pose contract for CAP-P3-04 / CAP-P3-05.
/// Disabled and excluded from basic v1 capture packages until validated on device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpatialPoseSample {
    pub session_id: String,
    pub frame_id: String,
    /// Monotonic tracking segment ID; increments on every tracking reset.
    pub tracking_segment_id: u32,
    /// `"TRACKING"` | `"PAUSED"` | `"STOPPED"` | `"UNAVAILABLE"`
    pub tracking_state: String,
    /// `"camera_to_world"` | `"world_to_camera"`
    pub transform_direction: String,
    /// `"arcore_right_up_back"` | `"colmap_right_down_forward"`
    pub coordinate_frame: String,
    /// Quaternion `[w, x, y, z]`
    pub quat_wxyz: [f64; 4],
    /// Translation in meters
    pub translation_m: [f64; 3],
    pub timestamp_ns: u64,
    pub clock_domain: String,
    pub confidence: String,
}

/// Checks whether a spatial pose sample is eligible for experimental geometry priors.
/// Tracking resets, non-tracking states, unnormalized quaternions, or missing clock
/// alignment force the sample out of geometric constraints cleanly.
pub fn validate_spatial_pose_sample(sample: &SpatialPoseSample) -> Result<(), &'static str> {
    if sample.tracking_state != "TRACKING" {
        return Err("tracking_not_active");
    }
    if sample.clock_domain == "unknown" || sample.clock_domain.trim().is_empty() {
        return Err("clock_domain_unknown");
    }
    if !sample.translation_m.iter().all(|v| v.is_finite())
        || !sample.quat_wxyz.iter().all(|v| v.is_finite())
    {
        return Err("non_finite_pose");
    }
    let qnorm = sample
        .quat_wxyz
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    if (qnorm - 1.0).abs() > 0.02 {
        return Err("unnormalized_quaternion");
    }
    if sample.confidence == "low" || sample.confidence == "unknown" {
        return Err("low_pose_confidence");
    }
    Ok(())
}

/// Device capability report required by P3: reports every sensor/feature
/// independently so missing AR or depth never blocks basic photo capture.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DeviceCapabilities {
    pub platform: String,
    pub tier: CaptureTier,
    pub camera_permission: PermissionState,
    pub photo_capture: CapabilityItem,
    pub video_capture: CapabilityItem,
    pub camera_intrinsics: CapabilityItem,
    pub imu: CapabilityItem,
    pub spatial_tracking: CapabilityItem,
    pub depth: CapabilityItem,
    pub file_export: CapabilityItem,
    pub hardware_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<CameraHardwareProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum LifecyclePauseReason {
    Backgrounded,
    ScreenLocked,
    IncomingCall,
    PermissionRevoked,
    LowStorage,
    UserStopped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CapturedFrameEvent {
    pub frame_id: String,
    pub temp_file_path: String,
    pub width: u32,
    pub height: u32,
    pub t_us: u64,
    pub rotation_degrees: i32,
}

/// Honest fallback capability report used on desktop hosts or unverified targets.
pub fn fallback_capabilities(platform: impl Into<String>, file_export_ok: bool) -> DeviceCapabilities {
    DeviceCapabilities {
        platform: platform.into(),
        tier: CaptureTier::Unsupported,
        camera_permission: PermissionState::NotDetermined,
        photo_capture: CapabilityItem::no("当前构建未链接原生相机插件，仅可查看、整理与导出已有项目"),
        video_capture: CapabilityItem::no("当前环境未验证原生录像"),
        camera_intrinsics: CapabilityItem::no("无原生相机内参来源"),
        imu: CapabilityItem::no("无原生 IMU 来源"),
        spatial_tracking: CapabilityItem::no("当前设备未启用或未验证 AR 追踪"),
        depth: CapabilityItem::no("当前设备无深度传感器或未验证"),
        file_export: if file_export_ok {
            CapabilityItem::yes()
        } else {
            CapabilityItem::no("当前环境不支持系统文件导出")
        },
        hardware_verified: false,
        hardware_profile: None,
    }
}

/// Evaluates whether basic offline photo capture is allowed under the report.
/// Missing AR, depth, IMU, or location never blocks basic photos.
pub fn can_capture_basic_photos(caps: &DeviceCapabilities) -> bool {
    caps.photo_capture.available && caps.camera_permission == PermissionState::Granted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_ar_and_depth_never_block_basic_photo_capture() {
        let caps = DeviceCapabilities {
            platform: "android".to_string(),
            tier: CaptureTier::PhotoOnly,
            camera_permission: PermissionState::Granted,
            photo_capture: CapabilityItem::yes(),
            video_capture: CapabilityItem::no("未启用"),
            camera_intrinsics: CapabilityItem::no("无"),
            imu: CapabilityItem::no("无"),
            spatial_tracking: CapabilityItem::no("无 Google Play 服务"),
            depth: CapabilityItem::no("无深度硬件"),
            file_export: CapabilityItem::yes(),
            hardware_verified: false,
            hardware_profile: None,
        };
        assert!(can_capture_basic_photos(&caps));
    }

    #[test]
    fn fallback_never_fakes_camera_support() {
        let caps = fallback_capabilities("windows", true);
        assert!(!caps.photo_capture.available);
        assert!(!caps.hardware_verified);
        assert!(!can_capture_basic_photos(&caps));
        assert!(caps.file_export.available);
    }

    #[test]
    fn frame_metadata_detects_lens_change_dimension_mismatch_and_focal_conflict() {
        let prev = FrameCaptureMetadata {
            lens_id: Some("0".into()),
            facing: Some("back".into()),
            focal_length_mm: Some(5.4),
            focal_length_px: Some(3000.0),
            focal_source: "camera2_characteristics".into(),
            sensor_width_mm: Some(7.2),
            active_array_width: Some(4000),
            active_array_height: Some(3000),
            crop_rect: None,
            output_width: Some(4000),
            output_height: Some(3000),
            rotation_degrees: 0,
            exposure_time_ns: Some(8_000_000),
            iso: Some(100),
            ae_locked: Some(false),
            awb_locked: Some(false),
            clock_domain: "elapsed_realtime".into(),
            timestamp_ns: Some(10_000_000),
            capture_request_t_us: Some(10_000),
            confidence: "medium".into(),
        };
        let ok = verify_frame_metadata(Some(&prev), 4000, 3000, Some(3050.0), None);
        assert!(ok.valid);
        assert_eq!(ok.confidence, "high");
        assert!(!ok.lens_changed_from_prev);

        // Lens switch + dimension mismatch + large EXIF conflict
        let mut changed = prev.clone();
        changed.lens_id = Some("2".into());
        changed.focal_length_mm = Some(2.2);
        changed.focal_length_px = Some(1200.0);
        changed.output_width = Some(3000);
        changed.output_height = Some(3000);
        let bad = verify_frame_metadata(Some(&changed), 4000, 3000, Some(3000.0), Some(&prev));
        assert!(!bad.valid);
        assert!(bad.dimension_mismatch);
        assert!(bad.lens_changed_from_prev);
        assert_eq!(bad.confidence, "low");
        assert!(!bad.warnings.is_empty());
    }

    #[test]
    fn spatial_pose_validation_rejects_untracked_or_unnormalized_samples() {
        let valid = SpatialPoseSample {
            session_id: "s01".into(),
            frame_id: "000001".into(),
            tracking_segment_id: 1,
            tracking_state: "TRACKING".into(),
            transform_direction: "camera_to_world".into(),
            coordinate_frame: "arcore_right_up_back".into(),
            quat_wxyz: [1.0, 0.0, 0.0, 0.0],
            translation_m: [0.0, 1.0, 2.0],
            timestamp_ns: 123_456,
            clock_domain: "arcore_frame_timestamp".into(),
            confidence: "high".into(),
        };
        assert!(validate_spatial_pose_sample(&valid).is_ok());

        let mut paused = valid.clone();
        paused.tracking_state = "PAUSED".into();
        assert_eq!(
            validate_spatial_pose_sample(&paused).unwrap_err(),
            "tracking_not_active"
        );

        let mut bad_q = valid;
        bad_q.quat_wxyz = [2.0, 0.0, 0.0, 0.0];
        assert_eq!(
            validate_spatial_pose_sample(&bad_q).unwrap_err(),
            "unnormalized_quaternion"
        );
    }
}
