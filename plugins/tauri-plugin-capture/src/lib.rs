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

/// Device capability report required by P3: reports every sensor/feature
/// independently so missing AR or depth never blocks basic photo capture.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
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
}
