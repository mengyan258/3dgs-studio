pub mod dataset;
pub mod checkpoints;
#[cfg(feature = "brush-native")]
pub mod native;
pub mod types;

#[cfg(feature = "brush-native")]
pub use native::NativeTrainingCoordinator;

#[cfg(not(feature = "brush-native"))]
#[derive(Clone, Default)]
pub struct NativeTrainingCoordinator;

#[cfg(not(feature = "brush-native"))]
impl NativeTrainingCoordinator {
    pub fn new() -> Self {
        Self
    }

    pub fn attach(&self, _app: tauri::AppHandle, _pm: crate::process_manager::ProcessManager) {}

    pub async fn engine_info(&self) -> types::NativeEngineInfoDto {
        let prov = dataset::native_build_provenance();
        types::NativeEngineInfoDto {
            compiled: false,
            available: false,
            engine: "brush-native".to_string(),
            reason: Some("当前构建未启用 brush-native Cargo feature".to_string()),
            brush_version: dataset::native_brush_version().to_owned(),
            brush_commit: prov
                .get("brushCommit")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            cubecl_commit: prov
                .get("cubeclCommit")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            target_os: std::env::consts::OS.to_string(),
            target_arch: std::env::consts::ARCH.to_string(),
            cargo_lock_sha256: prov
                .get("cargoLockSha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            device: None,
        }
    }

    pub async fn start_training(
        &self,
        _app: tauri::AppHandle,
        _pm: &crate::process_manager::ProcessManager,
        _req: types::NativeTrainStartRequest,
    ) -> Result<types::NativeTrainSessionDto, String> {
        Err("DEVICE_UNAVAILABLE:当前构建未启用原生 Brush 引擎 (brush-native feature)".to_string())
    }

    pub fn pause_training(&self, _session_id: &str) -> Result<types::ControlAckDto, String> {
        Err("DEVICE_UNAVAILABLE:当前构建未启用原生 Brush 引擎".to_string())
    }

    pub fn resume_training(&self, _session_id: &str) -> Result<types::ControlAckDto, String> {
        Err("DEVICE_UNAVAILABLE:当前构建未启用原生 Brush 引擎".to_string())
    }

    pub async fn cancel_training(
        &self,
        _session_id: &str,
        _reason: &str,
    ) -> Result<types::ControlAckDto, String> {
        Err("DEVICE_UNAVAILABLE:当前构建未启用原生 Brush 引擎".to_string())
    }

    pub async fn cancel_active_if_any(&self, _reason: &str) -> Result<bool, String> {
        Ok(false)
    }

    pub fn cancel_on_app_exit(&self) {}

    pub fn get_training_state(
        &self,
        _session_id: Option<&str>,
    ) -> Option<types::TrainingStateEventDto> {
        None
    }

    pub fn set_training_preview(
        &self,
        _req: types::SetTrainingPreviewRequest,
    ) -> Result<types::PreviewConfigDto, String> {
        Err("DEVICE_UNAVAILABLE:当前构建未启用原生 Brush 引擎".to_string())
    }

    pub fn get_training_preview(
        &self,
        _session_id: &str,
        _last_seen_seq: u64,
    ) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
}
