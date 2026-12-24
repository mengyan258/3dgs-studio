use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(not(feature = "brush-native"), allow(dead_code))]
#[serde(rename_all = "camelCase")]
pub struct NativeTrainStartRequest {
    pub project_dir: String,
    pub geometry_run_id: Option<String>,
    pub mask_set_id: Option<String>,
    pub use_masks: Option<bool>,
    pub max_iterations: u32,
    pub max_resolution: u32,
    pub max_splats: u32,
    pub sh_degree: u32,
    pub eval_every: u32,
    pub eval_split_every: Option<u32>,
    pub seed: Option<u64>,
    pub extra_args: Option<String>,
    pub preview_enabled: Option<bool>,
    pub preview_max_points: Option<u32>,
    pub preview_max_hz: Option<f32>,
    pub preview_max_bytes: Option<usize>,
    pub resume_checkpoint: Option<TrainingCheckpointRef>,
    pub resume_max_splats: Option<u32>,
    pub resume_max_resolution: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingCheckpointRef {
    pub run_id: String,
    pub file_name: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingCheckpointDto {
    pub run_id: String,
    pub version_id: String,
    pub file_name: String,
    pub version_name: String,
    pub iteration: u32,
    pub total_iterations: u32,
    pub max_splats: u32,
    pub max_resolution: u32,
    pub sh_degree: u32,
    pub eval_every: u32,
    pub eval_split_every: u32,
    pub gpu_memory_error: bool,
    pub splat_count: u64,
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeTrainSessionDto {
    pub session_id: String,
    pub version_id: String,
    pub version_name: String,
    pub run_dir: String,
    pub model_dir: String,
    pub input_dataset_dir: String,
    pub ply_path: String,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub status: String,
    pub event_seq: String,
}

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(not(feature = "brush-native"), allow(dead_code))]
#[serde(rename_all = "camelCase")]
pub struct SetTrainingPreviewRequest {
    pub session_id: String,
    pub enabled: Option<bool>,
    pub max_points: Option<u32>,
    pub max_hz: Option<f32>,
    pub max_bytes: Option<usize>,
    pub sh_degree: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewConfigDto {
    pub enabled: bool,
    pub max_points: u32,
    pub max_hz: f32,
    pub max_bytes: usize,
    pub sh_degree: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingStateEventDto {
    pub session_id: String,
    pub project_dir: String,
    pub run_id: String,
    pub version_id: String,
    pub version_name: String,
    pub engine: String,
    pub event_seq: String,
    pub status: String,
    pub phase_label: String,
    pub message: String,
    pub error_stage: Option<String>,
    pub output_ply_path: Option<String>,
    pub iter: u32,
    pub total_iters: u32,
    pub percent: f64,
    pub splat_count: u32,
    pub gpu_in_use_bytes: Option<u64>,
    pub gpu_reserved_bytes: Option<u64>,
    pub gpu_peak_in_use_bytes: Option<u64>,
    pub sh_degree: u32,
    pub scene_scale: Option<f32>,
    pub up_axis: Option<[f32; 3]>,
    pub train_views: Option<u32>,
    pub eval_views: Option<u32>,
    pub last_psnr: Option<f32>,
    pub last_ssim: Option<f32>,
    pub iter_ms: Option<f64>,
    pub steps_per_sec: Option<f64>,
    pub eta_secs: Option<f64>,
    pub elapsed_ms: u64,
    pub lod_progress: Option<(u32, u32)>,
    pub device: Option<serde_json::Value>,
    pub preview_enabled: bool,
    pub preview_max_points: u32,
    pub preview_max_hz: f32,
    pub preview_max_bytes: usize,
    pub last_preview_seq: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlAckDto {
    pub accepted: bool,
    pub session_id: String,
    pub status: String,
    pub message: String,
    pub state: Option<TrainingStateEventDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeEngineInfoDto {
    pub compiled: bool,
    pub available: bool,
    pub engine: String,
    pub reason: Option<String>,
    pub brush_version: String,
    pub brush_commit: String,
    pub cubecl_commit: String,
    pub target_os: String,
    pub target_arch: String,
    pub cargo_lock_sha256: String,
    pub device: Option<serde_json::Value>,
}
