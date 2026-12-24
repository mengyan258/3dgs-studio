use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Lifecycle state of a native training session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EngineStatus {
    Preparing,
    Loading,
    Running,
    Pausing,
    Paused,
    Cancelling,
    Exporting,
    Completed,
    Cancelled,
    Failed,
    Interrupted,
}

impl EngineStatus {
    /// Returns true once the session has reached a final immutable outcome.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Cancelled | Self::Failed | Self::Interrupted
        )
    }

    /// Returns true while the session still holds active GPU or slot resources.
    pub fn occupies_slot(self) -> bool {
        !self.is_terminal()
    }
}

/// Hardware/backend details for the native Brush execution device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NativeDeviceInfo {
    pub backend: String,
    pub device_debug: String,
    pub adapter_name: Option<String>,
    pub adapter_backend: Option<String>,
    pub device_type: Option<String>,
    pub driver_info: Option<String>,
}

/// Numerical training progress and quality metrics for UI reporting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineMetricSnapshot {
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
}

/// Per-stage CubeCL allocator and splat count sample captured at low-frequency boundaries.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StageMemorySample {
    pub stage: String,
    pub elapsed_ms: u64,
    pub splat_count: u32,
    pub cubecl_in_use_bytes: Option<u64>,
    pub cubecl_reserved_bytes: Option<u64>,
}

/// Detailed F3-compatible stage timing, densification, eval, export, and allocator telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SessionTelemetry {
    pub cold_start_ms: u64,
    pub normal_step_count: u64,
    pub normal_step_p50_ms: Option<f64>,
    pub normal_step_p95_ms: Option<f64>,
    pub longest_stall_ms: Option<f64>,
    pub longest_stall_stage: Option<String>,
    pub refine_rounds: u32,
    pub refine_total_ms: u64,
    pub initial_splat_count: u32,
    pub peak_splat_count: u32,
    pub eval_ms: u64,
    pub eval_views_evaluated: u32,
    pub eval_psnr: Option<f32>,
    pub eval_ssim: Option<f32>,
    pub gpu_readback_ms: u64,
    pub cpu_encode_write_ms: u64,
    pub cleanup_ms: u64,
    pub cubecl_baseline_in_use_bytes: Option<u64>,
    pub cubecl_baseline_reserved_bytes: Option<u64>,
    pub cubecl_peak_in_use_bytes: Option<u64>,
    pub cubecl_peak_reserved_bytes: Option<u64>,
    pub cubecl_peak_stage: Option<String>,
    pub cubecl_post_cleanup_in_use_bytes: Option<u64>,
    pub cubecl_post_cleanup_reserved_bytes: Option<u64>,
    pub stage_samples: Vec<StageMemorySample>,
}

/// Authoritative snapshot of a native training session's state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStateSnapshot {
    pub session_id: String,
    /// Monotonic event sequence formatted as decimal string to avoid JS 53-bit precision loss.
    pub event_seq: String,
    pub status: EngineStatus,
    pub phase_label: String,
    pub message: String,
    pub error_stage: Option<String>,
    pub output_ply_path: Option<String>,
    pub metrics: EngineMetricSnapshot,
    pub device: Option<NativeDeviceInfo>,
    pub preview_enabled: bool,
    pub preview_max_points: u32,
    pub preview_max_hz: f32,
    pub preview_max_bytes: usize,
    pub last_preview_seq: u64,
    #[serde(default)]
    pub telemetry: Option<SessionTelemetry>,
}

/// Host-facing stable events emitted by [`crate::BrushEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum EngineEvent {
    StateChanged {
        state: EngineStateSnapshot,
    },
    Progress {
        state: EngineStateSnapshot,
    },
    Eval {
        session_id: String,
        event_seq: String,
        iter: u32,
        avg_psnr: f32,
        avg_ssim: f32,
    },
    Refine {
        session_id: String,
        event_seq: String,
        iter: u32,
        splat_count: u32,
    },
    ConfigResolved {
        session_id: String,
        event_seq: String,
        initial_config: serde_json::Value,
        resolved_config: serde_json::Value,
        device: NativeDeviceInfo,
    },
    Log {
        session_id: String,
        event_seq: String,
        stream: String,
        line: String,
    },
    Warning {
        session_id: String,
        event_seq: String,
        message: String,
    },
    CheckpointSaved {
        session_id: String,
        event_seq: String,
        step: u32,
        path: String,
        file_size_bytes: u64,
        num_splats: u32,
        sh_degree: u32,
    },
}

/// Errors produced by the native training engine.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Another native training session is already active")]
    SessionBusy,
    #[error("Session mismatch: expected {expected:?}, got {actual}")]
    SessionMismatch {
        expected: Option<String>,
        actual: String,
    },
    #[error("Action '{action}' is not valid in state {current:?}")]
    InvalidState {
        current: EngineStatus,
        action: &'static str,
    },
    #[error("Native GPU device unavailable: {0}")]
    DeviceUnavailable(String),
    #[error("Training configuration rejected: {0}")]
    ConfigRejected(String),
    #[error("Training failed: {0}")]
    TrainingFailed(String),
    #[error("Export failed: {0}")]
    ExportFailed(String),
    #[error("Training cancelled")]
    Cancelled,
}
