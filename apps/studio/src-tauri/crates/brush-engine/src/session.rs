use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use brush_process::args_file::{config_to_args, split_args_str};
use brush_process::config::TrainStreamConfig;
use clap::{CommandFactory, FromArgMatches};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::events::{EngineError, EngineMetricSnapshot, EngineStateSnapshot, EngineStatus, NativeDeviceInfo};
use crate::snapshot::{EncodedPreviewFrame, PreviewConfig};

/// Parameters to start a native Brush training session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainRequest {
    pub session_id: String,
    pub dataset_dir: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub output_ply_path: PathBuf,
    pub max_iterations: u32,
    pub max_resolution: u32,
    pub max_splats: u32,
    pub sh_degree: u32,
    pub eval_every: u32,
    pub eval_split_every: Option<u32>,
    pub seed: Option<u64>,
    pub extra_args: String,
    #[serde(default)]
    pub resume_config: Option<serde_json::Value>,
    #[serde(default)]
    pub start_iter: u32,
    /// Optional standalone evaluation dataset directory (loaded with `eval_split_every = None`
    /// and never mixed into `dataset.train`).
    #[serde(default)]
    pub eval_dataset_dir: Option<PathBuf>,
    /// Optional low-frequency CubeCL memory sampling cadence in steps (e.g. `Some(50)` for trials).
    #[serde(default)]
    pub sample_memory_every: Option<u32>,
    /// When `true`, `BrushEngine` emits `EngineEvent::CheckpointSaved` and leaves old
    /// checkpoint pruning to the host orchestrator after DB intent/transaction commit.
    #[serde(default)]
    pub preserve_checkpoints: bool,
    /// Optional rolling checkpoint cadence override (defaults to Brush's `100, 1100, 2100...`).
    #[serde(default)]
    pub checkpoint_interval: Option<u32>,
}

/// Merge `initial` (from `args.txt` or defaults), Studio parameters, and user `extra_args`.
pub fn build_train_stream_config(
    initial: &TrainStreamConfig,
    req: &TrainRequest,
) -> Result<TrainStreamConfig, EngineError> {
    if req.max_iterations == 0 {
        return Err(EngineError::ConfigRejected(
            "max_iterations must be greater than 0".to_string(),
        ));
    }
    if req.max_resolution == 0 {
        return Err(EngineError::ConfigRejected(
            "max_resolution must be greater than 0".to_string(),
        ));
    }
    if req.max_splats == 0 {
        return Err(EngineError::ConfigRejected(
            "max_splats must be greater than 0".to_string(),
        ));
    }
    if req.sh_degree > 4 {
        return Err(EngineError::ConfigRejected(
            "sh_degree must be between 0 and 4".to_string(),
        ));
    }

    let restored;
    let initial = if let Some(config) = &req.resume_config {
        let mut config: TrainStreamConfig = serde_json::from_value(config.clone())
            .map_err(|e| EngineError::ConfigRejected(format!("Invalid checkpoint config: {e}")))?;
        // Host paths are applied directly below; do not split paths containing spaces into CLI tokens.
        config.process_config.export_path = TrainStreamConfig::default().process_config.export_path;
        restored = config;
        &restored
    } else { initial };
    let mut tokens = vec!["brush".to_string()];
    for arg in config_to_args(initial) {
        tokens.extend(arg.split_whitespace().map(str::to_owned));
    }

    tokens.extend([
        "--total-train-iters".to_string(),
        req.max_iterations.to_string(),
        "--growth-stop-iter".to_string(),
        req.max_iterations.to_string(),
        "--max-resolution".to_string(),
        req.max_resolution.to_string(),
        "--max-splats".to_string(),
        req.max_splats.to_string(),
        "--sh-degree".to_string(),
        req.sh_degree.to_string(),
        "--eval-every".to_string(),
        req.eval_every.max(1).to_string(),
    ]);
    if let Some(split) = req.eval_split_every.filter(|&v| v > 0) {
        tokens.extend(["--eval-split-every".to_string(), split.to_string()]);
    }
    if let Some(seed) = req.seed {
        tokens.extend(["--seed".to_string(), seed.to_string()]);
    }
    tokens.extend(split_args_str(&req.extra_args));

    let matches = TrainStreamConfig::command().args_override_self(true).try_get_matches_from(&tokens)
        .map_err(|e| EngineError::ConfigRejected(format!("Invalid Brush training args: {e}")))?;
    let mut cfg = TrainStreamConfig::from_arg_matches(&matches)
        .map_err(|e| EngineError::ConfigRejected(format!("Invalid Brush training args: {e}")))?;
    if req.resume_config.is_some() {
        cfg.process_config.start_iter = req.start_iter;
        cfg.load_config.subsample_points = None;
        // A resumed model needs a fresh growth window, including runs that
        // already passed the original growth-stop iteration.
        cfg.train_config.growth_start_iter = req.start_iter;
        cfg.train_config.growth_stop_iter = req.max_iterations;
    }
    if cfg.process_config.start_iter >= cfg.train_config.total_train_iters {
        return Err(EngineError::ConfigRejected("目标总步数必须大于恢复起始步数".into()));
    }

    // Set path and invariant flags directly after CLI parsing so whitespace in paths is preserved
    // and host-baked mask polarity / rerun isolation cannot be overridden inadvertently.
    cfg.process_config.export_path = req.checkpoint_dir.to_string_lossy().to_string();
    // The host owns rolling atomic checkpoints and the final export.
    cfg.process_config.export_every = u32::MAX;
    cfg.load_config.invert_masks = false;
    cfg.rerun_config.rerun_enabled = false;

    Ok(cfg)
}

#[derive(Debug)]
pub struct PreviewSlotState {
    pub config: PreviewConfig,
    pub latest_frame: Option<EncodedPreviewFrame>,
    pub building: bool,
    pub snapshot_seq: u64,
    pub last_served_seq: u64,
    pub last_generated_at: Option<Instant>,
}

impl Default for PreviewSlotState {
    fn default() -> Self {
        Self {
            config: PreviewConfig::default(),
            latest_frame: None,
            building: false,
            snapshot_seq: 0,
            last_served_seq: 0,
            last_generated_at: None,
        }
    }
}

pub struct ActiveSession {
    pub snapshot: EngineStateSnapshot,
    pub event_seq: u64,
    pub pause_requested: bool,
    pub cancel_requested: bool,
    pub pre_pause_status: EngineStatus,
    pub units_per_meter: f32,
    pub(crate) pending_checkpoint: Option<(u32, PathBuf, crate::export::ExportJob)>,
    pub(crate) last_checkpoint: Option<(u32, PathBuf)>,
    pub preserve_checkpoints: bool,
    pub(crate) resume_step: u32,
    // Keep these outside the training future so panic unwinding cannot erase them.
    pub(crate) last_memory_sample: Option<String>,
    pub(crate) first_gpu_failure: Option<String>,
    pub started_at: Instant,
    pub last_progress_emit: Option<Instant>,
    pub last_perf_sample_at: Option<Instant>,
    pub last_perf_sample_iter: u32,
    pub preview: PreviewSlotState,
    pub control_notify: Arc<Notify>,
    pub done_notify: Arc<Notify>,
}

impl ActiveSession {
    pub fn new(req: &TrainRequest, device: Option<NativeDeviceInfo>) -> Self {
        let preview = PreviewSlotState::default();
        let snapshot = EngineStateSnapshot {
            session_id: req.session_id.clone(),
            event_seq: "1".to_string(),
            status: EngineStatus::Preparing,
            phase_label: "正在准备原生训练会话...".to_string(),
            message: "已接收原生训练请求，正在初始化计算环境".to_string(),
            error_stage: None,
            output_ply_path: None,
            metrics: EngineMetricSnapshot {
                total_iters: req.max_iterations,
                sh_degree: req.sh_degree,
                ..Default::default()
            },
            device,
            preview_enabled: preview.config.enabled,
            preview_max_points: preview.config.max_points,
            preview_max_hz: preview.config.max_hz,
            preview_max_bytes: preview.config.max_bytes,
            last_preview_seq: 0,
            telemetry: None,
        };
        Self {
            snapshot,
            event_seq: 1,
            pause_requested: false,
            cancel_requested: false,
            pre_pause_status: EngineStatus::Running,
            units_per_meter: 1.0,
            pending_checkpoint: None,
            last_checkpoint: None,
            preserve_checkpoints: req.preserve_checkpoints,
            resume_step: req.start_iter,
            last_memory_sample: None,
            first_gpu_failure: None,
            started_at: Instant::now(),
            last_progress_emit: None,
            last_perf_sample_at: None,
            last_perf_sample_iter: 0,
            preview,
            control_notify: Arc::new(Notify::new()),
            done_notify: Arc::new(Notify::new()),
        }
    }

    pub fn next_seq_string(&mut self) -> String {
        self.event_seq = self.event_seq.saturating_add(1);
        let s = self.event_seq.to_string();
        self.snapshot.event_seq = s.clone();
        s
    }

    pub fn sync_preview_fields_to_snapshot(&mut self) {
        self.snapshot.preview_enabled = self.preview.config.enabled;
        self.snapshot.preview_max_points = self.preview.config.max_points;
        self.snapshot.preview_max_hz = self.preview.config.max_hz;
        self.snapshot.preview_max_bytes = self.preview.config.max_bytes;
        self.snapshot.last_preview_seq = self.preview.snapshot_seq;
    }
}
