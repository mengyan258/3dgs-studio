use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brush_async::Actor;
use burn::tensor::StreamId;
use brush_process::message::{ProcessMessage, TrainMessage};
use brush_process::{DataSource, ProcessDevice, RunningProcess, burn_init_setup, create_process_with_device};
use tokio::sync::{Notify, mpsc};
use tokio_stream::StreamExt;

use crate::controller::{ControlAck, PreviewFetchResult, PreviewUpdateRequest, apply_preview_patch, ensure_matching_session};
use crate::events::{
    EngineError, EngineEvent, EngineStateSnapshot, EngineStatus, NativeDeviceInfo,
    SessionTelemetry, StageMemorySample,
};
use crate::export::{begin_export, export_splats_to_ply_atomic};
use crate::session::{ActiveSession, TrainRequest, build_train_stream_config};
use crate::snapshot::{PreviewConfig, PreviewSampleCache, sample_splats_for_preview};

/// Minimum interval between `Progress` events (~4 Hz).
const PROGRESS_EMIT_INTERVAL: Duration = Duration::from_millis(250);
/// Minimum interval for throughput/ETA calculation sampling.
const PERF_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Maximum wait during synchronous/bounded cancellation confirmation.
const CANCEL_WAIT_TIMEOUT: Duration = Duration::from_secs(15);

/// Probe native wgpu / Metal device availability and adapter metadata.
pub async fn probe_native_device() -> Result<NativeDeviceInfo, EngineError> {
    if cfg!(target_os = "macos") {
        return Ok(NativeDeviceInfo {
            backend: "metal".to_string(),
            device_debug: "CubeCL Metal".to_string(),
            adapter_name: Some("Apple Metal GPU".to_string()),
            adapter_backend: Some("Metal".to_string()),
            device_type: Some("IntegratedGpu".to_string()),
            driver_info: None,
        });
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })
        .await
        .map_err(|e| EngineError::DeviceUnavailable(format!("No native wgpu adapter found: {e}")))?;

    let info = adapter.get_info();
    Ok(NativeDeviceInfo {
        backend: "wgpu".to_string(),
        device_debug: format!("{:?} ({})", info.backend, info.name),
        adapter_name: Some(info.name),
        adapter_backend: Some(format!("{:?}", info.backend)),
        device_type: Some(format!("{:?}", info.device_type)),
        driver_info: if info.driver_info.is_empty() {
            None
        } else {
            Some(info.driver_info)
        },
    })
}

pub type EventSink = Arc<dyn Fn(EngineEvent) + Send + Sync>;

struct EngineInner {
    actor: Actor,
    // The device is process-wide, but failed runs must not reuse a dirty stream.
    stream: Mutex<StreamId>,
    active: Mutex<Option<ActiveSession>>,
    device: Mutex<Option<(ProcessDevice, NativeDeviceInfo)>>,
    sink: EventSink,
}

/// Embeddable single-session native Brush training engine.
///
/// All GPU training, stream polling, preview and export readbacks run on a
/// dedicated OS thread (`brush_async::Actor`) so CubeCL's per-thread compute stream identity
/// remains invariant across the whole run.
#[derive(Clone)]
pub struct BrushEngine {
    inner: Arc<EngineInner>,
}

impl BrushEngine {
    /// Construct a new engine with an event callback sink.
    pub fn new(sink: EventSink) -> Self {
        Self {
            inner: Arc::new(EngineInner {
                actor: Actor::new("brush-native-trainer"),
                stream: Mutex::new(StreamId::allocate()),
                active: Mutex::new(None),
                device: Mutex::new(None),
                sink,
            }),
        }
    }

    /// Construct an engine coupled to a `tokio::sync::mpsc::UnboundedReceiver` for convenience.
    pub fn with_channel() -> (Self, mpsc::UnboundedReceiver<EngineEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let engine = Self::new(Arc::new(move |ev| {
            let _ = tx.send(ev);
        }));
        (engine, rx)
    }

    /// Return cached native device info if initialized, otherwise probe it asynchronously.
    pub async fn device_info(&self) -> Result<NativeDeviceInfo, EngineError> {
        if let Some((_, info)) = self.inner.device.lock().unwrap().as_ref() {
            return Ok(info.clone());
        }
        probe_native_device().await
    }

    /// Query the latest authoritative session state, if any session has been created.
    pub fn get_state(&self, session_id: Option<&str>) -> Option<EngineStateSnapshot> {
        let guard = self.inner.active.lock().unwrap();
        let active = guard.as_ref()?;
        if let Some(expected) = session_id
            && active.snapshot.session_id != expected
        {
            return None;
        }
        Some(active.snapshot.clone())
    }

    /// Atomically reserve the single training slot and launch training on the dedicated actor thread.
    pub fn start(&self, req: TrainRequest) -> Result<EngineStateSnapshot, EngineError> {
        if req.session_id.trim().is_empty() {
            return Err(EngineError::ConfigRejected(
                "session_id cannot be empty".to_string(),
            ));
        }

        let cached_dev = self
            .inner
            .device
            .lock()
            .unwrap()
            .as_ref()
            .map(|(_, info)| info.clone());

        let initial_snapshot = {
            let mut guard = self.inner.active.lock().unwrap();
            if let Some(existing) = guard.as_ref()
                && existing.snapshot.status.occupies_slot()
            {
                return Err(EngineError::SessionBusy);
            }
            let session = ActiveSession::new(&req, cached_dev);
            let snap = session.snapshot.clone();
            *guard = Some(session);
            snap
        };

        (self.inner.sink)(EngineEvent::StateChanged {
            state: initial_snapshot.clone(),
        });

        let inner = self.inner.clone();
        self.inner
            .actor
            .run(move || async move {
                let sid = req.session_id.clone();
                supervise_session(&inner, &sid, run_session_on_actor(inner.clone(), req)).await;
            })
            .detach();

        Ok(initial_snapshot)
    }

    /// Request pause for `session_id`; training stops at the next safe stream boundary.
    pub fn pause(&self, session_id: &str) -> Result<ControlAck, EngineError> {
        let (ack, event_snap) = {
            let mut guard = self.inner.active.lock().unwrap();
            let active_sid = guard.as_ref().map(|s| s.snapshot.session_id.as_str());
            ensure_matching_session(active_sid, session_id)?;
            let active = guard.as_mut().unwrap();

            match active.snapshot.status {
                EngineStatus::Running | EngineStatus::Loading => {
                    active.pre_pause_status = active.snapshot.status;
                    active.pause_requested = true;
                    active.snapshot.status = EngineStatus::Pausing;
                    active.snapshot.phase_label = "正在暂停训练...".to_string();
                    active.snapshot.message = "已收到暂停请求，等待当前步骤安全边界".to_string();
                    active.next_seq_string();
                    let snap = active.snapshot.clone();
                    (
                        ControlAck {
                            accepted: true,
                            session_id: session_id.to_string(),
                            status: snap.status,
                            message: snap.message.clone(),
                            state: snap.clone(),
                        },
                        Some(snap),
                    )
                }
                EngineStatus::Pausing | EngineStatus::Paused => {
                    let snap = active.snapshot.clone();
                    (
                        ControlAck {
                            accepted: true,
                            session_id: session_id.to_string(),
                            status: snap.status,
                            message: snap.message.clone(),
                            state: snap.clone(),
                        },
                        None,
                    )
                }
                other => {
                    return Err(EngineError::InvalidState {
                        current: other,
                        action: "pause",
                    });
                }
            }
        };

        if let Some(state) = event_snap {
            (self.inner.sink)(EngineEvent::StateChanged { state });
        }
        Ok(ack)
    }

    /// Resume a paused or pausing training session while preserving in-memory optimizer state.
    pub fn resume(&self, session_id: &str) -> Result<ControlAck, EngineError> {
        let (ack, event_snap, notify) = {
            let mut guard = self.inner.active.lock().unwrap();
            let active_sid = guard.as_ref().map(|s| s.snapshot.session_id.as_str());
            ensure_matching_session(active_sid, session_id)?;
            let active = guard.as_mut().unwrap();

            match active.snapshot.status {
                EngineStatus::Pausing | EngineStatus::Paused => {
                    active.pause_requested = false;
                    let target_status = if matches!(active.pre_pause_status, EngineStatus::Loading) {
                        EngineStatus::Loading
                    } else {
                        EngineStatus::Running
                    };
                    active.snapshot.status = target_status;
                    active.snapshot.phase_label = if matches!(target_status, EngineStatus::Loading) {
                        "继续加载数据集...".to_string()
                    } else {
                        "正在训练 (原生 GPU)".to_string()
                    };
                    active.snapshot.message = "已恢复原生训练".to_string();
                    active.next_seq_string();
                    let snap = active.snapshot.clone();
                    let notify = active.control_notify.clone();
                    (
                        ControlAck {
                            accepted: true,
                            session_id: session_id.to_string(),
                            status: snap.status,
                            message: snap.message.clone(),
                            state: snap.clone(),
                        },
                        Some(snap),
                        Some(notify),
                    )
                }
                EngineStatus::Running => {
                    let snap = active.snapshot.clone();
                    (
                        ControlAck {
                            accepted: true,
                            session_id: session_id.to_string(),
                            status: snap.status,
                            message: snap.message.clone(),
                            state: snap.clone(),
                        },
                        None,
                        None,
                    )
                }
                other => {
                    return Err(EngineError::InvalidState {
                        current: other,
                        action: "resume",
                    });
                }
            }
        };

        if let Some(n) = notify {
            // Store a permit if resume arrives between the pause check and the await.
            n.notify_one();
        }
        if let Some(state) = event_snap {
            (self.inner.sink)(EngineEvent::StateChanged { state });
        }
        Ok(ack)
    }

    /// Cancel `session_id` and await actor cleanup confirmation before releasing the slot.
    pub async fn cancel(&self, session_id: &str, reason: &str) -> Result<ControlAck, EngineError> {
        let (done_notify, initial_ack, event_snap, control_notify) = {
            let mut guard = self.inner.active.lock().unwrap();
            let active_sid = guard.as_ref().map(|s| s.snapshot.session_id.as_str());
            ensure_matching_session(active_sid, session_id)?;
            let active = guard.as_mut().unwrap();

            if active.snapshot.status.is_terminal() {
                let snap = active.snapshot.clone();
                return Ok(ControlAck {
                    accepted: true,
                    session_id: session_id.to_string(),
                    status: snap.status,
                    message: snap.message.clone(),
                    state: snap,
                });
            }

            if matches!(active.snapshot.status, EngineStatus::Exporting) {
                // Exporting is already finalizing the PLY; wait for completion/termination instead
                // of interrupting mid-write.
                let done = active.done_notify.clone();
                let snap = active.snapshot.clone();
                (done, Some(snap), None, None)
            } else {
                active.cancel_requested = true;
                active.pause_requested = false;
                active.preview.config.enabled = false;
                active.preview.latest_frame = None;
                active.sync_preview_fields_to_snapshot();

                let emit_change = !matches!(active.snapshot.status, EngineStatus::Cancelling);
                active.snapshot.status = EngineStatus::Cancelling;
                active.snapshot.phase_label = "正在保存训练进度...".to_string();
                active.snapshot.message = reason.to_string();
                let ev = if emit_change {
                    active.next_seq_string();
                    Some(active.snapshot.clone())
                } else {
                    None
                };
                let ack_snap = active.snapshot.clone();
                (
                    active.done_notify.clone(),
                    Some(ack_snap),
                    ev,
                    Some(active.control_notify.clone()),
                )
            }
        };

        if let Some(ctrl) = control_notify {
            ctrl.notify_one();
        }
        if let Some(state) = event_snap {
            (self.inner.sink)(EngineEvent::StateChanged { state });
        }

        // Wait until the actor thread confirms teardown (or timeout fallback).
        let finished = done_notify.notified();
        let already_terminal = self
            .get_state(Some(session_id))
            .is_some_and(|s| s.status.is_terminal());
        if !already_terminal {
            let _ = tokio::time::timeout(CANCEL_WAIT_TIMEOUT, finished).await;
        }

        if let Some(final_snap) = self.get_state(Some(session_id)) {
            return Ok(ControlAck {
                accepted: true,
                session_id: session_id.to_string(),
                status: final_snap.status,
                message: final_snap.message.clone(),
                state: final_snap,
            });
        }

        let fallback = initial_ack.expect("initial_ack present");
        Ok(ControlAck {
            accepted: true,
            session_id: session_id.to_string(),
            status: fallback.status,
            message: fallback.message.clone(),
            state: fallback,
        })
    }

    /// Update live preview configuration and budget for `session_id`.
    pub fn set_preview_config(&self, req: &PreviewUpdateRequest) -> Result<PreviewConfig, EngineError> {
        let (cfg, state_snap) = {
            let mut guard = self.inner.active.lock().unwrap();
            let active_sid = guard.as_ref().map(|s| s.snapshot.session_id.as_str());
            ensure_matching_session(active_sid, &req.session_id)?;
            let active = guard.as_mut().unwrap();

            if active.snapshot.status.is_terminal() || active.cancel_requested {
                return Ok(active.preview.config.clone());
            }
            apply_preview_patch(&mut active.preview.config, req);
            if !active.preview.config.enabled {
                active.preview.latest_frame = None;
            } else if active.snapshot.status == EngineStatus::Paused {
                active.control_notify.notify_one();
            }
            active.sync_preview_fields_to_snapshot();
            active.next_seq_string();
            (active.preview.config.clone(), active.snapshot.clone())
        };
        (self.inner.sink)(EngineEvent::StateChanged { state: state_snap });
        Ok(cfg)
    }

    /// Fetch the latest encoded preview frame if its `snapshot_seq` is newer than `last_seen_seq`.
    /// Never blocks on or triggers an inline GPU readback.
    pub fn get_preview_frame(
        &self,
        session_id: &str,
        last_seen_seq: u64,
    ) -> Result<PreviewFetchResult, EngineError> {
        let mut guard = self.inner.active.lock().unwrap();
        let active_sid = guard.as_ref().map(|s| s.snapshot.session_id.as_str());
        ensure_matching_session(active_sid, session_id)?;
        let active = guard.as_mut().unwrap();

        let Some(frame) = active.preview.latest_frame.as_ref() else {
            return Ok(PreviewFetchResult::NoNewFrame);
        };
        if frame.snapshot_seq <= last_seen_seq {
            return Ok(PreviewFetchResult::NoNewFrame);
        }
        active.preview.last_served_seq = active
            .preview
            .last_served_seq
            .max(frame.snapshot_seq);
        Ok(PreviewFetchResult::Frame(frame.clone()))
    }
}

// A detached actor job otherwise discards its JoinError, leaving the UI permanently
// "running" (and cancellation permanently "cancelling") after a training panic.
async fn supervise_session(
    inner: &Arc<EngineInner>,
    sid: &str,
    session: impl std::future::Future<Output = ()> + 'static,
) {
    let stream = *inner.stream.lock().unwrap();
    // A scoped stream override is thread-local. Restore it around every poll
    // rather than holding it across an await on the shared local executor.
    let mut session = Box::pin(session);
    let pinned = std::future::poll_fn(move |cx| stream.executes(|| session.as_mut().poll(cx)));
    if let Err(error) = tokio::task::spawn_local(pinned).await {
        let message = if error.is_panic() {
            let payload = error.into_panic();
            payload.downcast_ref::<String>().cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "训练任务发生未知异常".into())
        } else {
            error.to_string()
        };
        // A worker may still be encoding the last good model. Do not touch failed GPU tensors.
        finish_checkpoint(inner, sid, true).await;
        stream.executes(|| {
            finish_with_error(inner, sid, "training_panic", format!("原生训练任务异常退出: {message}"));
        });
    }
}

async fn ensure_actor_device(
    inner: &Arc<EngineInner>,
) -> Result<(ProcessDevice, NativeDeviceInfo), EngineError> {
    if let Some(pair) = inner.device.lock().unwrap().as_ref() {
        return Ok(pair.clone());
    }

    let info = probe_native_device().await?;
    // CubeCL registers its default GPU service once per process, across engine instances.
    static DEVICE: tokio::sync::OnceCell<ProcessDevice> = tokio::sync::OnceCell::const_new();
    let device = DEVICE.get_or_init(burn_init_setup).await.clone();
    let mut guard = inner.device.lock().unwrap();
    let pair = (device, info);
    *guard = Some(pair.clone());
    Ok(pair)
}

// Offset from the default 200-step refinement and 1000-step evaluation.
fn checkpoint_due(step: u32, total: u32) -> bool {
    step < total && step % 1000 == 100
}

fn checkpoint_due_with_interval(step: u32, total: u32, interval: Option<u32>) -> bool {
    match interval {
        Some(every) if every > 0 => step > 0 && step < total && step % every == 0,
        _ => checkpoint_due(step, total),
    }
}

async fn finish_checkpoint(inner: &Arc<EngineInner>, sid: &str, wait: bool) {
    let (step, path, job) = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut().filter(|a| a.snapshot.session_id == sid) else {
            return;
        };
        let Some((_, _, job)) = &active.pending_checkpoint else { return };
        if !wait && !job.is_finished() {
            return;
        }
        active.pending_checkpoint.take().unwrap()
    };
    let result = job.await.unwrap_or_else(|err| Err(EngineError::ExportFailed(err.to_string())));
    match result {
        Ok(meta) => {
            let (previous, preserve, event_seq) = {
                let mut guard = inner.active.lock().unwrap();
                let Some(active) = guard.as_mut().filter(|a| a.snapshot.session_id == sid) else {
                    return;
                };
                let preserve = active.preserve_checkpoints;
                let prev = active.last_checkpoint.replace((step, path.clone()));
                let seq = active.next_seq_string();
                (prev, preserve, seq)
            };
            (inner.sink)(EngineEvent::CheckpointSaved {
                session_id: sid.to_string(),
                event_seq,
                step,
                path: path.to_string_lossy().to_string(),
                file_size_bytes: meta.file_size_bytes,
                num_splats: meta.num_splats,
                sh_degree: meta.sh_degree,
            });
            // Only retire this session's previous autosave automatically when host did not opt into preserving checkpoints.
            if !preserve
                && let Some((_, previous)) = previous
                && let Err(err) = tokio::fs::remove_file(previous).await
            {
                emit_log(inner, sid, "stderr", &format!("清理旧自动保存失败: {err}"));
            }
            emit_log(inner, sid, "system", &format!("[Studio] 已自动保存第 {step} 步，可从此处继续训练"));
        }
        Err(err) => emit_log(inner, sid, "stderr", &format!("第 {step} 步自动保存失败: {err}")),
    }
}

async fn run_session_on_actor(inner: Arc<EngineInner>, req: TrainRequest) {
    let sid = req.session_id.clone();

    let (device, device_info) = match ensure_actor_device(&inner).await {
        Ok(pair) => pair,
        Err(err) => {
            finish_with_error(&inner, &sid, "device_init", err.to_string());
            return;
        }
    };

    if is_cancel_requested(&inner, &sid) {
        finish_cancelled(&inner, &sid, "取消生效：设备初始化前终止");
        return;
    }

    // Capture CubeCL baseline memory and initialize session telemetry.
    let session_start = Instant::now();
    let mut telemetry = TelemetryTracker::new(req.sample_memory_every);
    telemetry.record_baseline(&device);

    // Enter Loading state with device metadata attached.
    {
        let mut guard = inner.active.lock().unwrap();
        if let Some(active) = guard.as_mut()
            && active.snapshot.session_id == sid
        {
            active.snapshot.device = Some(device_info.clone());
            active.snapshot.status = EngineStatus::Loading;
            active.snapshot.phase_label = "正在加载数据集与点云...".to_string();
            active.snapshot.message = format!("使用设备 {} 启动训练", device_info.device_debug);
            active.next_seq_string();
            let snap = active.snapshot.clone();
            drop(guard);
            (inner.sink)(EngineEvent::StateChanged { state: snap });
        }
    }

    let inner_cfg = inner.clone();
    let req_cfg = req.clone();
    let dev_cfg = device_info.clone();
    let config_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let config_error_cb = config_error.clone();

    let mut process = create_process_with_device(
        DataSource::Path(req.dataset_dir.to_string_lossy().into_owned()),
        device.clone(),
        move |initial| async move {
            if is_cancel_requested(&inner_cfg, &req_cfg.session_id) {
                return None;
            }
            let init_json = serde_json::to_value(&initial).unwrap_or(serde_json::Value::Null);
            match build_train_stream_config(&initial, &req_cfg) {
                Ok(resolved) => {
                    let res_json =
                        serde_json::to_value(&resolved).unwrap_or(serde_json::Value::Null);
                    let total_iters = resolved.train_config.total_iters();
                    let units_per_meter = resolved.load_config.units_per_meter;
                    let sh_degree = resolved.model_config.sh_degree;

                    let seq = {
                        let mut guard = inner_cfg.active.lock().unwrap();
                        if let Some(active) = guard.as_mut()
                            && active.snapshot.session_id == req_cfg.session_id
                        {
                            active.units_per_meter = units_per_meter;
                            active.snapshot.metrics.total_iters = total_iters;
                            active.snapshot.metrics.iter = resolved.process_config.start_iter;
                            active.snapshot.metrics.percent = f64::from(resolved.process_config.start_iter)
                                / f64::from(total_iters.max(1)) * 100.0;
                            active.snapshot.metrics.sh_degree = sh_degree;
                            Some(active.next_seq_string())
                        } else {
                            None
                        }
                    };
                    if let Some(event_seq) = seq {
                        (inner_cfg.sink)(EngineEvent::ConfigResolved {
                            session_id: req_cfg.session_id.clone(),
                            event_seq,
                            initial_config: init_json,
                            resolved_config: res_json,
                            device: dev_cfg,
                        });
                    }
                    Some(resolved)
                }
                Err(err) => {
                    *config_error_cb.lock().unwrap() = Some(err.to_string());
                    None
                }
            }
        },
    );

    process.splat_view.enable_step_updates();
    let mut preview_cache = PreviewSampleCache::default();
    let mut done_training = false;
    let mut stream_err: Option<String> = None;
    let mut cancelled = false;
    let mut checkpoint_total = None;

    loop {
        if is_cancel_requested(&inner, &sid) {
            cancelled = true;
            break;
        }

        if is_pause_requested(&inner, &sid) {
            let Some(notify) = enter_paused_state(&inner, &sid) else { continue };
            // Generate one fresh snapshot at pause boundary if preview is enabled.
            update_preview_if_due(&inner, &sid, &process, &mut preview_cache, true).await;
            loop {
                if is_cancel_requested(&inner, &sid) {
                    cancelled = true;
                    break;
                }
                if !is_pause_requested(&inner, &sid) {
                    break;
                }
                notify.notified().await;
                if is_pause_requested(&inner, &sid) {
                    update_preview_if_due(&inner, &sid, &process, &mut preview_cache, true).await;
                }
            }
            if cancelled {
                break;
            }
        }

        let Some(item) = process.stream.next().await else {
            break;
        };

        if is_cancel_requested(&inner, &sid) {
            cancelled = true;
            break;
        }

        match item {
            Ok(msg) => {
                let eval_progress = matches!(
                    &msg, ProcessMessage::TrainMessage(TrainMessage::EvalProgress { .. })
                );
                if let ProcessMessage::TrainMessage(TrainMessage::TrainConfig { config }) = &msg {
                    checkpoint_total = (config.train_config.lod_levels == 0)
                        .then_some(config.train_config.total_train_iters);
                }
                let save_step = match &msg {
                    ProcessMessage::TrainMessage(TrainMessage::TrainStep { iter, .. })
                        if checkpoint_total.is_some_and(|total| {
                            checkpoint_due_with_interval(*iter, total, req.checkpoint_interval)
                        }) =>
                    {
                        Some(*iter)
                    }
                    _ => None,
                };
                let is_done = handle_process_message_with_telemetry(
                    &inner,
                    &sid,
                    msg,
                    &device,
                    &mut telemetry,
                    session_start,
                );
                if is_done {
                    done_training = true;
                    break;
                }
                finish_checkpoint(&inner, &sid, false).await;
                // Evaluation views all share one completed model. Don't read it
                // back for preview on every view while reporting progress.
                if eval_progress {
                    continue;
                }
                if let Some(step) = save_step
                    && step == process.splat_view.completed_step()
                    && let Some(splats) = process.splat_view.latest()
                {
                    let (units, up_axis) = {
                        let guard = inner.active.lock().unwrap();
                        let active = guard.as_ref().unwrap();
                        if active.pending_checkpoint.is_some() { continue; }
                        (active.units_per_meter, active.snapshot.metrics.up_axis)
                    };
                    let path = req.checkpoint_dir.join(format!("export_{step}.ply"));
                    match begin_export(splats, up_axis, units, &path).await {
                        Ok(job) => {
                            inner.active.lock().unwrap().as_mut().unwrap().pending_checkpoint =
                                Some((step, path, job));
                        }
                        Err(err) => {
                            record_gpu_failure(&inner, &sid, "checkpoint", &err.to_string());
                            emit_log(&inner, &sid, "stderr", &format!("第 {step} 步自动保存失败: {err}"));
                        }
                    }
                } else {
                    update_preview_if_due(&inner, &sid, &process, &mut preview_cache, false).await;
                }
            }
            Err(err) => {
                stream_err = Some(format!("{err:#}"));
                break;
            }
        }
    }

    finish_checkpoint(&inner, &sid, true).await;
    if let Some(cfg_err) = config_error.lock().unwrap().take() {
        drop(process);
        preview_cache.clear();
        device.memory_cleanup();
        finish_with_error(&inner, &sid, "config", cfg_err);
        return;
    }

    if cancelled || is_cancel_requested(&inner, &sid) {
        let step = process.splat_view.completed_step();
        let model = process.splat_view.latest();
        drop(process);
        preview_cache.clear();
        device.memory_cleanup();
        let saved = if step > req.start_iter {
            let (units, up_axis) = {
                let guard = inner.active.lock().unwrap();
                let active = guard.as_ref().unwrap();
                (active.units_per_meter, active.snapshot.metrics.up_axis)
            };
            match model {
                Some(splats) => {
                    let file = req.checkpoint_dir.join(format!("export_{step}.ply"));
                    export_splats_to_ply_atomic(splats, up_axis, units, &file)
                        .await
                        .map(|meta| Some((file, meta)))
                }
                None => Err(EngineError::ExportFailed("当前训练模型不可用".into())),
            }
        } else {
            Ok(None)
        };
        device.memory_cleanup();
        match saved {
            Ok(Some((saved, meta))) => {
                if req.preserve_checkpoints {
                    if let Some(event_seq) = next_seq(&inner, &sid) {
                        (inner.sink)(EngineEvent::CheckpointSaved {
                            session_id: sid.clone(),
                            event_seq,
                            step,
                            path: saved.to_string_lossy().to_string(),
                            file_size_bytes: meta.file_size_bytes,
                            num_splats: meta.num_splats,
                            sh_degree: meta.sh_degree,
                        });
                    }
                } else if let Ok(entries) = std::fs::read_dir(&req.checkpoint_dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        let is_checkpoint = entry.file_name().to_str().is_some_and(|name| {
                            name.strip_prefix("export_")
                                .and_then(|name| name.strip_suffix(".ply"))
                                .is_some_and(|step| step.parse::<u32>().is_ok())
                        });
                        if path != saved && is_checkpoint {
                            if let Err(error) = std::fs::remove_file(&path) {
                                log::warn!("Could not remove old checkpoint {}: {error}", path.display());
                            }
                        }
                    }
                }
                if let Some(active) = inner.active.lock().unwrap().as_mut() {
                    active.snapshot.metrics.iter = step;
                    active.snapshot.metrics.splat_count = meta.num_splats;
                    active.snapshot.metrics.sh_degree = meta.sh_degree;
                    active.snapshot.metrics.percent =
                        f64::from(step) / f64::from(active.snapshot.metrics.total_iters.max(1)) * 100.0;
                }
                finish_cancelled(&inner, &sid, &format!("已保存第 {step} 步，训练已停止"));
            }
            Ok(None) => finish_cancelled(&inner, &sid, "训练已停止"),
            Err(error) => finish_with_error(&inner, &sid, "export", error.to_string()),
        }
        return;
    }

    if let Some(err_msg) = stream_err {
        drop(process);
        preview_cache.clear();
        finish_with_error(&inner, &sid, "train", err_msg);
        return;
    }

    if !done_training {
        // Config callback returned None due to cancellation or stream ended unexpectedly.
        drop(process);
        preview_cache.clear();
        device.memory_cleanup();
        finish_with_error(
            &inner,
            &sid,
            "train",
            "Training stream ended before DoneTraining".to_string(),
        );
        return;
    }

    // Obtain final splats BEFORE dropping the process, then drop stream state to free memory.
    let final_splats = process.splat_view.latest();
    drop(process);
    preview_cache.clear();

    let Some(splats) = final_splats else {
        device.memory_cleanup();
        finish_with_error(
            &inner,
            &sid,
            "export",
            "Training finished without any splats in slot".to_string(),
        );
        return;
    };

    // Optional standalone evaluation pass (used by LS trials with eval_split_every = None).
    if let Some(eval_dir) = req.eval_dataset_dir.as_ref() {
        emit_log(
            &inner,
            &sid,
            "system",
            &format!("[brush-native] 正在使用独立验证集评估 ({})", eval_dir.display()),
        );
        let eval_start = Instant::now();
        match evaluate_standalone_dataset(&device, splats.clone(), eval_dir, req.max_resolution).await {
            Ok(Some((views_count, avg_psnr, avg_ssim))) => {
                let eval_ms = eval_start.elapsed().as_millis() as u64;
                telemetry.record_eval(eval_ms, views_count, avg_psnr, avg_ssim, splats.num_splats(), &device, session_start);
                let seq = {
                    let mut guard = inner.active.lock().unwrap();
                    if let Some(active) = guard.as_mut().filter(|a| a.snapshot.session_id == sid) {
                        active.snapshot.metrics.last_psnr = Some(avg_psnr);
                        active.snapshot.metrics.last_ssim = Some(avg_ssim);
                        Some(active.next_seq_string())
                    } else {
                        None
                    }
                };
                if let Some(event_seq) = seq {
                    let iter_now = inner.get_iter(&sid);
                    (inner.sink)(EngineEvent::Eval {
                        session_id: sid.clone(),
                        event_seq,
                        iter: iter_now,
                        avg_psnr,
                        avg_ssim,
                    });
                    emit_log(
                        &inner,
                        &sid,
                        "stdout",
                        &format!("[brush-native Standalone Eval] {views_count} views, PSNR={avg_psnr:.2} dB, SSIM={avg_ssim:.3}, {eval_ms} ms"),
                    );
                }
            }
            Ok(None) => {
                let eval_ms = eval_start.elapsed().as_millis() as u64;
                telemetry.eval_ms = eval_ms;
            }
            Err(err) => {
                emit_log(
                    &inner,
                    &sid,
                    "stderr",
                    &format!("[brush-native] 独立验证集评估失败: {err}"),
                );
            }
        }
    }

    let (units_per_meter, up_axis) = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut() else {
            device.memory_cleanup();
            return;
        };
        if active.snapshot.session_id != sid {
            device.memory_cleanup();
            return;
        }
        active.preview.config.enabled = false;
        active.preview.latest_frame = None;
        active.sync_preview_fields_to_snapshot();
        active.snapshot.status = EngineStatus::Exporting;
        active.snapshot.phase_label = "正在导出并校验 PLY 模型...".to_string();
        active.snapshot.message = "训练迭代已完成，正在后台导出 PLY".to_string();
        active.next_seq_string();
        let snap = active.snapshot.clone();
        let upm = active.units_per_meter;
        let up = active.snapshot.metrics.up_axis;
        drop(guard);
        (inner.sink)(EngineEvent::StateChanged { state: snap });
        (upm, up)
    };

    match export_splats_to_ply_atomic(splats, up_axis, units_per_meter, &req.output_ply_path).await {
        Ok(meta) => {
            telemetry.record_export(
                meta.gpu_readback_ms,
                meta.cpu_encode_write_ms,
                meta.num_splats,
                &device,
                session_start,
            );
            let cleanup_start = Instant::now();
            device.memory_cleanup();
            let cleanup_ms = cleanup_start.elapsed().as_millis() as u64;
            telemetry.record_cleanup(cleanup_ms, meta.num_splats, &device, session_start);
            let built_telemetry = telemetry.finalize();
            let done_notify = {
                let mut guard = inner.active.lock().unwrap();
                let Some(active) = guard.as_mut() else {
                    return;
                };
                if active.snapshot.session_id != sid {
                    return;
                }
                active.snapshot.status = EngineStatus::Completed;
                active.snapshot.phase_label = "训练完成".to_string();
                active.snapshot.message = format!(
                    "原生训练完成，已导出 {} 个高斯点 ({:.2} MB)",
                    meta.num_splats,
                    meta.file_size_bytes as f64 / (1024.0 * 1024.0)
                );
                active.snapshot.output_ply_path =
                    Some(req.output_ply_path.to_string_lossy().to_string());
                active.snapshot.metrics.splat_count = meta.num_splats;
                active.snapshot.metrics.sh_degree = meta.sh_degree;
                active.snapshot.metrics.percent = 100.0;
                active.snapshot.metrics.elapsed_ms = active.started_at.elapsed().as_millis() as u64;
                active.snapshot.telemetry = Some(built_telemetry);
                active.next_seq_string();
                let snap = active.snapshot.clone();
                let dn = active.done_notify.clone();
                drop(guard);
                (inner.sink)(EngineEvent::StateChanged { state: snap });
                dn
            };
            done_notify.notify_waiters();
        }
        Err(err) => {
            device.memory_cleanup();
            finish_with_error(&inner, &sid, "export", err.to_string());
        }
    }
}

impl EngineInner {
    fn get_iter(&self, sid: &str) -> u32 {
        let guard = self.active.lock().unwrap();
        guard
            .as_ref()
            .filter(|a| a.snapshot.session_id == sid)
            .map_or(0, |a| a.snapshot.metrics.iter)
    }
}

struct TelemetryTracker {
    sample_memory_every: Option<u32>,
    cold_start_ms: u64,
    prev_total_train_elapsed_ms: f64,
    normal_step_durations_ms: Vec<f64>,
    last_refine_iter: Option<u32>,
    refine_rounds: u32,
    refine_total_ms: u64,
    initial_splat_count: u32,
    current_splat_count: u32,
    peak_splat_count: u32,
    eval_ms: u64,
    eval_views_evaluated: u32,
    eval_psnr: Option<f32>,
    eval_ssim: Option<f32>,
    gpu_readback_ms: u64,
    cpu_encode_write_ms: u64,
    cleanup_ms: u64,
    longest_stall_ms: Option<f64>,
    longest_stall_stage: Option<String>,
    cubecl_baseline_in_use_bytes: Option<u64>,
    cubecl_baseline_reserved_bytes: Option<u64>,
    cubecl_peak_in_use_bytes: Option<u64>,
    cubecl_peak_reserved_bytes: Option<u64>,
    cubecl_peak_stage: Option<String>,
    cubecl_post_cleanup_in_use_bytes: Option<u64>,
    cubecl_post_cleanup_reserved_bytes: Option<u64>,
    stage_samples: Vec<StageMemorySample>,
}

impl TelemetryTracker {
    fn new(sample_memory_every: Option<u32>) -> Self {
        Self {
            sample_memory_every,
            cold_start_ms: 0,
            prev_total_train_elapsed_ms: 0.0,
            normal_step_durations_ms: Vec::new(),
            last_refine_iter: None,
            refine_rounds: 0,
            refine_total_ms: 0,
            initial_splat_count: 0,
            current_splat_count: 0,
            peak_splat_count: 0,
            eval_ms: 0,
            eval_views_evaluated: 0,
            eval_psnr: None,
            eval_ssim: None,
            gpu_readback_ms: 0,
            cpu_encode_write_ms: 0,
            cleanup_ms: 0,
            longest_stall_ms: None,
            longest_stall_stage: None,
            cubecl_baseline_in_use_bytes: None,
            cubecl_baseline_reserved_bytes: None,
            cubecl_peak_in_use_bytes: None,
            cubecl_peak_reserved_bytes: None,
            cubecl_peak_stage: None,
            cubecl_post_cleanup_in_use_bytes: None,
            cubecl_post_cleanup_reserved_bytes: None,
            stage_samples: Vec::new(),
        }
    }

    fn query_cubecl_memory(device: &ProcessDevice) -> Option<(u64, u64)> {
        device
            .measure_memory()
            .map(|r| (r.usage.bytes_in_use as u64, r.usage.bytes_reserved as u64))
    }

    fn record_stall(&mut self, stage: &str, duration_ms: f64) {
        if self.longest_stall_ms.is_none_or(|cur| duration_ms > cur) {
            self.longest_stall_ms = Some(duration_ms);
            self.longest_stall_stage = Some(stage.to_string());
        }
    }

    fn push_memory_sample(
        &mut self,
        stage: &str,
        elapsed_ms: u64,
        splat_count: u32,
        device: &ProcessDevice,
    ) {
        let mem = Self::query_cubecl_memory(device);
        if let Some((in_use, reserved)) = mem {
            if self.cubecl_peak_reserved_bytes.is_none_or(|p| reserved > p) {
                self.cubecl_peak_reserved_bytes = Some(reserved);
                self.cubecl_peak_stage = Some(stage.to_string());
            }
            if self.cubecl_peak_in_use_bytes.is_none_or(|p| in_use > p) {
                self.cubecl_peak_in_use_bytes = Some(in_use);
            }
        }
        self.stage_samples.push(StageMemorySample {
            stage: stage.to_string(),
            elapsed_ms,
            splat_count,
            cubecl_in_use_bytes: mem.map(|m| m.0),
            cubecl_reserved_bytes: mem.map(|m| m.1),
        });
    }

    fn record_baseline(&mut self, device: &ProcessDevice) {
        if let Some((in_use, reserved)) = Self::query_cubecl_memory(device) {
            self.cubecl_baseline_in_use_bytes = Some(in_use);
            self.cubecl_baseline_reserved_bytes = Some(reserved);
        }
    }

    fn record_cold_start(&mut self, elapsed_ms: u64, splat_count: u32, device: &ProcessDevice) {
        self.cold_start_ms = elapsed_ms;
        self.initial_splat_count = splat_count;
        self.current_splat_count = splat_count;
        self.peak_splat_count = self.peak_splat_count.max(splat_count);
        self.record_stall("cold_start", elapsed_ms as f64);
        if self.sample_memory_every.is_some() {
            self.push_memory_sample("cold_start", elapsed_ms, splat_count, device);
        }
    }

    fn record_eval(
        &mut self,
        eval_ms: u64,
        views: u32,
        psnr: f32,
        ssim: f32,
        splat_count: u32,
        device: &ProcessDevice,
        session_start: Instant,
    ) {
        self.eval_ms = self.eval_ms.saturating_add(eval_ms);
        self.eval_views_evaluated = views;
        self.eval_psnr = Some(psnr);
        self.eval_ssim = Some(ssim);
        self.record_stall("eval", eval_ms as f64);
        if self.sample_memory_every.is_some() {
            self.push_memory_sample(
                "eval",
                session_start.elapsed().as_millis() as u64,
                splat_count,
                device,
            );
        }
    }

    fn record_export(
        &mut self,
        gpu_readback_ms: u64,
        cpu_encode_write_ms: u64,
        splat_count: u32,
        device: &ProcessDevice,
        session_start: Instant,
    ) {
        self.gpu_readback_ms = gpu_readback_ms;
        self.cpu_encode_write_ms = cpu_encode_write_ms;
        self.record_stall("gpu_readback", gpu_readback_ms as f64);
        self.record_stall("cpu_encode_write", cpu_encode_write_ms as f64);
        if self.sample_memory_every.is_some() {
            self.push_memory_sample(
                "export",
                session_start.elapsed().as_millis() as u64,
                splat_count,
                device,
            );
        }
    }

    fn record_cleanup(
        &mut self,
        cleanup_ms: u64,
        splat_count: u32,
        device: &ProcessDevice,
        session_start: Instant,
    ) {
        self.cleanup_ms = cleanup_ms;
        if let Some((in_use, reserved)) = Self::query_cubecl_memory(device) {
            self.cubecl_post_cleanup_in_use_bytes = Some(in_use);
            self.cubecl_post_cleanup_reserved_bytes = Some(reserved);
            if self.sample_memory_every.is_some() {
                self.stage_samples.push(StageMemorySample {
                    stage: "cleanup".to_string(),
                    elapsed_ms: session_start.elapsed().as_millis() as u64,
                    splat_count,
                    cubecl_in_use_bytes: Some(in_use),
                    cubecl_reserved_bytes: Some(reserved),
                });
            }
        }
    }

    fn finalize(mut self) -> SessionTelemetry {
        self.normal_step_durations_ms.sort_by(f64::total_cmp);
        let normal_step_count = self.normal_step_durations_ms.len() as u64;
        let percentile = |vals: &[f64], q: f64| -> Option<f64> {
            if vals.is_empty() {
                return None;
            }
            let idx = (((vals.len() - 1) as f64) * q).round() as usize;
            Some(vals[idx.min(vals.len() - 1)])
        };
        SessionTelemetry {
            cold_start_ms: self.cold_start_ms,
            normal_step_count,
            normal_step_p50_ms: percentile(&self.normal_step_durations_ms, 0.50),
            normal_step_p95_ms: percentile(&self.normal_step_durations_ms, 0.95),
            longest_stall_ms: self.longest_stall_ms,
            longest_stall_stage: self.longest_stall_stage,
            refine_rounds: self.refine_rounds,
            refine_total_ms: self.refine_total_ms,
            initial_splat_count: self.initial_splat_count,
            peak_splat_count: self.peak_splat_count,
            eval_ms: self.eval_ms,
            eval_views_evaluated: self.eval_views_evaluated,
            eval_psnr: self.eval_psnr,
            eval_ssim: self.eval_ssim,
            gpu_readback_ms: self.gpu_readback_ms,
            cpu_encode_write_ms: self.cpu_encode_write_ms,
            cleanup_ms: self.cleanup_ms,
            cubecl_baseline_in_use_bytes: self.cubecl_baseline_in_use_bytes,
            cubecl_baseline_reserved_bytes: self.cubecl_baseline_reserved_bytes,
            cubecl_peak_in_use_bytes: self.cubecl_peak_in_use_bytes,
            cubecl_peak_reserved_bytes: self.cubecl_peak_reserved_bytes,
            cubecl_peak_stage: self.cubecl_peak_stage,
            cubecl_post_cleanup_in_use_bytes: self.cubecl_post_cleanup_in_use_bytes,
            cubecl_post_cleanup_reserved_bytes: self.cubecl_post_cleanup_reserved_bytes,
            stage_samples: self.stage_samples,
        }
    }
}

async fn evaluate_standalone_dataset(
    device: &ProcessDevice,
    splats: brush_render::gaussian_splats::Splats,
    eval_dir: &std::path::Path,
    max_resolution: u32,
) -> Result<Option<(u32, f32, f32)>, String> {
    let vfs = DataSource::Path(eval_dir.to_string_lossy().into_owned())
        .into_vfs()
        .await
        .map_err(|e| format!("打开验证集 VFS 失败: {e}"))?;
    let load_cfg = brush_dataset::config::LoadDatasetConfig {
        max_frames: None,
        max_resolution,
        eval_split_every: None,
        subsample_frames: None,
        subsample_points: None,
        alpha_mode: None,
        invert_masks: false,
        units_per_meter: 1.0,
        max_scene_batch_cache_size: 256 * 1024 * 1024,
    };
    let loaded = brush_dataset::load_dataset(vfs, &load_cfg)
        .await
        .map_err(|e| format!("加载验证集失败: {e}"))?;
    let views = loaded.dataset.train.views;
    if views.is_empty() {
        return Ok(None);
    }

    let mut psnr_sum = 0.0f32;
    let mut ssim_sum = 0.0f32;
    let mut count = 0u32;
    for view in views.iter() {
        brush_async::yield_now().await;
        let eval_img = view
            .image
            .load()
            .await
            .map_err(|e| format!("读取验证图像失败: {e}"))?;
        let sample = brush_train::eval::eval_stats(
            splats.clone(),
            &view.camera,
            eval_img,
            view.image.alpha_mode(),
            device,
        )
        .await
        .map_err(|e| format!("执行验证评估失败: {e}"))?;
        let p = sample
            .psnr
            .clone()
            .into_scalar_async::<f32>()
            .await
            .map_err(|e| format!("读取 PSNR 标量失败: {e}"))?;
        let s = sample
            .ssim
            .clone()
            .into_scalar_async::<f32>()
            .await
            .map_err(|e| format!("读取 SSIM 标量失败: {e}"))?;
        psnr_sum += p;
        ssim_sum += s;
        count += 1;
    }

    Ok(Some((count, psnr_sum / count as f32, ssim_sum / count as f32)))
}

fn handle_process_message_with_telemetry(
    inner: &Arc<EngineInner>,
    sid: &str,
    msg: ProcessMessage,
    device: &ProcessDevice,
    telemetry: &mut TelemetryTracker,
    session_start: Instant,
) -> bool {
    let previous_samples = telemetry.stage_samples.len();
    match &msg {
        ProcessMessage::SplatsUpdated { num_splats, .. } => {
            telemetry.current_splat_count = *num_splats;
            telemetry.peak_splat_count = telemetry.peak_splat_count.max(*num_splats);
        }
        ProcessMessage::DoneLoading => {
            let elapsed_ms = session_start.elapsed().as_millis() as u64;
            let splats_now = telemetry.current_splat_count;
            telemetry.record_cold_start(elapsed_ms, splats_now, device);
        }
        ProcessMessage::TrainMessage(TrainMessage::RefineStep { cur_splat_count, iter }) => {
            telemetry.last_refine_iter = Some(*iter);
            telemetry.refine_rounds = telemetry.refine_rounds.saturating_add(1);
            telemetry.current_splat_count = *cur_splat_count;
            telemetry.peak_splat_count = telemetry.peak_splat_count.max(*cur_splat_count);
            if telemetry.sample_memory_every.is_some() {
                telemetry.push_memory_sample(
                    "refine",
                    session_start.elapsed().as_millis() as u64,
                    *cur_splat_count,
                    device,
                );
            }
        }
        ProcessMessage::TrainMessage(TrainMessage::TrainStep { iter, total_elapsed, .. }) => {
            let total_ms = total_elapsed.as_secs_f64() * 1000.0;
            let delta_ms = (total_ms - telemetry.prev_total_train_elapsed_ms).max(0.0);
            telemetry.prev_total_train_elapsed_ms = total_ms;
            if telemetry.last_refine_iter == Some(iter.saturating_sub(1)) {
                telemetry.refine_total_ms = telemetry.refine_total_ms.saturating_add(delta_ms.round() as u64);
                telemetry.record_stall("refine", delta_ms);
            } else {
                telemetry.normal_step_durations_ms.push(delta_ms);
                telemetry.record_stall("normal_step", delta_ms);
            }
            if let Some(every) = telemetry.sample_memory_every
                && every > 0
                && iter % every == 0
            {
                let sc = telemetry.current_splat_count;
                telemetry.push_memory_sample(
                    "normal_step",
                    session_start.elapsed().as_millis() as u64,
                    sc,
                    device,
                );
            }
        }
        ProcessMessage::TrainMessage(TrainMessage::EvalResult { avg_psnr, avg_ssim, .. }) => {
            telemetry.eval_psnr = Some(*avg_psnr);
            telemetry.eval_ssim = Some(*avg_ssim);
        }
        _ => {}
    }
    if let Some(sample) = telemetry.stage_samples.get(previous_samples) {
        let step = match &msg {
            ProcessMessage::TrainMessage(TrainMessage::TrainStep { iter, .. }
                | TrainMessage::RefineStep { iter, .. }) => *iter,
            _ => inner.active.lock().unwrap().as_ref().map_or(0, |a| a.resume_step),
        };
        let line = format!(
            "[brush-native GPU @ {step}] stage={} splats={} in_use={} reserved={} peak_in_use={} peak_reserved={}",
            sample.stage, sample.splat_count, mib(sample.cubecl_in_use_bytes),
            mib(sample.cubecl_reserved_bytes), mib(telemetry.cubecl_peak_in_use_bytes),
            mib(telemetry.cubecl_peak_reserved_bytes),
        );
        if let Some(active) = inner.active.lock().unwrap().as_mut()
            && active.snapshot.session_id == sid
        {
            active.last_memory_sample = Some(line.clone());
            let metrics = &mut active.snapshot.metrics;
            metrics.gpu_in_use_bytes = sample.cubecl_in_use_bytes;
            metrics.gpu_reserved_bytes = sample.cubecl_reserved_bytes;
            metrics.gpu_peak_in_use_bytes = telemetry.cubecl_peak_in_use_bytes;
        }
        emit_log(inner, sid, "system", &line);
    }
    handle_process_message(inner, sid, msg)
}

fn handle_process_message(inner: &Arc<EngineInner>, sid: &str, msg: ProcessMessage) -> bool {
    match msg {
        ProcessMessage::NewProcess => {
            emit_log(inner, sid, "system", "[brush-native] 启动原生训练进程流");
            false
        }
        ProcessMessage::StartLoading { name, .. } => {
            let snap = {
                let mut guard = inner.active.lock().unwrap();
                let Some(active) = guard.as_mut() else {
                    return false;
                };
                if active.snapshot.session_id != sid {
                    return false;
                }
                active.snapshot.phase_label = format!("正在解析数据集 ({name})...");
                active.snapshot.message = format!("正在加载数据集 {name}");
                active.next_seq_string();
                active.snapshot.clone()
            };
            (inner.sink)(EngineEvent::StateChanged { state: snap });
            emit_log(inner, sid, "system", &format!("[brush-native] 正在加载数据集: {name}"));
            false
        }
        ProcessMessage::SplatsUpdated {
            up_axis,
            num_splats,
            sh_degree,
            scene_scale,
            ..
        } => {
            let mut guard = inner.active.lock().unwrap();
            if let Some(active) = guard.as_mut()
                && active.snapshot.session_id == sid
            {
                active.snapshot.metrics.splat_count = num_splats;
                active.snapshot.metrics.sh_degree = sh_degree;
                if scene_scale.is_finite() && scene_scale > 0.0 {
                    active.snapshot.metrics.scene_scale = Some(scene_scale);
                }
                if let Some(up) = up_axis {
                    active.snapshot.metrics.up_axis = Some([up.x, up.y, up.z]);
                }
            }
            false
        }
        ProcessMessage::DoneLoading => {
            let snap = {
                let mut guard = inner.active.lock().unwrap();
                let Some(active) = guard.as_mut() else {
                    return false;
                };
                if active.snapshot.session_id != sid {
                    return false;
                }
                if !active.pause_requested && !active.cancel_requested {
                    active.snapshot.status = EngineStatus::Running;
                    active.snapshot.phase_label = "正在训练 (原生 GPU)".to_string();
                    active.snapshot.message = "初始高斯点云已就绪，正在迭代优化".to_string();
                }
                active.next_seq_string();
                active.snapshot.clone()
            };
            (inner.sink)(EngineEvent::StateChanged { state: snap });
            emit_log(
                inner,
                sid,
                "system",
                "[brush-native] 数据集与初始高斯点云已就绪，开始原生 GPU 迭代",
            );
            false
        }
        ProcessMessage::Warning { error } => {
            let text = format!("{error:#}");
            record_gpu_failure(inner, sid, "process", &text);
            let seq = next_seq(inner, sid);
            if let Some(event_seq) = seq {
                (inner.sink)(EngineEvent::Warning {
                    session_id: sid.to_string(),
                    event_seq,
                    message: text,
                });
            }
            false
        }
        ProcessMessage::TrainMessage(tm) => match tm {
            TrainMessage::TrainConfig { config } => {
                let mut guard = inner.active.lock().unwrap();
                if let Some(active) = guard.as_mut()
                    && active.snapshot.session_id == sid
                {
                    active.snapshot.metrics.total_iters = config.train_config.total_iters();
                    active.snapshot.metrics.sh_degree = config.model_config.sh_degree;
                }
                false
            }
            TrainMessage::Dataset { dataset } => {
                let tv = dataset.train.views.len() as u32;
                let ev = dataset.eval.as_ref().map_or(0, |s| s.views.len() as u32);
                let snap = {
                    let mut guard = inner.active.lock().unwrap();
                    let Some(active) = guard.as_mut() else {
                        return false;
                    };
                    if active.snapshot.session_id != sid {
                        return false;
                    }
                    active.snapshot.metrics.train_views = Some(tv);
                    active.snapshot.metrics.eval_views = Some(ev);
                    active.snapshot.phase_label = "初始化高斯点云...".to_string();
                    active.next_seq_string();
                    active.snapshot.clone()
                };
                (inner.sink)(EngineEvent::StateChanged { state: snap });
                emit_log(
                    inner,
                    sid,
                    "system",
                    &format!("[brush-native] 数据集就绪: {tv} 训练视角 / {ev} 验证视角"),
                );
                false
            }
            TrainMessage::TrainStep {
                iter,
                total_elapsed: _,
                lod_progress,
            } => {
                let progress_snap = {
                    let mut guard = inner.active.lock().unwrap();
                    let Some(active) = guard.as_mut() else {
                        return false;
                    };
                    if active.snapshot.session_id != sid {
                        return false;
                    }
                    let total = active.snapshot.metrics.total_iters.max(1);
                    let pct = ((f64::from(iter) / f64::from(total)) * 100.0).clamp(0.0, 100.0);
                    active.snapshot.metrics.iter = iter;
                    active.snapshot.metrics.percent = pct;
                    active.snapshot.metrics.lod_progress = lod_progress;
                    active.snapshot.metrics.elapsed_ms = active.started_at.elapsed().as_millis() as u64;

                    let now = Instant::now();
                    let should_sample_perf = match active.last_perf_sample_at {
                        None => {
                            active.last_perf_sample_at = Some(now);
                            active.last_perf_sample_iter = iter;
                            false
                        }
                        Some(prev) if now.duration_since(prev) >= PERF_SAMPLE_INTERVAL => {
                            let dt_secs = now.duration_since(prev).as_secs_f64();
                            let d_iter = iter.saturating_sub(active.last_perf_sample_iter);
                            if d_iter > 0 && dt_secs > 0.0 {
                                let sps = f64::from(d_iter) / dt_secs;
                                let iter_ms = (dt_secs * 1000.0) / f64::from(d_iter);
                                active.snapshot.metrics.steps_per_sec = Some(sps);
                                active.snapshot.metrics.iter_ms = Some(iter_ms);
                                let rem_iters = total.saturating_sub(iter);
                                active.snapshot.metrics.eta_secs = if sps > 0.0 {
                                    Some(f64::from(rem_iters) / sps)
                                } else {
                                    None
                                };
                                active.last_perf_sample_at = Some(now);
                                active.last_perf_sample_iter = iter;
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };

                    let should_emit = iter >= total
                        || active
                            .last_progress_emit
                            .is_none_or(|prev| now.duration_since(prev) >= PROGRESS_EMIT_INTERVAL)
                        || should_sample_perf;

                    if should_emit {
                        active.last_progress_emit = Some(now);
                        active.next_seq_string();
                        Some(active.snapshot.clone())
                    } else {
                        None
                    }
                };
                if let Some(state) = progress_snap {
                    (inner.sink)(EngineEvent::Progress { state });
                }
                false
            }
            TrainMessage::RefineStep {
                cur_splat_count,
                iter,
            } => {
                let seq = {
                    let mut guard = inner.active.lock().unwrap();
                    let Some(active) = guard.as_mut() else {
                        return false;
                    };
                    if active.snapshot.session_id != sid {
                        return false;
                    }
                    active.snapshot.metrics.splat_count = cur_splat_count;
                    active.next_seq_string()
                };
                (inner.sink)(EngineEvent::Refine {
                    session_id: sid.to_string(),
                    event_seq: seq,
                    iter,
                    splat_count: cur_splat_count,
                });
                false
            }
            TrainMessage::EvalProgress { iter, view, total } => {
                let state = {
                    let mut guard = inner.active.lock().unwrap();
                    let Some(active) = guard.as_mut().filter(|a| a.snapshot.session_id == sid) else {
                        return false;
                    };
                    if active.pause_requested || active.cancel_requested {
                        return false;
                    }
                    let now = Instant::now();
                    if view != 1 && view != total && active.last_progress_emit
                        .is_some_and(|prev| now.duration_since(prev) < PROGRESS_EMIT_INTERVAL)
                    {
                        return false;
                    }
                    // The step is complete before evaluation. Publish a transient
                    // label and force the next step to restore the training UI,
                    // including when evaluation ends with a recoverable warning.
                    active.last_progress_emit = (view != total).then_some(now);
                    active.next_seq_string();
                    let mut state = active.snapshot.clone();
                    state.phase_label = format!("正在评估 {view}/{total}");
                    state.metrics.iter = iter;
                    state.metrics.percent = (100.0 * f64::from(iter)
                        / f64::from(state.metrics.total_iters.max(1))).min(100.0);
                    state.metrics.elapsed_ms = active.started_at.elapsed().as_millis() as u64;
                    state
                };
                (inner.sink)(EngineEvent::Progress { state });
                false
            }
            TrainMessage::EvalResult {
                iter,
                avg_psnr,
                avg_ssim,
                cache_hits,
                views,
                prepare_time,
                metrics_time,
                total_time,
            } => {
                let seq = {
                    let mut guard = inner.active.lock().unwrap();
                    let Some(active) = guard.as_mut() else {
                        return false;
                    };
                    if active.snapshot.session_id != sid {
                        return false;
                    }
                    active.snapshot.metrics.last_psnr = Some(avg_psnr);
                    active.snapshot.metrics.last_ssim = Some(avg_ssim);
                    active.next_seq_string()
                };
                (inner.sink)(EngineEvent::Eval {
                    session_id: sid.to_string(),
                    event_seq: seq,
                    iter,
                    avg_psnr,
                    avg_ssim,
                });
                emit_log(
                    inner,
                    sid,
                    "stdout",
                    &format!(
                        "[brush-native Eval @ {iter}] PSNR={avg_psnr:.2} dB, SSIM={avg_ssim:.3}, cache={cache_hits}/{views}, prepare={}ms, metrics={}ms, total={}ms",
                        prepare_time.as_millis(), metrics_time.as_millis(), total_time.as_millis()
                    ),
                );
                false
            }
            TrainMessage::DoneTraining => true,
        },
    }
}

async fn update_preview_if_due(
    inner: &Arc<EngineInner>,
    sid: &str,
    process: &RunningProcess,
    preview_cache: &mut PreviewSampleCache,
    force_once_on_pause: bool,
) {
    let params = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut() else {
            return;
        };
        if active.snapshot.session_id != sid || active.cancel_requested {
            return;
        }
        if !active.preview.config.enabled || active.preview.building {
            return;
        }
        if !force_once_on_pause
            && active.preview.latest_frame.is_some()
            && active.preview.last_served_seq < active.preview.snapshot_seq
        {
            // Backpressure: previous encoded snapshot has not been consumed by the frontend yet.
            return;
        }
        let min_interval = Duration::from_secs_f32(1.0 / active.preview.config.max_hz.max(0.1));
        if !force_once_on_pause
            && active
                .preview
                .last_generated_at
                .is_some_and(|t| t.elapsed() < min_interval)
        {
            return;
        }
        let Some(splats) = process.splat_view.latest() else {
            return;
        };

        active.preview.building = true;
        active.preview.snapshot_seq = active.preview.snapshot_seq.saturating_add(1);
        let next_seq = active.preview.snapshot_seq;
        (
            splats,
            active.preview.config.clone(),
            next_seq,
            active.snapshot.metrics.iter,
            active.snapshot.metrics.scene_scale,
            active.snapshot.metrics.up_axis,
        )
    };

    let (splats, cfg, preview_seq, iter, scene_scale, up_axis) = params;
    // Finish the bounded gather/readback before polling more training work. A
    // detached preview keeps the full SH/optimizer input buffers alive across
    // subsequent steps/refines, forcing extra full-model allocations (~540 MiB
    // for SH3 at 3M splats) even though only 100K points are previewed.
    {
        let res = sample_splats_for_preview(
            &splats,
            preview_cache,
            &cfg,
            sid,
            preview_seq,
            iter,
            scene_scale,
            up_axis,
        )
        .await;

        drop(splats);
        let mut guard = inner.active.lock().unwrap();
        if let Some(active) = guard.as_mut()
            && active.snapshot.session_id == sid
        {
            active.preview.building = false;
            if !active.cancel_requested && active.preview.config.enabled {
                match res {
                    Ok(Some(frame)) => {
                        active.preview.latest_frame = Some(frame);
                        active.preview.last_generated_at = Some(Instant::now());
                        active.sync_preview_fields_to_snapshot();
                    }
                    Ok(None) => {}
                    Err(err_msg) => {
                        active.preview.last_generated_at = Some(Instant::now());
                        drop(guard);
                        record_gpu_failure(inner, sid, "preview", &err_msg);
                        let Some(seq) = next_seq(inner, sid) else { return };
                        (inner.sink)(EngineEvent::Warning {
                            session_id: sid.to_owned(),
                            event_seq: seq,
                            message: format!("Preview snapshot skipped: {err_msg}"),
                        });
                    }
                }
            }
        }
    }
}

fn is_cancel_requested(inner: &Arc<EngineInner>, sid: &str) -> bool {
    inner
        .active
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|s| s.snapshot.session_id == sid && s.cancel_requested)
}

fn is_pause_requested(inner: &Arc<EngineInner>, sid: &str) -> bool {
    inner
        .active
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|s| s.snapshot.session_id == sid && s.pause_requested)
}

fn enter_paused_state(inner: &Arc<EngineInner>, sid: &str) -> Option<Arc<Notify>> {
    let (snap, notify) = {
        let mut guard = inner.active.lock().unwrap();
        let active = guard.as_mut()?;
        if active.snapshot.session_id != sid || !active.pause_requested || active.cancel_requested {
            return None;
        }
        active.snapshot.status = EngineStatus::Paused;
        active.snapshot.phase_label = "已暂停 (保留内存状态)".to_string();
        active.snapshot.message = format!("训练已暂停于 Step {}", active.snapshot.metrics.iter);
        active.next_seq_string();
        (active.snapshot.clone(), active.control_notify.clone())
    };
    (inner.sink)(EngineEvent::StateChanged { state: snap });
    Some(notify)
}

fn finish_cancelled(inner: &Arc<EngineInner>, sid: &str, msg: &str) {
    let (snap, done) = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut() else {
            return;
        };
        if active.snapshot.session_id != sid {
            return;
        }
        active.snapshot.status = EngineStatus::Cancelled;
        active.snapshot.phase_label = "已取消".to_string();
        active.snapshot.message = msg.to_string();
        active.preview.latest_frame = None;
        active.preview.config.enabled = false;
        active.sync_preview_fields_to_snapshot();
        active.next_seq_string();
        (active.snapshot.clone(), active.done_notify.clone())
    };
    (inner.sink)(EngineEvent::StateChanged { state: snap });
    done.notify_waiters();
}

fn mib(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "n/a".into(), |n| format!("{:.1}MiB", n as f64 / 1048576.0))
}

// Only explicit allocation failures qualify for automatic OOM recovery.
fn gpu_failure_stage(message: &str) -> Option<&'static str> {
    let text = message.to_ascii_lowercase();
    if ["out of device memory", "outofmemory", "gpu out of memory", "error_out_of_device_memory"]
        .iter().any(|s| text.contains(s))
    {
        Some("gpu_memory")
    } else if ["device lost", "device was lost", "devicelost", "device_lost", "device poisoned"]
        .iter().any(|s| text.contains(s))
    {
        Some("gpu_device_lost")
    } else if ["memory location was never initialized", "the bytes were never written",
               "couldn't find resource for that handle", "failed to read counts"]
        .iter().any(|s| text.contains(s))
    {
        Some("gpu_execution")
    } else {
        None
    }
}

fn record_gpu_failure(inner: &Arc<EngineInner>, sid: &str, source: &str, error: &str) {
    let Some(kind) = gpu_failure_stage(error) else { return };
    let line = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut().filter(|a| a.snapshot.session_id == sid) else { return };
        if active.first_gpu_failure.is_some() { return; }
        let metrics = &active.snapshot.metrics;
        let line = format!(
            "[brush-native GPU first error] source={source} kind={kind} last_step={} splats={} preview={} {} error={error}",
            metrics.iter.max(active.resume_step), metrics.splat_count, active.preview.config.enabled,
            active.last_memory_sample.as_deref().unwrap_or("memory=n/a"),
        );
        active.first_gpu_failure = Some(line.clone());
        line
    };
    emit_log(inner, sid, "stderr", &line);
}

// Run after the process and preview tensors are dropped, before releasing the
// training slot. Never re-register the process-wide CubeCL device or reset a GPU
// owned by another consumer. An already lost device may require an app restart.
fn reset_training_stream(inner: &Arc<EngineInner>, sid: &str) -> bool {
    let device = inner.device.lock().unwrap().as_ref().map(|(d, _)| d.clone());
    let mut healthy = true;
    if let Some(device) = device {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let sync = catch_unwind(AssertUnwindSafe(|| device.sync()));
        let cleanup = catch_unwind(AssertUnwindSafe(|| device.memory_cleanup()));
        healthy = matches!(sync, Ok(Ok(()))) && cleanup.is_ok();
        if !healthy {
            emit_log(inner, sid, "stderr", &format!(
                "[brush-native GPU cleanup] sync={sync:?} cleanup_ok={}", cleanup.is_ok()
            ));
        }
    }
    let new_stream = StreamId::allocate();
    let old = std::mem::replace(&mut *inner.stream.lock().unwrap(), new_stream);
    emit_log(inner, sid, "system", &format!(
        "[brush-native GPU reset] stream={} next_stream={} cleanup_ok={healthy}",
        old.value, new_stream.value,
    ));
    healthy
}

fn finish_with_error(inner: &Arc<EngineInner>, sid: &str, stage: &str, err: String) {
    let kind = gpu_failure_stage(&err);
    record_gpu_failure(inner, sid, stage, &err);
    let reset = kind.is_some() || matches!(stage, "training_panic" | "train");
    let cleanup_ok = !reset || reset_training_stream(inner, sid);
    let (snap, done) = {
        let mut guard = inner.active.lock().unwrap();
        let Some(active) = guard.as_mut() else {
            return;
        };
        if active.snapshot.session_id != sid {
            return;
        }
        active.snapshot.status = EngineStatus::Failed;
        active.snapshot.phase_label = "训练失败".to_string();
        active.snapshot.error_stage = Some(kind.unwrap_or(stage).to_string());
        let saved = active.last_checkpoint.as_ref().map_or(active.resume_step, |(step, _)| *step);
        let recovery = if saved > 0 {
            format!("可在“选择版本继续训练”中从第 {saved} 步恢复。")
        } else {
            "本次训练尚无可恢复的检查点。".to_string()
        };
        let reason = match kind {
            Some("gpu_memory") => "GPU 显存不足，训练已停止。请限制高斯点数、降低分辨率或关闭预览。",
            Some("gpu_execution") => "GPU 计算失败，详细信息已写入训练日志。可尝试降低分辨率或关闭预览。",
            Some("gpu_device_lost") => "GPU 设备连接已丢失。",
            _ => "",
        };
        let restart = if !cleanup_ok || kind == Some("gpu_device_lost") {
            "请先重启 Studio。"
        } else { "" };
        active.snapshot.message = format!("{reason}{restart}{recovery}\n{err}");
        active.preview.latest_frame = None;
        active.preview.config.enabled = false;
        active.sync_preview_fields_to_snapshot();
        active.next_seq_string();
        (active.snapshot.clone(), active.done_notify.clone())
    };
    (inner.sink)(EngineEvent::StateChanged { state: snap });
    done.notify_waiters();
}

fn next_seq(inner: &Arc<EngineInner>, sid: &str) -> Option<String> {
    let mut guard = inner.active.lock().unwrap();
    let active = guard.as_mut()?;
    if active.snapshot.session_id != sid {
        return None;
    }
    Some(active.next_seq_string())
}

fn emit_log(inner: &Arc<EngineInner>, sid: &str, stream: &str, line: &str) {
    if let Some(event_seq) = next_seq(inner, sid) {
        (inner.sink)(EngineEvent::Log {
            session_id: sid.to_string(),
            event_seq,
            stream: stream.to_string(),
            line: line.to_string(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{decode_preview_frame, encode_preview_frame_parts, max_points_for_budget};
    use brush_process::config::TrainStreamConfig;
    use brush_render::gaussian_splats::{SplatRenderMode, Splats};
    use brush_serde::load_splat_from_ply;
    use std::io::Cursor;
    use std::path::PathBuf;

    #[test]
    fn rolling_checkpoint_schedule_avoids_eval_refine_and_final_steps() {
        let steps: Vec<_> = (1..=3100).filter(|&step| checkpoint_due(step, 3100)).collect();
        assert_eq!(steps, [100, 1100, 2100]);
    }

    #[test]
    fn unwritten_buffers_are_not_proof_of_oom() {
        let err = "Failed to read counts: The bytes were never written; Memory location was never initialized";
        assert_eq!(gpu_failure_stage(err), Some("gpu_execution"));
        assert_eq!(gpu_failure_stage(&format!("{err}: out of device memory")), Some("gpu_memory"));
        assert_eq!(gpu_failure_stage(&format!("{err}: device lost")), Some("gpu_device_lost"));
        assert_eq!(gpu_failure_stage("permission denied writing model"), None);
    }

    #[tokio::test]
    async fn eval_batches_share_budget_but_never_training_pixels() {
        use brush_dataset::{scene::{LoadImage, Scene, SceneView}, scene_loader::SceneLoader};
        let dir = std::env::temp_dir().join(format!("brush_eval_cache_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        for (name, color) in [("train.png", 12), ("eval.png", 81), ("other.png", 150)] {
            write_minimal_rgb_png(&dir.join(name), 16, 8, &[color; 16 * 8 * 3]);
        }
        let vfs = DataSource::Path(dir.to_string_lossy().into_owned()).into_vfs().await.unwrap();
        let view = |name: &str| SceneView {
            image: LoadImage::new(vfs.clone(), name.into(), None, 16, None, false),
            camera: Default::default(),
        };
        let train = Scene::new(vec![view("train.png")]);
        let eval = Scene::new(vec![view("eval.png"), view("other.png")]);
        for budget in [0, 2 * 16 * 8 * 4] {
            let mut config = TrainStreamConfig::default().load_config;
            config.max_scene_batch_cache_size = budget;
            let mut loader = SceneLoader::with_eval(&train, Some(eval.clone()), 42, &config);
            let train_batch = loader.next_batch().await;
            let (first, hit) = loader.eval_batch(0).await.unwrap();
            assert!(!hit);
            assert_eq!(first.img_size(), [8, 16]);
            assert_ne!(train_batch.img_packed.as_bytes(), first.img_packed.as_bytes());
            let (second, hit) = loader.eval_batch(0).await.unwrap();
            assert_eq!(hit, budget != 0);
            assert_eq!(first.img_packed.as_bytes(), second.img_packed.as_bytes());
            if hit {
                assert_eq!(first.img_packed.as_bytes().as_ptr(), second.img_packed.as_bytes().as_ptr());
            }
            for _ in 0..2 {
                let (other, hit) = loader.eval_batch(1).await.unwrap();
                assert!(!hit, "training + first validation image fill the budget");
                assert_ne!(first.img_packed.as_bytes(), other.img_packed.as_bytes());
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Compare the image and packed paths against a fixed exported model without
    /// modifying its training run. Set BRUSH_EVAL_MODEL_DIR to a version directory.
    #[tokio::test]
    #[ignore = "Requires an exported Studio model, its frozen dataset and a GPU"]
    async fn replay_eval_cache_on_exported_model() {
        use brush_dataset::scene_loader::SceneLoader;
        use brush_train::eval::{eval_batch, eval_stats};

        let dir = PathBuf::from(std::env::var_os("BRUSH_EVAL_MODEL_DIR").unwrap());
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("train_config.json")).unwrap(),
        ).unwrap();
        let config: TrainStreamConfig =
            serde_json::from_value(meta["resolvedBrushConfig"].clone()).unwrap();
        let vfs = DataSource::Path(dir.join("input-dataset").to_string_lossy().into_owned())
            .into_vfs().await.unwrap();
        let dataset = brush_dataset::load_dataset(vfs, &config.load_config).await.unwrap().dataset;
        let (engine, _) = BrushEngine::with_channel();
        let (device, _) = ensure_actor_device(&engine.inner).await.unwrap();
        let ply = std::fs::read(dir.join("point_cloud.ply")).unwrap();
        let parsed = load_splat_from_ply(Cursor::new(ply), None).await.unwrap();
        let mode = parsed.meta.render_mode.unwrap_or(SplatRenderMode::Default);
        let splats = parsed.data.into_splats(&device, mode);
        let loader = SceneLoader::with_eval(
            &dataset.train, dataset.eval, config.process_config.seed, &config.load_config,
        );
        let views = &loader.eval_scene().expect("validation split required").views;
        let mut reference = Vec::new();
        for pass in ["uncached", "cold", "warm"] {
            let start = Instant::now();
            let mut hits = 0;
            let mut scores = Vec::new();
            for (i, view) in views.iter().enumerate() {
                let sample = if pass == "uncached" {
                    eval_stats(
                        splats.clone(), &view.camera, view.image.load().await.unwrap(),
                        view.image.alpha_mode(), &device,
                    ).await.unwrap()
                } else {
                    let (batch, hit) = loader.eval_batch(i).await.unwrap();
                    hits += usize::from(hit);
                    eval_batch(splats.clone(), batch, &device).await.unwrap()
                };
                scores.push((
                    sample.psnr.into_scalar_async::<f32>().await.unwrap(),
                    sample.ssim.into_scalar_async::<f32>().await.unwrap(),
                ));
            }
            eprintln!("{pass}: {:?}, hits={hits}/{}", start.elapsed(), views.len());
            if pass == "uncached" {
                reference = scores;
            } else {
                for ((psnr, ssim), &(p, s)) in scores.iter().zip(&reference) {
                    assert!((psnr - p).abs() < 1e-3 && (ssim - s).abs() < 1e-5);
                }
            }
        }
    }

    #[tokio::test]
    async fn test_training_panic_releases_session_and_reports_original_error() {
        let (engine, mut events) = BrushEngine::with_channel();
        let req = TrainRequest {
            session_id: "panic_regression".into(), dataset_dir: PathBuf::new(),
            checkpoint_dir: PathBuf::new(), output_ply_path: PathBuf::new(),
            max_iterations: 1, max_resolution: 32, max_splats: 100, sh_degree: 0,
            eval_every: 1, eval_split_every: None, seed: None, extra_args: String::new(),
            resume_config: None, start_iter: 0,
            eval_dataset_dir: None, sample_memory_every: None,
            preserve_checkpoints: false, checkpoint_interval: None,
        };
        *engine.inner.active.lock().unwrap() = Some(ActiveSession::new(&req, None));
        let inner = engine.inner.clone();
        engine.inner.actor.run(move || async move {
            supervise_session(&inner, "panic_regression", async {
                panic!("refine regression: original failure");
            }).await;
        }).await;
        let state = engine.get_state(Some("panic_regression")).unwrap();
        assert_eq!(state.status, EngineStatus::Failed);
        assert!(!state.status.occupies_slot());
        assert!(state.message.contains("refine regression: original failure"));
        assert_eq!(state.error_stage.as_deref(), Some("training_panic"));
        assert!(matches!(events.recv().await, Some(EngineEvent::Log { line, .. }) if line.contains("GPU reset")));
        assert!(matches!(events.recv().await, Some(EngineEvent::StateChanged { .. })));
        assert_eq!(engine.cancel("panic_regression", "stop").await.unwrap().status, EngineStatus::Failed);

        *engine.inner.active.lock().unwrap() = Some(ActiveSession::new(&req, None));
        let inner = engine.inner.clone();
        engine.inner.actor.run(move || async move {
            supervise_session(&inner, "panic_regression", async {
                panic!("out of device memory allocating 567642240 bytes");
            }).await;
        }).await;
        let state = engine.get_state(None).unwrap();
        assert_eq!(state.error_stage.as_deref(), Some("gpu_memory"));
        assert!(state.message.contains("显存不足"));
        assert!(state.message.contains("尚无可恢复的检查点"));

        // A failed background write must not displace the previous good checkpoint.
        let mut session = ActiveSession::new(&req, None);
        session.last_checkpoint = Some((100, PathBuf::from("export_100.ply")));
        session.pending_checkpoint = Some((1100, PathBuf::from("export_1100.ply"), tokio::spawn(async {
            Err(EngineError::ExportFailed("disk full".into()))
        })));
        *engine.inner.active.lock().unwrap() = Some(session);
        let inner = engine.inner.clone();
        engine.inner.actor.run(move || async move {
            supervise_session(&inner, "panic_regression", async {
                panic!("out of device memory allocating 480399552 bytes");
            }).await;
        }).await;
        let state = engine.get_state(None).unwrap();
        assert!(state.message.contains("第 100 步恢复"));
        assert!(state.message.contains("480399552"));
    }

    /// Opt-in reproduction against an existing frozen input snapshot. All outputs go to temp;
    /// neither the source model nor the user's run/config/checkpoints are modified.
    #[tokio::test]
    #[ignore = "Requires BRUSH_REPRO_CONFIG and a GPU with enough free memory"]
    async fn test_large_checkpoint_refinement_regression() {
        let config_path = std::env::var("BRUSH_REPRO_CONFIG").expect("set BRUSH_REPRO_CONFIG");
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(config_path).unwrap()).unwrap();
        let cfg = config["resolvedBrushConfig"].clone();
        let start = cfg["start-iter"].as_u64().unwrap_or(0) as u32;
        let steps = std::env::var("BRUSH_REPRO_STEPS").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(405);
        let target = start + steps;
        let with_preview = std::env::var_os("BRUSH_REPRO_PREVIEW").is_some();
        let max_splats = std::env::var("BRUSH_REPRO_MAX_SPLATS").ok().and_then(|s| s.parse::<u32>().ok());
        let temp = std::env::temp_dir().join(format!("brush_refine_repro_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let req = TrainRequest {
            session_id: "refine_repro".into(),
            dataset_dir: PathBuf::from(config["datasetSummary"]["inputDatasetDir"].as_str().unwrap()),
            checkpoint_dir: temp.join("checkpoints"), output_ply_path: temp.join("output.ply"),
            max_iterations: cfg["total-train-iters"].as_u64().unwrap() as u32,
            max_resolution: cfg["max-resolution"].as_u64().unwrap() as u32,
            max_splats: max_splats.unwrap_or(cfg["max-splats"].as_u64().unwrap() as u32),
            sh_degree: cfg["sh-degree"].as_u64().unwrap() as u32,
            eval_every: cfg["eval-every"].as_u64().unwrap() as u32,
            eval_split_every: cfg["eval-split-every"].as_u64().map(|n| n as u32),
            seed: cfg["seed"].as_u64(), extra_args: String::new(), resume_config: Some(cfg), start_iter: start,
            eval_dataset_dir: None, sample_memory_every: None,
            preserve_checkpoints: false, checkpoint_interval: None,
        };
        let (engine, mut events) = BrushEngine::with_channel();
        engine.start(req).unwrap();
        engine.set_preview_config(&PreviewUpdateRequest {
            session_id: "refine_repro".into(), enabled: Some(with_preview), max_points: None,
            max_hz: None, max_bytes: None, sh_degree: None,
        }).unwrap();
        let mut reached_target = false;
        let mut preview_seq = 0;
        let terminal = tokio::time::timeout(Duration::from_secs(600), async {
            while let Some(event) = events.recv().await {
                match event {
                    EngineEvent::StateChanged { state } => {
                        eprintln!("REPRO state {:?} iter={} {}", state.status, state.metrics.iter, state.message);
                        if state.status.is_terminal() { return state; }
                    }
                    EngineEvent::Progress { state } => {
                        if let Some(limit) = max_splats { assert!(state.metrics.splat_count <= limit); }
                        if with_preview {
                            if let Ok(PreviewFetchResult::Frame(frame)) = engine.get_preview_frame("refine_repro", preview_seq) {
                                preview_seq = frame.snapshot_seq;
                            }
                        }
                        if state.metrics.iter.is_multiple_of(100) || state.metrics.iter >= target {
                            eprintln!("REPRO step={} splats={} ms={:?}", state.metrics.iter, state.metrics.splat_count, state.metrics.iter_ms);
                        }
                        if state.metrics.iter >= target && !reached_target {
                            reached_target = true;
                            engine.cancel("refine_repro", "regression target reached").await.unwrap();
                        }
                    }
                    EngineEvent::Warning { message, .. } => eprintln!("REPRO warning {message}"),
                    _ => {}
                }
            }
            panic!("event stream closed without terminal state");
        }).await.expect("refinement stalled for 10 minutes");
        assert_ne!(terminal.status, EngineStatus::Failed, "{}", terminal.message);
        assert!(reached_target, "did not reach iteration {target}");
        if with_preview { assert!(preview_seq > 2, "preview must actually be generated and consumed"); }
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn test_controller_rejects_session_mismatch_and_invalid_states() {
        let (engine, _rx) = BrushEngine::with_channel();
        // No active session -> pause/resume/cancel/preview return SessionMismatch
        assert!(matches!(
            engine.pause("missing_sid"),
            Err(EngineError::SessionMismatch { .. })
        ));
        assert!(matches!(
            engine.resume("missing_sid"),
            Err(EngineError::SessionMismatch { .. })
        ));
        assert!(matches!(
            engine.get_preview_frame("missing_sid", 0),
            Err(EngineError::SessionMismatch { .. })
        ));
        assert!(engine.get_state(None).is_none());

        // Preview budget caps points within 8 MiB for SH0 (56 bytes/splat)
        let max_pts = max_points_for_budget(crate::snapshot::DEFAULT_PREVIEW_MAX_BYTES, 0);
        assert!(max_pts >= 100_000);
        let tiny_pts = max_points_for_budget(160 + 56 * 10, 0);
        assert_eq!(tiny_pts, 10);
    }

    #[test]
    fn test_preview_protocol_roundtrip_and_validation() {
        let pos = vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.5];
        let rot_xyzw = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let scales = vec![-2.0, -2.0, -2.0, -1.5, -1.5, -1.5];
        let opac = vec![0.8, -0.3];
        let sh = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];

        let encoded = encode_preview_frame_parts(
            "native_001",
            7,
            125,
            2,
            500,
            0,
            true,
            true,
            3.5,
            Some([0.0, -1.0, 0.0]),
            &pos,
            &rot_xyzw,
            &scales,
            &opac,
            &sh,
        )
        .unwrap();

        let decoded = decode_preview_frame(&encoded).unwrap();
        assert_eq!(decoded.header.session_id, "native_001");
        assert_eq!(decoded.header.snapshot_seq, 7);
        assert_eq!(decoded.header.iter, 125);
        assert_eq!(decoded.header.point_count, 2);
        assert_eq!(decoded.header.total_splats, 500);
        assert_eq!(decoded.header.sh_degree, 0);
        assert_eq!(decoded.header.up_axis, Some([0.0, -1.0, 0.0]));
        assert_eq!(decoded.positions, pos);
        assert_eq!(decoded.rotations_xyzw, rot_xyzw);
        assert_eq!(decoded.log_scales, scales);
        assert_eq!(decoded.raw_opacities, opac);
        assert_eq!(decoded.sh_coeffs, sh);

        // Corrupt magic
        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(decode_preview_frame(&bad_magic).is_err());

        // Truncated frame
        assert!(decode_preview_frame(&encoded[..encoded.len() - 4]).is_err());

        // NaN injected into payload
        let mut bad_nan = encoded.clone();
        let nan_bytes = f32::NAN.to_le_bytes();
        bad_nan[crate::snapshot::PREVIEW_HEADER_BYTES..crate::snapshot::PREVIEW_HEADER_BYTES + 4]
            .copy_from_slice(&nan_bytes);
        assert!(decode_preview_frame(&bad_nan).is_err());
    }

    #[test]
    fn test_build_train_stream_config_merges_and_rejects_bad_flags() {
        let req = TrainRequest {
            session_id: "s1".to_string(),
            dataset_dir: std::path::PathBuf::from("C:/path with spaces/ds"),
            checkpoint_dir: std::path::PathBuf::from("C:/path with spaces/ckpt"),
            output_ply_path: std::path::PathBuf::from("C:/path with spaces/point_cloud.ply"),
            max_iterations: 500,
            max_resolution: 1024,
            max_splats: 100_000,
            sh_degree: 2,
            eval_every: 200,
            eval_split_every: Some(4),
            seed: Some(77),
            extra_args: "--ssim-weight 0.25".to_string(),
            resume_config: None,
            start_iter: 0,
            eval_dataset_dir: None,
            sample_memory_every: None,
            preserve_checkpoints: false,
            checkpoint_interval: None,
        };

        let cfg = build_train_stream_config(&TrainStreamConfig::default(), &req).unwrap();
        assert_eq!(cfg.train_config.total_train_iters, 500);
        assert_eq!(cfg.load_config.max_resolution, 1024);
        assert_eq!(cfg.train_config.max_splats, 100_000);
        assert_eq!(cfg.model_config.sh_degree, 2);
        assert_eq!(cfg.process_config.eval_every, 200);
        assert_eq!(cfg.load_config.eval_split_every, Some(4));
        assert_eq!(cfg.process_config.seed, 77);
        assert!((cfg.train_config.ssim_weight - 0.25).abs() < 1e-6);

        let mut resume_req = req.clone();
        let mut original = TrainStreamConfig::default();
        original.train_config.ssim_weight = 0.35;
        original.train_config.max_splats = 80_000;
        original.train_config.growth_stop_iter = 150;
        original.load_config.subsample_points = Some(4);
        original.process_config.export_path = "old checkpoint path with spaces".into();
        resume_req.resume_config = Some(serde_json::to_value(original).unwrap());
        resume_req.start_iter = 200;
        resume_req.extra_args.clear();
        let resumed = build_train_stream_config(&TrainStreamConfig::default(), &resume_req).unwrap();
        assert_eq!(resumed.process_config.start_iter, 200);
        assert_eq!(resumed.train_config.total_train_iters, 500);
        assert_eq!(resumed.train_config.max_splats, 100_000);
        assert_eq!(resumed.train_config.growth_start_iter, 200);
        assert_eq!(resumed.train_config.growth_stop_iter, 500);
        assert!(resumed.load_config.subsample_points.is_none());
        assert!((resumed.train_config.ssim_weight - 0.35).abs() < 1e-6);
        assert_eq!(resumed.process_config.export_path, req.checkpoint_dir.to_string_lossy());
        resume_req.start_iter = 500;
        assert!(build_train_stream_config(&TrainStreamConfig::default(), &resume_req).is_err());
        assert!(!cfg.rerun_config.rerun_enabled);
        assert!(!cfg.load_config.invert_masks);
        assert_eq!(cfg.process_config.export_path, "C:/path with spaces/ckpt");

        let mut bad_req = req.clone();
        bad_req.extra_args = "--not-a-valid-brush-flag".to_string();
        assert!(build_train_stream_config(&TrainStreamConfig::default(), &bad_req).is_err());
    }

    /// Stage B real GPU integration test:
    /// Runs native BrushEngine on a synthetic minimal dataset past the first autosave,
    /// verifies progress, pause/resume, cancellation rejection of concurrent start,
    /// and atomic PLY export readable by `brush_serde::load_splat_from_ply`.
    #[tokio::test]
    #[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
    async fn test_stage_b_minimal_native_training_and_ply_export() {
        let base = std::env::temp_dir().join(format!(
            "brush_engine_stage_b_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ds_dir = base.join("dataset");
        let images_dir = ds_dir.join("images");
        let ckpt_dir = base.join("checkpoints");
        let out_ply = base.join("model/point_cloud.ply");
        std::fs::create_dir_all(&images_dir).unwrap();

        // Create 4 tiny 64x64 synthetic PNGs + transforms.json (nerfstudio format)
        let mut frames = Vec::new();
        for i in 0..4 {
            let fname = format!("frame_{i:02}.png");
            let img_path = images_dir.join(&fname);
            let mut buf = vec![0u8; 64 * 64 * 3];
            for y in 0..64 {
                for x in 0..64 {
                    let idx = (y * 64 + x) * 3;
                    buf[idx] = ((x * 4 + i * 20) % 255) as u8;
                    buf[idx + 1] = ((y * 4 + i * 15) % 255) as u8;
                    buf[idx + 2] = (((x + y) * 2) % 255) as u8;
                }
            }
            // Write minimal uncompressed RGB PNG via image crate? Wait: brush-engine doesn't depend on `image` directly,
            // let's check or write a valid PPM/BMP or uncompressed PNG! Actually `image` is only 1 line or we can write a valid tiny PNG.
            // Let's write a valid uncompressed 64x64 RGB PNG using crc/adler or just add image as dev-dependency!
            let _ = img_path;
            let angle = (i as f32) * std::f32::consts::FRAC_PI_2;
            let r = 3.0f32;
            let cx = r * angle.cos();
            let cz = r * angle.sin();
            frames.push(serde_json::json!({
                "file_path": format!("images/{fname}"),
                "transform_matrix": [
                    [-angle.sin(), 0.0, angle.cos(), cx],
                    [0.0, 1.0, 0.0, 0.0],
                    [-angle.cos(), 0.0, -angle.sin(), cz],
                    [0.0, 0.0, 0.0, 1.0]
                ]
            }));
            write_minimal_rgb_png(&img_path, 64, 64, &buf);
        }
        let transforms = serde_json::json!({
            "fl_x": 50.0,
            "fl_y": 50.0,
            "cx": 32.0,
            "cy": 32.0,
            "w": 64,
            "h": 64,
            "frames": frames
        });
        std::fs::write(
            ds_dir.join("transforms.json"),
            serde_json::to_string_pretty(&transforms).unwrap(),
        )
        .unwrap();

        let (engine, mut rx) = BrushEngine::with_channel();
        let req = TrainRequest {
            session_id: "stage_b_001".to_string(),
            dataset_dir: ds_dir,
            checkpoint_dir: ckpt_dir.clone(),
            output_ply_path: out_ply.clone(),
            max_iterations: 105,
            max_resolution: 64,
            max_splats: 5000,
            sh_degree: 3,
            eval_every: 50,
            eval_split_every: Some(4),
            seed: Some(42),
            extra_args: String::new(),
            resume_config: None,
            start_iter: 0,
            eval_dataset_dir: None,
            sample_memory_every: Some(100),
            preserve_checkpoints: false,
            checkpoint_interval: None,
        };

        let start_snap = engine.start(req.clone()).unwrap();
        assert_eq!(start_snap.status, EngineStatus::Preparing);

        // Concurrent start must be rejected with SessionBusy
        assert!(matches!(engine.start(req.clone()), Err(EngineError::SessionBusy)));

        let mut saw_progress = false;
        let mut saw_memory = false;
        let mut eval_steps = Vec::new();
        let mut eval_logs = Vec::new();
        let mut resolved = None;
        let mut final_state: Option<EngineStateSnapshot> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::ConfigResolved { resolved_config, .. } => resolved = Some(resolved_config),
                EngineEvent::Progress { state } => {
                    if state.phase_label == "正在评估 1/1" {
                        eval_steps.push(state.metrics.iter);
                    }
                    if state.metrics.iter > 0 {
                        saw_progress = true;
                    }
                }
                EngineEvent::Log { line, .. } if line.starts_with("[brush-native Eval @") => {
                    eval_logs.push(line);
                }
                EngineEvent::Log { line, .. } if line.starts_with("[brush-native GPU @ 100]") => {
                    assert!(line.contains("peak_reserved=") && line.contains("in_use="));
                    saw_memory = true;
                }
                EngineEvent::StateChanged { state } if state.status.is_terminal() => {
                    final_state = Some(state);
                    break;
                }
                _ => {}
            }
        }

        let final_state = final_state.expect("should reach terminal state");
        assert_eq!(
            final_state.status,
            EngineStatus::Completed,
            "unexpected failure: {}",
            final_state.message
        );
        assert!(saw_progress, "expected progress updates during 100 iters");
        assert!(saw_memory);
        assert_eq!(eval_steps, [50, 100, 105]);
        assert_eq!(eval_logs.len(), 3);
        assert!(eval_logs[0].contains("cache=0/1"));
        assert!(eval_logs[1..].iter().all(|line| line.contains("cache=1/1")));
        assert!(final_state.metrics.last_psnr.is_some_and(f32::is_finite));
        assert!(final_state.metrics.last_ssim.is_some_and(f32::is_finite));
        assert!(out_ply.is_file(), "exported PLY missing");
        let autosave = std::fs::read(ckpt_dir.join("export_100.ply")).unwrap();
        let saved = load_splat_from_ply(Cursor::new(autosave), None).await.unwrap();
        assert!(saved.data.num_splats() > 0);
        assert_eq!(saved.data.sh_coeffs.as_ref().unwrap().len(), saved.data.num_splats() * 48);
        assert_eq!(std::fs::read_dir(&ckpt_dir).unwrap().count(), 1);

        // Exercise real GPU cleanup and the new stream on the same device. The
        // failure itself is injected, so no live adapter needs to be exhausted.
        let previous_stream = *engine.inner.stream.lock().unwrap();
        let mut interrupted = ActiveSession::new(&req, None);
        interrupted.last_checkpoint = Some((100, ckpt_dir.join("export_100.ply")));
        interrupted.last_memory_sample = Some("reserved=42MiB".into());
        *engine.inner.active.lock().unwrap() = Some(interrupted);
        let inner = engine.inner.clone();
        engine.inner.actor.run(move || async move {
            record_gpu_failure(&inner, "stage_b_001", "preview", "The bytes were never written");
            supervise_session(&inner, "stage_b_001", async {
                panic!("Failed to read counts: Memory location was never initialized");
            }).await;
        }).await;
        assert_ne!(*engine.inner.stream.lock().unwrap(), previous_stream);
        let mut failures = Vec::new();
        let mut reset = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                EngineEvent::Log { line, .. } if line.contains("GPU first error") => failures.push(line),
                EngineEvent::Log { line, .. } if line.contains("GPU reset") => {
                    reset = line.contains("cleanup_ok=true");
                }
                EngineEvent::StateChanged { state } if state.status == EngineStatus::Failed => {
                    assert!(reset, "stream cleanup must precede the terminal event");
                    assert_eq!(state.error_stage.as_deref(), Some("gpu_execution"));
                    assert!(state.message.contains("第 100 步恢复"));
                }
                _ => {}
            }
        }
        assert!(reset);
        assert_eq!(failures.len(), 1);
        assert!(failures[0].contains("source=preview") && failures[0].contains("reserved=42MiB"));

        // Resume the rolling checkpoint, pause in memory, then cross a refinement.
        std::fs::copy(ckpt_dir.join("export_100.ply"), req.dataset_dir.join("init.ply")).unwrap();
        let resumed = TrainRequest {
            session_id: "stage_b_resume".into(),
            output_ply_path: base.join("resumed.ply"),
            max_iterations: 220,
            max_resolution: 48,
            max_splats: saved.data.num_splats() as u32,
            start_iter: 100,
            resume_config: Some(resolved.unwrap()),
            ..req
        };
        engine.start(resumed).unwrap();
        let mut paused = false;
        tokio::time::timeout(Duration::from_secs(120), async {
            loop {
                match rx.recv().await.unwrap() {
                    EngineEvent::StateChanged { state } if state.status.is_terminal() => {
                        assert_eq!(state.status, EngineStatus::Completed, "{}", state.message);
                        assert_eq!(state.metrics.iter, 220);
                        assert!(state.metrics.splat_count as usize <= saved.data.num_splats());
                        break;
                    }
                    EngineEvent::StateChanged { state } if state.status == EngineStatus::Running && !paused => {
                        assert_eq!(state.metrics.iter, 100);
                        assert_eq!(state.metrics.splat_count as usize, saved.data.num_splats());
                        engine.pause("stage_b_resume").unwrap();
                    }
                    EngineEvent::StateChanged { state } if state.status == EngineStatus::Paused => {
                        paused = true;
                        engine.resume("stage_b_resume").unwrap();
                    }
                    _ => {}
                }
            }
        }).await.expect("resumed training stalled");
        assert!(paused);

        // Verify PLY can be loaded back by brush-serde
        let ply_bytes = std::fs::read(&out_ply).unwrap();
        let parsed = load_splat_from_ply(Cursor::new(ply_bytes), None)
            .await
            .expect("PLY must parse");
        assert!(parsed.data.num_splats() > 0);

        // Verify GPU-side preview sampling + min_scale folding works on real Splats
        let (dev, _) = ensure_actor_device(&engine.inner).await.unwrap();
        let coeffs = parsed.data.sh_coeffs.clone().unwrap();
        let splats: Splats = parsed.data.into_splats(&dev, SplatRenderMode::Default);
        let encoded = brush_serde::splat_to_ply(splats.clone(), None).await.unwrap();
        let roundtrip = load_splat_from_ply(Cursor::new(encoded), None).await.unwrap();
        assert!(roundtrip.data.sh_coeffs.unwrap() == coeffs, "SH coefficients changed in PLY roundtrip");
        let mut cache = PreviewSampleCache::default();
        let preview = sample_splats_for_preview(
            &splats,
            &mut cache,
            &PreviewConfig::default(),
            "stage_b_001",
            1,
            100,
            Some(1.0),
            None,
        )
        .await
        .unwrap()
        .expect("should encode preview frame");
        let decoded = decode_preview_frame(&preview.bytes).unwrap();
        assert_eq!(decoded.header.point_count, splats.num_splats());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    #[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
    async fn test_native_checkpoint_continues_from_saved_model_and_iteration() {
        let base = std::env::temp_dir().join(format!("brush_resume_gpu_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let dataset = base.join("dataset");
        std::fs::create_dir_all(dataset.join("images")).unwrap();
        write_minimal_rgb_png(&dataset.join("images/frame.png"), 32, 32, &vec![128; 32 * 32 * 3]);
        std::fs::write(dataset.join("transforms.json"), serde_json::to_vec(&serde_json::json!({
            "fl_x": 30.0, "fl_y": 30.0, "cx": 16.0, "cy": 16.0, "w": 32, "h": 32,
            "frames": [{"file_path": "images/frame.png", "transform_matrix": [
                [1.0,0.0,0.0,0.0], [0.0,1.0,0.0,0.0], [0.0,0.0,1.0,3.0], [0.0,0.0,0.0,1.0]]}]
        })).unwrap()).unwrap();
        // A small, fully specified trained-style PLY makes a reinitialization visible in the count.
        let mut ply = "ply\nformat ascii 1.0\nelement vertex 3\n".to_string();
        for prop in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] {
            ply.push_str(&format!("property float {prop}\n"));
        }
        ply.push_str("end_header\n-0.1 0 0 0 0 0 1 -2 -2 -2 1 0 0 0\n0.1 0 0 0 0 0 1 -2 -2 -2 1 0 0 0\n0 0.1 0 0 0 0 1 -2 -2 -2 1 0 0 0\n");
        std::fs::write(dataset.join("init.ply"), ply).unwrap();
        let (engine, mut events) = BrushEngine::with_channel();
        let mut request = TrainRequest {
            session_id: "checkpoint_source".into(), dataset_dir: dataset.clone(),
            checkpoint_dir: base.join("checkpoints"), output_ply_path: base.join("source.ply"),
            max_iterations: 500, max_resolution: 32, max_splats: 100,
            sh_degree: 0, eval_every: 100, eval_split_every: None, seed: Some(42),
            extra_args: String::new(), resume_config: None, start_iter: 0,
            eval_dataset_dir: None, sample_memory_every: None,
            preserve_checkpoints: false, checkpoint_interval: None,
        };
        let mut config = None;
        for run in 0..2 {
            engine.start(request.clone()).unwrap();
            engine.set_preview_config(&PreviewUpdateRequest {
                session_id: request.session_id.clone(), enabled: Some(false), max_points: None,
                max_hz: None, max_bytes: None, sh_degree: None,
            }).unwrap();
            let mut saw_restored_state = false;
            let terminal = tokio::time::timeout(Duration::from_secs(120), async {
                loop {
                    match events.recv().await.expect("engine event stream") {
                        EngineEvent::ConfigResolved { resolved_config, .. } => config = Some(resolved_config),
                        EngineEvent::StateChanged { state }
                            if state.session_id == request.session_id && state.status.is_terminal() => break state,
                        EngineEvent::StateChanged { state } if state.status == EngineStatus::Running && run == 1 => {
                            assert_eq!(state.metrics.iter, request.start_iter);
                            assert_eq!(state.metrics.splat_count, 3);
                            saw_restored_state = true;
                        }
                        EngineEvent::Progress { state } if run == 0 && state.metrics.iter >= 5 => {
                            break engine.cancel(&request.session_id, "test stop").await.unwrap().state;
                        }
                        EngineEvent::Progress { state } if run == 1 => {
                            assert!(state.metrics.iter > request.start_iter);
                        }
                        _ => {}
                    }
                }
            }).await.expect("training must not stall");
            if run == 0 {
                assert_eq!(terminal.status, EngineStatus::Cancelled, "{}", terminal.message);
                let step = terminal.metrics.iter;
                assert!((5..request.max_iterations).contains(&step));
                let checkpoint = request.checkpoint_dir.join(format!("export_{step}.ply"));
                assert_eq!(std::fs::read_dir(&request.checkpoint_dir).unwrap().count(), 1);
                std::fs::copy(checkpoint, dataset.join("init.ply")).unwrap();
                request.session_id = "checkpoint_resumed".into();
                request.output_ply_path = base.join("resumed.ply");
                request.resume_config = config.clone();
                request.start_iter = step;
                request.max_iterations = step + 5;
            } else {
                assert_eq!(terminal.status, EngineStatus::Completed, "{}", terminal.message);
                assert_eq!(terminal.metrics.iter, request.max_iterations);
                assert!(saw_restored_state);
            }
        }
        assert!(base.join("resumed.ply").is_file());
        let _ = std::fs::remove_dir_all(&base);
    }

    fn write_minimal_rgb_png(path: &PathBuf, width: u32, height: u32, rgb: &[u8]) {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFF_FFFF;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(data: &[u8]) -> u32 {
            let mut s1: u32 = 1;
            let mut s2: u32 = 0;
            for &b in data {
                s1 = (s1 + u32::from(b)) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            (s2 << 16) | s1
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            let mut crc_in = Vec::with_capacity(4 + data.len());
            crc_in.extend_from_slice(tag);
            crc_in.extend_from_slice(data);
            out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
        }

        let mut raw = Vec::with_capacity((height as usize) * (1 + width as usize * 3));
        for y in 0..height as usize {
            raw.push(0); // filter type 0
            let row_start = y * (width as usize) * 3;
            raw.extend_from_slice(&rgb[row_start..row_start + (width as usize) * 3]);
        }

        // Uncompressed DEFLATE stored block(s) inside zlib wrapper
        let mut zlib = Vec::with_capacity(raw.len() + 64);
        zlib.push(0x78);
        zlib.push(0x01);
        let mut offset = 0usize;
        while offset < raw.len() {
            let chunk_len = (raw.len() - offset).min(65535);
            let is_last = offset + chunk_len == raw.len();
            zlib.push(if is_last { 0x01 } else { 0x00 });
            let len16 = chunk_len as u16;
            zlib.extend_from_slice(&len16.to_le_bytes());
            zlib.extend_from_slice(&(!len16).to_le_bytes());
            zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
            offset += chunk_len;
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // color type RGB
        ihdr.push(0);
        ihdr.push(0);
        ihdr.push(0);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        std::fs::write(path, png).unwrap();
    }
}
