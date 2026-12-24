use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use brush_engine::{
    BrushEngine, EngineError, EngineEvent, EngineStateSnapshot, EngineStatus, PreviewFetchResult,
    PreviewUpdateRequest, TrainRequest, probe_native_device,
};
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

use crate::process_manager::{ProcessLogPayload, ProcessManager, ProcessStatusPayload, TrainProgressPayload};
use crate::training::dataset::{
    ModelCommitParams, native_brush_version, native_build_provenance, patch_train_config_files,
    prepare_training_workspace, validate_and_commit_model, write_train_config_files,
};
use crate::training::types::{
    ControlAckDto, NativeEngineInfoDto, NativeTrainSessionDto, NativeTrainStartRequest,
    PreviewConfigDto, SetTrainingPreviewRequest, TrainingStateEventDto,
};

static SESSION_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
struct ActiveNativeMeta {
    session_id: String,
    project_dir: PathBuf,
    version_id: String,
    version_name: String,
    run_dir: PathBuf,
    model_dir: PathBuf,
    ply_path: PathBuf,
    geometry_run_id: String,
    mask_set_id: Option<String>,
    dataset_summary_json: Option<String>,
    requested_params: Value,
    initial_config: Option<Value>,
    resolved_config: Option<Value>,
    device: Option<Value>,
    last_state: Option<TrainingStateEventDto>,
    logs: Vec<String>,
}

/// Coordinates the standalone [`BrushEngine`] with Tauri events, ProcessManager slots,
/// config persistence, and SQLite model version registration.
#[derive(Clone)]
pub struct NativeTrainingCoordinator {
    engine: BrushEngine,
    inner: Arc<CoordinatorInner>,
}

#[derive(Clone)]
struct HostEventSink(Arc<dyn Fn(&str, Value) + Send + Sync>);

impl HostEventSink {
    fn emit<T: serde::Serialize>(&self, event: &str, payload: T) -> Result<(), ()> {
        if let Ok(val) = serde_json::to_value(payload) {
            (self.0)(event, val);
        }
        Ok(())
    }
}

struct CoordinatorInner {
    meta: StdMutex<Option<ActiveNativeMeta>>,
    trial_observer: StdMutex<Option<(String, mpsc::UnboundedSender<EngineEvent>)>>,
    commit_lock: AsyncMutex<()>,
    app_handle: StdMutex<Option<HostEventSink>>,
    process_manager: StdMutex<Option<ProcessManager>>,
    event_rx: StdMutex<Option<mpsc::UnboundedReceiver<EngineEvent>>>,
}

impl Default for NativeTrainingCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeTrainingCoordinator {
    pub fn new() -> Self {
        let (engine, rx) = BrushEngine::with_channel();
        Self {
            engine,
            inner: Arc::new(CoordinatorInner {
                meta: StdMutex::new(None),
                trial_observer: StdMutex::new(None),
                commit_lock: AsyncMutex::new(()),
                app_handle: StdMutex::new(None),
                process_manager: StdMutex::new(None),
                event_rx: StdMutex::new(Some(rx)),
            }),
        }
    }

    /// Bind Tauri AppHandle and ProcessManager once during app setup and launch the event pump.
    pub fn attach(&self, app: AppHandle, pm: ProcessManager) {
        let sink = HostEventSink(Arc::new(move |ev, payload| {
            let _ = app.emit(ev, payload);
        }));
        *self.inner.app_handle.lock().unwrap() = Some(sink);
        *self.inner.process_manager.lock().unwrap() = Some(pm);

        if let Some(rx) = self.inner.event_rx.lock().unwrap().take() {
            let coord = self.clone();
            tauri::async_runtime::spawn(async move {
                coord.run_event_loop(rx).await;
            });
        }
    }

    #[cfg(test)]
    pub fn start_headless_event_loop_for_test(&self) {
        if let Some(rx) = self.inner.event_rx.lock().unwrap().take() {
            let coord = self.clone();
            tokio::spawn(async move {
                coord.run_event_loop(rx).await;
            });
        }
    }

    pub async fn engine_info(&self) -> NativeEngineInfoDto {
        let prov = native_build_provenance();
        let brush_commit = prov
            .get("brushCommit")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let cubecl_commit = prov
            .get("cubeclCommit")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let cargo_lock_sha256 = prov
            .get("cargoLockSha256")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        match probe_native_device().await {
            Ok(dev) => NativeEngineInfoDto {
                compiled: true,
                available: true,
                engine: "brush-native".to_string(),
                reason: None,
                brush_version: native_brush_version().to_owned(),
                brush_commit,
                cubecl_commit,
                target_os: std::env::consts::OS.to_string(),
                target_arch: std::env::consts::ARCH.to_string(),
                cargo_lock_sha256,
                device: serde_json::to_value(dev).ok(),
            },
            Err(err) => NativeEngineInfoDto {
                compiled: true,
                available: false,
                engine: "brush-native".to_string(),
                reason: Some(err.to_string()),
                brush_version: native_brush_version().to_owned(),
                brush_commit,
                cubecl_commit,
                target_os: std::env::consts::OS.to_string(),
                target_arch: std::env::consts::ARCH.to_string(),
                cargo_lock_sha256,
                device: None,
            },
        }
    }

    pub async fn start_training(
        &self,
        app: AppHandle,
        pm: &ProcessManager,
        mut req: NativeTrainStartRequest,
    ) -> Result<NativeTrainSessionDto, String> {
        if req.max_splats == 0 {
            req.max_splats = u32::MAX;
        }
        if req.resume_max_splats == Some(0) {
            req.resume_max_splats = Some(u32::MAX);
        }
        let seq_n = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("native_{}_{}", std::process::id(), seq_n);

        // 1. Atomically reserve the global heavy-task slot before touching project files.
        pm.reserve_external_slot(
            "train",
            Some(req.project_dir.clone()),
            Some(session_id.clone()),
            Some("brush-native".to_string()),
        )
        .await?;

        let prepare_req = req.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            if let Some(selection) = &prepare_req.resume_checkpoint {
                super::checkpoints::prepare_checkpoint_resume(
                    Path::new(&prepare_req.project_dir), selection, prepare_req.max_iterations,
                    prepare_req.resume_max_splats,
                ).map(|(ws, config, iter)| (ws, Some(config), iter))
            } else {
                prepare_training_workspace(
                    &prepare_req.project_dir, prepare_req.geometry_run_id.as_deref(),
                    prepare_req.mask_set_id.as_deref(), prepare_req.use_masks.unwrap_or(false),
                ).map(|ws| (ws, None, 0))
            }
        }).await.map_err(|e| format!("准备训练输入失败: {e}")).and_then(|r| r);
        let (workspace, resume_config, start_iter) = match prepared {
            Ok(ws) => ws,
            Err(err) => {
                pm.release_slot_if_matching("train", Some(&session_id)).await;
                return Err(err);
            }
        };

        // Continue with the source run's actual settings and frozen views/masks.
        // Only explicit resume overrides may replace the frozen configuration.
        if let Some(config) = &resume_config {
            let number = |key: &str, fallback: u32| config.get(key).and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()).unwrap_or(fallback);
            req.max_resolution = req.resume_max_resolution.filter(|&n| n > 0)
                .unwrap_or_else(|| number("max-resolution", req.max_resolution));
            req.max_splats = number("max-splats", req.max_splats);
            req.sh_degree = number("sh-degree", req.sh_degree);
            req.eval_every = number("eval-every", req.eval_every);
            req.eval_split_every = config.get("eval-split-every").and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok());
            req.seed = config.get("seed").and_then(Value::as_u64);
            req.extra_args = None;
            req.use_masks = Some(workspace.mask_set_id.is_some());
        }

        pm.update_slot_run_id("train", Some(&session_id), Some(workspace.version_id.clone()))
            .await;

        let requested_params = json!({
            "geometryRunId": workspace.geometry_run_id,
            "maskSetId": workspace.mask_set_id,
            "useMasks": req.use_masks.unwrap_or(false),
            "maxIterations": req.max_iterations,
            "maxResolution": req.max_resolution,
            "maxSplats": req.max_splats,
            "shDegree": req.sh_degree,
            "evalEvery": req.eval_every,
            "evalSplitEvery": req.eval_split_every,
            "seed": req.seed,
            "extraArgs": req.extra_args.as_deref().unwrap_or(""),
            "resumeCheckpoint": req.resume_checkpoint,
            "resumeMaxSplats": req.resume_max_splats,
            "startIter": start_iter,
        });

        let build_info = native_build_provenance();
        let initial_train_cfg = json!({
            "schemaVersion": 2,
            "sessionId": session_id,
            "versionId": workspace.version_id,
            "versionName": workspace.version_name,
            "engine": "brush-native",
            "status": "prepared",
            "geometryRunId": workspace.geometry_run_id,
            "geometryEngine": workspace.geometry_engine,
            "maskSetId": workspace.mask_set_id,
            "requestedParams": requested_params,
            "datasetSummary": workspace.dataset_summary_val,
            "buildInfo": build_info,
            "resumeMode": resume_config.as_ref().map(|_| "ply-warm-start"),
            "resolvedBrushConfig": resume_config,
        });

        if let Err(err) = write_train_config_files(
            &workspace.run_dir,
            Some(&workspace.model_dir),
            &initial_train_cfg,
        ) {
            if resume_config.is_none() {
                let _ = std::fs::remove_dir_all(&workspace.model_dir);
                let _ = std::fs::remove_dir_all(&workspace.run_dir);
            } else {
                remove_resume_input(&workspace.model_dir);
            }
            pm.release_slot_if_matching("train", Some(&workspace.version_id))
                .await;
            return Err(err);
        }

        let checkpoint_dir = workspace.run_dir.join("checkpoints");
        let _ = std::fs::create_dir_all(&checkpoint_dir);

        {
            let mut guard = self.inner.meta.lock().unwrap();
            *guard = Some(ActiveNativeMeta {
                session_id: session_id.clone(),
                project_dir: workspace.project_dir.clone(),
                version_id: workspace.version_id.clone(),
                version_name: workspace.version_name.clone(),
                run_dir: workspace.run_dir.clone(),
                model_dir: workspace.model_dir.clone(),
                ply_path: workspace.ply_path.clone(),
                geometry_run_id: workspace.geometry_run_id.clone(),
                mask_set_id: workspace.mask_set_id.clone(),
                dataset_summary_json: workspace.dataset_summary_json.clone(),
                requested_params,
                initial_config: None,
                resolved_config: None,
                device: None,
                last_state: None,
                logs: Vec::new(),
            });
        }

        let train_req = TrainRequest {
            session_id: session_id.clone(),
            dataset_dir: workspace.input_dataset_dir.clone(),
            checkpoint_dir,
            output_ply_path: workspace.ply_path.clone(),
            max_iterations: req.max_iterations,
            max_resolution: req.max_resolution,
            max_splats: req.max_splats,
            sh_degree: req.sh_degree,
            eval_every: req.eval_every,
            eval_split_every: req.eval_split_every,
            seed: req.seed,
            extra_args: req.extra_args.unwrap_or_default(),
            resume_config,
            start_iter,
            eval_dataset_dir: None,
            // Sample the allocator without reading model tensors back to the CPU.
            sample_memory_every: Some(100),
            preserve_checkpoints: false,
            checkpoint_interval: None,
        };

        let start_snap = match self.engine.start(train_req) {
            Ok(snap) => snap,
            Err(err) => {
                *self.inner.meta.lock().unwrap() = None;
                if start_iter > 0 {
                    remove_resume_input(&workspace.model_dir);
                }
                let _ = patch_train_config_files(
                    &workspace.run_dir,
                    Some(&workspace.model_dir),
                    |obj| {
                        obj.insert("status".to_string(), json!("failed"));
                        obj.insert("message".to_string(), json!(err.to_string()));
                    },
                );
                pm.release_slot_if_matching("train", Some(&workspace.version_id))
                    .await;
                return Err(format!("启动原生训练引擎失败: {err}"));
            }
        };

        if start_iter > 0 {
            let _ = app.emit("process-log", ProcessLogPayload {
                stage: "train".into(), stream: "system".into(),
                line: format!("[Studio] 从第 {start_iter} 步继续到 {} 步；沿用模型版本和高斯参数，重新初始化 Adam 动量与随机状态", req.max_iterations),
            });
        }

        if req.preview_enabled.is_some()
            || req.preview_max_points.is_some()
            || req.preview_max_hz.is_some()
            || req.preview_max_bytes.is_some()
        {
            let _ = self.engine.set_preview_config(&PreviewUpdateRequest {
                session_id: session_id.clone(),
                enabled: req.preview_enabled,
                max_points: req.preview_max_points,
                max_hz: req.preview_max_hz,
                max_bytes: req.preview_max_bytes,
                sh_degree: Some(0),
            });
        }

        let _ = app.emit(
            "process-log",
            ProcessLogPayload {
                stage: "train".to_string(),
                stream: "system".to_string(),
                line: format!(
                    "[Studio] 启动原生 Rust 训练 {} ({}, 几何={}, Mask={})",
                    workspace.version_name,
                    workspace.version_id,
                    workspace.geometry_run_id,
                    workspace.mask_set_id.as_deref().unwrap_or("未启用")
                ),
            },
        );

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "train".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: format!("正在启动原生训练 {}...", workspace.version_name),
                output_artifact: Some(workspace.model_dir.to_string_lossy().to_string()),
                project_dir: Some(req.project_dir),
                run_id: Some(workspace.version_id.clone()),
                engine: Some("brush-native".to_string()),
            },
        );

        Ok(NativeTrainSessionDto {
            session_id,
            version_id: workspace.version_id,
            version_name: workspace.version_name,
            run_dir: workspace.run_dir.to_string_lossy().to_string(),
            model_dir: workspace.model_dir.to_string_lossy().to_string(),
            input_dataset_dir: workspace.input_dataset_dir.to_string_lossy().to_string(),
            ply_path: workspace.ply_path.to_string_lossy().to_string(),
            geometry_run_id: workspace.geometry_run_id,
            mask_set_id: workspace.mask_set_id,
            status: status_str(start_snap.status).to_string(),
            event_seq: start_snap.event_seq,
        })
    }

    pub fn pause_training(&self, session_id: &str) -> Result<ControlAckDto, String> {
        let ack = self
            .engine
            .pause(session_id)
            .map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    pub fn resume_training(&self, session_id: &str) -> Result<ControlAckDto, String> {
        let ack = self
            .engine
            .resume(session_id)
            .map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    pub async fn cancel_training(
        &self,
        session_id: &str,
        reason: &str,
    ) -> Result<ControlAckDto, String> {
        let _commit_guard = self.inner.commit_lock.lock().await;
        let ack = self
            .engine
            .cancel(session_id, reason)
            .await
            .map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    /// Start a single LS queue block session on the shared actor thread, forwarding all
    /// `EngineEvent`s for `req.session_id` to `event_tx` without modifying `ActiveNativeMeta`.
    pub fn start_ls_block_session(
        &self,
        req: TrainRequest,
        event_tx: mpsc::UnboundedSender<EngineEvent>,
    ) -> Result<EngineStateSnapshot, String> {
        let sid = req.session_id.clone();
        {
            let mut guard = self.inner.trial_observer.lock().unwrap();
            if guard.is_some() {
                return Err("已有正在运行的大场景块会话或试训会话".to_string());
            }
            *guard = Some((sid.clone(), event_tx));
        }
        let res = self.engine.start(req).map_err(map_engine_err);
        if res.is_err() {
            let mut guard = self.inner.trial_observer.lock().unwrap();
            if guard.as_ref().is_some_and(|(s, _)| s == &sid) {
                *guard = None;
            }
        }
        res
    }

    pub fn clear_ls_session_observer(&self, session_id: &str) {
        if let Ok(mut guard) = self.inner.trial_observer.lock() {
            if guard.as_ref().is_some_and(|(s, _)| s == session_id) {
                *guard = None;
            }
        }
    }

    pub fn pause_ls_session(&self, session_id: &str) -> Result<ControlAckDto, String> {
        let ack = self.engine.pause(session_id).map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    pub fn resume_ls_session(&self, session_id: &str) -> Result<ControlAckDto, String> {
        let ack = self.engine.resume(session_id).map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    pub async fn cancel_ls_session(&self, session_id: &str, reason: &str) -> Result<ControlAckDto, String> {
        let ack = self.engine.cancel(session_id, reason).await.map_err(map_engine_err)?;
        Ok(self.map_ack(ack))
    }

    pub fn set_ls_session_preview(&self, session_id: &str, enabled: bool) -> Result<(), String> {
        self.engine
            .set_preview_config(&PreviewUpdateRequest {
                session_id: session_id.to_string(),
                enabled: Some(enabled),
                max_points: None,
                max_hz: None,
                max_bytes: None,
                sh_degree: None,
            })
            .map(|_| ())
            .map_err(map_engine_err)
    }

    /// Run an isolated BrushEngine session (used by LS-P0-08 trials) on the shared
    /// actor thread without creating `model_versions` or touching `ActiveNativeMeta`.
    pub async fn run_isolated_trial_session(
        &self,
        req: TrainRequest,
    ) -> Result<EngineStateSnapshot, String> {
        struct ObserverGuard {
            inner: Arc<CoordinatorInner>,
            sid: String,
        }
        impl Drop for ObserverGuard {
            fn drop(&mut self) {
                if let Ok(mut g) = self.inner.trial_observer.lock() {
                    if g.as_ref().is_some_and(|(s, _)| s == &self.sid) {
                        *g = None;
                    }
                }
            }
        }

        let sid = req.session_id.clone();
        let (tx, mut rx) = mpsc::unbounded_channel();
        {
            let mut guard = self.inner.trial_observer.lock().unwrap();
            if guard.is_some() {
                return Err("已有正在运行的隔离试训会话".to_string());
            }
            *guard = Some((sid.clone(), tx));
        }
        let _guard = ObserverGuard {
            inner: self.inner.clone(),
            sid: sid.clone(),
        };

        self.engine.start(req).map_err(map_engine_err)?;
        let _ = self.engine.set_preview_config(&PreviewUpdateRequest {
            session_id: sid.clone(),
            enabled: Some(false),
            max_points: None,
            max_hz: None,
            max_bytes: None,
            sh_degree: None,
        });

        while let Some(ev) = rx.recv().await {
            if let EngineEvent::StateChanged { state } = ev {
                if state.session_id == sid && state.status.is_terminal() {
                    return Ok(state);
                }
            }
        }
        Err("隔离试训事件流意外终止".to_string())
    }

    /// Cancel whichever native session is currently active (used by `stop_active_process`).
    pub async fn cancel_active_if_any(&self, reason: &str) -> Result<bool, String> {
        let trial_sid = {
            let guard = self.inner.trial_observer.lock().unwrap();
            guard.as_ref().map(|(s, _)| s.clone())
        };
        if let Some(tsid) = trial_sid {
            let _ = self.engine.cancel(&tsid, reason).await.map_err(map_engine_err)?;
            return Ok(true);
        }

        let sid = {
            let guard = self.inner.meta.lock().unwrap();
            let Some(meta) = guard.as_ref() else {
                return Ok(false);
            };
            if meta
                .last_state
                .as_ref()
                .is_some_and(|s| matches!(s.status.as_str(), "completed" | "cancelled" | "failed" | "interrupted"))
            {
                return Ok(false);
            }
            meta.session_id.clone()
        };
        let _ = self.cancel_training(&sid, reason).await?;
        Ok(true)
    }

    /// Best-effort bounded cancellation on application exit (never force-kills the GPU thread).
    pub fn cancel_on_app_exit(&self) {
        let trial_sid = self
            .inner
            .trial_observer
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|(s, _)| s.clone()));
        let sid = trial_sid.or_else(|| {
            let Ok(guard) = self.inner.meta.try_lock() else {
                return None;
            };
            let meta = guard.as_ref()?;
            if meta
                .last_state
                .as_ref()
                .is_some_and(|s| matches!(s.status.as_str(), "completed" | "cancelled" | "failed" | "interrupted"))
            {
                return None;
            }
            Some(meta.session_id.clone())
        });
        let Some(sid) = sid else {
            return;
        };

        let engine = self.engine.clone();
        let _ = std::thread::Builder::new()
            .name("brush-exit-cleanup".to_string())
            .spawn(move || {
                if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    let _ = rt.block_on(tokio::time::timeout(
                        std::time::Duration::from_secs(2),
                        engine.cancel(&sid, "应用退出，正在停止原生训练"),
                    ));
                }
            })
            .and_then(|h| Ok(h.join()));
    }

    pub fn get_training_state(&self, session_id: Option<&str>) -> Option<TrainingStateEventDto> {
        let snap = self.engine.get_state(session_id)?;
        let guard = self.inner.meta.lock().unwrap();
        let meta = guard.as_ref()?;
        if meta.session_id != snap.session_id {
            return None;
        }
        // Prefer coordinator's last_state if it has persisted completion/failure state.
        if let Some(ref ls) = meta.last_state {
            if ls.session_id == snap.session_id
                && matches!(ls.status.as_str(), "completed" | "failed" | "cancelled")
            {
                return Some(ls.clone());
            }
        }
        Some(map_snapshot_to_dto(&snap, meta))
    }

    pub fn set_training_preview(
        &self,
        req: SetTrainingPreviewRequest,
    ) -> Result<PreviewConfigDto, String> {
        let cfg = self
            .engine
            .set_preview_config(&PreviewUpdateRequest {
                session_id: req.session_id,
                enabled: req.enabled,
                max_points: req.max_points,
                max_hz: req.max_hz,
                max_bytes: req.max_bytes,
                sh_degree: req.sh_degree,
            })
            .map_err(map_engine_err)?;
        Ok(PreviewConfigDto {
            enabled: cfg.enabled,
            max_points: cfg.max_points,
            max_hz: cfg.max_hz,
            max_bytes: cfg.max_bytes,
            sh_degree: cfg.sh_degree,
        })
    }

    pub fn get_training_preview(
        &self,
        session_id: &str,
        last_seen_seq: u64,
    ) -> Result<Vec<u8>, String> {
        match self
            .engine
            .get_preview_frame(session_id, last_seen_seq)
            .map_err(map_engine_err)?
        {
            PreviewFetchResult::Frame(frame) => Ok(frame.bytes),
            PreviewFetchResult::NoNewFrame => Ok(Vec::new()),
        }
    }

    fn map_ack(&self, ack: brush_engine::ControlAck) -> ControlAckDto {
        let state_dto = {
            let guard = self.inner.meta.lock().unwrap();
            guard
                .as_ref()
                .filter(|m| m.session_id == ack.session_id)
                .map(|m| map_snapshot_to_dto(&ack.state, m))
        };
        ControlAckDto {
            accepted: ack.accepted,
            session_id: ack.session_id,
            status: status_str(ack.status).to_string(),
            message: ack.message,
            state: state_dto,
        }
    }

    async fn run_event_loop(self, mut rx: mpsc::UnboundedReceiver<EngineEvent>) {
        while let Some(ev) = rx.recv().await {
            self.handle_engine_event(ev).await;
        }
    }

    async fn handle_engine_event(&self, ev: EngineEvent) {
        let app_opt = self.inner.app_handle.lock().unwrap().clone();
        let pm_opt = self.inner.process_manager.lock().unwrap().clone();

        // Forward events belonging to an active isolated LS trial session without touching formal model state.
        let ev_sid = match &ev {
            EngineEvent::StateChanged { state } | EngineEvent::Progress { state } => &state.session_id,
            EngineEvent::Eval { session_id, .. }
            | EngineEvent::Refine { session_id, .. }
            | EngineEvent::ConfigResolved { session_id, .. }
            | EngineEvent::Log { session_id, .. }
            | EngineEvent::Warning { session_id, .. }
            | EngineEvent::CheckpointSaved { session_id, .. } => session_id,
        };
        let trial_tx = {
            let guard = self.inner.trial_observer.lock().unwrap();
            guard
                .as_ref()
                .filter(|(sid, _)| sid == ev_sid)
                .map(|(_, tx)| tx.clone())
        };
        if let Some(tx) = trial_tx {
            if let Some(ref app) = app_opt {
                match &ev {
                    EngineEvent::StateChanged { state } => {
                        let _ = app.emit(
                            "process-log",
                            ProcessLogPayload {
                                stage: "ls_trial".to_string(),
                                stream: "system".to_string(),
                                line: format!("[LS Trial {}] {} - {}", state.session_id, state.phase_label, state.message),
                            },
                        );
                    }
                    EngineEvent::Log { stream, line, .. } => {
                        let _ = app.emit(
                            "process-log",
                            ProcessLogPayload {
                                stage: "ls_trial".to_string(),
                                stream: stream.clone(),
                                line: line.clone(),
                            },
                        );
                    }
                    EngineEvent::Warning { message, .. } => {
                        let _ = app.emit(
                            "process-log",
                            ProcessLogPayload {
                                stage: "ls_trial".to_string(),
                                stream: "stderr".to_string(),
                                line: format!("[LS Trial Warning] {message}"),
                            },
                        );
                    }
                    _ => {}
                }
            }
            let _ = tx.send(ev);
            return;
        }

        match ev {
            EngineEvent::ConfigResolved {
                session_id,
                initial_config,
                resolved_config,
                device,
                ..
            } => {
                let dev_val = serde_json::to_value(&device).unwrap_or(Value::Null);
                let paths = {
                    let mut guard = self.inner.meta.lock().unwrap();
                    if let Some(meta) = guard.as_mut() {
                        if meta.session_id == session_id {
                            meta.initial_config = Some(initial_config.clone());
                            meta.resolved_config = Some(resolved_config.clone());
                            meta.device = Some(dev_val.clone());
                            Some((meta.run_dir.clone(), meta.model_dir.clone()))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some((run_dir, model_dir)) = paths {
                    let _ = patch_train_config_files(&run_dir, Some(&model_dir), |obj| {
                        obj.insert("status".to_string(), json!("running"));
                        obj.insert("nativeDevice".to_string(), dev_val);
                        obj.insert("initialBrushConfig".to_string(), initial_config);
                        obj.insert("resolvedBrushConfig".to_string(), resolved_config);
                    });
                }
            }
            EngineEvent::StateChanged { state } => {
                let Some(mut dto) = self.update_meta_state(&state) else {
                    return;
                };

                match state.status {
                    EngineStatus::Completed => {
                        let _commit_guard = self.inner.commit_lock.lock().await;
                        // Check if cancellation won before commit
                        let current_meta = self.inner.meta.lock().unwrap().clone();
                        let Some(meta) = current_meta.filter(|m| m.session_id == state.session_id) else {
                            return;
                        };

                        if meta.requested_params["resumeCheckpoint"].is_object() {
                            remove_resume_input(&meta.model_dir);
                        }
                        let commit_res = self.perform_final_commit(&meta, &state).await;
                        match commit_res {
                            Ok((ply_bytes, ply_sha256, vertex_count, cleaned_ckpt_bytes)) => {
                                dto.splat_count = vertex_count;
                                dto.message = format!(
                                    "原生训练 {} 完成 ({} 点, {:.2} MB)",
                                    meta.version_name,
                                    vertex_count,
                                    ply_bytes as f64 / (1024.0 * 1024.0)
                                );
                                self.set_meta_last_state(&state.session_id, dto.clone());
                                let tail = if cleaned_ckpt_bytes > 0 {
                                    format!(
                                        "[Studio] 完成提交: sha256={ply_sha256}\n[Studio] 已清理中间训练快照 checkpoints ({:.2} MB)",
                                        cleaned_ckpt_bytes as f64 / (1024.0 * 1024.0)
                                    )
                                } else {
                                    format!("[Studio] 完成提交: sha256={ply_sha256}")
                                };
                                self.flush_run_log(&meta, Some(&tail));

                                if let Some(ref app) = app_opt {
                                    let _ = app.emit("training-state", &dto);
                                    let _ = app.emit(
                                        "process-log",
                                        ProcessLogPayload {
                                            stage: "train".to_string(),
                                            stream: "system".to_string(),
                                            line: format!(
                                                "[brush-native] 已保存并登记 {} ({:.2} MB, {} 点)",
                                                meta.ply_path.display(),
                                                ply_bytes as f64 / (1024.0 * 1024.0),
                                                vertex_count
                                            ),
                                        },
                                    );
                                    if cleaned_ckpt_bytes > 0 {
                                        let _ = app.emit(
                                            "process-log",
                                            ProcessLogPayload {
                                                stage: "train".to_string(),
                                                stream: "system".to_string(),
                                                line: format!(
                                                    "[Studio] 已清理中间训练快照 checkpoints ({:.2} MB)",
                                                    cleaned_ckpt_bytes as f64 / (1024.0 * 1024.0)
                                                ),
                                            },
                                        );
                                    }
                                    let _ = app.emit(
                                        "process-status",
                                        ProcessStatusPayload {
                                            stage: "train".to_string(),
                                            status: "completed".to_string(),
                                            exit_code: Some(0),
                                            message: dto.message.clone(),
                                            output_artifact: Some(
                                                meta.ply_path.to_string_lossy().to_string(),
                                            ),
                                            project_dir: Some(
                                                meta.project_dir.to_string_lossy().to_string(),
                                            ),
                                            run_id: Some(meta.version_id.clone()),
                                            engine: Some("brush-native".to_string()),
                                        },
                                    );
                                }
                            }
                            Err(err_msg) => {
                                dto.status = "failed".to_string();
                                dto.phase_label = "模型登记失败".to_string();
                                dto.error_stage = Some("persistence".to_string());
                                dto.message = format!("训练完成但模型登记失败: {err_msg}");
                                self.set_meta_last_state(&state.session_id, dto.clone());
                                self.flush_run_log(&meta, Some(&format!("[Studio Error] {err_msg}")));

                                if let Some(ref app) = app_opt {
                                    let _ = app.emit("training-state", &dto);
                                    let _ = app.emit(
                                        "process-log",
                                        ProcessLogPayload {
                                            stage: "train".to_string(),
                                            stream: "stderr".to_string(),
                                            line: format!("[brush-native Error] {}", dto.message),
                                        },
                                    );
                                    let _ = app.emit(
                                        "process-status",
                                        ProcessStatusPayload {
                                            stage: "train".to_string(),
                                            status: "failed".to_string(),
                                            exit_code: Some(1),
                                            message: dto.message.clone(),
                                            output_artifact: None,
                                            project_dir: Some(
                                                meta.project_dir.to_string_lossy().to_string(),
                                            ),
                                            run_id: Some(meta.version_id.clone()),
                                            engine: Some("brush-native".to_string()),
                                        },
                                    );
                                }
                            }
                        }

                        if let Some(ref pm) = pm_opt {
                            pm.release_slot_if_matching("train", Some(&meta.version_id))
                                .await;
                        }
                    }
                    EngineStatus::Cancelled | EngineStatus::Failed => {
                        let meta_opt = self.inner.meta.lock().unwrap().clone();
                        if let Some(meta) = meta_opt.filter(|m| m.session_id == state.session_id) {
                            if meta.requested_params["resumeCheckpoint"].is_object() {
                                remove_resume_input(&meta.model_dir);
                            }
                            let mut saved_model = None;
                            let start = meta.requested_params["startIter"].as_u64().unwrap_or(0);
                            if state.status == EngineStatus::Cancelled && u64::from(state.metrics.iter) > start {
                                let _commit_guard = self.inner.commit_lock.lock().await;
                                let source = meta.run_dir.join("checkpoints")
                                    .join(format!("export_{}.ply", state.metrics.iter));
                                let target = meta.ply_path.clone();
                                let staged = tokio::task::spawn_blocking(move || {
                                    super::checkpoints::stage_resume_ply(&source, &target)
                                }).await.map_err(|error| error.to_string()).and_then(|result| result);
                                let committed = match staged {
                                    Ok(()) => self.perform_final_commit(&meta, &state).await.map(|_| ()),
                                    Err(error) => Err(error),
                                };
                                match committed {
                                    Ok(()) => saved_model = Some(meta.ply_path.to_string_lossy().to_string()),
                                    Err(error) => {
                                        dto.status = "failed".into();
                                        dto.error_stage = Some("commit".into());
                                        dto.message = format!("模型登记失败: {error}");
                                    }
                                }
                            }
                            let status_val = dto.status.clone();
                            let msg_val = dto.message.clone();
                            let stage_val = dto.error_stage.clone();
                            let _ = patch_train_config_files(
                                &meta.run_dir,
                                Some(&meta.model_dir),
                                |obj| {
                                    obj.insert("status".to_string(), json!(status_val));
                                    obj.insert("message".to_string(), json!(msg_val));
                                    if let Some(st) = stage_val {
                                        obj.insert("errorStage".to_string(), json!(st));
                                    }
                                },
                            );
                            self.flush_run_log(&meta, Some(&format!("[Studio] {}: {}", dto.status, dto.message)));

                            if let Some(ref app) = app_opt {
                                let _ = app.emit("training-state", &dto);
                                let _ = app.emit(
                                    "process-log",
                                    ProcessLogPayload {
                                        stage: "train".to_string(),
                                        stream: if dto.status == "failed" { "stderr" } else { "system" }
                                            .to_string(),
                                        line: format!("[brush-native] {}", dto.message),
                                    },
                                );
                                let _ = app.emit(
                                    "process-status",
                                    ProcessStatusPayload {
                                        stage: "train".to_string(),
                                        status: dto.status.clone(),
                                        exit_code: if dto.status == "failed" { Some(1) } else { None },
                                        message: dto.message.clone(),
                                        output_artifact: saved_model,
                                        project_dir: Some(
                                            meta.project_dir.to_string_lossy().to_string(),
                                        ),
                                        run_id: Some(meta.version_id.clone()),
                                        engine: Some("brush-native".to_string()),
                                    },
                                );
                            }

                            if let Some(ref pm) = pm_opt {
                                pm.release_slot_if_matching("train", Some(&meta.version_id))
                                    .await;
                            }
                        }
                    }
                    _ => {
                        if let Some(ref app) = app_opt {
                            let _ = app.emit("training-state", &dto);
                        }
                    }
                }
            }
            EngineEvent::Progress { state } => {
                let Some(dto) = self.update_meta_state(&state) else {
                    return;
                };
                if let Some(ref app) = app_opt {
                    let _ = app.emit("training-state", &dto);
                    let speed = dto.steps_per_sec.map(|s| format!("{s:.1} it/s"));
                    let eta = dto.eta_secs.map(format_eta);
                    let _ = app.emit(
                        "train-progress",
                        TrainProgressPayload {
                            step: u64::from(dto.iter),
                            total_steps: u64::from(dto.total_iters),
                            percent: dto.percent,
                            loss: None, // Section 7: TrainStep exposes no per-step loss; keep None.
                            psnr: dto.last_psnr.map(f64::from),
                            iter_ms: dto.iter_ms,
                            speed,
                            eta,
                            raw_line: format!("Step {}/{}", dto.iter, dto.total_iters),
                        },
                    );
                }
            }
            // The engine also emits a formatted Log event for each evaluation.
            EngineEvent::Eval { .. } => {}
            EngineEvent::Refine {
                session_id,
                iter,
                splat_count,
                ..
            } => {
                let line = format!("[brush-native Refine @ {iter}] splats={splat_count}");
                self.push_log_line(&session_id, &line);
            }
            EngineEvent::Log {
                session_id,
                stream,
                line,
                ..
            } => {
                self.push_log_line(&session_id, &line);
                if let Some(ref app) = app_opt {
                    let _ = app.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "train".to_string(),
                            stream,
                            line,
                        },
                    );
                }
            }
            EngineEvent::Warning {
                session_id,
                message,
                ..
            } => {
                let line = format!("[brush-native Warning] {message}");
                self.push_log_line(&session_id, &line);
                if let Some(ref app) = app_opt {
                    let _ = app.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "train".to_string(),
                            stream: "stderr".to_string(),
                            line,
                        },
                    );
                }
            }
            EngineEvent::CheckpointSaved {
                session_id,
                step,
                num_splats,
                file_size_bytes,
                ..
            } => {
                self.push_log_line(
                    &session_id,
                    &format!(
                        "[brush-native Checkpoint @ {step}] splats={num_splats}, bytes={file_size_bytes}"
                    ),
                );
            }
        }
    }

    async fn perform_final_commit(
        &self,
        meta: &ActiveNativeMeta,
        state: &EngineStateSnapshot,
    ) -> Result<(u64, String, u32, u64), String> {
        let meta_c = meta.clone();
        let total_steps = u64::from(state.metrics.iter);
        let elapsed_secs = (state.metrics.elapsed_ms as f64) / 1000.0;
        let final_splats = state.metrics.splat_count;
        let final_sh = state.metrics.sh_degree;
        let train_views = state.metrics.train_views;
        let eval_views = state.metrics.eval_views;
        let scene_scale = state.metrics.scene_scale;
        let up_axis = state.metrics.up_axis;
        let last_psnr = state.metrics.last_psnr;
        let last_ssim = state.metrics.last_ssim;

        let build_info = native_build_provenance();
        let tool_versions = json!({
            "engine": "brush-native",
            "buildInfo": build_info,
            "nativeDevice": meta_c.device,
            "geometryRunId": meta_c.geometry_run_id,
            "maskSetId": meta_c.mask_set_id,
            "requestedParams": meta_c.requested_params,
            "initialBrushConfig": meta_c.initial_config,
            "resolvedBrushConfig": meta_c.resolved_config,
            "elapsedSecs": (elapsed_secs * 100.0).round() / 100.0,
            "finalSplatCount": final_splats,
            "finalShDegree": final_sh,
            "trainViews": train_views,
            "evalViews": eval_views,
            "sceneScale": scene_scale,
            "upAxis": up_axis,
            "lastPsnr": last_psnr,
            "lastSsim": last_ssim,
        });
        let tool_versions_json = serde_json::to_string(&tool_versions).ok();

        tokio::task::spawn_blocking(move || {
            let (ply_bytes, ply_sha256, vertex_count) =
                validate_and_commit_model(ModelCommitParams {
                    project_dir: &meta_c.project_dir,
                    version_id: &meta_c.version_id,
                    version_name: &meta_c.version_name,
                    engine: "brush-native",
                    run_dir: &meta_c.run_dir,
                    model_dir: Some(&meta_c.model_dir),
                    ply_path: &meta_c.ply_path,
                    total_steps,
                    final_loss: None,
                    geometry_run_id: &meta_c.geometry_run_id,
                    mask_set_id: meta_c.mask_set_id.as_deref(),
                    dataset_summary_json: meta_c.dataset_summary_json.as_deref(),
                    tool_versions_json: tool_versions_json.as_deref(),
                })?;
            let cleaned_ckpt_bytes = cleanup_training_checkpoints(&meta_c.run_dir);
            Ok((ply_bytes, ply_sha256, vertex_count, cleaned_ckpt_bytes))
        })
        .await
        .map_err(|e| format!("模型提交任务异常: {e}"))?
    }

    fn update_meta_state(&self, snap: &EngineStateSnapshot) -> Option<TrainingStateEventDto> {
        let mut guard = self.inner.meta.lock().unwrap();
        let meta = guard.as_mut()?;
        if meta.session_id != snap.session_id {
            return None;
        }
        let dto = map_snapshot_to_dto(snap, meta);
        meta.last_state = Some(dto.clone());
        Some(dto)
    }

    fn set_meta_last_state(&self, session_id: &str, dto: TrainingStateEventDto) {
        let mut guard = self.inner.meta.lock().unwrap();
        if let Some(meta) = guard.as_mut() {
            if meta.session_id == session_id {
                meta.last_state = Some(dto);
            }
        }
    }

    fn push_log_line(&self, session_id: &str, line: &str) {
        crate::app_logger::log_line("train", "brush", line);
        let mut guard = self.inner.meta.lock().unwrap();
        if let Some(meta) = guard.as_mut() {
            if meta.session_id == session_id {
                if meta.logs.len() >= 1000 {
                    meta.logs.remove(0);
                }
                meta.logs.push(line.to_string());
            }
        }
    }

    fn flush_run_log(&self, meta: &ActiveNativeMeta, tail_line: Option<&str>) {
        let mut lines = meta.logs.clone();
        if let Some(tail) = tail_line {
            lines.push(tail.to_string());
        }
        let log_path = meta.run_dir.join("train.log");
        let _ = std::fs::write(log_path, lines.join("\n"));
    }
}

fn map_snapshot_to_dto(
    snap: &EngineStateSnapshot,
    meta: &ActiveNativeMeta,
) -> TrainingStateEventDto {
    TrainingStateEventDto {
        session_id: snap.session_id.clone(),
        project_dir: meta.project_dir.to_string_lossy().to_string(),
        run_id: meta.version_id.clone(),
        version_id: meta.version_id.clone(),
        version_name: meta.version_name.clone(),
        engine: "brush-native".to_string(),
        event_seq: snap.event_seq.clone(),
        status: status_str(snap.status).to_string(),
        phase_label: snap.phase_label.clone(),
        message: snap.message.clone(),
        error_stage: snap.error_stage.clone(),
        output_ply_path: snap.output_ply_path.clone(),
        iter: snap.metrics.iter,
        total_iters: snap.metrics.total_iters,
        percent: snap.metrics.percent,
        splat_count: snap.metrics.splat_count,
        gpu_in_use_bytes: snap.metrics.gpu_in_use_bytes,
        gpu_reserved_bytes: snap.metrics.gpu_reserved_bytes,
        gpu_peak_in_use_bytes: snap.metrics.gpu_peak_in_use_bytes,
        sh_degree: snap.metrics.sh_degree,
        scene_scale: snap.metrics.scene_scale,
        up_axis: snap.metrics.up_axis,
        train_views: snap.metrics.train_views,
        eval_views: snap.metrics.eval_views,
        last_psnr: snap.metrics.last_psnr,
        last_ssim: snap.metrics.last_ssim,
        iter_ms: snap.metrics.iter_ms,
        steps_per_sec: snap.metrics.steps_per_sec,
        eta_secs: snap.metrics.eta_secs,
        elapsed_ms: snap.metrics.elapsed_ms,
        lod_progress: snap.metrics.lod_progress,
        device: snap
            .device
            .as_ref()
            .and_then(|d| serde_json::to_value(d).ok()),
        preview_enabled: snap.preview_enabled,
        preview_max_points: snap.preview_max_points,
        preview_max_hz: snap.preview_max_hz,
        preview_max_bytes: snap.preview_max_bytes,
        last_preview_seq: snap.last_preview_seq,
    }
}

fn status_str(status: EngineStatus) -> &'static str {
    match status {
        EngineStatus::Preparing => "preparing",
        EngineStatus::Loading => "loading",
        EngineStatus::Running => "running",
        EngineStatus::Pausing => "pausing",
        EngineStatus::Paused => "paused",
        EngineStatus::Cancelling => "cancelling",
        EngineStatus::Exporting => "exporting",
        EngineStatus::Completed => "completed",
        EngineStatus::Cancelled => "cancelled",
        EngineStatus::Failed => "failed",
        EngineStatus::Interrupted => "interrupted",
    }
}

fn map_engine_err(err: EngineError) -> String {
    match err {
        EngineError::SessionBusy => "BUSY:已有正在运行的任务，请先等待停止确认".to_string(),
        EngineError::SessionMismatch { expected, actual } => {
            format!("SESSION_EXPIRED:会话已过期或不存在 (active={expected:?}, req={actual})")
        }
        EngineError::InvalidState { current, action } => {
            format!("INVALID_STATE:当前状态 {} 不支持操作 {action}", status_str(current))
        }
        EngineError::DeviceUnavailable(m) => format!("DEVICE_UNAVAILABLE:{m}"),
        EngineError::ConfigRejected(m) => format!("CONFIG_REJECTED:{m}"),
        EngineError::TrainingFailed(m) => format!("TRAINING_FAILED:{m}"),
        EngineError::ExportFailed(m) => format!("EXPORT_FAILED:{m}"),
        EngineError::Cancelled => "CANCELLED:训练已取消".to_string(),
    }
}

fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return String::new();
    }
    let s = secs.round() as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let rem = s % 60;
    if h > 0 {
        format!("{h}:{m:02}:{rem:02}")
    } else {
        format!("{m}:{rem:02}")
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = entry.metadata() {
            if meta.is_dir() {
                total = total.saturating_add(dir_size_bytes(&path));
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn remove_resume_input(model_dir: &Path) {
    let path = model_dir.join("input-dataset").join("init.ply");
    if let Err(error) = std::fs::remove_file(&path) {
        if error.kind() != std::io::ErrorKind::NotFound {
            eprintln!("Could not remove temporary resume input {}: {error}", path.display());
        }
    }
}

/// Best-effort removal of intermediate `checkpoints/` after the final PLY is validated and committed.
fn cleanup_training_checkpoints(run_dir: &Path) -> u64 {
    let checkpoint_dir = run_dir.join("checkpoints");
    if !checkpoint_dir.is_dir() {
        return 0;
    }
    let bytes = dir_size_bytes(&checkpoint_dir);
    match std::fs::remove_dir_all(&checkpoint_dir) {
        Ok(()) => bytes,
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cleanup_training_checkpoints_removes_dir_and_preserves_siblings() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_native_ckpt_cleanup_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let run_dir = base.join("training").join("run_001");
        let ckpt_dir = run_dir.join("checkpoints");
        let nested_dir = ckpt_dir.join("eval_5000");
        std::fs::create_dir_all(&nested_dir).unwrap();

        std::fs::write(run_dir.join("train_config.json"), b"{}").unwrap();
        std::fs::write(ckpt_dir.join("export_05000.ply"), vec![1u8; 1024]).unwrap();
        std::fs::write(nested_dir.join("img.png"), vec![2u8; 512]).unwrap();

        let freed = cleanup_training_checkpoints(&run_dir);
        assert_eq!(freed, 1536);
        assert!(!ckpt_dir.exists());
        assert!(run_dir.join("train_config.json").is_file());

        // Idempotent when checkpoints/ does not exist.
        assert_eq!(cleanup_training_checkpoints(&run_dir), 0);

        let _ = std::fs::remove_dir_all(&base);
    }
}
