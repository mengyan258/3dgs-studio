//! Android host. All filesystem paths and frame identities stay on the native side.
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::Ordering,
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
};

use serde::Deserialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, Wry};
use tauri_plugin_capture::Camera;
use uuid::Uuid;

use crate::{
    commands::CaptureBackend,
    exporter,
    lan::{self, LanSendRequest, LanSenderJob},
    store::StagedFrame,
};

const COMMIT_QUEUE_CAPACITY: usize = 6;

struct CommitTask {
    app: AppHandle,
    staged: StagedFrame,
    view: Value,
}

struct CommitQueue {
    tx: Mutex<mpsc::SyncSender<CommitTask>>,
    pending: Arc<(Mutex<usize>, Condvar)>,
}

impl CommitQueue {
    fn new(decode_lock: Arc<Mutex<()>>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<CommitTask>(COMMIT_QUEUE_CAPACITY);
        let pending = Arc::new((Mutex::new(0usize), Condvar::new()));
        let pending_worker = pending.clone();
        thread::Builder::new()
            .name("capture-commit-worker".to_string())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    process_commit_task(&task, &decode_lock, &pending_worker);
                }
            })
            .expect("启动后台照片校验队列失败");
        Self {
            tx: Mutex::new(tx),
            pending,
        }
    }

    fn pending_count(&self) -> usize {
        self.pending.0.lock().map(|g| *g).unwrap_or(0)
    }

    fn wait_for_idle(&self) {
        if let Ok(mut guard) = self.pending.0.lock() {
            while *guard > 0 {
                guard = match self.pending.1.wait(guard) {
                    Ok(g) => g,
                    Err(e) => e.into_inner(),
                };
            }
        }
    }

    fn try_enqueue(&self, task: CommitTask) -> Result<(), CommitTask> {
        let app_clone = task.app.clone();
        let host = app_clone.state::<Host>();
        {
            let mut guard = match self.pending.0.lock() {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
            *guard += 1;
            host.backend.guidance_set_pending_commits(*guard, *guard >= COMMIT_QUEUE_CAPACITY);
        }
        let tx_guard = match self.tx.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        match tx_guard.try_send(task) {
            Ok(()) => Ok(()),
            Err(mpsc::TrySendError::Full(t)) | Err(mpsc::TrySendError::Disconnected(t)) => {
                // Keep `pending` incremented; caller runs `process_commit_task`
                // synchronously which decrements `pending` and notifies waiters.
                Err(t)
            }
        }
    }
}

fn process_commit_task(
    task: &CommitTask,
    decode_lock: &Arc<Mutex<()>>,
    pending: &Arc<(Mutex<usize>, Condvar)>,
) {
    let host = task.app.state::<Host>();
    let backend = &host.backend;
    let commit_res = {
        let _guard = decode_lock.lock();
        backend.commit_staged_photo(&task.staged)
    };
    // Do not count a viewpoint until the JPEG and all required metadata are durable.
    if commit_res.is_ok() {
        let _ = task.app.state::<Camera<Wry>>().0.run_mobile_plugin::<Value>(
            "commitView", task.view.clone(),
        );
    }
    {
        let mut guard = match pending.0.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        *guard = guard.saturating_sub(1);
        let rem = *guard;
        backend.guidance_set_pending_commits(rem, rem >= COMMIT_QUEUE_CAPACITY);
        pending.1.notify_all();
    }

    match commit_res {
        Ok((frame, _)) => {
            let _ = task.app.emit(
                "capture-frame-status",
                json!({
                    "sessionId": frame.session_id,
                    "frameId": frame.frame_id,
                    "state": "committed",
                    "frame": frame,
                }),
            );
        }
        Err(e) => {
            backend.guidance_verification_failed(&task.staged.frame.session_id, &e);
            let mut frame = task.staged.frame.clone();
            frame.state = crate::store::FrameState::Quarantined;
            frame.quality_note = Some(e.clone());
            let _ = task.app.emit(
                "capture-frame-status",
                json!({
                    "sessionId": task.staged.frame.session_id,
                    "frameId": task.staged.frame.frame_id,
                    "state": "quarantined",
                    "frame": frame,
                    "error": e,
                }),
            );
        }
    }
}

struct Host {
    backend: CaptureBackend,
    lan_sender: LanSenderJob,
    cache: PathBuf,
    // Serialize store metadata/staging/export mutations briefly.
    writing: Mutex<()>,
    // Limit peak memory to one full-resolution JPEG decode at a time.
    decode_lock: Arc<Mutex<()>>,
    commit_queue: CommitQueue,
    approved: Mutex<Option<Value>>,
}

struct PendingFile(PathBuf);
impl Drop for PendingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Photo {
    candidate_id: String,
    route: Option<capture_format::RouteContext>,
    project_id: String,
    session_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Export {
    #[serde(default)]
    photos_only: bool,
    project_id: String,
    session_ids: Vec<String>,
}

fn dispatch(app: AppHandle, command: String, payload: Value) -> Result<Value, String> {
    let host = app.state::<Host>();
    let camera = app.state::<Camera<Wry>>();
    let native = |method: &str, args: Value| {
        camera
            .0
            .run_mobile_plugin::<Value>(method, args)
            .map_err(|e| e.to_string())
    };
    match command.as_str() {
        "capture_get_capabilities" => return native("getCapabilities", json!({})),
        "capture_request_camera_permission" => return native("requestCameraPermission", json!({})),
        "capture_open_app_settings" => return native("openAppSettings", json!({})),
        "capture_start_preview" => return native("startPreview", payload),
        "capture_set_collection" => {
            let enabled = payload["enabled"].as_bool().unwrap_or(false);
            *host.approved.lock().map_err(|_| "取景状态异常")? = None;
            host.backend.guidance_pause();
            host.backend.set_auto_capture(enabled);
            return native("setKeyframeCollection", payload);
        }
        "capture_poll_guidance" => {
            let mut sample = native("getPreviewSample", json!({}))?;
            let Some(sample) = sample.as_object_mut().filter(|s| s.contains_key("luma")) else {
                return Ok(Value::Null);
            };
            let mut flags = payload["flags"].as_object().cloned().unwrap_or_default();
            let candidate = sample.remove("candidateId").filter(Value::is_string);
            let mut view = json!({"candidateId":candidate, "sessionId":payload["sessionId"]});
            for key in ["pitchDeg", "rollDeg", "headingDeg", "coverage", "captureLocks"] {
                if let Some(v) = sample.remove(key) { view[key] = v; }
            }
            flags.insert("previewOnly".into(), json!(candidate.is_none()));
            for key in ["spatialTracking", "spatialDisplacementM", "angleDeltaDeg", "angularSpeedRadS", "localCamera"] {
                if let Some(value) = sample.remove(key) {
                    flags.insert(key.into(), value);
                }
            }
            let feature_aspect = sample.remove("featureAspect");
            let feature_rect = sample.remove("featureRect");
            let local_available = sample.remove("localAvailable");
            sample.insert("flags".into(), Value::Object(flags));
            let mut advice = host.backend.dispatch(
                "capture_analyze_preview_frame", Value::Object(std::mem::take(sample)),
            )?;
            for key in ["pitchDeg", "rollDeg", "headingDeg", "coverage", "captureLocks"] {
                if !view[key].is_null() { advice[key] = view[key].clone(); }
            }
            let fire = advice["autoTriggerShutter"] == true && candidate.is_some();
            if fire { advice["candidateId"] = view["candidateId"].clone(); }
            *host.approved.lock().map_err(|_| "取景状态异常")? = fire.then_some(view);
            advice["featureAspect"] = json!(feature_aspect);
            advice["featureRect"] = json!(feature_rect);
            if let Some(available) = local_available {
                advice["localAvailable"] = available;
            }
            return Ok(advice);
        }
        "capture_request_ar_service" => return native("requestArService", json!({})),
        "capture_stop_preview" => {
            host.backend.guidance_pause();
            return native("stopPreview", json!({}));
        }
        "capture_set_capture_locks" => return native("setCaptureLocks", payload),
        "capture_set_screen_orientation" => return native("setScreenOrientation", payload),
        "capture_place_link_anchor" => return native("placeLinkAnchor", payload),
        "capture_set_ghost_overlay" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct Req {
                visible: bool,
                #[serde(default)]
                session_id: Option<String>,
                #[serde(default)]
                frame_id: Option<String>,
                #[serde(default)]
                alpha: Option<f32>,
            }
            let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            if !req.visible {
                return native("setGhostOverlay", json!({ "visible": false }));
            }
            let (Some(sid), Some(fid)) = (req.session_id.as_deref(), req.frame_id.as_deref()) else {
                return native("setGhostOverlay", json!({ "visible": false }));
            };
            let path = host.backend.store().thumbnail_file_path(sid, fid)?;
            if !path.is_file() {
                let _guard = host.decode_lock.lock().map_err(|_| "存储服务不可用")?;
                let _ = host.backend.store().thumbnail(sid, fid)?;
            }
            return native(
                "setGhostOverlay",
                json!({
                    "visible": true,
                    "path": path.to_string_lossy(),
                    "alpha": req.alpha.unwrap_or(0.35).clamp(0.1, 0.85),
                }),
            );
        }
        "capture_scan_qr" => return native("scanQrCode", json!({})),
        "capture_available_space" => return native("availableSpace", json!({})),
        "capture_lan_parse_qr" => {
            #[derive(Deserialize)]
            struct Req {
                raw: String,
            }
            let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            return serde_json::to_value(lan::parse_pairing_json(&req.raw)?).map_err(|e| e.to_string());
        }
        // Cancel must never wait for `host.writing` held by an active export/send.
        "capture_cancel_export" => {
            host.backend.cancel_export();
            return Ok(json!(true));
        }
        "capture_lan_cancel_send" => {
            host.lan_sender.cancel();
            return Ok(json!(true));
        }
        "capture_lan_clear_cache" => {
            host.lan_sender.clear_cache();
            return Ok(json!(true));
        }
        "capture_flush_pending" => {
            host.commit_queue.wait_for_idle();
            return Ok(Value::Null);
        }
        "capture_lan_send" => {
            host.commit_queue.wait_for_idle();
            let req: LanSendRequest = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let (prepared, sender_id) = {
                let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
                let emit_app = app.clone();
                let prepared = host.lan_sender.prepare_package(
                    host.backend.store(),
                    &capture_format::Limits::DEFAULT,
                    &host.cache,
                    &req.project_id,
                    &req.session_ids,
                    |p| {
                        let _ = emit_app.emit("capture-lan-send-progress", p);
                    },
                )?;
                let sender_id = lan::ensure_sender_id(host.backend.store())?;
                (prepared, sender_id)
            };
            // Store lock is intentionally released before blocking network I/O so
            // `capture_lan_cancel_send` and UI reads remain responsive.
            let emit_app = app.clone();
            let result = host.lan_sender.transmit_prepared(
                &prepared,
                &sender_id,
                &req,
                None,
                |p| {
                    let _ = emit_app.emit("capture-lan-send-progress", p);
                },
            );
            return serde_json::to_value(result).map_err(|e| e.to_string());
        }
        "capture_last_recovery_report" => {
            return serde_json::to_value(host.backend.last_recovery_report())
                .map_err(|e| e.to_string());
        }
        "capture_take_keyframe" => {
            let req: Photo = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let Some(mut view) = host.approved.lock().map_err(|_| "取景状态异常")?.take()
                .filter(|v| v["candidateId"] == req.candidate_id && v["sessionId"] == req.session_id)
                else { return Ok(Value::Null) };
            if host.commit_queue.pending_count() > 0 {
                return Ok(Value::Null);
            }
            let backend = &host.backend;
            let name = format!("{}.jpg", Uuid::new_v4());
            let file = PendingFile(host.cache.join(&name));
            let packet = PendingFile(file.0.with_extension("bin"));
            // The camera stream keeps running while the selected buffer is encoded.
            backend.guidance_shutter_started();
            let result = native("takeKeyframe", json!({ "fileName": name, "candidateId": req.candidate_id }))
                .inspect_err(|error| backend.guidance_capture_failed(error))?;
            backend.guidance_shutter_finished(result["tUs"].as_u64());
            if result.is_null() {
                return Ok(Value::Null);
            }
            let t_us = match result["tUs"].as_u64() {
                Some(t) => t,
                None => {
                    let msg = "相机未返回时间戳".to_string();
                    backend.guidance_capture_failed(&msg);
                    return Err(msg);
                }
            };
            let mut geometry: capture_format::FrameGeometry =
                serde_json::from_value(result["geometry"].clone()).map_err(|error| error.to_string())?;
            if geometry.timestamp_ns.to_string() != req.candidate_id {
                return Err("选帧时间戳与相机不一致".into());
            }
            let metadata = geometry.metadata.get_or_insert_with(Default::default);
            metadata.route = req.route.map(|mut route| {
                // Use the anchor tracked at exposure time, even if the UI has since advanced.
                route.anchor_index = metadata.link_index;
                route
            });
            if !geometry.is_valid() {
                return Err("相机返回无效关键帧几何".into());
            }
            let staged = {
                let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
                match backend.stage_photo_file(&req.project_id, &req.session_id, &file.0, t_us) {
                    Ok(s) => s,
                    Err(e) => {
                        backend.guidance_capture_failed(&e);
                        return Err(e);
                    }
                }
            };
            backend.store().record_staged_capture(&staged, &geometry, &packet.0)?;
            view["timestampNs"] = json!(req.candidate_id);
            if let Some(pose) = &geometry.arcore_pose {
                view["translationM"] = json!(pose.translation_m);
                view["trackingSegment"] = json!(pose.tracking_segment);
            }
            let staged_frame = staged.frame.clone();
            let task = CommitTask {
                app: app.clone(),
                staged,
                view,
            };
            if let Err(fallback_task) = host.commit_queue.try_enqueue(task) {
                // Fail safe: commit synchronously rather than dropping a staged frame.
                process_commit_task(&fallback_task, &host.decode_lock, &host.commit_queue.pending);
            }
            return Ok(json!(staged_frame));
        }
        _ => {}
    }

    if matches!(
        command.as_str(),
        "capture_export_sessions_v1"
            | "capture_estimate_export"
            | "capture_analyze_session_quality"
            | "capture_branch_reselection_session"
    ) {
        host.commit_queue.wait_for_idle();
    }

    let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
    let backend = &host.backend;
    match command.as_str() {
        "capture_export_sessions_v1" => {
            let req: Export = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let name = format!("{}.gsCapture", Uuid::new_v4());
            let file = PendingFile(host.cache.join(&name));
            let project = backend
                .list_projects()?
                .into_iter()
                .find(|p| p.project_id == req.project_id)
                .ok_or("项目不存在")?;
            let label = format!("{}.gsCapture", project.name.replace(['/', '\\'], "_"));
            backend.reset_cancel_export();
            let cancel_flag = backend.cancel_export_flag();
            let emit_app = app.clone();
            let mut result = exporter::export_with_progress_and_delivery(
                backend.store(),
                &req.project_id,
                &req.session_ids,
                &file.0,
                req.photos_only,
                &capture_format::Limits::default(),
                &move || cancel_flag.load(Ordering::SeqCst),
                &move |progress| {
                    let _ = emit_app.emit("capture-export-progress", progress);
                },
                |_| {
                    native("exportPackage", json!({"fileName": name, "label": label}))?;
                    Ok(())
                },
            )?;
            result.output_path = label;
            Ok(json!(result))
        }
        _ => backend.dispatch(&command, payload),
    }
}

#[tauri::command]
async fn capture_thumbnail(
    app: AppHandle,
    session_id: String,
    frame_id: String,
) -> Result<tauri::ipc::Response, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let host = app.state::<Host>();
        // Fast path: cached thumbnail needs no decode lock or store write lock.
        if let Some(bytes) = host.backend.store().cached_thumbnail(&session_id, &frame_id)? {
            return Ok(tauri::ipc::Response::new(bytes));
        }
        // Slow path (cache miss): limit peak memory to one full-resolution decode.
        let _guard = host.decode_lock.lock().map_err(|_| "存储服务不可用")?;
        host.backend
            .store()
            .thumbnail(&session_id, &frame_id)
            .map(tauri::ipc::Response::new)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn capture_preview_image(
    app: AppHandle,
    session_id: String,
    frame_id: String,
) -> Result<tauri::ipc::Response, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let host = app.state::<Host>();
        let _guard = host.decode_lock.lock().map_err(|_| "存储服务不可用")?;
        host.backend
            .store()
            .preview_image(&session_id, &frame_id)
            .map(tauri::ipc::Response::new)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn capture_dispatch(
    app: AppHandle,
    command: String,
    payload: Value,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || dispatch(app, command, payload))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::mobile_entry_point]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_capture::init())
        .setup(|app| {
            let backend = CaptureBackend::open(app.path().app_data_dir()?.join("capture"))?;
            backend.recover_store()?;
            let decode_lock = Arc::new(Mutex::new(()));
            let commit_queue = CommitQueue::new(decode_lock.clone());
            app.manage(Host {
                backend,
                lan_sender: LanSenderJob::default(),
                cache: app.path().app_cache_dir()?,
                writing: Mutex::new(()),
                decode_lock,
                commit_queue,
                approved: Mutex::new(None),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            capture_dispatch,
            capture_thumbnail,
            capture_preview_image
        ])
        .run(tauri::generate_context!())
        .expect("3DGS Capture 启动失败");
}
