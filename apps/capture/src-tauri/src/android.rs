//! Android host. All filesystem paths and frame identities stay on the native side.
use std::{fs, path::PathBuf, sync::atomic::Ordering, sync::Mutex};

use serde::Deserialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, Wry};
use tauri_plugin_capture::Camera;
use uuid::Uuid;

use crate::{
    commands::CaptureBackend,
    exporter,
    lan::{self, LanSendRequest, LanSenderJob},
};

struct Host {
    backend: CaptureBackend,
    lan_sender: LanSenderJob,
    cache: PathBuf,
    // Serialize store mutations across a shutter press or document delivery.
    writing: Mutex<()>,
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
    project_id: String,
    session_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Export {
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
        "capture_poll_guidance" => {
            let mut sample = native("getPreviewSample", json!({}))?;
            let Some(sample) = sample.as_object_mut().filter(|s| s.contains_key("luma")) else {
                return Ok(Value::Null);
            };
            let mut flags = payload["flags"].as_object().cloned().unwrap_or_default();
            for key in ["spatialTracking", "spatialDisplacementM"] {
                if let Some(value) = sample.remove(key) {
                    flags.insert(key.into(), value);
                }
            }
            sample.insert("flags".into(), Value::Object(flags));
            return host.backend.dispatch("capture_analyze_preview_frame", Value::Object(std::mem::take(sample)));
        }
        "capture_request_ar_service" => return native("requestArService", json!({})),
        "capture_stop_preview" => {
            host.backend.guidance_pause();
            return native("stopPreview", json!({}));
        }
        "capture_set_capture_locks" => return native("setCaptureLocks", payload),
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
        "capture_lan_send" => {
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
        _ => {}
    }

    let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
    let backend = &host.backend;
    match command.as_str() {
        "capture_photo" => {
            let req: Photo = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let name = format!("{}.jpg", Uuid::new_v4());
            let file = PendingFile(host.cache.join(&name));
            backend.guidance_manual_shutter();
            let result = match native("capturePhoto", json!({ "fileName": name })) {
                Ok(v) => v,
                Err(e) => {
                    backend.guidance_capture_failed(&e);
                    return Err(e);
                }
            };
            let t_us = result["tUs"].as_u64().ok_or("相机未返回时间戳")?;
            let jpeg = match fs::read(&file.0) {
                Ok(b) => b,
                Err(e) => {
                    let msg = format!("读取相机照片失败: {e}");
                    backend.guidance_capture_failed(&msg);
                    return Err(msg);
                }
            };
            let frame = match backend.save_photo(&req.project_id, &req.session_id, &jpeg, t_us) {
                Ok(f) => f,
                Err(e) => {
                    backend.guidance_capture_failed(&e);
                    return Err(e);
                }
            };
            if result["arCapture"] == true {
                let _ = native("commitArCapture", json!({ "fileName": name }));
            }
            // CAP-P3-07: Verify native Camera2 metadata against saved JPEG without failing capture.
            let meta = result
                .get("metadata")
                .and_then(|v| serde_json::from_value::<tauri_plugin_capture::FrameCaptureMetadata>(v.clone()).ok());
            let exif_focal = capture_format::extract_focal_length_px(&jpeg);
            let meta_verification = backend.verify_saved_frame_metadata(
                meta.as_ref(),
                frame.width,
                frame.height,
                exif_focal,
            );
            let mut val = json!(frame);
            if let Some(obj) = val.as_object_mut() {
                obj.insert("metadataVerification".to_string(), json!(meta_verification));
            }
            Ok(val)
        }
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
        // Limit peak memory to one full-resolution JPEG at a time.
        let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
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
        let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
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
            app.manage(Host {
                backend,
                lan_sender: LanSenderJob::default(),
                cache: app.path().app_cache_dir()?,
                writing: Mutex::new(()),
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
