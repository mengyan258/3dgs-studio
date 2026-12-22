//! Android host. All filesystem paths and frame identities stay on the native side.
use std::{fs, path::PathBuf, sync::Mutex};

use serde::Deserialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_capture::Camera;
use uuid::Uuid;

use crate::{commands::CaptureBackend, exporter};

struct Host {
    backend: CaptureBackend,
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
        "capture_start_preview" => return native("startPreview", payload),
        "capture_stop_preview" => return native("stopPreview", json!({})),
        "capture_available_space" => return native("availableSpace", json!({})),
        _ => {}
    }

    let _guard = host.writing.lock().map_err(|_| "存储服务不可用")?;
    let backend = &host.backend;
    match command.as_str() {
        "capture_photo" => {
            let req: Photo = serde_json::from_value(payload).map_err(|e| e.to_string())?;
            let name = format!("{}.jpg", Uuid::new_v4());
            let file = PendingFile(host.cache.join(&name));
            let result = native("capturePhoto", json!({ "fileName": name }))?;
            let t_us = result["tUs"].as_u64().ok_or("相机未返回时间戳")?;
            let jpeg = fs::read(&file.0).map_err(|e| format!("读取相机照片失败: {e}"))?;
            let frame = backend.save_photo(&req.project_id, &req.session_id, &jpeg, t_us)?;
            Ok(json!(frame))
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
            let mut result = exporter::export_with_delivery(
                backend.store(),
                &req.project_id,
                &req.session_ids,
                &file.0,
                &capture_format::Limits::default(),
                &|| false,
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
                cache: app.path().app_cache_dir()?,
                writing: Mutex::new(()),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            capture_dispatch,
            capture_thumbnail
        ])
        .run(tauri::generate_context!())
        .expect("3DGS Capture 启动失败");
}
