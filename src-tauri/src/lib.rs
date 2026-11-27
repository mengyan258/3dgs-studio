mod env_detector;
mod job_object;
mod ply_processor;
mod process_manager;
mod static_server;

use env_detector::{
    detect_environments, ensure_workspace_paths, inspect_env_dir, validate_ascii_path, EnvInfo,
    WorkspacePaths,
};
use ply_processor::{crop_ply_file, inspect_ply_bounds, CropResult, PlyBounds};
use process_manager::{
    EnvSetupRequest, ExportRequest, ProcessDataRequest, ProcessManager, TrainRequest,
};
use std::sync::Arc;
use tauri::{AppHandle, Manager, RunEvent, State};
use tokio::sync::OnceCell;

struct AppState {
    process_manager: ProcessManager,
    static_port: Arc<OnceCell<u16>>,
}

#[tauri::command]
fn get_workspace_paths() -> WorkspacePaths {
    ensure_workspace_paths()
}

#[tauri::command]
fn detect_python_envs() -> Vec<EnvInfo> {
    detect_environments()
}

#[tauri::command]
fn validate_python_env(env_path: String) -> EnvInfo {
    inspect_env_dir(&env_path, "manual")
}

#[tauri::command]
fn check_colmap_path(path: String) -> Result<(), String> {
    validate_ascii_path(&path)
}

#[tauri::command]
async fn get_static_server_port(state: State<'_, AppState>) -> Result<u16, String> {
    if let Some(port) = state.static_port.get() {
        return Ok(*port);
    }
    let port = static_server::start_static_server().await?;
    let _ = state.static_port.set(port);
    Ok(port)
}

#[tauri::command]
async fn start_process_data(
    app: AppHandle,
    state: State<'_, AppState>,
    req: ProcessDataRequest,
) -> Result<(), String> {
    state.process_manager.run_process_data(app, req).await
}

#[tauri::command]
async fn start_train(
    app: AppHandle,
    state: State<'_, AppState>,
    req: TrainRequest,
) -> Result<(), String> {
    state.process_manager.run_train(app, req).await
}

#[tauri::command]
async fn start_export(
    app: AppHandle,
    state: State<'_, AppState>,
    req: ExportRequest,
) -> Result<(), String> {
    state.process_manager.run_export(app, req).await
}

#[tauri::command]
async fn start_env_setup(
    app: AppHandle,
    state: State<'_, AppState>,
    req: EnvSetupRequest,
) -> Result<(), String> {
    state.process_manager.run_env_setup(app, req).await
}

#[tauri::command]
async fn stop_active_process(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    state.process_manager.stop(Some(&app)).await
}

#[tauri::command]
async fn is_process_running(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(state.process_manager.is_running().await)
}

#[tauri::command]
async fn check_viser_ready(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_ok()
}

#[tauri::command]
async fn get_ply_bounds(path: String) -> Result<PlyBounds, String> {
    tokio::task::spawn_blocking(move || inspect_ply_bounds(&path))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn crop_ply(
    input_path: String,
    output_path: String,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
) -> Result<CropResult, String> {
    tokio::task::spawn_blocking(move || {
        crop_ply_file(
            &input_path,
            &output_path,
            min_x,
            max_x,
            min_y,
            max_y,
            min_z,
            max_z,
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = AppState {
        process_manager: ProcessManager::default(),
        static_port: Arc::new(OnceCell::new()),
    };

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(app_state)
        .setup(|app| {
            let static_port = app.state::<AppState>().static_port.clone();
            tauri::async_runtime::spawn(async move {
                if let Ok(port) = static_server::start_static_server().await {
                    let _ = static_port.set(port);
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_workspace_paths,
            detect_python_envs,
            validate_python_env,
            check_colmap_path,
            get_static_server_port,
            start_process_data,
            start_train,
            start_export,
            start_env_setup,
            stop_active_process,
            is_process_running,
            check_viser_ready,
            get_ply_bounds,
            crop_ply,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
            let state = app_handle.state::<AppState>();
            state.process_manager.terminate_sync_on_exit();
        }
    });
}
