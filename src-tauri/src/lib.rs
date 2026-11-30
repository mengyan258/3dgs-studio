mod colmap_parser;
mod env_detector;
mod job_object;
mod ply_processor;
mod process_manager;
mod project_store;
mod static_server;
mod training_engine;

use colmap_parser::{promote_largest_sparse_model, ColmapSparseSnapshot};

use env_detector::{
    detect_toolchain, ensure_app_paths, find_newest_ply, validate_ascii_path, AppPaths,
    ToolchainInfo,
};
use ply_processor::{
    analyze_ply_stats, crop_ply_file, inspect_ply_bounds, process_ply_file, CropResult, PlyBounds,
    PlyStats, ProcessPlyRequest, ProcessPlyResult,
};
use process_manager::{
    spawn_brush_viewer_detached, ColmapRequest, ExtractFramesRequest, ProcessManager,
    ToolsSetupRequest, TrainRequest,
};
use project_store::{
    allocate_next_processed_version, batch_update_media_status, create_studio_project,
    get_project_detail, import_project_assets, list_batch_media, list_studio_projects,
    open_studio_project, register_model_version, update_media_status, AssetBatch,
    CreateProjectRequest, ImportAssetsRequest, MediaItem, ModelVersion, ProjectDetail,
    StudioProjectSummary,
};
use std::path::Path;
use std::sync::Arc;
use tauri::{AppHandle, Manager, RunEvent, State};
use tokio::sync::OnceCell;

struct AppState {
    process_manager: ProcessManager,
    static_port: Arc<OnceCell<u16>>,
}

#[tauri::command]
fn get_app_paths() -> AppPaths {
    ensure_app_paths()
}

#[tauri::command]
fn get_toolchain_info() -> ToolchainInfo {
    detect_toolchain()
}

#[tauri::command]
fn check_colmap_path(path: String) -> Result<(), String> {
    validate_ascii_path(&path)
}

#[tauri::command]
fn list_projects_cmd() -> Vec<StudioProjectSummary> {
    list_studio_projects()
}

#[tauri::command]
fn create_project_cmd(req: CreateProjectRequest) -> Result<ProjectDetail, String> {
    create_studio_project(req)
}

#[tauri::command]
fn open_project_cmd(project_dir: String) -> Result<ProjectDetail, String> {
    open_studio_project(&project_dir)
}

#[tauri::command]
fn get_project_detail_cmd(project_dir: String) -> Result<ProjectDetail, String> {
    get_project_detail(&project_dir)
}

#[tauri::command]
fn import_assets_cmd(req: ImportAssetsRequest) -> Result<AssetBatch, String> {
    import_project_assets(req)
}

#[tauri::command]
fn list_batch_media_cmd(project_dir: String, batch_id: String) -> Result<Vec<MediaItem>, String> {
    list_batch_media(&project_dir, &batch_id)
}

#[tauri::command]
fn update_media_status_cmd(
    project_dir: String,
    media_id: i64,
    status: String,
) -> Result<(), String> {
    update_media_status(&project_dir, media_id, &status)
}

#[tauri::command]
fn batch_update_media_status_cmd(
    project_dir: String,
    media_ids: Vec<i64>,
    status: String,
) -> Result<(), String> {
    batch_update_media_status(&project_dir, &media_ids, &status)
}

#[tauri::command]
fn export_ply_file_cmd(src_path: String, dest_path: String) -> Result<String, String> {
    let src = Path::new(&src_path);
    if !src.is_file() {
        return Err(format!("源模型文件不存在: {src_path}"));
    }
    let dest = Path::new(&dest_path);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建导出目录失败: {e}"))?;
    }
    std::fs::copy(src, dest).map_err(|e| format!("导出文件失败: {e}"))?;
    Ok(dest.to_string_lossy().to_string())
}

#[tauri::command]
fn get_latest_ply(dir: String) -> Option<String> {
    find_newest_ply(Path::new(&dir))
}

#[tauri::command]
fn open_brush_viewer(target_path: Option<String>) -> Result<(), String> {
    spawn_brush_viewer_detached(target_path.as_deref())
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
async fn start_extract_frames(
    app: AppHandle,
    state: State<'_, AppState>,
    req: ExtractFramesRequest,
) -> Result<(), String> {
    state.process_manager.run_extract_frames(app, req).await
}

#[tauri::command]
async fn start_colmap_sfm(
    app: AppHandle,
    state: State<'_, AppState>,
    req: ColmapRequest,
) -> Result<(), String> {
    state.process_manager.run_colmap_sfm(app, req).await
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
async fn start_tools_setup(
    app: AppHandle,
    state: State<'_, AppState>,
    req: ToolsSetupRequest,
) -> Result<(), String> {
    state.process_manager.run_tools_setup(app, req).await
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
async fn get_colmap_sparse_data(project_dir: String) -> Result<ColmapSparseSnapshot, String> {
    tokio::task::spawn_blocking(move || promote_largest_sparse_model(Path::new(&project_dir)))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ProcessPlyResponse {
    result: ProcessPlyResult,
    registered_version: Option<ModelVersion>,
}

#[tauri::command]
async fn get_ply_bounds(path: String) -> Result<PlyBounds, String> {
    tokio::task::spawn_blocking(move || inspect_ply_bounds(&path))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn get_ply_stats(path: String) -> Result<PlyStats, String> {
    tokio::task::spawn_blocking(move || analyze_ply_stats(&path))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn process_ply(req: ProcessPlyRequest) -> Result<ProcessPlyResponse, String> {
    tokio::task::spawn_blocking(move || {
        if req.register_version {
            let proj_dir_str = req
                .project_dir
                .as_deref()
                .ok_or_else(|| "注册模型版本需要提供 projectDir".to_string())?;
            let proj_dir = Path::new(proj_dir_str);
            let (version_id, version_name, model_dir, target_ply) =
                allocate_next_processed_version(proj_dir, req.version_name.as_deref())?;
            let out_str = target_ply.to_string_lossy().to_string();
            let result = process_ply_file(&req, &out_str)?;
            register_model_version(
                proj_dir,
                &version_id,
                &version_name,
                "processed",
                &model_dir,
                &target_ply,
                0,
                None,
            )?;
            let registered = ModelVersion {
                id: version_id,
                name: version_name,
                engine: "processed".to_string(),
                run_dir: model_dir.to_string_lossy().to_string(),
                ply_path: out_str,
                total_steps: 0,
                final_loss: None,
                created_at: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            };
            Ok(ProcessPlyResponse {
                result,
                registered_version: Some(registered),
            })
        } else {
            let out_str = req
                .output_path
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "未提供输出文件路径".to_string())?
                .to_string();
            let result = process_ply_file(&req, &out_str)?;
            Ok(ProcessPlyResponse {
                result,
                registered_version: None,
            })
        }
    })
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
            get_app_paths,
            get_toolchain_info,
            check_colmap_path,
            list_projects_cmd,
            create_project_cmd,
            open_project_cmd,
            get_project_detail_cmd,
            import_assets_cmd,
            list_batch_media_cmd,
            update_media_status_cmd,
            batch_update_media_status_cmd,
            export_ply_file_cmd,
            get_latest_ply,
            open_brush_viewer,
            get_static_server_port,
            start_extract_frames,
            start_colmap_sfm,
            start_train,
            start_tools_setup,
            stop_active_process,
            is_process_running,
            get_ply_bounds,
            get_ply_stats,
            process_ply,
            crop_ply,
            get_colmap_sparse_data,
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
