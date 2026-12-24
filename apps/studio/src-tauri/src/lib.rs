mod app_logger;
mod app_updates;
mod asset_catalog;
#[cfg(test)]
mod cap_p1_04_tests;
mod capture_commands;
mod colmap_parser;
mod env_detector;
mod job_object;
mod lan_commands;
#[allow(dead_code)]
mod large_scene;
mod masks;
mod ply_processor;
mod process_manager;
mod project_store;
mod reconstruction;
mod scene_align;
mod scene_commands;
mod scene_export;
mod scene_store;
mod single_instance;
mod splat_exporter;
mod static_server;
mod tool_manager;
mod training;

use colmap_parser::ColmapSparseSnapshot;
use env_detector::{
    detect_toolchain_with_app, ensure_app_paths, find_newest_ply, load_tools_config,
    probe_ai_environment, resolve_ai_cache_dir, resolve_ai_python_path, resolve_python_script,
    save_tools_config, validate_ascii_path, AiEnvReport, AppPaths, ToolchainInfo, ToolsConfig,
};
use masks::{
    check_mask_set_coverage, clone_mask_set_with_edit, create_white_filled_mask_set,
    import_external_mask_folder, load_mask_set_manifest, resolve_geometry_run_dataset_images,
    toggle_mask_set_polarity, MaskCoverageReport, MaskSetManifest,
};
use ply_processor::{
    analyze_ply_stats, crop_ply_file, inspect_ply_bounds, process_ply_file, CropResult, PlyBounds,
    PlyStats, ProcessPlyRequest, ProcessPlyResult,
};
use process_manager::{
    ColmapRequest, ExtractFramesRequest, InstallAiPackRequest, ProcessManager,
    Sam2PropagateRequest, ToolsSetupRequest,
};
use project_store::{
    allocate_next_processed_version, analyze_batch_media_quality, batch_update_media_status,
    delete_project_items, DeletionTarget,
    bind_model_geometry_run, create_studio_project, get_project_detail, import_project_assets,
    list_batch_media, list_studio_projects, mark_all_projects_interrupted_runs_on_startup,
    open_studio_project, preview_vggt_keyframes, register_model_version, set_active_geometry_run,
    set_active_mask_set, update_media_status, AssetBatch, AssetImportProgress, CreateProjectRequest,
    ImportAssetsRequest, KeyframeCandidate, MaskSet, MediaItem, MediaQualitySummary, ModelInitialView,
    ModelVersion, ProjectDetail, StudioProjectSummary,
};
use reconstruction::artifact::InputManifestImage;
use reconstruction::{load_geometry_sparse_snapshot, GeometryRunRequest};
use splat_exporter::{export_model_file, ExportModelRequest, ExportModelResult};
use std::path::Path;
use std::sync::Arc;
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, RunEvent, State,
};
use tokio::sync::OnceCell;
use training::types::{
    ControlAckDto, NativeEngineInfoDto, NativeTrainSessionDto, NativeTrainStartRequest,
    PreviewConfigDto, SetTrainingPreviewRequest, TrainingStateEventDto,
};
use training::NativeTrainingCoordinator;

struct AppState {
    process_manager: ProcessManager,
    training: NativeTrainingCoordinator,
    #[cfg(feature = "brush-native")]
    ls_queue: large_scene::queue_orchestrator::LsQueueManager,
    static_port: Arc<OnceCell<u16>>,
    scene_export: scene_commands::ExportJob,
    capture_import: Arc<capture_commands::CaptureImportJob>,
    lan_receiver: Arc<lan_commands::LanReceiverJob>,
}

#[tauri::command]
fn get_app_paths() -> AppPaths {
    ensure_app_paths()
}

#[tauri::command]
fn append_app_log(stage: String, stream: String, line: String) {
    app_logger::log_line(&stage, &stream, &line);
}

#[tauri::command]
fn hide_to_tray(app: AppHandle) -> Result<(), String> {
    if let Some(window) = app.get_webview_window("main") {
        window.hide().map_err(|e| format!("最小化到托盘失败: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn exit_app(app: AppHandle) {
    let state = app.state::<AppState>();
    scene_commands::signal_cancel(&state.scene_export, None);
    state.training.cancel_on_app_exit();
    state.process_manager.terminate_sync_on_exit();
    app.exit(0);
}

#[tauri::command]
async fn get_toolchain_info(app: AppHandle) -> ToolchainInfo {
    let mut info = detect_toolchain_with_app(Some(&app));
    if cfg!(all(windows, target_arch = "x86_64")) {
        let tool = env_detector::resolve_managed_tool("colmap");
        info.colmap_gpu = Some(tool_manager::colmap_gpu::installed(tool.as_ref()).await);
    }
    info
}

#[tauri::command]
async fn get_core_tool_version(tool_name: String) -> Option<String> {
    env_detector::probe_core_tool_version(&tool_name).await
}

#[tauri::command]
async fn check_app_update(app: AppHandle) -> Result<app_updates::AppUpdateStatus, String> {
    tokio::task::spawn_blocking(move || app_updates::check(&app)).await
        .map_err(|err| format!("更新检查失败：{err}"))?
}

#[tauri::command]
async fn install_app_update(app: AppHandle, state: State<'_, AppState>, version: String) -> Result<(), String> {
    app_updates::install(&app, &state.process_manager, &version).await
}

#[tauri::command]
fn get_cross_platform_tools_status(
    app: AppHandle,
) -> Result<Vec<tool_manager::CrossPlatformToolStatus>, String> {
    tool_manager::init_runtime_roots(
        app.path().app_local_data_dir().ok(),
        app.path().resource_dir().ok(),
    );
    let writable = env_detector::resolve_writable_tools_root();
    let search_dirs: Vec<std::path::PathBuf> = env_detector::resolve_tools_search_dirs()
        .into_iter()
        .filter(|d| d != &writable)
        .collect();
    tool_manager::list_tool_statuses(&writable, &search_dirs)
}

#[tauri::command]
fn get_tools_config_cmd() -> ToolsConfig {
    load_tools_config()
}

#[tauri::command]
fn save_tools_config_cmd(cfg: ToolsConfig) -> Result<ToolsConfig, String> {
    save_tools_config(&cfg)
}

#[tauri::command]
async fn probe_ai_environment_cmd() -> Result<AiEnvReport, String> {
    tokio::task::spawn_blocking(probe_ai_environment)
        .await
        .map_err(|e| format!("AI 环境探测任务异常: {e}"))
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
async fn get_project_detail_cmd(project_dir: String) -> Result<ProjectDetail, String> {
    tokio::task::spawn_blocking(move || get_project_detail(&project_dir))
        .await
        .map_err(|e| format!("读取项目详情任务异常: {e}"))?
}

#[tauri::command]
async fn get_model_initial_view_cmd(
    project_dir: String,
    model_path: String,
) -> Result<Option<ModelInitialView>, String> {
    tokio::task::spawn_blocking(move || {
        project_store::load_model_initial_view(Path::new(&project_dir), Path::new(&model_path))
    })
    .await
    .map_err(|e| format!("读取初始视角任务异常: {e}"))?
}

#[tauri::command]
async fn save_model_initial_view_cmd(
    project_dir: String,
    model_path: String,
    view: Option<ModelInitialView>,
) -> Result<(), String> {
    tokio::task::spawn_blocking(move || {
        project_store::save_model_initial_view(
            Path::new(&project_dir),
            Path::new(&model_path),
            view,
        )
    })
    .await
    .map_err(|e| format!("保存初始视角任务异常: {e}"))?
}

#[tauri::command]
async fn import_assets_cmd(
    req: ImportAssetsRequest,
    on_progress: tauri::ipc::Channel<AssetImportProgress>,
) -> Result<AssetBatch, String> {
    tokio::task::spawn_blocking(move || {
        let mut last_sent: Option<(project_store::AssetImportPhase, std::time::Instant)> = None;
        import_project_assets(req, |progress| {
            let now = std::time::Instant::now();
            let should_send = last_sent.as_ref().map_or(true, |(phase, time)| {
                *phase != progress.phase || now.duration_since(*time).as_millis() >= 100
            }) || progress.processed_files == 0
                || progress.total_files == Some(progress.processed_files);
            if should_send {
                last_sent = Some((progress.phase, now));
                let _ = on_progress.send(progress);
            }
        })
    })
    .await
    .map_err(|e| format!("素材导入任务异常: {e}"))?
}

#[tauri::command]
async fn delete_project_items_cmd(
    project_dir: String,
    target: DeletionTarget,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let pm = &state.process_manager;
    pm.reserve_external_slot("delete", Some(project_dir.clone()), Some("delete".into()), None).await?;
    let result = tokio::task::spawn_blocking(move || delete_project_items(Path::new(&project_dir), target))
        .await.map_err(|error| format!("删除任务异常: {error}")).and_then(|result| result);
    pm.release_slot_if_matching("delete", Some("delete")).await;
    result
}

#[tauri::command]
async fn list_batch_media_cmd(
    project_dir: String,
    batch_id: String,
) -> Result<Vec<MediaItem>, String> {
    tokio::task::spawn_blocking(move || list_batch_media(&project_dir, &batch_id))
        .await
        .map_err(|e| format!("读取批次素材任务异常: {e}"))?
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
async fn analyze_batch_quality_cmd(
    project_dir: String,
    batch_id: String,
    apply_status_tags: bool,
) -> Result<MediaQualitySummary, String> {
    tokio::task::spawn_blocking(move || {
        analyze_batch_media_quality(Path::new(&project_dir), &batch_id, apply_status_tags)
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn preview_vggt_keyframes_cmd(
    project_dir: String,
    max_frames: usize,
    selected_media_ids: Option<Vec<i64>>,
) -> Result<Vec<KeyframeCandidate>, String> {
    tokio::task::spawn_blocking(move || {
        preview_vggt_keyframes(
            Path::new(&project_dir),
            max_frames,
            selected_media_ids.as_deref(),
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
fn set_active_geometry_run_cmd(project_dir: String, run_id: String) -> Result<(), String> {
    set_active_geometry_run(Path::new(&project_dir), &run_id)
}

#[tauri::command]
fn bind_model_geometry_run_cmd(
    project_dir: String,
    model_id: String,
    geometry_run_id: String,
) -> Result<(), String> {
    bind_model_geometry_run(Path::new(&project_dir), &model_id, &geometry_run_id)
}

#[tauri::command]
fn get_geometry_run_images_cmd(
    project_dir: String,
    run_id: String,
) -> Result<Vec<InputManifestImage>, String> {
    let (_ds, images) = resolve_geometry_run_dataset_images(Path::new(&project_dir), &run_id)?;
    Ok(images)
}

#[tauri::command]
async fn import_mask_folder_cmd(
    project_dir: String,
    geometry_run_id: String,
    mask_dir: String,
    name: Option<String>,
    invert_input: bool,
) -> Result<MaskSet, String> {
    tokio::task::spawn_blocking(move || {
        import_external_mask_folder(
            Path::new(&project_dir),
            &geometry_run_id,
            Path::new(&mask_dir),
            name.as_deref(),
            invert_input,
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
fn get_mask_set_manifest_cmd(
    project_dir: String,
    mask_set_id: String,
) -> Result<MaskSetManifest, String> {
    load_mask_set_manifest(Path::new(&project_dir), &mask_set_id)
}

#[tauri::command]
fn check_mask_coverage_cmd(
    project_dir: String,
    mask_set_id: String,
    geometry_run_id: String,
) -> Result<MaskCoverageReport, String> {
    check_mask_set_coverage(Path::new(&project_dir), &mask_set_id, &geometry_run_id)
}

#[tauri::command]
async fn fill_missing_masks_white_cmd(
    project_dir: String,
    base_mask_set_id: String,
    geometry_run_id: String,
) -> Result<MaskSet, String> {
    tokio::task::spawn_blocking(move || {
        create_white_filled_mask_set(
            Path::new(&project_dir),
            &base_mask_set_id,
            &geometry_run_id,
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
fn toggle_mask_polarity_cmd(
    project_dir: String,
    mask_set_id: String,
    invert: bool,
) -> Result<MaskSet, String> {
    toggle_mask_set_polarity(Path::new(&project_dir), &mask_set_id, invert)
}

#[tauri::command]
fn set_active_mask_set_cmd(project_dir: String, mask_set_id: Option<String>) -> Result<(), String> {
    set_active_mask_set(Path::new(&project_dir), mask_set_id.as_deref())
}

#[tauri::command]
async fn save_edited_mask_cmd(
    project_dir: String,
    base_mask_set_id: Option<String>,
    geometry_run_id: String,
    dataset_stem: String,
    png_bytes: Vec<u8>,
    new_name: Option<String>,
) -> Result<MaskSet, String> {
    tokio::task::spawn_blocking(move || {
        clone_mask_set_with_edit(
            Path::new(&project_dir),
            base_mask_set_id.as_deref(),
            &geometry_run_id,
            &dataset_stem,
            &png_bytes,
            new_name.as_deref(),
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Sam2PreviewResult {
    mask_png_path: String,
    score: f64,
    foreground_pixels: usize,
    width: u32,
    height: u32,
}

#[tauri::command]
async fn sam2_predict_frame_cmd(
    project_dir: String,
    image_path: String,
    dataset_stem: String,
    points: Vec<serde_json::Value>,
    box_coords: Option<[f64; 4]>,
    exclude_object: bool,
) -> Result<Sam2PreviewResult, String> {
    tokio::task::spawn_blocking(move || {
        let cfg = load_tools_config();
        let (python_exe, _) = resolve_ai_python_path(&cfg)
            .ok_or_else(|| "未配置独立 AI Python 环境".to_string())?;
        let script = resolve_python_script("sam2_adapter.py")
            .ok_or_else(|| "未找到 sam2_adapter.py".to_string())?;
        let cache_dir = resolve_ai_cache_dir(&cfg);
        let _ = std::fs::create_dir_all(&cache_dir);

        let preview_dir = Path::new(&project_dir).join("masks/preview");
        std::fs::create_dir_all(&preview_dir)
            .map_err(|e| format!("创建预览目录失败: {e}"))?;
        let prompts_path = preview_dir.join("prompts.json");
        let out_mask = preview_dir.join(format!("{dataset_stem}_preview.png"));

        let prompts_json = serde_json::json!({
            "points": points,
            "box": box_coords,
        });
        std::fs::write(
            &prompts_path,
            serde_json::to_string_pretty(&prompts_json).unwrap_or_default(),
        )
        .map_err(|e| format!("写入提示文件失败: {e}"))?;

        let mut cmd = std::process::Command::new(&python_exe);
        cmd.arg(&script)
            .arg("predict-frame")
            .arg("--image")
            .arg(&image_path)
            .arg("--prompts-json")
            .arg(&prompts_path)
            .arg("--output-mask")
            .arg(&out_mask)
            .arg("--cache-dir")
            .arg(&cache_dir)
            .env("HF_HOME", cache_dir.to_string_lossy().to_string())
            .env("TORCH_HOME", cache_dir.to_string_lossy().to_string());
        if !exclude_object {
            cmd.arg("--keep-object");
        }
        if let Some(ref ckpt) = cfg.sam2_checkpoint_path {
            if !ckpt.trim().is_empty() {
                cmd.arg("--checkpoint").arg(ckpt);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }

        let out = cmd.output().map_err(|e| format!("启动 SAM 2 预测失败: {e}"))?;
        if !out.status.success() {
            let err_txt = String::from_utf8_lossy(&out.stderr);
            return Err(format!("SAM 2 单帧预测失败: {err_txt}"));
        }
        let stdout_txt = String::from_utf8_lossy(&out.stdout);
        let v: serde_json::Value = serde_json::from_str(stdout_txt.trim())
            .map_err(|e| format!("解析 SAM 2 输出失败: {e} ({stdout_txt})"))?;

        Ok(Sam2PreviewResult {
            mask_png_path: out_mask.to_string_lossy().to_string(),
            score: v.get("score").and_then(|x| x.as_f64()).unwrap_or(0.0),
            foreground_pixels: v
                .get("foregroundPixels")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize,
            width: v.get("width").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            height: v.get("height").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        })
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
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
async fn export_model_cmd(req: ExportModelRequest) -> Result<ExportModelResult, String> {
    tokio::task::spawn_blocking(move || export_model_file(&req))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
fn get_latest_ply(dir: String) -> Option<String> {
    find_newest_ply(Path::new(&dir))
}

#[tauri::command]
async fn get_static_server_port(state: State<'_, AppState>) -> Result<u16, String> {
    state.static_port.get_or_try_init(static_server::start_static_server).await.copied()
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
async fn start_geometry_reconstruction(
    app: AppHandle,
    state: State<'_, AppState>,
    req: GeometryRunRequest,
) -> Result<(), String> {
    state
        .process_manager
        .run_geometry_reconstruction(app, req)
        .await
}

#[tauri::command]
async fn start_sam2_propagate(
    app: AppHandle,
    state: State<'_, AppState>,
    req: Sam2PropagateRequest,
) -> Result<(), String> {
    state.process_manager.run_sam2_propagate(app, req).await
}

#[tauri::command]
async fn get_native_engine_info(state: State<'_, AppState>) -> Result<NativeEngineInfoDto, String> {
    Ok(state.training.engine_info().await)
}

#[tauri::command]
async fn start_native_training(
    app: AppHandle,
    state: State<'_, AppState>,
    req: NativeTrainStartRequest,
) -> Result<NativeTrainSessionDto, String> {
    state
        .training
        .start_training(app, &state.process_manager, req)
        .await
}

#[tauri::command]
async fn list_training_checkpoints(
    project_dir: String,
) -> Result<Vec<training::types::TrainingCheckpointDto>, String> {
    tokio::task::spawn_blocking(move || {
        training::checkpoints::list_training_checkpoints(Path::new(&project_dir))
    }).await.map_err(|e| format!("读取训练检查点失败: {e}"))?
}

#[tauri::command]
async fn pause_training(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<ControlAckDto, String> {
    state.training.pause_training(&session_id)
}

#[tauri::command]
async fn resume_training(
    state: State<'_, AppState>,
    session_id: String,
) -> Result<ControlAckDto, String> {
    state.training.resume_training(&session_id)
}

#[tauri::command]
async fn cancel_training(
    state: State<'_, AppState>,
    session_id: String,
    reason: Option<String>,
) -> Result<ControlAckDto, String> {
    state
        .training
        .cancel_training(
            &session_id,
            reason.as_deref().unwrap_or("任务已由用户手动停止"),
        )
        .await
}

#[tauri::command]
async fn get_training_state(
    state: State<'_, AppState>,
    session_id: Option<String>,
) -> Result<Option<TrainingStateEventDto>, String> {
    Ok(state.training.get_training_state(session_id.as_deref()))
}

#[tauri::command]
async fn set_training_preview(
    state: State<'_, AppState>,
    req: SetTrainingPreviewRequest,
) -> Result<PreviewConfigDto, String> {
    state.training.set_training_preview(req)
}

#[tauri::command]
async fn get_training_preview(
    state: State<'_, AppState>,
    session_id: String,
    last_seen_seq: u64,
) -> Result<tauri::ipc::Response, String> {
    let bytes = state
        .training
        .get_training_preview(&session_id, last_seen_seq)?;
    Ok(tauri::ipc::Response::new(bytes))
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
async fn start_install_ai_pack(
    app: AppHandle,
    state: State<'_, AppState>,
    req: InstallAiPackRequest,
) -> Result<(), String> {
    state.process_manager.run_install_ai_pack(app, req).await
}

#[tauri::command]
async fn stop_active_process(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    if scene_commands::signal_cancel(&state.scene_export, None) {
        return Ok(true);
    }
    state.process_manager.stop(Some(&app)).await
}

#[tauri::command]
async fn is_process_running(state: State<'_, AppState>) -> Result<bool, String> {
    Ok(state.process_manager.is_running().await)
}

#[tauri::command]
async fn get_colmap_sparse_data(project_dir: String) -> Result<ColmapSparseSnapshot, String> {
    tokio::task::spawn_blocking(move || {
        load_geometry_sparse_snapshot(Path::new(&project_dir), None, None)
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn get_geometry_sparse_data(
    project_dir: String,
    run_id: Option<String>,
    model_ply_path: Option<String>,
    apply_alignment: Option<bool>,
) -> Result<ColmapSparseSnapshot, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::load_geometry_sparse_snapshot_ex(
            Path::new(&project_dir),
            run_id.as_deref(),
            model_ply_path.as_deref(),
            apply_alignment.unwrap_or(true),
        )
    })
    .await
    .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn get_geometry_alignment(
    project_dir: String,
    run_id: String,
) -> Result<reconstruction::alignment::GeometryAlignmentState, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::alignment::load_geometry_alignment_state(Path::new(&project_dir), &run_id)
    })
    .await
    .map_err(|e| format!("读取坐标校正状态任务异常: {e}"))?
}

#[tauri::command]
async fn get_geometry_diagnostics(
    project_dir: String,
    run_id: String,
) -> Result<reconstruction::diagnostics::GeometryDiagnosticsReport, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::diagnostics::load_geometry_diagnostics(Path::new(&project_dir), &run_id)
    })
    .await
    .map_err(|e| format!("读取轨迹诊断任务异常: {e}"))?
}

#[tauri::command]
async fn preview_geometry_alignment(
    project_dir: String,
    run_id: String,
    params: reconstruction::alignment::AlignmentEditParams,
) -> Result<reconstruction::alignment::GeometryAlignmentRecord, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::alignment::preview_geometry_alignment(
            Path::new(&project_dir),
            &run_id,
            &params,
        )
    })
    .await
    .map_err(|e| format!("预览坐标校正任务异常: {e}"))?
}

#[tauri::command]
async fn save_geometry_alignment(
    project_dir: String,
    run_id: String,
    params: reconstruction::alignment::AlignmentEditParams,
) -> Result<reconstruction::alignment::GeometryAlignmentRecord, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::alignment::save_geometry_alignment(
            Path::new(&project_dir),
            &run_id,
            &params,
        )
    })
    .await
    .map_err(|e| format!("保存坐标校正任务异常: {e}"))?
}

#[tauri::command]
async fn get_geometry_registration_report(
    project_dir: String, run_id: String,
) -> Result<reconstruction::registration::GeometryRegistrationReport, String> {
    tokio::task::spawn_blocking(move || reconstruction::registration::load_registration_report(Path::new(&project_dir), &run_id))
        .await.map_err(|e| format!("读取注册状态任务异常: {e}"))?
}

#[tauri::command]
async fn get_geometry_reshoot_plan(
    project_dir: String,
    run_id: String,
) -> Result<reconstruction::reshoot::ReshootGuidanceReport, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::reshoot::load_reshoot_guidance_report(Path::new(&project_dir), &run_id)
    })
    .await
    .map_err(|e| format!("生成补拍建议任务异常: {e}"))?
}

#[tauri::command]
async fn compare_geometry_runs_cmd(
    project_dir: String,
    baseline_run_id: String,
    candidate_run_id: String,
) -> Result<reconstruction::reshoot::GeometryRunComparison, String> {
    tokio::task::spawn_blocking(move || {
        reconstruction::reshoot::compare_geometry_runs(
            Path::new(&project_dir),
            &baseline_run_id,
            &candidate_run_id,
        )
    })
    .await
    .map_err(|e| format!("对比几何版本任务异常: {e}"))?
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
async fn process_ply(req: ProcessPlyRequest, state: State<'_, AppState>) -> Result<ProcessPlyResponse, String> {
    let pm = &state.process_manager;
    pm.reserve_external_slot("model-processing", req.project_dir.clone(), Some("model-processing".into()), None).await?;
    let result = tokio::task::spawn_blocking(move || {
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

            // Inherit source model's geometryRunId / maskSetId if inputPath matches a registered version
            let (src_geo_id, src_mask_id): (Option<String>, Option<String>) =
                if let Ok(conn) = project_store::open_project_db(proj_dir) {
                    conn.query_row(
                        "SELECT geometry_run_id, mask_set_id FROM model_versions WHERE ply_path = ?1 ORDER BY rowid DESC LIMIT 1",
                        rusqlite::params![&req.input_path],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .unwrap_or((None, None))
                } else {
                    (None, None)
                };

            register_model_version(
                proj_dir,
                &version_id,
                &version_name,
                "processed",
                &model_dir,
                &target_ply,
                0,
                None,
                src_geo_id.as_deref(),
                src_mask_id.as_deref(),
                None,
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
                geometry_run_id: src_geo_id,
                mask_set_id: src_mask_id,
                dataset_summary_json: None,
                tool_versions_json: None,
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
            crate::scene_store::SceneStore::default()
                .preserve_path_if_referenced(Path::new(&out_str))?;
            let result = process_ply_file(&req, &out_str)?;
            Ok(ProcessPlyResponse {
                result,
                registered_version: None,
            })
        }
    })
    .await
    .map_err(|e| format!("Task join error: {e}")).and_then(|result| result);
    pm.release_slot_if_matching("model-processing", Some("model-processing")).await;
    result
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
    state: State<'_, AppState>,
) -> Result<CropResult, String> {
    let pm = &state.process_manager;
    pm.reserve_external_slot("model-processing", None, Some("model-processing".into()), None).await?;
    let result = tokio::task::spawn_blocking(move || {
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
    .map_err(|e| format!("Task join error: {e}")).and_then(|result| result);
    pm.release_slot_if_matching("model-processing", Some("model-processing")).await;
    result
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let instance_guard = Arc::new(std::sync::Mutex::new(
        single_instance::SingleInstanceGuard::acquire(
            env_detector::resolve_data_root().join("workbench"),
        ),
    ));
    if instance_guard.lock().unwrap().is_none() {
        return;
    }
    app_logger::init(env!("CARGO_PKG_VERSION"));

    let app_state = AppState {
        process_manager: ProcessManager::default(),
        training: NativeTrainingCoordinator::new(),
        #[cfg(feature = "brush-native")]
        ls_queue: large_scene::queue_orchestrator::LsQueueManager::default(),
        static_port: Arc::new(OnceCell::new()),
        scene_export: Default::default(),
        capture_import: Arc::new(capture_commands::CaptureImportJob::default()),
        lan_receiver: Arc::new(lan_commands::LanReceiverJob::default()),
    };

    let setup_guard = instance_guard.clone();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(app_state)
        .setup(move |app| {
            tool_manager::init_runtime_roots(
                app.path().app_local_data_dir().ok(),
                app.path().resource_dir().ok(),
            );
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_zoom(1.0);
            }
            if let Ok(mut guard) = setup_guard.lock() {
                if let Some(ref mut g) = *guard {
                    g.start_listener(app.handle().clone());
                }
            }
            let show_item = MenuItem::with_id(app, "tray_show", "显示主窗口", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "tray_quit", "退出 3DGS Studio", true, None::<&str>)?;
            let tray_menu = Menu::with_items(app, &[&show_item, &quit_item])?;
            let mut tray_builder = TrayIconBuilder::with_id("main-tray")
                .tooltip("3DGS Studio")
                .menu(&tray_menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "tray_show" => single_instance::show_main_window(app),
                    "tray_quit" => {
                        single_instance::show_main_window(app);
                        let _ = app.emit("tray-quit-requested", ());
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        single_instance::show_main_window(tray.app_handle());
                    }
                });
            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            tray_builder.build(app)?;

            let app_handle = app.handle().clone();
            let pm = app.state::<AppState>().process_manager.clone();
            let training = app.state::<AppState>().training.clone();
            training.attach(app_handle, pm.clone());
            let training_for_stop = training.clone();
            #[cfg(feature = "brush-native")]
            let ls_queue_for_stop = app.state::<AppState>().ls_queue.clone();
            pm.set_native_stop_hook(Arc::new(move || {
                let t = training_for_stop.clone();
                #[cfg(feature = "brush-native")]
                let lsq = ls_queue_for_stop.clone();
                Box::pin(async move {
                    let stopped_train = t.cancel_active_if_any("任务已由用户手动停止").await?;
                    #[cfg(feature = "brush-native")]
                    let stopped_ls = if lsq.has_active_queue() {
                        lsq.trigger_stop_from_host(&t);
                        true
                    } else {
                        false
                    };
                    #[cfg(not(feature = "brush-native"))]
                    let stopped_ls = false;
                    Ok(stopped_train || stopped_ls)
                })
            }));

            let static_port = app.state::<AppState>().static_port.clone();
            tauri::async_runtime::spawn(async move {
                let _ = static_port.get_or_try_init(static_server::start_static_server).await;
            });
            tauri::async_runtime::spawn_blocking(|| {
                mark_all_projects_interrupted_runs_on_startup();
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_app_paths,
            append_app_log,
            hide_to_tray,
            exit_app,
            get_toolchain_info,
            get_core_tool_version,
            check_app_update,
            install_app_update,
            get_cross_platform_tools_status,
            get_tools_config_cmd,
            save_tools_config_cmd,
            probe_ai_environment_cmd,
            check_colmap_path,
            list_projects_cmd,
            create_project_cmd,
            open_project_cmd,
            get_project_detail_cmd,
            get_model_initial_view_cmd,
            save_model_initial_view_cmd,
            import_assets_cmd,
            capture_commands::plan_capture_import_cmd,
            capture_commands::import_capture_package_cmd,
            capture_commands::cancel_capture_import_cmd,
            capture_commands::list_capture_sessions_cmd,
            lan_commands::start_lan_receiver_cmd,
            lan_commands::decide_lan_transfer_cmd,
            lan_commands::stop_lan_receiver_cmd,
            list_batch_media_cmd,
            delete_project_items_cmd,
            update_media_status_cmd,
            batch_update_media_status_cmd,
            analyze_batch_quality_cmd,
            preview_vggt_keyframes_cmd,
            set_active_geometry_run_cmd,
            bind_model_geometry_run_cmd,
            get_geometry_run_images_cmd,
            import_mask_folder_cmd,
            get_mask_set_manifest_cmd,
            check_mask_coverage_cmd,
            fill_missing_masks_white_cmd,
            toggle_mask_polarity_cmd,
            set_active_mask_set_cmd,
            save_edited_mask_cmd,
            sam2_predict_frame_cmd,
            export_ply_file_cmd,
            export_model_cmd,
            get_latest_ply,
            get_static_server_port,
            start_extract_frames,
            start_colmap_sfm,
            start_geometry_reconstruction,
            start_sam2_propagate,
            get_native_engine_info,
            start_native_training,
            list_training_checkpoints,
            pause_training,
            resume_training,
            cancel_training,
            get_training_state,
            set_training_preview,
            get_training_preview,
            large_scene::commands::ls_analyze_scene_cmd,
            large_scene::commands::ls_restore_trial_cmd,
            large_scene::commands::ls_clear_preview_cache_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_run_trials_and_calibration_cmd,
            large_scene::commands::ls_list_parent_runs_cmd,
            large_scene::commands::ls_get_queue_snapshot_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_start_queue_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_resume_queue_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_pause_queue_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_resume_paused_queue_cmd,
            #[cfg(feature = "brush-native")]
            large_scene::commands::ls_stop_and_save_queue_cmd,
            large_scene::delivery_commands::ls_build_delivery,
            large_scene::delivery_commands::ls_read_delivery,
            large_scene::delivery_commands::ls_export_delivery,
            large_scene::delivery_commands::ls_inspect_seam,
            large_scene::delivery_commands::ls_prepare_block_retrain,
            large_scene::pack_commands::ls_build_scene_pack,
            large_scene::pack_commands::ls_open_scene_pack,
            large_scene::pack_commands::ls_read_scene_page,
            large_scene::pack_commands::ls_import_scene_pack,
            large_scene::pack_commands::ls_copy_scene_pack,
            large_scene::pack_commands::ls_list_scene_packs,
            large_scene::pack_commands::ls_open_scene_pack_revision,
            start_tools_setup,
            start_install_ai_pack,
            stop_active_process,
            is_process_running,
            get_ply_bounds,
            get_ply_stats,
            process_ply,
            crop_ply,
            get_colmap_sparse_data,
            get_geometry_sparse_data,
            get_geometry_alignment,
            get_geometry_diagnostics,
            preview_geometry_alignment,
            save_geometry_alignment,
            get_geometry_registration_report,
            get_geometry_reshoot_plan,
            compare_geometry_runs_cmd,
            scene_commands::list_model_assets,
            scene_commands::import_model_asset,
            scene_commands::hide_model_asset,
            scene_commands::relink_external_model_asset,
            scene_commands::pin_model_assets,
            scene_commands::list_scenes,
            scene_commands::open_scene,
            scene_commands::save_scene,
            scene_commands::preview_scene_model,
            scene_commands::preview_library_model,
            scene_commands::relink_scene_model,
            scene_commands::relink_scene,
            scene_commands::list_asset_references,
            scene_commands::preserve_asset_revision,
            scene_commands::check_scene_updates,
            scene_commands::get_model_thumbnail,
            scene_commands::solve_point_pair_alignment,
            scene_commands::plan_scene_export,
            scene_commands::start_scene_export,
            scene_commands::cancel_scene_export,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(move |app_handle, event| {
        if let RunEvent::ExitRequested { .. } | RunEvent::Exit = event {
            let state = app_handle.state::<AppState>();
            state.lan_receiver.stop_all();
            state.capture_import.cancel_all();
            scene_commands::signal_cancel(&state.scene_export, None);
            #[cfg(feature = "brush-native")]
            state.ls_queue.trigger_stop_from_host(&state.training);
            state.training.cancel_on_app_exit();
            state.process_manager.terminate_sync_on_exit();
            if matches!(event, RunEvent::Exit) {
                if let Ok(mut guard) = instance_guard.lock() {
                    let _ = guard.take();
                }
            }
        }
    });
}
