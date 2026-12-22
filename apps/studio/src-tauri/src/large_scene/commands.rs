use std::path::Path;
use std::time::{Duration, Instant};

use tauri::ipc::Channel;
use tauri::State;
#[cfg(feature = "brush-native")]
use tauri::{AppHandle, Emitter};

use super::analysis_progress::AnalysisProgress;
#[cfg(feature = "brush-native")]
use crate::process_manager::ProcessStatusPayload;
use crate::{large_scene, AppState};

#[tauri::command]
pub async fn ls_analyze_scene_cmd(
    req: large_scene::analysis_preview::LargeSceneAnalysisRequest,
    on_progress: Channel<AnalysisProgress>,
) -> Result<large_scene::analysis_preview::LargeSceneAnalysisResult, String> {
    tokio::task::spawn_blocking(move || {
        let mut last_update = Instant::now();
        large_scene::analysis_preview::analyze_with_progress(&req, |progress| {
            if progress.is_intermediate_count()
                && last_update.elapsed() < Duration::from_millis(150)
            {
                return;
            }
            last_update = Instant::now();
            let _ = on_progress.send(progress);
        })
    })
    .await
    .map_err(|e| format!("大场景只读分析任务异常: {e}"))?
}

#[tauri::command]
pub async fn ls_restore_trial_cmd(
    req: large_scene::analysis_preview::LargeSceneAnalysisRequest,
) -> Result<large_scene::trial_calibration::LargeSceneTrialReport, String> {
    tokio::task::spawn_blocking(move || super::trial_confirmation::restore_latest_trial(&req))
        .await
        .map_err(|e| format!("读取试训报告任务异常：{e}"))?
}

#[tauri::command]
pub async fn ls_clear_preview_cache_cmd(project_dir: String) -> Result<(), String> {
    tokio::task::spawn_blocking(move || {
        let cache_dir = Path::new(&project_dir)
            .join("training")
            .join("ls_preview_cache");
        if cache_dir.is_dir() {
            std::fs::remove_dir_all(&cache_dir)
                .map_err(|e| format!("清理大场景预览缓存失败: {e}"))?;
        }
        Ok(())
    })
    .await
    .map_err(|e| format!("清理大场景预览缓存任务异常: {e}"))?
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_run_trials_and_calibration_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    req: large_scene::trial_calibration::LargeSceneTrialRequest,
) -> Result<large_scene::trial_calibration::LargeSceneTrialReport, String> {
    let project_dir = req.analysis_request.project_dir.clone();
    let trial_slot_id = format!("ls_trial_{}", std::process::id());
    state
        .process_manager
        .reserve_external_slot(
            "ls_trial",
            Some(project_dir.clone()),
            Some(trial_slot_id.clone()),
            Some("brush-native".to_string()),
        )
        .await?;

    let _ = app.emit(
        "process-status",
        ProcessStatusPayload {
            stage: "ls_trial".to_string(),
            status: "running".to_string(),
            exit_code: None,
            message: "正在运行大场景独立试训与显存校准...".to_string(),
            output_artifact: None,
            project_dir: Some(project_dir.clone()),
            run_id: Some(trial_slot_id.clone()),
            engine: Some("brush-native".to_string()),
        },
    );

    let coord = state.training.clone();
    let runner: large_scene::trial_calibration::IsolatedSessionRunner<'_> =
        Box::new(move |train_req| {
            let c = coord.clone();
            Box::pin(async move { c.run_isolated_trial_session(train_req).await })
        });

    let res =
        large_scene::trial_calibration::run_large_scene_trials_and_calibration(&req, runner).await;
    state
        .process_manager
        .release_slot_if_matching("ls_trial", Some(&trial_slot_id))
        .await;

    match &res {
        Ok(report) => {
            let _ = app.emit(
                "process-status",
                ProcessStatusPayload {
                    stage: "ls_trial".to_string(),
                    status: "completed".to_string(),
                    exit_code: Some(0),
                    message: format!("大场景试训校准完成 ({} 轮运行)", report.runs.len()),
                    output_artifact: Some(report.report_path.clone()),
                    project_dir: Some(project_dir),
                    run_id: Some(trial_slot_id),
                    engine: Some("brush-native".to_string()),
                },
            );
        }
        Err(err) => {
            let _ = app.emit(
                "process-status",
                ProcessStatusPayload {
                    stage: "ls_trial".to_string(),
                    status: "failed".to_string(),
                    exit_code: Some(1),
                    message: format!("大场景试训校准失败: {err}"),
                    output_artifact: None,
                    project_dir: Some(project_dir),
                    run_id: Some(trial_slot_id),
                    engine: Some("brush-native".to_string()),
                },
            );
        }
    }

    res
}

#[tauri::command]
pub async fn ls_list_parent_runs_cmd(
    project_dir: String,
) -> Result<Vec<large_scene::queue_store::LsParentRunSummaryDto>, String> {
    tokio::task::spawn_blocking(move || {
        large_scene::queue_store::list_ls_parent_runs(Path::new(&project_dir))
    })
    .await
    .map_err(|e| format!("读取大场景运行列表任务异常: {e}"))?
}

#[tauri::command]
pub async fn ls_get_queue_snapshot_cmd(
    state: State<'_, AppState>,
    project_dir: String,
    run_id: String,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    #[cfg(feature = "brush-native")]
    let active_matching = state
        .ls_queue
        .active_run_info()
        .is_some_and(|(dir, rid, _, _)| rid == run_id && dir == Path::new(&project_dir));
    #[cfg(not(feature = "brush-native"))]
    let active_matching = {
        let _ = state;
        false
    };
    tokio::task::spawn_blocking(move || {
        let proj = Path::new(&project_dir);
        if !active_matching {
            let _ = large_scene::queue_store::reconcile_ls_run(proj, &run_id, false);
        }
        large_scene::queue_store::load_ls_queue_snapshot(proj, &run_id)
    })
    .await
    .map_err(|e| format!("读取大场景队列快照任务异常: {e}"))?
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_start_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    req: large_scene::queue_store::LsStartQueueRequest,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    state
        .ls_queue
        .start_new_queue(
            Some(large_scene::queue_orchestrator::tauri_queue_sink(app)),
            &state.process_manager,
            state.training.clone(),
            req,
        )
        .await
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_resume_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    req: large_scene::queue_orchestrator::LsResumeQueueRequest,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    state
        .ls_queue
        .resume_queue(
            Some(large_scene::queue_orchestrator::tauri_queue_sink(app)),
            &state.process_manager,
            state.training.clone(),
            req,
        )
        .await
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_pause_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    project_dir: String,
    run_id: String,
    expected_attempt: Option<u32>,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    let sink = large_scene::queue_orchestrator::tauri_queue_sink(app);
    state.ls_queue.pause_queue(
        Some(&sink),
        &state.training,
        Path::new(&project_dir),
        &run_id,
        expected_attempt,
    )
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_resume_paused_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    project_dir: String,
    run_id: String,
    expected_attempt: Option<u32>,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    let sink = large_scene::queue_orchestrator::tauri_queue_sink(app);
    state.ls_queue.resume_paused_queue(
        Some(&sink),
        &state.training,
        Path::new(&project_dir),
        &run_id,
        expected_attempt,
    )
}

#[cfg(feature = "brush-native")]
#[tauri::command]
pub async fn ls_stop_and_save_queue_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    project_dir: String,
    run_id: String,
    expected_attempt: Option<u32>,
) -> Result<large_scene::queue_store::LsQueueSnapshotDto, String> {
    let sink = large_scene::queue_orchestrator::tauri_queue_sink(app);
    state
        .ls_queue
        .stop_and_save_queue(
            Some(&sink),
            &state.training,
            Path::new(&project_dir),
            &run_id,
            expected_attempt,
        )
        .await
}
