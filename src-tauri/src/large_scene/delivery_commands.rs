use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use tauri::State;

use super::delivery::{self, DeliveryView};
use crate::AppState;

const STAGE: &str = "ls_delivery";

pub(super) async fn run_job<T: Send + 'static>(
    state: State<'_, AppState>,
    task_id: String,
    job: impl FnOnce(Arc<AtomicBool>) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    state
        .process_manager
        .reserve_external_slot(STAGE, None, Some(task_id.clone()), None)
        .await?;
    let cancel = Arc::new(AtomicBool::new(false));
    *state.scene_export.lock().unwrap_or_else(|e| e.into_inner()) =
        Some((task_id.clone(), cancel.clone()));
    let result = tokio::task::spawn_blocking(move || job(cancel)).await;
    *state.scene_export.lock().unwrap_or_else(|e| e.into_inner()) = None;
    state
        .process_manager
        .release_slot_if_matching(STAGE, Some(&task_id))
        .await;
    result.map_err(|e| format!("大场景交付任务异常：{e}"))?
}

pub(super) fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Acquire) {
        Err("已取消大场景交付".into())
    } else {
        Ok(())
    }
}

#[tauri::command]
pub async fn ls_build_delivery(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    run_id: String,
) -> Result<DeliveryView, String> {
    run_job(state, task_id, move |cancel| {
        delivery::build_delivery(&project_dir, &run_id, || check_cancel(&cancel))
    })
    .await
}

#[tauri::command]
pub async fn ls_read_delivery(
    project_dir: PathBuf,
    run_id: String,
) -> Result<Option<DeliveryView>, String> {
    tokio::task::spawn_blocking(move || delivery::find_delivery(&project_dir, &run_id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_export_delivery(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    revision_id: String,
    destination: PathBuf,
    baseline: bool,
) -> Result<(), String> {
    run_job(state, task_id, move |cancel| {
        delivery::export_delivery(&project_dir, &revision_id, &destination, baseline, || {
            check_cancel(&cancel)
        })
    })
    .await
}

#[tauri::command]
pub async fn ls_inspect_seam(
    project_dir: PathBuf,
    revision_id: String,
    seam_index: usize,
) -> Result<super::seam_preview::SeamPreview, String> {
    tokio::task::spawn_blocking(move || {
        super::seam_preview::load(&project_dir, &revision_id, seam_index)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_prepare_block_retrain(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    run_id: String,
    block_id: String,
) -> Result<super::queue_store::LsQueueSnapshotDto, String> {
    run_job(state, task_id, move |cancel| {
        super::queue_revision::prepare_retrain(&project_dir, &run_id, &block_id, || {
            check_cancel(&cancel)
        })
    })
    .await
}
