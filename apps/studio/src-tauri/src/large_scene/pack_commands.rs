use std::path::PathBuf;

use rusqlite::{params, OptionalExtension};
use serde::Serialize;
use tauri::{ipc::Response, State};

use super::delivery_commands::{check_cancel, run_job};
use super::pack::{self, ScenePackView};
use crate::{project_store::open_project_db, AppState};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackSummary {
    revision_id: String,
    finest_point_count: String,
}

#[tauri::command]
pub async fn ls_list_scene_packs(project_dir: PathBuf) -> Result<Vec<PackSummary>, String> {
    tokio::task::spawn_blocking(move || {
        let root = pack::pack_root(&project_dir);
        let mut found = Vec::new();
        if !root.is_dir() {
            return Ok(found);
        }
        for entry in std::fs::read_dir(root).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if let Some(revision) = entry.file_name().to_str() {
                if let Ok(view) = pack::open_pack(&project_dir, revision) {
                    found.push(PackSummary {
                        revision_id: view.revision_id,
                        finest_point_count: view.manifest.finest_point_count,
                    });
                }
            }
        }
        found.sort_by(|a, b| a.revision_id.cmp(&b.revision_id));
        Ok(found)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_open_scene_pack_revision(
    project_dir: PathBuf,
    revision_id: String,
) -> Result<ScenePackView, String> {
    tokio::task::spawn_blocking(move || pack::open_pack(&project_dir, &revision_id))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_build_scene_pack(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    fusion_revision: String,
) -> Result<ScenePackView, String> {
    run_job(state, task_id, move |cancel| {
        super::pack_build::build_pack(&project_dir, &fusion_revision, || check_cancel(&cancel))
    })
    .await
}

#[tauri::command]
pub async fn ls_open_scene_pack(
    project_dir: PathBuf,
    run_id: String,
) -> Result<Option<ScenePackView>, String> {
    tokio::task::spawn_blocking(move || {
        let revision = open_project_db(&project_dir)?.query_row(
            "SELECT v.published_revision_id
             FROM ls_versions v JOIN ls_parent_runs r ON v.version_id = r.version_id WHERE r.run_id = ?1",
            params![run_id], |row| row.get::<_, Option<String>>(0),
        ).optional().map_err(|e| e.to_string())?.flatten();
        revision.map(|id| pack::open_pack(&project_dir, &id)).transpose()
    }).await.map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_read_scene_page(
    project_dir: PathBuf,
    revision_id: String,
    node: u32,
) -> Result<Response, String> {
    tokio::task::spawn_blocking(move || {
        pack::read_page(&project_dir, &revision_id, node).map(Response::new)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn ls_import_scene_pack(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    source: PathBuf,
) -> Result<ScenePackView, String> {
    run_job(state, task_id, move |cancel| {
        super::pack_transfer::import_pack(&project_dir, &source, || check_cancel(&cancel))
    })
    .await
}

#[tauri::command]
pub async fn ls_copy_scene_pack(
    state: State<'_, AppState>,
    task_id: String,
    project_dir: PathBuf,
    revision_id: String,
    destination: PathBuf,
) -> Result<PathBuf, String> {
    run_job(state, task_id, move |cancel| {
        let view = pack::open_pack(&project_dir, &revision_id)?;
        super::pack_transfer::transfer_pack(
            &pack::pack_root(&project_dir).join(view.revision_id),
            &destination,
            || check_cancel(&cancel),
        )
        .map(|(_, path)| path)
    })
    .await
}
