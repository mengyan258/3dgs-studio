use crate::asset_catalog::{AssetReferenceImpact, ModelAsset, PreviewModel, SourceUpdateInfo};
use crate::process_manager::ProcessStatusPayload;
use crate::scene_align::{AlignmentResult, PointPair};
use crate::scene_export::{self, ExportInput, ExportPlan, ExportResult, GaussianPly};
use crate::scene_store::{LocalCrop, OpenedScene, SceneDocument, SceneEntry, SceneSource, SceneStore};
use crate::AppState;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, State};

pub const EXPORT_STAGE: &str = "scene-export";
pub type ExportJob = Mutex<Option<(String, Arc<AtomicBool>)>>;

fn store(_app: &AppHandle) -> Result<SceneStore, String> {
    Ok(SceneStore::default())
}

async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tokio::task::spawn_blocking(work).await.map_err(|e| format!("工作台任务中断：{e}"))?
}

#[tauri::command]
pub async fn list_model_assets(app: AppHandle) -> Result<Vec<ModelAsset>, String> {
    let store = store(&app)?;
    blocking(move || store.list_assets()).await
}

#[tauri::command]
pub async fn import_model_asset(app: AppHandle, path: PathBuf) -> Result<ModelAsset, String> {
    let store = store(&app)?;
    blocking(move || store.register_asset(&path, None)).await
}

#[tauri::command]
pub async fn hide_model_asset(app: AppHandle, id: String) -> Result<(), String> {
    let store = store(&app)?;
    blocking(move || store.hide_asset(&id)).await
}

#[tauri::command]
pub async fn relink_external_model_asset(app: AppHandle, id: String, path: PathBuf) -> Result<(), String> {
    let store = store(&app)?;
    blocking(move || store.relink_external_asset(&id, &path)).await
}

#[tauri::command]
pub async fn pin_model_assets(app: AppHandle, ids: Vec<String>) -> Result<Vec<SceneSource>, String> {
    let store = store(&app)?;
    blocking(move || store.pin_assets(&ids)).await
}

#[tauri::command]
pub async fn list_scenes(app: AppHandle) -> Result<Vec<SceneEntry>, String> {
    let store = store(&app)?;
    blocking(move || store.list()).await
}

#[tauri::command]
pub async fn open_scene(app: AppHandle, scene_id: Option<String>, path: Option<PathBuf>) -> Result<OpenedScene, String> {
    let store = store(&app)?;
    blocking(move || store.open(scene_id.as_deref(), path)).await
}

#[tauri::command]
pub async fn save_scene(
    app: AppHandle,
    document: SceneDocument,
    path: PathBuf,
    expected: Option<String>,
) -> Result<OpenedScene, String> {
    static SAVING: Mutex<()> = Mutex::new(());
    let store = store(&app)?;
    blocking(move || {
        let _save = SAVING.lock().map_err(|_| "无法取得场景保存锁")?;
        store.save(document, &path, expected.as_deref())
    }).await
}

#[tauri::command]
pub async fn preview_scene_model(
    app: AppHandle,
    source: SceneSource,
    scene_path: Option<PathBuf>,
    crop: Option<LocalCrop>,
) -> Result<PreviewModel, String> {
    let store = store(&app)?;
    blocking(move || store.preview_model(&source, scene_path.as_deref(), crop)).await
}

#[tauri::command]
pub async fn preview_library_model(app: AppHandle, path: PathBuf) -> Result<PreviewModel, String> {
    let store = store(&app)?;
    blocking(move || store.preview_file(&path, None, None)).await
}

#[tauri::command]
pub async fn relink_scene_model(app: AppHandle, sha256: String, path: PathBuf) -> Result<(), String> {
    let store = store(&app)?;
    blocking(move || store.pin_file(&path, Some(&sha256)).map(|_| ())).await
}

#[tauri::command]
pub async fn relink_scene(app: AppHandle, scene_id: String, path: PathBuf) -> Result<OpenedScene, String> {
    let store = store(&app)?;
    blocking(move || store.relink_scene(&scene_id, path)).await
}

#[tauri::command]
pub async fn list_asset_references(
    app: AppHandle,
    asset_id: Option<String>,
    project_dir: Option<PathBuf>,
    model_id: Option<String>,
    run_id: Option<String>,
) -> Result<AssetReferenceImpact, String> {
    let store = store(&app)?;
    blocking(move || {
        if let Some(id) = asset_id {
            store.list_references_for_asset(&id)
        } else if let Some(dir) = project_dir {
            store.list_references_for_project_item(&dir, model_id.as_deref(), run_id.as_deref())
        } else {
            Err("缺少引用查询参数".into())
        }
    }).await
}

#[tauri::command]
pub async fn preserve_asset_revision(app: AppHandle, path: PathBuf) -> Result<Option<String>, String> {
    let store = store(&app)?;
    blocking(move || store.preserve_path_if_referenced(&path)).await
}

#[tauri::command]
pub async fn check_scene_updates(app: AppHandle, sources: Vec<SceneSource>) -> Result<Vec<SourceUpdateInfo>, String> {
    let store = store(&app)?;
    blocking(move || store.check_scene_updates(&sources)).await
}

#[tauri::command]
pub async fn get_model_thumbnail(app: AppHandle, path: PathBuf) -> Result<PathBuf, String> {
    let store = store(&app)?;
    blocking(move || store.model_thumbnail(&path)).await
}

#[tauri::command]
pub fn solve_point_pair_alignment(pairs: Vec<PointPair>) -> Result<AlignmentResult, String> {
    crate::scene_align::solve_point_pairs(&pairs)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportSelection {
    document: SceneDocument,
    scene_path: Option<PathBuf>,
    node_ids: Vec<String>,
}

impl ExportSelection {
    fn inputs(&self, store: &SceneStore, mut check: impl FnMut() -> Result<(), String>) -> Result<Vec<ExportInput>, String> {
        self.document.validate()?;
        let selected: HashSet<_> = self.node_ids.iter().collect();
        let sources: HashMap<_, _> = self.document.sources.iter().map(|source| (&source.revision_id, source)).collect();
        let mut paths = HashMap::new();
        let mut inputs = Vec::new();
        for node in self.document.nodes.iter().filter(|node| selected.contains(&node.id)) {
            check()?;
            let source = sources[&node.revision_id];
            if !paths.contains_key(&source.sha256) {
                let path = store.resolve_source(source, self.scene_path.as_deref())?;
                paths.insert(&source.sha256, path);
            }
            inputs.push(ExportInput { ply: GaussianPly::open(&paths[&source.sha256])?, node: node.clone() });
        }
        if inputs.len() != selected.len() {
            return Err("导出清单含有已移除的对象".into());
        }
        Ok(inputs)
    }

    fn provenance(&self) -> Result<String, String> {
        let selected: HashSet<_> = self.node_ids.iter().collect();
        let nodes: Vec<_> = self.document.nodes.iter().filter(|node| selected.contains(&node.id)).collect();
        let revisions: HashSet<_> = nodes.iter().map(|node| &node.revision_id).collect();
        let sources: Vec<_> = self.document.sources.iter().filter(|source| revisions.contains(&source.revision_id)).collect();
        let snapshot = serde_json::to_vec(&self.document).map_err(|e| e.to_string())?;
        serde_json::to_string(&serde_json::json!({
            "sceneId": self.document.scene_id,
            "fingerprint": crate::scene_store::digest(snapshot),
            "nodes": nodes,
            "sources": sources,
        })).map_err(|e| e.to_string())
    }
}

#[tauri::command]
pub async fn plan_scene_export(app: AppHandle, selection: ExportSelection) -> Result<ExportPlan, String> {
    let store = store(&app)?;
    blocking(move || scene_export::plan(&selection.inputs(&store, || Ok(()))?)).await
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ExportProgress {
    task_id: String,
    scanned: usize,
    total: usize,
}

fn export_status(app: &AppHandle, task_id: &str, status: &str, message: &str, output: Option<&Path>) {
    let _ = app.emit("process-status", ProcessStatusPayload {
        stage: EXPORT_STAGE.into(), status: status.into(), exit_code: None, message: message.into(),
        output_artifact: output.map(|path| path.to_string_lossy().into_owned()),
        project_dir: None, run_id: Some(task_id.to_owned()), engine: None,
    });
}

#[tauri::command]
pub async fn start_scene_export(
    app: AppHandle,
    state: State<'_, AppState>,
    task_id: String,
    selection: ExportSelection,
    path: PathBuf,
    register_result: bool,
) -> Result<ExportResult, String> {
    let store = store(&app)?;
    let cancel = Arc::new(AtomicBool::new(false));
    state.process_manager.reserve_external_slot(EXPORT_STAGE, None, Some(task_id.clone()), None).await?;
    // This command owns the slot until the blocking worker has stopped writing.
    *state.scene_export.lock().unwrap_or_else(|e| e.into_inner()) = Some((task_id.clone(), cancel.clone()));
    export_status(&app, &task_id, "running", "正在导出合并 PLY", None);
    let worker_app = app.clone();
    let worker_cancel = cancel.clone();
    let worker_task_id = task_id.clone();
    let result = blocking(move || {
        let check = || {
            if worker_cancel.load(Ordering::Acquire) { Err("已取消合并导出".into()) } else { Ok(()) }
        };
        let inputs = selection.inputs(&store, check)?;
        check()?;
        let provenance = register_result.then(|| selection.provenance()).transpose()?;
        let mut result = scene_export::write(&inputs, &path, false, 0, |scanned, total| {
            check()?;
            let _ = worker_app.emit("scene-export-progress", ExportProgress { task_id: worker_task_id.clone(), scanned, total });
            Ok(())
        })?;
        if let Some(provenance) = provenance {
            result.index_warning = store.register_asset(Path::new(&result.path), Some(&provenance)).err();
        }
        Ok(result)
    }).await;
    *state.scene_export.lock().unwrap_or_else(|e| e.into_inner()) = None;
    match &result {
        Ok(output) => export_status(&app, &task_id, "completed", "合并 PLY 已导出", Some(&output.path)),
        Err(error) => export_status(&app, &task_id,
            if cancel.load(Ordering::Acquire) { "cancelled" } else { "failed" }, error, None),
    }
    state.process_manager.release_slot_if_matching(EXPORT_STAGE, Some(&task_id)).await;
    result
}

pub fn signal_cancel(job: &ExportJob, task_id: Option<&str>) -> bool {
    let guard = job.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((active, flag)) = guard.as_ref() {
        if task_id.is_none_or(|id| active == id) {
            flag.store(true, Ordering::Release);
            return true;
        }
    }
    false
}

#[tauri::command]
pub fn cancel_scene_export(state: State<'_, AppState>, task_id: String) -> bool {
    signal_cancel(&state.scene_export, Some(&task_id))
}
