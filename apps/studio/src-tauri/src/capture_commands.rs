//! Tauri commands and progress events for importing `.gsCapture` packages.

use crate::project_store::capture::{
    self, CaptureImportOptions, CaptureImportPhase, CaptureImportPlan, CaptureImportResult,
    CaptureSessionInfo,
};
use crate::project_store::open_project_db;
use crate::AppState;
use capture_format::Limits;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::{AppHandle, Emitter, State};

pub const CAPTURE_IMPORT_PROGRESS_EVENT: &str = "capture-import-progress";

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum CaptureImportMode {
    Plan,
    Import,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureImportProgressEvent {
    pub operation_id: String,
    pub project_dir: String,
    pub mode: CaptureImportMode,
    pub phase: CaptureImportPhase,
    pub processed_files: usize,
    pub total_files: Option<usize>,
    pub current_file: Option<String>,
}

struct ActiveOperation {
    project_dir: String,
    mode: CaptureImportMode,
    cancelled: Arc<AtomicBool>,
}

#[derive(Default)]
pub struct CaptureImportJob {
    operations: Mutex<HashMap<String, ActiveOperation>>,
}

struct OperationGuard<'a> {
    job: &'a CaptureImportJob,
    operation_id: String,
}

impl Drop for OperationGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut ops) = self.job.operations.lock() {
            ops.remove(&self.operation_id);
        }
    }
}

impl CaptureImportJob {
    fn register(
        &self,
        operation_id: &str,
        project_dir: &str,
        mode: CaptureImportMode,
    ) -> Result<Arc<AtomicBool>, String> {
        let trimmed = operation_id.trim();
        if trimmed.is_empty() {
            return Err("操作 ID 不能为空".to_string());
        }
        let mut ops = self
            .operations
            .lock()
            .map_err(|_| "采集包导入状态锁异常".to_string())?;
        if ops.contains_key(trimmed) {
            return Err("相同的采集包操作正在进行中，请勿重复提交".to_string());
        }
        if mode == CaptureImportMode::Import
            && ops
                .values()
                .any(|op| op.mode == CaptureImportMode::Import && op.project_dir == project_dir)
        {
            return Err("当前项目已有正在进行的采集包导入任务，请等待完成或先取消".to_string());
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        ops.insert(
            trimmed.to_string(),
            ActiveOperation {
                project_dir: project_dir.to_string(),
                mode,
                cancelled: cancelled.clone(),
            },
        );
        Ok(cancelled)
    }

    pub fn cancel(&self, operation_id: &str) -> Result<bool, String> {
        let ops = self
            .operations
            .lock()
            .map_err(|_| "采集包导入状态锁异常".to_string())?;
        if let Some(op) = ops.get(operation_id.trim()) {
            op.cancelled.store(true, Ordering::SeqCst);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn cancel_all(&self) {
        if let Ok(ops) = self.operations.lock() {
            for op in ops.values() {
                op.cancelled.store(true, Ordering::SeqCst);
            }
        }
    }
}

fn normalize_project_key(project_dir: &str) -> String {
    crate::env_detector::strip_windows_verbatim_prefix(Path::new(project_dir.trim()))
        .to_string_lossy()
        .to_string()
}

fn should_emit_progress(
    last_sent: &Option<(CaptureImportPhase, Instant)>,
    phase: CaptureImportPhase,
    processed_files: usize,
    total_files: Option<usize>,
    now: Instant,
) -> bool {
    processed_files == 0
        || total_files == Some(processed_files)
        || matches!(phase, CaptureImportPhase::Registering | CaptureImportPhase::Completed)
        || last_sent.as_ref().map_or(true, |(prev_phase, prev_time)| {
            *prev_phase != phase || now.duration_since(*prev_time).as_millis() >= 80
        })
}

fn validate_paths(project_dir: &str, package_path: &str) -> Result<(PathBuf, PathBuf), String> {
    let project = crate::env_detector::strip_windows_verbatim_prefix(Path::new(project_dir.trim()));
    if !project.is_dir() {
        return Err(format!("项目目录不存在: {}", project.display()));
    }
    let package = crate::env_detector::strip_windows_verbatim_prefix(Path::new(package_path.trim()));
    if !package.exists() {
        return Err(format!("采集包路径不存在: {}", package.display()));
    }
    Ok((project, package))
}

#[tauri::command]
pub async fn plan_capture_import_cmd(
    app: AppHandle,
    project_dir: String,
    package_path: String,
    operation_id: String,
    state: State<'_, AppState>,
) -> Result<CaptureImportPlan, String> {
    let (project, package) = validate_paths(&project_dir, &package_path)?;
    let project_key = normalize_project_key(&project_dir);
    let cancelled =
        state
            .capture_import
            .register(&operation_id, &project_key, CaptureImportMode::Plan)?;
    let job = state.capture_import.clone();
    let op_id = operation_id.trim().to_string();
    let emit_project_dir = project_dir.clone();

    let result = tokio::task::spawn_blocking(move || {
        let _guard = OperationGuard {
            job: &job,
            operation_id: op_id.clone(),
        };
        let flag = cancelled.clone();
        let is_cancelled = move || flag.load(Ordering::SeqCst);
        let options = CaptureImportOptions {
            expected_fingerprint: None,
            reimport_sessions: Vec::new(),
            is_cancelled: &is_cancelled,
            limits: Limits::default(),
        };
        let mut last_sent: Option<(CaptureImportPhase, Instant)> = None;
        capture::plan_capture_import(&project, &package, &options, |progress| {
            let now = Instant::now();
            if should_emit_progress(
                &last_sent,
                progress.phase,
                progress.processed_files,
                progress.total_files,
                now,
            ) {
                last_sent = Some((progress.phase, now));
                let _ = app.emit(
                    CAPTURE_IMPORT_PROGRESS_EVENT,
                    CaptureImportProgressEvent {
                        operation_id: op_id.clone(),
                        project_dir: emit_project_dir.clone(),
                        mode: CaptureImportMode::Plan,
                        phase: progress.phase,
                        processed_files: progress.processed_files,
                        total_files: progress.total_files,
                        current_file: progress.current_file,
                    },
                );
            }
        })
    })
    .await
    .map_err(|e| format!("检查采集包任务异常: {e}"))?;

    result
}

#[tauri::command]
pub async fn import_capture_package_cmd(
    app: AppHandle,
    project_dir: String,
    package_path: String,
    operation_id: String,
    expected_fingerprint: Option<String>,
    reimport_sessions: Option<Vec<String>>,
    state: State<'_, AppState>,
) -> Result<CaptureImportResult, String> {
    let (project, package) = validate_paths(&project_dir, &package_path)?;
    let project_key = normalize_project_key(&project_dir);
    let cancelled =
        state
            .capture_import
            .register(&operation_id, &project_key, CaptureImportMode::Import)?;
    let job = state.capture_import.clone();
    let op_id = operation_id.trim().to_string();
    let emit_project_dir = project_dir.clone();

    let result = tokio::task::spawn_blocking(move || {
        let _guard = OperationGuard {
            job: &job,
            operation_id: op_id.clone(),
        };
        let flag = cancelled.clone();
        let is_cancelled = move || flag.load(Ordering::SeqCst);
        let options = CaptureImportOptions {
            expected_fingerprint: expected_fingerprint
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            reimport_sessions: reimport_sessions.unwrap_or_default(),
            is_cancelled: &is_cancelled,
            limits: Limits::default(),
        };
        let mut last_sent: Option<(CaptureImportPhase, Instant)> = None;
        capture::import_capture_package(&project, &package, &options, |progress| {
            let now = Instant::now();
            if should_emit_progress(
                &last_sent,
                progress.phase,
                progress.processed_files,
                progress.total_files,
                now,
            ) {
                last_sent = Some((progress.phase, now));
                let _ = app.emit(
                    CAPTURE_IMPORT_PROGRESS_EVENT,
                    CaptureImportProgressEvent {
                        operation_id: op_id.clone(),
                        project_dir: emit_project_dir.clone(),
                        mode: CaptureImportMode::Import,
                        phase: progress.phase,
                        processed_files: progress.processed_files,
                        total_files: progress.total_files,
                        current_file: progress.current_file,
                    },
                );
            }
        })
    })
    .await
    .map_err(|e| format!("导入采集包任务异常: {e}"))?;

    result
}

#[tauri::command]
pub fn cancel_capture_import_cmd(
    operation_id: String,
    state: State<'_, AppState>,
) -> Result<bool, String> {
    state.capture_import.cancel(&operation_id)
}

#[tauri::command]
pub async fn list_capture_sessions_cmd(
    project_dir: String,
) -> Result<Vec<CaptureSessionInfo>, String> {
    let project = crate::env_detector::strip_windows_verbatim_prefix(Path::new(project_dir.trim()));
    if !project.is_dir() {
        return Err(format!("项目目录不存在: {}", project.display()));
    }
    tokio::task::spawn_blocking(move || {
        let conn = open_project_db(&project)?;
        capture::capture_sessions_of(&conn)
    })
    .await
    .map_err(|e| format!("查询手机采集来源任务异常: {e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operation_job_rejects_duplicate_and_allows_cancel() {
        let job = CaptureImportJob::default();
        let flag = job
            .register("op-1", "/proj/a", CaptureImportMode::Import)
            .expect("register first");
        assert!(!flag.load(Ordering::SeqCst));

        // Same operation ID rejected.
        assert!(job
            .register("op-1", "/proj/a", CaptureImportMode::Import)
            .is_err());
        // Concurrent import on same project rejected.
        assert!(job
            .register("op-2", "/proj/a", CaptureImportMode::Import)
            .is_err());
        // Different project import allowed.
        let _other = job
            .register("op-3", "/proj/b", CaptureImportMode::Import)
            .expect("register other project");

        assert!(job.cancel("op-1").unwrap());
        assert!(flag.load(Ordering::SeqCst));
        assert!(!job.cancel("missing").unwrap());
        // After guard drops, same project can register again.
        drop(OperationGuard {
            job: &job,
            operation_id: "op-1".to_string(),
        });
        assert!(job
            .register("op-4", "/proj/a", CaptureImportMode::Import)
            .is_ok());
    }

    #[test]
    fn cancel_all_sets_every_active_flag() {
        let job = CaptureImportJob::default();
        let a = job
            .register("op-a", "/proj/a", CaptureImportMode::Plan)
            .unwrap();
        let b = job
            .register("op-b", "/proj/b", CaptureImportMode::Import)
            .unwrap();
        job.cancel_all();
        assert!(a.load(Ordering::SeqCst));
        assert!(b.load(Ordering::SeqCst));
    }

    #[test]
    fn progress_throttle_always_emits_boundaries() {
        let now = Instant::now();
        assert!(should_emit_progress(
            &Some((CaptureImportPhase::Copying, now)),
            CaptureImportPhase::Copying,
            0,
            Some(10),
            now
        ));
        assert!(should_emit_progress(
            &Some((CaptureImportPhase::Copying, now)),
            CaptureImportPhase::Copying,
            10,
            Some(10),
            now
        ));
        assert!(should_emit_progress(
            &Some((CaptureImportPhase::Copying, now)),
            CaptureImportPhase::Registering,
            10,
            Some(10),
            now
        ));
        assert!(should_emit_progress(
            &Some((CaptureImportPhase::Copying, now)),
            CaptureImportPhase::Completed,
            10,
            Some(10),
            now
        ));
        assert!(!should_emit_progress(
            &Some((CaptureImportPhase::Copying, now)),
            CaptureImportPhase::Copying,
            3,
            Some(10),
            now
        ));
    }
}
