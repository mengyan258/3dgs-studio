//! LS-P1-02, LS-P1-03, LS-P1-04, LS-P1-06: Single-GPU sequential large-scene queue
//! orchestrator, session/attempt fencing, Save-and-Stop lifecycle, failure classification,
//! user-confirmed degradation validation, and fault-injection tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brush_engine::events::{EngineEvent, EngineStatus};
use brush_engine::session::TrainRequest;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::process_manager::ProcessManager;
use crate::project_store::{now_iso, open_project_db};
use crate::training::native::NativeTrainingCoordinator;

use super::queue_store::{
    block_root_dir_for_run, commit_ls_checkpoint_with_intent, find_client_request_run_id,
    find_latest_valid_block_checkpoint, load_ls_persisted_plan, load_ls_queue_snapshot,
    prepare_block_attempt_inputs, prepare_or_get_confirmed_parent_run, reconcile_ls_run,
    LsPersistedPlan, LsQueueSnapshotDto, LsStartQueueRequest, VerifiedCheckpointRecord,
};

pub const LS_QUEUE_STATE_EVENT: &str = "ls-queue-state";

pub type LsQueueEventSink = Arc<dyn Fn(&str, &LsQueueSnapshotDto) + Send + Sync>;

pub fn tauri_queue_sink(app: tauri::AppHandle) -> LsQueueEventSink {
    use tauri::Emitter;
    Arc::new(move |event, payload| {
        let _ = app.emit(event, payload);
    })
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LsResumeBlockOverride {
    pub block_id: String,
    /// One of `"tighten_splats_no_preview"`, `"lower_resolution"`, `"defer_block"`,
    /// `"retry_commit_recovery"`, `"recheck_device"`, `"retry_from_scratch_reduced"`.
    pub action_kind: String,
    pub max_splats: Option<u32>,
    pub max_resolution: Option<u32>,
    pub preview_enabled: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LsResumeQueueRequest {
    pub project_dir: String,
    pub run_id: String,
    #[serde(default)]
    pub overrides: Vec<LsResumeBlockOverride>,
    #[serde(default)]
    pub expected_plan_hash: Option<String>,
    #[serde(default)]
    pub expected_input_hash: Option<String>,
    #[serde(default)]
    pub checkpoint_interval: Option<u32>,
}

#[derive(Debug, Clone)]
struct ActiveQueueControl {
    project_dir: PathBuf,
    run_id: String,
    slot_token: String,
    stop_requested: Arc<AtomicBool>,
    current_block_id: Option<String>,
    current_attempt: u32,
    current_session_id: Option<String>,
    next_event_seq: u64,
    last_progress_emit: Option<Instant>,
}

/// Coordinates a single active GPU large-scene block queue at a time across the app.
#[derive(Clone, Default)]
pub struct LsQueueManager {
    active: Arc<Mutex<Option<ActiveQueueControl>>>,
}

struct QueueSlotGuard {
    manager: LsQueueManager,
    pm: ProcessManager,
    slot_run_id: String,
    released: bool,
}

impl QueueSlotGuard {
    async fn release_now(&mut self) {
        if !self.released {
            self.released = true;
            {
                let mut guard = self.manager.active.lock().unwrap();
                if guard
                    .as_ref()
                    .is_some_and(|a| a.slot_token == self.slot_run_id)
                {
                    *guard = None;
                }
            }
            self.pm
                .release_slot_if_matching("ls_queue", Some(&self.slot_run_id))
                .await;
        }
    }
}

impl Drop for QueueSlotGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            {
                let mut guard = self.manager.active.lock().unwrap();
                if guard
                    .as_ref()
                    .is_some_and(|a| a.slot_token == self.slot_run_id)
                {
                    *guard = None;
                }
            }
            let pm = self.pm.clone();
            let rid = self.slot_run_id.clone();
            spawn_queue_task(async move {
                pm.release_slot_if_matching("ls_queue", Some(&rid)).await;
            });
        }
    }
}

/// Pure helper verifying monotonic event sequencing and `(session_id, attempt)` fencing (`F4-4`).
pub(crate) fn should_accept_fenced_event(
    expected_session_id: &str,
    expected_attempt: u32,
    event_session_id: &str,
    event_attempt: u32,
) -> bool {
    expected_attempt > 0
        && expected_attempt == event_attempt
        && !expected_session_id.is_empty()
        && expected_session_id == event_session_id
}

/// Pure helper classifying Brush engine failure stage & message into normalized P1 recovery stages.
pub(crate) fn classify_failure_stage(engine_stage: Option<&str>, message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("out of memory")
        || lower.contains("oom")
        || lower.contains("allocate")
        || lower.contains("allocation")
        || lower.contains("vram")
        || message.contains("显存")
    {
        return "gpu_memory";
    }
    if engine_stage == Some("device") || lower.contains("device") || lower.contains("adapter") {
        if lower.contains("lost") {
            return "device_lost";
        }
        return "device_init";
    }
    if engine_stage == Some("export") {
        return "export";
    }
    if message.contains("刷盘") || message.contains("落盘") || message.contains("检查点") {
        return "persistence";
    }
    "train"
}

fn emit_snapshot(
    manager: &LsQueueManager,
    sink: Option<&LsQueueEventSink>,
    project_dir: &Path,
    run_id: &str,
    persist_seq: bool,
) -> Result<LsQueueSnapshotDto, String> {
    let seq = {
        let mut guard = manager.active.lock().unwrap();
        if let Some(ctrl) = guard.as_mut().filter(|c| c.run_id == run_id) {
            ctrl.next_event_seq = ctrl.next_event_seq.saturating_add(1);
            ctrl.next_event_seq
        } else {
            let conn = open_project_db(project_dir)?;
            let prev: i64 = conn
                .query_row(
                    "SELECT last_event_seq FROM ls_parent_runs WHERE run_id = ?1",
                    params![run_id],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            (prev.max(0) as u64).saturating_add(1)
        }
    };

    if persist_seq {
        if let Ok(conn) = open_project_db(project_dir) {
            let _ = conn.execute(
                "UPDATE ls_parent_runs SET last_event_seq = MAX(last_event_seq, ?2) WHERE run_id = ?1",
                params![run_id, seq as i64],
            );
        }
    }

    let mut snap = load_ls_queue_snapshot(project_dir, run_id)?;
    snap.event_seq = seq.to_string();
    if let Some(emit) = sink {
        emit(LS_QUEUE_STATE_EVENT, &snap);
    }
    Ok(snap)
}

fn maybe_emit_throttled_progress(
    manager: &LsQueueManager,
    sink: Option<&LsQueueEventSink>,
    project_dir: &Path,
    run_id: &str,
) {
    let should_emit = {
        let mut guard = manager.active.lock().unwrap();
        if let Some(ctrl) = guard.as_mut().filter(|c| c.run_id == run_id) {
            let now = Instant::now();
            if ctrl
                .last_progress_emit
                .is_none_or(|prev| now.duration_since(prev) >= Duration::from_millis(250))
            {
                ctrl.last_progress_emit = Some(now);
                true
            } else {
                false
            }
        } else {
            false
        }
    };
    if should_emit {
        let _ = emit_snapshot(manager, sink, project_dir, run_id, false);
    }
}

impl LsQueueManager {
    pub fn has_active_queue(&self) -> bool {
        self.active.lock().unwrap().is_some()
    }

    pub fn active_run_info(&self) -> Option<(PathBuf, String, Option<String>, u32)> {
        self.active.lock().unwrap().as_ref().map(|c| {
            (
                c.project_dir.clone(),
                c.run_id.clone(),
                c.current_session_id.clone(),
                c.current_attempt,
            )
        })
    }

    /// Start a new confirmed large-scene parent run and enqueue all blocks sequentially (`LS-P1-01` + `LS-P1-02`).
    pub async fn start_new_queue(
        &self,
        sink: Option<LsQueueEventSink>,
        pm: &ProcessManager,
        coord: NativeTrainingCoordinator,
        req: LsStartQueueRequest,
    ) -> Result<LsQueueSnapshotDto, String> {
        let project_dir = PathBuf::from(&req.analysis_request.project_dir);
        if !project_dir.is_dir() {
            return Err(format!("项目目录不存在: {}", project_dir.display()));
        }

        // Fast idempotent lookup by `client_request_id` BEFORE claiming GPU slot, so double clicks
        // or retries while running return the current parent run cleanly without spurious busy errors.
        if let Some(existing_run_id) =
            find_client_request_run_id(&project_dir, &req.client_request_id)?
        {
            return load_ls_queue_snapshot(&project_dir, &existing_run_id);
        }

        let proj_str = project_dir.to_string_lossy().to_string();
        let temp_tok = format!("ls_init_{}", chrono::Utc::now().timestamp_micros());
        pm.reserve_external_slot("ls_queue", Some(proj_str), Some(temp_tok.clone()), None)
            .await?;

        let (snap, plan, is_new) = match prepare_or_get_confirmed_parent_run(&req) {
            Ok(v) => v,
            Err(e) => {
                pm.release_slot_if_matching("ls_queue", Some(&temp_tok))
                    .await;
                return Err(e);
            }
        };

        if !is_new {
            pm.release_slot_if_matching("ls_queue", Some(&temp_tok))
                .await;
            return Ok(snap);
        }

        pm.update_slot_run_id("ls_queue", Some(&temp_tok), Some(snap.run_id.clone()))
            .await;

        let initial_seq = snap.event_seq.parse::<u64>().unwrap_or(0);
        let stop_requested = Arc::new(AtomicBool::new(false));
        {
            let mut guard = self.active.lock().unwrap();
            *guard = Some(ActiveQueueControl {
                project_dir: project_dir.clone(),
                run_id: snap.run_id.clone(),
                slot_token: snap.run_id.clone(),
                stop_requested: stop_requested.clone(),
                current_block_id: None,
                current_attempt: 0,
                current_session_id: None,
                next_event_seq: initial_seq,
                last_progress_emit: None,
            });
        }

        let run_id = snap.run_id.clone();
        let slot_guard = QueueSlotGuard {
            manager: self.clone(),
            pm: pm.clone(),
            slot_run_id: run_id.clone(),
            released: false,
        };

        let mgr = self.clone();
        let sink_clone = sink.clone();
        let proj_clone = project_dir.clone();
        let run_clone = run_id.clone();
        let ckpt_interval = req.checkpoint_interval;
        spawn_queue_task(async move {
            run_queue_worker(
                mgr,
                sink_clone,
                coord,
                slot_guard,
                proj_clone,
                run_clone,
                plan,
                stop_requested,
                ckpt_interval,
            )
            .await;
        });

        emit_snapshot(self, sink.as_ref(), &project_dir, &run_id, true)
    }

    /// Resume an unfinished large-scene parent run (`stopped | interrupted | failed | incomplete`),
    /// after applying & validating user-confirmed recovery/degradation choices (`LS-P1-04`).
    pub async fn resume_queue(
        &self,
        sink: Option<LsQueueEventSink>,
        pm: &ProcessManager,
        coord: NativeTrainingCoordinator,
        req: LsResumeQueueRequest,
    ) -> Result<LsQueueSnapshotDto, String> {
        let project_dir = PathBuf::from(&req.project_dir);
        if !project_dir.is_dir() {
            return Err(format!("项目目录不存在: {}", project_dir.display()));
        }
        if self.has_active_queue() {
            return Err("已有大场景训练队列正在运行，请等待或先暂停/停止当前队列".to_string());
        }
        pm.reserve_external_slot(
            "ls_queue",
            Some(project_dir.to_string_lossy().into_owned()),
            Some(req.run_id.clone()),
            None,
        )
        .await?;
        let mut slot_guard = QueueSlotGuard {
            manager: self.clone(),
            pm: pm.clone(),
            slot_run_id: req.run_id.clone(),
            released: false,
        };

        // Reconcile disk & commit intents first (`LS-P1-03`).
        let _quarantined = reconcile_ls_run(&project_dir, &req.run_id, false)?;
        let plan = load_ls_persisted_plan(&project_dir, &req.run_id)?;

        if let Some(ref exp_in) = req.expected_input_hash {
            if exp_in != &plan.input_hash {
                return Err(format!(
                    "冻结输入摘要不匹配（期望 {exp_in}，记录 {}），拒绝跨版本混用恢复点",
                    plan.input_hash
                ));
            }
        }
        if let Some(ref exp_pl) = req.expected_plan_hash {
            if exp_pl != &plan.plan_hash {
                return Err(format!(
                    "分块计划摘要不匹配（期望 {exp_pl}，记录 {}），拒绝跨计划恢复",
                    plan.plan_hash
                ));
            }
        }

        // Serialize changes to attempts and recovery choices with queue startup.
        apply_resume_overrides(&project_dir, &plan, &req.run_id, &req.overrides).await?;
        validate_resume_preconditions(&project_dir, &plan, &req.run_id)?;

        let snap_before = load_ls_queue_snapshot(&project_dir, &req.run_id)?;
        let has_runnable = snap_before
            .blocks
            .iter()
            .any(|b| matches!(b.status.as_str(), "pending" | "stopped" | "interrupted"));
        if !has_runnable {
            // Re-evaluate final parent status (may be completed or incomplete if only deferred/failed remain).
            update_parent_terminal_status_from_blocks(&project_dir, &req.run_id)?;
            slot_guard.release_now().await;
            return emit_snapshot(self, sink.as_ref(), &project_dir, &req.run_id, true);
        }

        let stop_requested = Arc::new(AtomicBool::new(false));
        let initial_seq = snap_before.event_seq.parse::<u64>().unwrap_or(0);
        {
            let conn = open_project_db(&project_dir)?;
            let now = now_iso();
            conn.execute(
                "UPDATE ls_parent_runs SET status = 'running', error_message = NULL, updated_at = ?2 WHERE run_id = ?1",
                params![&req.run_id, &now],
            )
            .map_err(|e| format!("更新恢复运行状态失败: {e}"))?;
        }
        {
            let mut guard = self.active.lock().unwrap();
            *guard = Some(ActiveQueueControl {
                project_dir: project_dir.clone(),
                run_id: req.run_id.clone(),
                slot_token: req.run_id.clone(),
                stop_requested: stop_requested.clone(),
                current_block_id: None,
                current_attempt: 0,
                current_session_id: None,
                next_event_seq: initial_seq,
                last_progress_emit: None,
            });
        }

        let mgr = self.clone();
        let sink_clone = sink.clone();
        let run_clone = req.run_id.clone();
        let ckpt_interval = req.checkpoint_interval;
        spawn_queue_task(async move {
            run_queue_worker(
                mgr,
                sink_clone,
                coord,
                slot_guard,
                project_dir,
                run_clone,
                plan,
                stop_requested,
                ckpt_interval,
            )
            .await;
        });

        emit_snapshot(
            self,
            sink.as_ref(),
            Path::new(&req.project_dir),
            &req.run_id,
            true,
        )
    }

    /// Pause the active block session without releasing GPU context or queue slot.
    pub fn pause_queue(
        &self,
        sink: Option<&LsQueueEventSink>,
        coord: &NativeTrainingCoordinator,
        project_dir: &Path,
        run_id: &str,
        expected_attempt: Option<u32>,
    ) -> Result<LsQueueSnapshotDto, String> {
        let session_id = {
            let guard = self.active.lock().unwrap();
            let ctrl = guard
                .as_ref()
                .filter(|c| c.run_id == run_id)
                .ok_or_else(|| format!("队列 {run_id} 当前未在运行"))?;
            if let Some(exp) = expected_attempt {
                if exp != ctrl.current_attempt {
                    return Err(format!(
                        "陈旧尝试控制请求被拒绝（期望 attempt={exp}，当前 attempt={}）",
                        ctrl.current_attempt
                    ));
                }
            }
            ctrl.current_session_id
                .clone()
                .ok_or_else(|| "当前正在切换分块边界，请稍后再试暂停".to_string())?
        };

        coord.pause_ls_session(&session_id)?;
        {
            let conn = open_project_db(project_dir)?;
            let now = now_iso();
            conn.execute(
                "UPDATE ls_parent_runs SET status = 'paused', updated_at = ?2 WHERE run_id = ?1",
                params![run_id, &now],
            )
            .map_err(|e| e.to_string())?;
        }
        emit_snapshot(self, sink, project_dir, run_id, true)
    }

    /// Resume a paused block session cleanly.
    pub fn resume_paused_queue(
        &self,
        sink: Option<&LsQueueEventSink>,
        coord: &NativeTrainingCoordinator,
        project_dir: &Path,
        run_id: &str,
        expected_attempt: Option<u32>,
    ) -> Result<LsQueueSnapshotDto, String> {
        let session_id = {
            let guard = self.active.lock().unwrap();
            let ctrl = guard
                .as_ref()
                .filter(|c| c.run_id == run_id)
                .ok_or_else(|| format!("队列 {run_id} 当前未处于活动运行"))?;
            if let Some(exp) = expected_attempt {
                if exp != ctrl.current_attempt {
                    return Err(format!(
                        "陈旧尝试控制请求被拒绝（期望 attempt={exp}，当前 attempt={}）",
                        ctrl.current_attempt
                    ));
                }
            }
            ctrl.current_session_id
                .clone()
                .ok_or_else(|| "当前无挂起的分块会话可恢复".to_string())?
        };

        coord.resume_ls_session(&session_id)?;
        {
            let conn = open_project_db(project_dir)?;
            let now = now_iso();
            conn.execute(
                "UPDATE ls_parent_runs SET status = 'running', updated_at = ?2 WHERE run_id = ?1",
                params![run_id, &now],
            )
            .map_err(|e| e.to_string())?;
        }
        emit_snapshot(self, sink, project_dir, run_id, true)
    }

    /// Save completed steps of the active block at a clean boundary and stop the queue (`F4-3`).
    pub async fn stop_and_save_queue(
        &self,
        sink: Option<&LsQueueEventSink>,
        coord: &NativeTrainingCoordinator,
        project_dir: &Path,
        run_id: &str,
        expected_attempt: Option<u32>,
    ) -> Result<LsQueueSnapshotDto, String> {
        let (session_id, stop_flag) = {
            let guard = self.active.lock().unwrap();
            let Some(ctrl) = guard.as_ref().filter(|c| c.run_id == run_id) else {
                // Already stopped / terminal: idempotent return.
                return load_ls_queue_snapshot(project_dir, run_id);
            };
            if let Some(exp) = expected_attempt {
                if exp != ctrl.current_attempt {
                    return Err(format!(
                        "陈旧尝试停止请求被拒绝（期望 attempt={exp}，当前 attempt={}）",
                        ctrl.current_attempt
                    ));
                }
            }
            (ctrl.current_session_id.clone(), ctrl.stop_requested.clone())
        };

        // Immediately prevent dequeueing any subsequent block even if current block is finishing commit.
        stop_flag.store(true, Ordering::SeqCst);

        if let Some(sid) = session_id {
            // If engine already reached Completed/Exporting between calls, `cancel_ls_session` may
            // return InvalidState; in that case `stop_requested` ensures orchestrator stops right
            // after committing the finalizing block.
            let _ = coord
                .cancel_ls_session(&sid, "用户主动保存并停止大场景队列")
                .await;
        }
        emit_snapshot(self, sink, project_dir, run_id, true)
    }

    /// Trigger stop-and-save synchronously/asynchronously when global `ProcessManager::stop` or app exit fires.
    pub fn trigger_stop_from_host(&self, coord: &NativeTrainingCoordinator) {
        let active = self.active_run_info();
        if let Some((_, _, sid_opt, _)) = active {
            if let Some(ctrl) = self.active.lock().unwrap().as_ref() {
                ctrl.stop_requested.store(true, Ordering::SeqCst);
            }
            if let Some(sid) = sid_opt {
                let c = coord.clone();
                spawn_queue_task(async move {
                    let _ = c
                        .cancel_ls_session(&sid, "全局停止/退出前保存大场景进度")
                        .await;
                });
            }
        }
    }
}

fn spawn_queue_task<F>(fut: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    tokio::spawn(fut);
}

/// Validate & apply user recovery overrides before starting/resuming (`LS-P1-04` + `F5-1`).
pub(crate) async fn apply_resume_overrides(
    project_dir: &Path,
    plan: &LsPersistedPlan,
    run_id: &str,
    overrides: &[LsResumeBlockOverride],
) -> Result<(), String> {
    if overrides.is_empty() {
        return Ok(());
    }
    let now = now_iso();
    for ov in overrides {
        let (status, eff_splats, eff_res, error_stage): (String, u32, u32, Option<String>) = {
            let conn = open_project_db(project_dir)?;
            conn.query_row(
                "SELECT status, effective_max_splats, effective_max_resolution, error_stage
                 FROM ls_block_states WHERE run_id = ?1 AND block_id = ?2",
                params![run_id, &ov.block_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u32,
                        r.get::<_, i64>(2)? as u32,
                        r.get::<_, Option<String>>(3)?,
                    ))
                },
            )
            .map_err(|e| format!("未找到分块 {} 状态: {e}", ov.block_id))?
        };
        if status == "completed" {
            return Err(format!("块 {} 已完成且产出不可覆盖，禁止修改", ov.block_id));
        }

        let valid_ckpt = find_latest_valid_block_checkpoint(
            project_dir,
            run_id,
            &ov.block_id,
            &plan.input_hash,
            &plan.plan_hash,
        );

        match ov.action_kind.as_str() {
            "defer_block" => {
                let conn = open_project_db(project_dir)?;
                conn.execute(
                    "UPDATE ls_block_states SET status = 'deferred', updated_at = ?3 WHERE run_id = ?1 AND block_id = ?2",
                    params![run_id, &ov.block_id, &now],
                )
                .map_err(|e| e.to_string())?;
            }
            "tighten_splats_no_preview" => {
                let ckpt = valid_ckpt.ok_or_else(|| {
                    format!("块 {} 无可用有效恢复点，无法按已保存点数收紧", ov.block_id)
                })?;
                let new_splats = ov.max_splats.unwrap_or(ckpt.splat_count as u32);
                if u64::from(new_splats) < ckpt.splat_count {
                    return Err(format!(
                        "块 {} 禁止将高斯上限 ({new_splats}) 设低于当前恢复点点数 ({})",
                        ov.block_id, ckpt.splat_count
                    ));
                }
                let conn = open_project_db(project_dir)?;
                conn.execute(
                    "UPDATE ls_block_states
                     SET status = 'stopped', effective_max_splats = ?3, preview_enabled = 0,
                         error_stage = NULL, error_message = NULL, updated_at = ?4
                     WHERE run_id = ?1 AND block_id = ?2",
                    params![run_id, &ov.block_id, i64::from(new_splats), &now],
                )
                .map_err(|e| e.to_string())?;
            }
            "lower_resolution" => {
                let suggested = if eff_res > 1280 {
                    1280
                } else if eff_res > 1024 {
                    1024
                } else {
                    (eff_res * 3 / 4).max(512)
                };
                let new_res = ov.max_resolution.unwrap_or(suggested);
                if new_res < 256 || new_res >= eff_res {
                    return Err(format!(
                        "块 {} 降分辨率目标 ({new_res}) 必须严格低于当前分辨率 ({eff_res}) 且不少于 256",
                        ov.block_id
                    ));
                }
                let new_splats = ov.max_splats.unwrap_or(eff_splats);
                if let Some(ref ckpt) = valid_ckpt {
                    if u64::from(new_splats) < ckpt.splat_count {
                        return Err(format!(
                            "块 {} 禁止将高斯上限 ({new_splats}) 设低于当前恢复点点数 ({})",
                            ov.block_id, ckpt.splat_count
                        ));
                    }
                }
                let preview_flag = i64::from(ov.preview_enabled.unwrap_or(false));
                let conn = open_project_db(project_dir)?;
                conn.execute(
                    "UPDATE ls_block_states
                     SET status = 'stopped', effective_max_resolution = ?3, effective_max_splats = ?4,
                         preview_enabled = ?5, error_stage = NULL, error_message = NULL, updated_at = ?6
                     WHERE run_id = ?1 AND block_id = ?2",
                    params![
                        run_id,
                        &ov.block_id,
                        i64::from(new_res),
                        i64::from(new_splats),
                        preview_flag,
                        &now
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
            "retry_commit_recovery" => {
                let _ = reconcile_ls_run(project_dir, run_id, false)?;
                let conn = open_project_db(project_dir)?;
                let re_status: String = conn
                    .query_row(
                        "SELECT status FROM ls_block_states WHERE run_id = ?1 AND block_id = ?2",
                        params![run_id, &ov.block_id],
                        |r| r.get(0),
                    )
                    .map_err(|e| e.to_string())?;
                if re_status != "completed" {
                    conn.execute(
                        "UPDATE ls_block_states SET status = 'stopped', error_stage = NULL, error_message = NULL, updated_at = ?3
                         WHERE run_id = ?1 AND block_id = ?2",
                        params![run_id, &ov.block_id, &now],
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            "recheck_device" => {
                brush_engine::probe_native_device().await.map_err(|e| {
                    format!("GPU 设备仍不可用，请检查驱动或重启应用后再恢复队列: {e}")
                })?;
                let conn = open_project_db(project_dir)?;
                conn.execute(
                    "UPDATE ls_block_states SET status = 'stopped', error_stage = NULL, error_message = NULL, updated_at = ?3
                     WHERE run_id = ?1 AND block_id = ?2",
                    params![run_id, &ov.block_id, &now],
                )
                .map_err(|e| e.to_string())?;
            }
            "retry_from_scratch_reduced" => {
                let new_splats = ov
                    .max_splats
                    .unwrap_or_else(|| (eff_splats * 4 / 5).max(100_000));
                let new_res = ov.max_resolution.unwrap_or_else(|| eff_res.min(1024));
                if error_stage.as_deref() == Some("gpu_memory")
                    && new_splats >= eff_splats
                    && new_res >= eff_res
                    && ov.preview_enabled.unwrap_or(true)
                {
                    return Err(format!(
                        "块 {} 上次因显存不足失败，禁止使用完全相同或更高配置自动重试",
                        ov.block_id
                    ));
                }
                if let Some(ref ckpt) = valid_ckpt {
                    if u64::from(new_splats) < ckpt.splat_count {
                        return Err(format!(
                            "块 {} 禁止将高斯上限 ({new_splats}) 设低于当前恢复点点数 ({})",
                            ov.block_id, ckpt.splat_count
                        ));
                    }
                }
                let conn = open_project_db(project_dir)?;
                conn.execute(
                    "UPDATE ls_block_states
                     SET status = 'stopped', effective_max_splats = ?3, effective_max_resolution = ?4,
                         preview_enabled = ?5, error_stage = NULL, error_message = NULL, updated_at = ?6
                     WHERE run_id = ?1 AND block_id = ?2",
                    params![
                        run_id,
                        &ov.block_id,
                        i64::from(new_splats),
                        i64::from(new_res),
                        i64::from(ov.preview_enabled.unwrap_or(false)),
                        &now
                    ],
                )
                .map_err(|e| e.to_string())?;
            }
            other => {
                return Err(format!("未知恢复动作: {other}"));
            }
        }
    }
    Ok(())
}

/// Forbid resuming a queue automatically into an uncalibrated OOM retry loop (`LS-P1-04` + `F5-1`),
/// and verify intactness of already completed blocks.
pub(crate) fn validate_resume_preconditions(
    project_dir: &Path,
    plan: &LsPersistedPlan,
    run_id: &str,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let mut stmt = conn
        .prepare(
            "SELECT block_id, status, error_stage, final_ply_sha256, effective_max_splats
             FROM ls_block_states WHERE run_id = ?1 ORDER BY order_index ASC",
        )
        .map_err(|e| e.to_string())?;
    let rows = stmt
        .query_map(params![run_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, i64>(4)? as u32,
            ))
        })
        .map_err(|e| e.to_string())?;

    for row in rows.flatten() {
        let (block_id, status, error_stage, final_sha, eff_splats) = row;
        if status == "completed" {
            let ok = find_latest_valid_block_checkpoint(
                project_dir,
                run_id,
                &block_id,
                &plan.input_hash,
                &plan.plan_hash,
            )
            .is_some_and(|checkpoint| {
                checkpoint.is_final && final_sha.as_deref() == Some(&checkpoint.sha256)
            });
            if !ok {
                return Err(format!(
                    "已完成块 {block_id} 输出校验失败，需先修复或重新核算"
                ));
            }
        } else if status == "failed" && error_stage.as_deref() == Some("gpu_memory") {
            return Err(format!(
                "块 {block_id} 因显存不足失败，必须先在恢复卡片中选择降级或暂缓动作，禁止同参数自动重试"
            ));
        } else if matches!(status.as_str(), "pending" | "stopped" | "interrupted") {
            if let Some(ckpt) = find_latest_valid_block_checkpoint(
                project_dir,
                run_id,
                &block_id,
                &plan.input_hash,
                &plan.plan_hash,
            ) {
                if u64::from(eff_splats) < ckpt.splat_count {
                    return Err(format!(
                        "块 {block_id} 配置上限 ({eff_splats}) 低于已保存点数 ({})",
                        ckpt.splat_count
                    ));
                }
            }
        }
    }
    Ok(())
}

mod worker;
#[cfg(test)]
use worker::query_next_runnable_block;
use worker::{run_queue_worker, update_parent_terminal_status_from_blocks};

#[cfg(test)]
mod tests;
