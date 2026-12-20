use super::*;

pub(super) fn update_parent_terminal_status_from_blocks(
    project_dir: &Path,
    run_id: &str,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    let total: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM ls_block_states WHERE run_id = ?1",
            params![run_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let completed: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM ls_block_states WHERE run_id = ?1 AND status = 'completed'",
            params![run_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    let failed: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM ls_block_states WHERE run_id = ?1 AND status = 'failed'",
            params![run_id],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let new_status = if total > 0 && completed == total {
        "completed"
    } else if failed > 0 && completed == 0 {
        "failed"
    } else {
        "incomplete"
    };

    conn.execute(
        "UPDATE ls_parent_runs SET status = ?2, current_block_id = NULL, updated_at = ?3 WHERE run_id = ?1",
        params![run_id, new_status, &now],
    )
    .map_err(|e| e.to_string())?;
    if new_status == "completed" {
        conn.execute(
            "UPDATE ls_versions SET status = 'completed', updated_at = ?2
             WHERE version_id = (SELECT version_id FROM ls_parent_runs WHERE run_id = ?1)",
            params![run_id, &now],
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(super) async fn run_queue_worker(
    manager: LsQueueManager,
    sink: Option<LsQueueEventSink>,
    coord: NativeTrainingCoordinator,
    mut slot_guard: QueueSlotGuard,
    project_dir: PathBuf,
    run_id: String,
    plan: LsPersistedPlan,
    stop_requested: Arc<AtomicBool>,
    checkpoint_interval: Option<u32>,
) {
    let run_dir = project_dir.join("training").join(&run_id);

    loop {
        if stop_requested.load(Ordering::SeqCst) {
            let _ = mark_parent_stopped(&project_dir, &run_id);
            let _ = emit_snapshot(&manager, sink.as_ref(), &project_dir, &run_id, true);
            break;
        }

        // Select the next runnable block strictly in `order_index` order (`pending`, `stopped`, `interrupted`).
        let next_block = query_next_runnable_block(&project_dir, &run_id);
        let Some(block_row) = next_block else {
            let _ = update_parent_terminal_status_from_blocks(&project_dir, &run_id);
            let _ = emit_snapshot(&manager, sink.as_ref(), &project_dir, &run_id, true);
            break;
        };

        let outcome = execute_single_block(
            &manager,
            sink.as_ref(),
            &coord,
            &project_dir,
            &run_dir,
            &run_id,
            &plan,
            &block_row,
            &stop_requested,
            checkpoint_interval,
        )
        .await;

        match outcome {
            BlockOutcome::Completed => {
                // `BrushEngine` calls `device.memory_cleanup()` on the CubeCL actor thread before terminal state.
                if stop_requested.load(Ordering::SeqCst) {
                    let _ = mark_parent_stopped(&project_dir, &run_id);
                    let _ = emit_snapshot(&manager, sink.as_ref(), &project_dir, &run_id, true);
                    break;
                }
            }
            BlockOutcome::Stopped => {
                let _ = mark_parent_stopped(&project_dir, &run_id);
                let _ = emit_snapshot(&manager, sink.as_ref(), &project_dir, &run_id, true);
                break;
            }
            BlockOutcome::Failed(msg) => {
                let _ = mark_parent_failed(&project_dir, &run_id, &msg);
                let _ = emit_snapshot(&manager, sink.as_ref(), &project_dir, &run_id, true);
                break;
            }
        }
    }

    slot_guard.release_now().await;
}

#[derive(Debug, Clone)]
pub(super) struct RunnableBlockRow {
    pub(super) block_id: String,
    latest_attempt: u32,
    pub(super) effective_max_splats: u32,
    pub(super) effective_max_resolution: u32,
    effective_sh_degree: u32,
    pub(super) preview_enabled: bool,
}

enum BlockOutcome {
    Completed,
    Stopped,
    Failed(String),
}

pub(super) fn query_next_runnable_block(
    project_dir: &Path,
    run_id: &str,
) -> Option<RunnableBlockRow> {
    let conn = open_project_db(project_dir).ok()?;
    conn.query_row(
        "SELECT block_id, latest_attempt, effective_max_splats, effective_max_resolution, effective_sh_degree, preview_enabled
         FROM ls_block_states
         WHERE run_id = ?1 AND status IN ('pending', 'stopped', 'interrupted')
         ORDER BY order_index ASC LIMIT 1",
        params![run_id],
        |r| {
            Ok(RunnableBlockRow {
                block_id: r.get(0)?,
                latest_attempt: r.get::<_, i64>(1)? as u32,
                effective_max_splats: r.get::<_, i64>(2)? as u32,
                effective_max_resolution: r.get::<_, i64>(3)? as u32,
                effective_sh_degree: r.get::<_, i64>(4)? as u32,
                preview_enabled: r.get::<_, i64>(5)? != 0,
            })
        },
    )
    .ok()
}

fn mark_parent_stopped(project_dir: &Path, run_id: &str) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    conn.execute(
        "UPDATE ls_parent_runs SET status = 'stopped', current_block_id = NULL, updated_at = ?2 WHERE run_id = ?1",
        params![run_id, &now],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn mark_parent_failed(project_dir: &Path, run_id: &str, msg: &str) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    conn.execute(
        "UPDATE ls_parent_runs SET status = 'failed', error_message = ?2, updated_at = ?3 WHERE run_id = ?1",
        params![run_id, msg, &now],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

async fn execute_single_block(
    manager: &LsQueueManager,
    sink: Option<&LsQueueEventSink>,
    coord: &NativeTrainingCoordinator,
    project_dir: &Path,
    run_dir: &Path,
    run_id: &str,
    plan: &LsPersistedPlan,
    block: &RunnableBlockRow,
    stop_requested: &Arc<AtomicBool>,
    checkpoint_interval: Option<u32>,
) -> BlockOutcome {
    let block_spec = match plan.blocks.iter().find(|b| b.block_id == block.block_id) {
        Some(s) => s,
        None => return BlockOutcome::Failed(format!("计划中缺少块 {}", block.block_id)),
    };

    let prep = tokio::task::spawn_blocking({
        let pdir = project_dir.to_path_buf();
        let rid = run_id.to_string();
        let bid = block.block_id.clone();
        let splats = block.effective_max_splats;
        let res = block.effective_max_resolution;
        move || prepare_block_attempt_inputs(&pdir, &rid, &bid, splats, res)
    })
    .await;

    let (start_iter, recoverable_ckpt, b_root, train_ds, eval_ds_opt) = match prep {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let _ = record_block_failure(
                project_dir,
                run_id,
                &block.block_id,
                block.latest_attempt,
                "persistence",
                &e,
            );
            return BlockOutcome::Failed(e);
        }
        Err(e) => return BlockOutcome::Failed(format!("准备分块任务线程失败: {e}")),
    };

    let attempt = block.latest_attempt.saturating_add(1);
    let session_id = format!("ls_{run_id}_b{}_a{attempt}", block.block_id);
    let attempt_dir = b_root.join("attempts").join(format!("attempt_{attempt}"));
    if let Err(e) = std::fs::create_dir_all(&attempt_dir) {
        let msg = format!("创建 attempt_{attempt} 目录失败: {e}");
        let _ = record_block_failure(
            project_dir,
            run_id,
            &block.block_id,
            block.latest_attempt,
            "persistence",
            &msg,
        );
        return BlockOutcome::Failed(msg);
    }

    if let Err(e) = begin_block_attempt_db(
        project_dir,
        run_id,
        &block.block_id,
        attempt,
        &session_id,
        block.effective_max_splats,
        block.effective_max_resolution,
        block.effective_sh_degree,
        plan.target_iterations,
        start_iter,
        recoverable_ckpt.as_ref().map(|c| c.id),
    ) {
        return BlockOutcome::Failed(e);
    }

    {
        let mut guard = manager.active.lock().unwrap();
        if let Some(ctrl) = guard.as_mut().filter(|c| c.run_id == run_id) {
            ctrl.current_block_id = Some(block.block_id.clone());
            ctrl.current_attempt = attempt;
            ctrl.current_session_id = Some(session_id.clone());
        }
    }
    let _ = emit_snapshot(manager, sink, project_dir, run_id, true);

    let output_ply_path = attempt_dir.join(format!("final_stage_attempt_{attempt}.ply"));
    let req = TrainRequest {
        session_id: session_id.clone(),
        dataset_dir: train_ds,
        checkpoint_dir: attempt_dir.clone(),
        output_ply_path: output_ply_path.clone(),
        max_iterations: plan.target_iterations,
        max_resolution: block.effective_max_resolution,
        max_splats: block.effective_max_splats,
        sh_degree: block.effective_sh_degree,
        eval_every: plan.target_iterations.max(100),
        eval_split_every: None,
        seed: Some(plan.seed),
        extra_args: String::new(),
        resume_config: None,
        start_iter,
        eval_dataset_dir: eval_ds_opt,
        sample_memory_every: Some(100),
        preserve_checkpoints: true,
        checkpoint_interval,
    };

    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    if let Err(e) = coord.start_ls_block_session(req, event_tx) {
        let stage = classify_failure_stage(Some("device"), &e);
        let _ = record_attempt_and_block_failure(
            project_dir,
            run_id,
            &block.block_id,
            attempt,
            stage,
            &e,
        );
        clear_active_session_fields(manager, run_id);
        return BlockOutcome::Failed(e);
    }

    if !block.preview_enabled {
        let _ = coord.set_ls_session_preview(&session_id, false);
    }
    if stop_requested.load(Ordering::SeqCst) {
        let _ = coord
            .cancel_ls_session(&session_id, "用户主动保存并停止大场景队列")
            .await;
    }

    let mut latest_ckpt: Option<VerifiedCheckpointRecord> = recoverable_ckpt;
    let mut latest_iter = start_iter;
    let mut commit_error: Option<String> = None;

    let outcome = loop {
        let Some(ev) = event_rx.recv().await else {
            break BlockOutcome::Failed("训练事件通道提前关闭".to_string());
        };

        // Strict `(session_id, attempt)` event fence (`LS-P1-02` + `F4-4`).
        let ev_sid = event_session_id(&ev);
        if !should_accept_fenced_event(&session_id, attempt, ev_sid, attempt) {
            continue;
        }
        if let EngineEvent::StateChanged { state } = &ev {
            if state.status.is_terminal() {
                if let Some(telemetry) = &state.telemetry {
                    if let Err(error) = crate::large_scene::delivery::write_json(
                        &attempt_dir.join("telemetry.json"),
                        telemetry,
                    ) {
                        eprintln!(
                            "块 {} 第 {attempt} 次训练统计保存失败：{error}",
                            block.block_id
                        );
                    }
                }
            }
        }

        match ev {
            EngineEvent::Progress { state } => {
                latest_iter = state.metrics.iter.max(latest_iter);
                if let Ok(conn) = open_project_db(project_dir) {
                    let now = now_iso();
                    let _ = conn.execute(
                        "UPDATE ls_block_states SET completed_iter = MAX(completed_iter, ?3), updated_at = ?4
                         WHERE run_id = ?1 AND block_id = ?2",
                        params![run_id, &block.block_id, i64::from(latest_iter), &now],
                    );
                    let _ = conn.execute(
                        "UPDATE ls_block_attempts SET completed_iter = MAX(completed_iter, ?4), updated_at = ?5
                         WHERE run_id = ?1 AND block_id = ?2 AND attempt = ?3",
                        params![run_id, &block.block_id, i64::from(attempt), i64::from(latest_iter), &now],
                    );
                }
                maybe_emit_throttled_progress(manager, sink, project_dir, run_id);
            }
            EngineEvent::CheckpointSaved { step, path, .. } => {
                latest_iter = step.max(latest_iter);
                let src = PathBuf::from(&path);
                let target_rel = format!("attempts/attempt_{attempt}/ckpt_{step:06}.ply");
                let res = tokio::task::spawn_blocking({
                    let pdir = project_dir.to_path_buf();
                    let rid = run_id.to_string();
                    let bid = block.block_id.clone();
                    let origin = block_spec.local_origin;
                    let ih = plan.input_hash.clone();
                    let ph = plan.plan_hash.clone();
                    let src_ckpt = latest_ckpt.as_ref().map(|c| c.id);
                    move || {
                        commit_ls_checkpoint_with_intent(
                            &pdir,
                            &rid,
                            &bid,
                            attempt,
                            step,
                            &src,
                            &target_rel,
                            origin,
                            &ih,
                            &ph,
                            false,
                            src_ckpt,
                        )
                    }
                })
                .await;
                match res {
                    Ok(Ok(rec)) => {
                        latest_ckpt = Some(rec);
                        let _ = emit_snapshot(manager, sink, project_dir, run_id, true);
                    }
                    Ok(Err(e)) => {
                        commit_error = Some(format!("检查点提交失败: {e}"));
                    }
                    Err(e) => {
                        commit_error = Some(format!("检查点提交任务异常: {e}"));
                    }
                }
            }
            EngineEvent::StateChanged { state } => match state.status {
                EngineStatus::Paused => {
                    if let Ok(conn) = open_project_db(project_dir) {
                        let now = now_iso();
                        let _ = conn.execute(
                            "UPDATE ls_block_states SET status = 'paused', updated_at = ?3 WHERE run_id = ?1 AND block_id = ?2",
                            params![run_id, &block.block_id, &now],
                        );
                    }
                    let _ = emit_snapshot(manager, sink, project_dir, run_id, true);
                }
                EngineStatus::Running => {
                    if let Ok(conn) = open_project_db(project_dir) {
                        let now = now_iso();
                        let _ = conn.execute(
                            "UPDATE ls_block_states SET status = 'running', updated_at = ?3 WHERE run_id = ?1 AND block_id = ?2",
                            params![run_id, &block.block_id, &now],
                        );
                    }
                }
                EngineStatus::Completed => {
                    let final_src = state
                        .output_ply_path
                        .as_deref()
                        .map(PathBuf::from)
                        .unwrap_or_else(|| output_ply_path.clone());
                    let final_rel = format!("final_block_{}.ply", block.block_id);
                    let src_ckpt = latest_ckpt.as_ref().map(|c| c.id);
                    let target_steps = state.metrics.iter.max(plan.target_iterations);
                    let res = tokio::task::spawn_blocking({
                        let pdir = project_dir.to_path_buf();
                        let rid = run_id.to_string();
                        let bid = block.block_id.clone();
                        let origin = block_spec.local_origin;
                        let ih = plan.input_hash.clone();
                        let ph = plan.plan_hash.clone();
                        move || {
                            commit_ls_checkpoint_with_intent(
                                &pdir,
                                &rid,
                                &bid,
                                attempt,
                                target_steps,
                                &final_src,
                                &final_rel,
                                origin,
                                &ih,
                                &ph,
                                true,
                                src_ckpt,
                            )
                        }
                    })
                    .await;
                    match res {
                        Ok(Ok(_final_rec)) => {
                            let _ = mark_attempt_status(
                                project_dir,
                                run_id,
                                &block.block_id,
                                attempt,
                                "completed",
                                target_steps,
                                None,
                                None,
                            );
                            let _ = run_dir;
                            break BlockOutcome::Completed;
                        }
                        Ok(Err(e)) => {
                            let _ = record_attempt_and_block_failure(
                                project_dir,
                                run_id,
                                &block.block_id,
                                attempt,
                                "persistence",
                                &e,
                            );
                            break BlockOutcome::Failed(e);
                        }
                        Err(e) => {
                            let msg = format!("最终 PLY 提交任务异常: {e}");
                            let _ = record_attempt_and_block_failure(
                                project_dir,
                                run_id,
                                &block.block_id,
                                attempt,
                                "persistence",
                                &msg,
                            );
                            break BlockOutcome::Failed(msg);
                        }
                    }
                }
                EngineStatus::Cancelled => {
                    let _ = mark_attempt_status(
                        project_dir,
                        run_id,
                        &block.block_id,
                        attempt,
                        "stopped",
                        latest_iter,
                        None,
                        None,
                    );
                    if let Ok(conn) = open_project_db(project_dir) {
                        let now = now_iso();
                        let rec_iter = latest_ckpt.as_ref().map_or(0, |c| c.completed_iter);
                        let _ = conn.execute(
                            "UPDATE ls_block_states
                             SET status = 'stopped', recoverable_iter = ?3, error_stage = NULL, error_message = NULL, updated_at = ?4
                             WHERE run_id = ?1 AND block_id = ?2",
                            params![run_id, &block.block_id, i64::from(rec_iter), &now],
                        );
                    }
                    break BlockOutcome::Stopped;
                }
                EngineStatus::Failed | EngineStatus::Interrupted => {
                    let stage = if commit_error.is_some() {
                        "persistence"
                    } else {
                        classify_failure_stage(state.error_stage.as_deref(), &state.message)
                    };
                    let err_msg = commit_error
                        .clone()
                        .unwrap_or_else(|| state.message.clone());
                    let _ = record_attempt_and_block_failure(
                        project_dir,
                        run_id,
                        &block.block_id,
                        attempt,
                        stage,
                        &err_msg,
                    );
                    break BlockOutcome::Failed(err_msg);
                }
                _ => {}
            },
            _ => {}
        }
    };

    coord.clear_ls_session_observer(&session_id);
    clear_active_session_fields(manager, run_id);
    outcome
}

fn event_session_id(ev: &EngineEvent) -> &str {
    match ev {
        EngineEvent::StateChanged { state } | EngineEvent::Progress { state } => &state.session_id,
        EngineEvent::Eval { session_id, .. }
        | EngineEvent::Refine { session_id, .. }
        | EngineEvent::ConfigResolved { session_id, .. }
        | EngineEvent::Log { session_id, .. }
        | EngineEvent::Warning { session_id, .. }
        | EngineEvent::CheckpointSaved { session_id, .. } => session_id,
    }
}

fn clear_active_session_fields(manager: &LsQueueManager, run_id: &str) {
    let mut guard = manager.active.lock().unwrap();
    if let Some(ctrl) = guard.as_mut().filter(|c| c.run_id == run_id) {
        ctrl.current_session_id = None;
        ctrl.current_block_id = None;
    }
}

fn begin_block_attempt_db(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    session_id: &str,
    max_splats: u32,
    max_resolution: u32,
    sh_degree: u32,
    target_iterations: u32,
    start_iter: u32,
    source_checkpoint_id: Option<i64>,
) -> Result<(), String> {
    let now = now_iso();
    let mut conn = open_project_db(project_dir)?;
    let tx = conn.transaction().map_err(|e| e.to_string())?;
    tx.execute(
        "INSERT INTO ls_block_attempts (
            run_id, block_id, attempt, session_id, status, max_splats, max_resolution,
            sh_degree, target_iterations, start_iter, completed_iter, recoverable_iter,
            source_checkpoint_id, error_stage, error_message, created_at, updated_at
         ) VALUES (?1, ?2, ?3, ?4, 'running', ?5, ?6, ?7, ?8, ?9, ?9, ?9, ?10, NULL, NULL, ?11, ?11)",
        params![
            run_id,
            block_id,
            i64::from(attempt),
            session_id,
            i64::from(max_splats),
            i64::from(max_resolution),
            i64::from(sh_degree),
            i64::from(target_iterations),
            i64::from(start_iter),
            source_checkpoint_id,
            &now
        ],
    )
    .map_err(|e| format!("创建尝试记录失败: {e}"))?;
    tx.execute(
        "UPDATE ls_block_states
         SET status = 'running', latest_attempt = ?3, completed_iter = ?4,
             recoverable_iter = ?4, error_stage = NULL, error_message = NULL, updated_at = ?5
         WHERE run_id = ?1 AND block_id = ?2",
        params![
            run_id,
            block_id,
            i64::from(attempt),
            i64::from(start_iter),
            &now
        ],
    )
    .map_err(|e| format!("更新分块开始状态失败: {e}"))?;
    tx.execute(
        "UPDATE ls_parent_runs SET status = 'running', current_block_id = ?2, updated_at = ?3 WHERE run_id = ?1",
        params![run_id, block_id, &now],
    )
    .map_err(|e| format!("更新父运行当前块失败: {e}"))?;
    tx.commit().map_err(|e| e.to_string())?;
    Ok(())
}

fn mark_attempt_status(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    status: &str,
    completed_iter: u32,
    error_stage: Option<&str>,
    error_message: Option<&str>,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    conn.execute(
        "UPDATE ls_block_attempts
         SET status = ?4, completed_iter = MAX(completed_iter, ?5), error_stage = ?6, error_message = ?7, updated_at = ?8
         WHERE run_id = ?1 AND block_id = ?2 AND attempt = ?3",
        params![
            run_id,
            block_id,
            i64::from(attempt),
            status,
            i64::from(completed_iter),
            error_stage,
            error_message,
            &now
        ],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn record_block_failure(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    _attempt: u32,
    stage: &str,
    message: &str,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    conn.execute(
        "UPDATE ls_block_states
         SET status = 'failed', error_stage = ?3, error_message = ?4, updated_at = ?5
         WHERE run_id = ?1 AND block_id = ?2 AND status != 'completed'",
        params![run_id, block_id, stage, message, &now],
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn record_attempt_and_block_failure(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    stage: &str,
    message: &str,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let now = now_iso();
    conn.execute(
        "UPDATE ls_block_attempts
         SET status = 'failed', error_stage = ?4, error_message = ?5, updated_at = ?6
         WHERE run_id = ?1 AND block_id = ?2 AND attempt = ?3",
        params![run_id, block_id, i64::from(attempt), stage, message, &now],
    )
    .map_err(|e| e.to_string())?;
    conn.execute(
        "UPDATE ls_block_states
         SET status = 'failed', error_stage = ?3, error_message = ?4, updated_at = ?5
         WHERE run_id = ?1 AND block_id = ?2 AND status != 'completed'",
        params![run_id, block_id, stage, message, &now],
    )
    .map_err(|e| e.to_string())?;
    let _ = block_root_dir_for_run;
    Ok(())
}
