use super::*;
use std::collections::HashSet;

/// Two-phase commit for a block rolling checkpoint or final block PLY (`LS-P1-03`).
///
/// 1. Verifies source file PLY layout & computes SHA-256.
/// 2. Persists `ls_commit_intents` (`pending`) before moving/publishing to `target_rel_path`.
/// 3. Publishes file atomically on same volume & verifies target SHA-256.
/// 4. Commits `ls_checkpoints`, updates `ls_commit_intents = committed` and `ls_block_states`.
/// 5. Only AFTER DB commit succeeds, prunes older non-final rolling snapshots from the
///    **exact same `(run_id, block_id, attempt)`** that are not referenced as `source_checkpoint_id`.
pub fn commit_ls_checkpoint_with_intent(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    completed_iter: u32,
    src_ply_path: &Path,
    target_rel_path: &str,
    local_origin: [f64; 3],
    input_hash: &str,
    plan_hash: &str,
    is_final: bool,
    source_checkpoint_id: Option<i64>,
) -> Result<VerifiedCheckpointRecord, String> {
    let rel_buf = validate_safe_rel_path(target_rel_path)?;
    let info = verify_ls_ply_file(src_ply_path)?;
    sync_file_best_effort(src_ply_path)?;

    let run_dir = project_dir.join("training").join(run_id);
    let b_root = block_root_dir(&run_dir, block_id);
    let target_abs = b_root.join(&rel_buf);
    if let Some(parent) = target_abs.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("创建块检查点目录失败 ({}): {e}", parent.display()))?;
    }

    let intent_id = format!(
        "{}_{}_{}_{}_{}",
        run_id,
        block_id,
        attempt,
        completed_iter,
        if is_final { "final" } else { "ckpt" }
    );
    let local_origin_json =
        serde_json::to_string(&local_origin).unwrap_or_else(|_| "[0,0,0]".to_string());
    let now = now_iso();

    // Step 2: Persist pending commit intent BEFORE publishing target file.
    {
        let conn = open_project_db(project_dir)?;
        conn.execute(
            "INSERT OR REPLACE INTO ls_commit_intents (
                intent_id, run_id, block_id, attempt, completed_iter, target_rel_path,
                sha256, file_bytes, splat_count, sh_degree, local_origin_json,
                input_hash, plan_hash, is_final, source_checkpoint_id, state, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, 'pending', ?16)",
            params![
                &intent_id,
                run_id,
                block_id,
                i64::from(attempt),
                i64::from(completed_iter),
                target_rel_path,
                &info.sha256,
                info.file_bytes as i64,
                info.splat_count as i64,
                i64::from(info.sh_degree),
                &local_origin_json,
                input_hash,
                plan_hash,
                if is_final { 1i64 } else { 0i64 },
                source_checkpoint_id,
                &now
            ],
        )
        .map_err(|e| format!("写入待提交意图失败: {e}"))?;
    }

    // Step 3: Publish to unique target on same volume & re-verify SHA-256.
    if src_ply_path != target_abs {
        let staging_name = format!(
            ".staging_{}_{}_{}.tmp.ply",
            std::process::id(),
            attempt,
            completed_iter
        );
        let staging_path = target_abs.parent().unwrap_or(&b_root).join(staging_name);
        if staging_path.exists() {
            let _ = std::fs::remove_file(&staging_path);
        }
        std::fs::copy(src_ply_path, &staging_path)
            .map_err(|e| format!("暂存检查点副本失败: {e}"))?;
        sync_file_best_effort(&staging_path)?;
        std::fs::rename(&staging_path, &target_abs)
            .map_err(|e| format!("发布检查点到目标路径失败: {e}"))?;
        let _ = std::fs::remove_file(src_ply_path);
    }

    let verified_target = verify_ls_ply_file(&target_abs)?;
    if verified_target.sha256 != info.sha256 {
        return Err("检查点发布后校验哈希不一致".to_string());
    }

    // Step 4: DB transaction registration.
    let ckpt_id = commit_intent_db_tx(
        project_dir,
        &intent_id,
        run_id,
        block_id,
        attempt,
        completed_iter,
        target_rel_path,
        &verified_target,
        &local_origin_json,
        input_hash,
        plan_hash,
        is_final,
        source_checkpoint_id,
        &target_abs,
    )?;

    // Step 5: ONLY AFTER DB commit succeeds, prune older non-final rolling snapshots
    // belonging ONLY to this `(run_id, block_id, attempt)` that are not referenced.
    if !is_final {
        prune_obsolete_attempt_checkpoints(
            project_dir,
            &b_root,
            run_id,
            block_id,
            attempt,
            ckpt_id,
        );
    }

    Ok(VerifiedCheckpointRecord {
        id: ckpt_id,
        run_id: run_id.to_string(),
        block_id: block_id.to_string(),
        attempt,
        completed_iter,
        abs_path: target_abs,
        rel_path: target_rel_path.to_string(),
        file_bytes: verified_target.file_bytes,
        splat_count: verified_target.splat_count,
        sh_degree: verified_target.sh_degree,
        sha256: verified_target.sha256,
        is_final,
    })
}

fn commit_intent_db_tx(
    project_dir: &Path,
    intent_id: &str,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    completed_iter: u32,
    target_rel_path: &str,
    info: &VerifiedPlyInfo,
    local_origin_json: &str,
    input_hash: &str,
    plan_hash: &str,
    is_final: bool,
    source_checkpoint_id: Option<i64>,
    target_abs: &Path,
) -> Result<i64, String> {
    let now = now_iso();
    let mut conn = open_project_db(project_dir)?;
    let tx = conn
        .transaction()
        .map_err(|e| format!("开启检查点登记事务失败: {e}"))?;

    tx.execute(
        "INSERT OR IGNORE INTO ls_checkpoints (
            run_id, block_id, attempt, completed_iter, rel_path,
            file_bytes, splat_count, sh_degree, layout, local_origin_json,
            input_hash, plan_hash, sha256, is_final, source_checkpoint_id, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        params![
            run_id,
            block_id,
            i64::from(attempt),
            i64::from(completed_iter),
            target_rel_path,
            info.file_bytes as i64,
            info.splat_count as i64,
            i64::from(info.sh_degree),
            LS_CHECKPOINT_LAYOUT_V1,
            local_origin_json,
            input_hash,
            plan_hash,
            &info.sha256,
            if is_final { 1i64 } else { 0i64 },
            source_checkpoint_id,
            &now
        ],
    )
    .map_err(|e| format!("登记 ls_checkpoints 失败: {e}"))?;

    let ckpt_id: i64 = tx
        .query_row(
            "SELECT id FROM ls_checkpoints
             WHERE run_id = ?1 AND block_id = ?2 AND attempt = ?3 AND completed_iter = ?4 AND rel_path = ?5",
            params![
                run_id,
                block_id,
                i64::from(attempt),
                i64::from(completed_iter),
                target_rel_path
            ],
            |r| r.get(0),
        )
        .map_err(|e| format!("查询检查点 ID 失败: {e}"))?;

    tx.execute(
        "UPDATE ls_commit_intents SET state = 'committed' WHERE intent_id = ?1",
        params![intent_id],
    )
    .map_err(|e| format!("更新提交意图状态失败: {e}"))?;

    tx.execute(
        "UPDATE ls_block_attempts
         SET recoverable_iter = MAX(recoverable_iter, ?4),
             completed_iter = MAX(completed_iter, ?4),
             updated_at = ?5
         WHERE run_id = ?1 AND block_id = ?2 AND attempt = ?3",
        params![
            run_id,
            block_id,
            i64::from(attempt),
            i64::from(completed_iter),
            &now
        ],
    )
    .map_err(|e| format!("更新块尝试可恢复步数失败: {e}"))?;

    if is_final {
        tx.execute(
            "UPDATE ls_block_states
             SET status = 'completed',
                 completed_iter = ?3,
                 recoverable_iter = ?3,
                 final_ply_path = ?4,
                 final_ply_sha256 = ?5,
                 final_splat_count = ?6,
                 error_stage = NULL,
                 error_message = NULL,
                 updated_at = ?7
             WHERE run_id = ?1 AND block_id = ?2",
            params![
                run_id,
                block_id,
                i64::from(completed_iter),
                target_abs.to_string_lossy().to_string(),
                &info.sha256,
                info.splat_count as i64,
                &now
            ],
        )
        .map_err(|e| format!("更新完成块状态失败: {e}"))?;
    } else {
        tx.execute(
            "UPDATE ls_block_states
             SET recoverable_iter = MAX(recoverable_iter, ?3),
                 completed_iter = MAX(completed_iter, ?3),
                 updated_at = ?4
             WHERE run_id = ?1 AND block_id = ?2",
            params![run_id, block_id, i64::from(completed_iter), &now],
        )
        .map_err(|e| format!("更新块可恢复步数失败: {e}"))?;
    }

    tx.commit()
        .map_err(|e| format!("提交检查点事务失败: {e}"))?;
    Ok(ckpt_id)
}

fn prune_obsolete_attempt_checkpoints(
    project_dir: &Path,
    b_root: &Path,
    run_id: &str,
    block_id: &str,
    attempt: u32,
    keep_ckpt_id: i64,
) {
    let Ok(conn) = open_project_db(project_dir) else {
        return;
    };
    let rows: Vec<(i64, String)> = {
        let Ok(mut stmt) = conn.prepare(
            "SELECT c.id, c.rel_path FROM ls_checkpoints c
             WHERE c.run_id = ?1 AND c.block_id = ?2 AND c.attempt = ?3
               AND c.id != ?4 AND c.is_final = 0
               AND NOT EXISTS (SELECT 1 FROM ls_block_attempts a WHERE a.source_checkpoint_id = c.id)
               AND NOT EXISTS (SELECT 1 FROM ls_checkpoints c2 WHERE c2.source_checkpoint_id = c.id)",
        ) else {
            return;
        };
        let Ok(mapped) = stmt.query_map(
            params![run_id, block_id, i64::from(attempt), keep_ckpt_id],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
        ) else {
            return;
        };
        mapped.flatten().collect()
    };

    for (cid, rel) in rows {
        if let Ok(safe_rel) = validate_safe_rel_path(&rel) {
            let abs = b_root.join(safe_rel);
            if abs.is_file() {
                if std::fs::remove_file(&abs).is_ok() {
                    let _ = conn.execute("DELETE FROM ls_checkpoints WHERE id = ?1", params![cid]);
                }
            } else {
                let _ = conn.execute("DELETE FROM ls_checkpoints WHERE id = ?1", params![cid]);
            }
        }
    }
}

/// Find the highest verified valid checkpoint for a block matching `(input_hash, plan_hash, block_id)`.
/// Falls back to older intact checkpoints if the newest file is missing or truncated (`F4-2`, `F5-2`).
pub fn find_latest_valid_block_checkpoint(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    expected_input_hash: &str,
    expected_plan_hash: &str,
) -> Option<VerifiedCheckpointRecord> {
    let conn = open_project_db(project_dir).ok()?;
    let run_dir = project_dir.join("training").join(run_id);
    let b_root = block_root_dir(&run_dir, block_id);

    let mut stmt = conn
        .prepare(
            "SELECT id, attempt, completed_iter, rel_path, file_bytes, splat_count, sh_degree,
                    layout, input_hash, plan_hash, sha256, is_final
             FROM ls_checkpoints
             WHERE run_id = ?1 AND block_id = ?2
             ORDER BY completed_iter DESC, attempt DESC, id DESC",
        )
        .ok()?;
    let rows = stmt
        .query_map(params![run_id, block_id], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)? as u32,
                r.get::<_, i64>(2)? as u32,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)? as u64,
                r.get::<_, i64>(5)? as u64,
                r.get::<_, i64>(6)? as u32,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
                r.get::<_, String>(10)?,
                r.get::<_, i64>(11)? != 0,
            ))
        })
        .ok()?;

    for row in rows.flatten() {
        let (
            id,
            attempt,
            completed_iter,
            rel_path,
            file_bytes,
            splat_count,
            sh_degree,
            layout,
            in_hash,
            pl_hash,
            sha256,
            is_final,
        ) = row;
        if layout != LS_CHECKPOINT_LAYOUT_V1
            || in_hash != expected_input_hash
            || pl_hash != expected_plan_hash
        {
            continue;
        }
        let Ok(safe_rel) = validate_safe_rel_path(&rel_path) else {
            continue;
        };
        let abs = b_root.join(safe_rel);
        let Ok(info) = verify_ls_ply_file(&abs) else {
            continue;
        };
        if info.file_bytes != file_bytes || info.splat_count != splat_count || info.sha256 != sha256
        {
            continue;
        }
        return Some(VerifiedCheckpointRecord {
            id,
            run_id: run_id.to_string(),
            block_id: block_id.to_string(),
            attempt,
            completed_iter,
            abs_path: abs,
            rel_path,
            file_bytes,
            splat_count,
            sh_degree,
            sha256,
            is_final,
        });
    }
    None
}

/// Reconcile interrupted parent runs, pending commit intents, truncated files, and
/// untracked orphan PLY files on startup or reopen (`LS-P1-03`). Idempotent.
pub fn reconcile_project_ls_runs_on_startup(project_dir: &Path) {
    let Ok(conn) = open_project_db(project_dir) else {
        return;
    };
    let run_ids: Vec<String> = {
        let Ok(mut stmt) = conn.prepare("SELECT run_id FROM ls_parent_runs") else {
            return;
        };
        let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) else {
            return;
        };
        rows.flatten().collect()
    };
    drop(conn);

    for run_id in run_ids {
        let _ = reconcile_ls_run(project_dir, &run_id, true);
    }
}

pub fn reconcile_ls_run(
    project_dir: &Path,
    run_id: &str,
    mark_active_as_interrupted: bool,
) -> Result<Vec<String>, String> {
    let now = now_iso();
    let mut quarantined = Vec::new();

    let (plan_hash, input_hash, parent_status) = {
        let conn = open_project_db(project_dir)?;
        let row: Option<(String, String, String)> = conn
            .query_row(
                "SELECT plan_hash, input_hash, status FROM ls_parent_runs WHERE run_id = ?1",
                params![run_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| format!("查询大场景运行失败: {e}"))?;
        let Some(row) = row else {
            return Err(format!("未找到大场景运行 {run_id}"));
        };
        row
    };

    if mark_active_as_interrupted
        && matches!(
            parent_status.as_str(),
            "preparing" | "running" | "pausing" | "stopping"
        )
    {
        let conn = open_project_db(project_dir)?;
        let _ = conn.execute(
            "UPDATE ls_parent_runs SET status = 'interrupted', updated_at = ?2 WHERE run_id = ?1 AND status IN ('preparing','running','pausing','stopping')",
            params![run_id, &now],
        );
        let _ = conn.execute(
            "UPDATE ls_block_states SET status = 'interrupted', updated_at = ?2 WHERE run_id = ?1 AND status IN ('running','pausing','stopping')",
            params![run_id, &now],
        );
        let _ = conn.execute(
            "UPDATE ls_block_attempts SET status = 'interrupted', updated_at = ?2 WHERE run_id = ?1 AND status IN ('preparing','running','pausing','stopping')",
            params![run_id, &now],
        );
    }

    let run_dir = project_dir
        .join("training")
        .join(validate_safe_rel_path(run_id)?);

    // 1. Replay pending commit intents whose target file exists and verifies cleanly.
    let pending_intents: Vec<(
        String,
        String,
        u32,
        u32,
        String,
        String,
        u64,
        u64,
        u32,
        String,
        String,
        String,
        bool,
        Option<i64>,
    )> = {
        let conn = open_project_db(project_dir)?;
        let mut stmt = conn
            .prepare(
                "SELECT intent_id, block_id, attempt, completed_iter, target_rel_path,
                        sha256, file_bytes, splat_count, sh_degree, local_origin_json,
                        input_hash, plan_hash, is_final, source_checkpoint_id
                 FROM ls_commit_intents
                 WHERE run_id = ?1 AND state = 'pending'",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![run_id], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get::<_, i64>(2)? as u32,
                    r.get::<_, i64>(3)? as u32,
                    r.get(4)?,
                    r.get(5)?,
                    r.get::<_, i64>(6)? as u64,
                    r.get::<_, i64>(7)? as u64,
                    r.get::<_, i64>(8)? as u32,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                    r.get::<_, i64>(12)? != 0,
                    r.get(13)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        rows.flatten().collect()
    };

    for (
        intent_id,
        block_id,
        attempt,
        completed_iter,
        rel_path,
        exp_sha,
        exp_bytes,
        exp_splats,
        _exp_sh,
        local_origin_json,
        in_h,
        pl_h,
        is_final,
        src_ckpt_id,
    ) in pending_intents
    {
        let Ok(safe_rel) = validate_safe_rel_path(&rel_path) else {
            continue;
        };
        let target_abs = block_root_dir(&run_dir, &block_id).join(safe_rel);
        if let Ok(info) = verify_ls_ply_file(&target_abs) {
            if info.sha256 == exp_sha
                && info.file_bytes == exp_bytes
                && info.splat_count == exp_splats
                && in_h == input_hash
                && pl_h == plan_hash
            {
                let _ = commit_intent_db_tx(
                    project_dir,
                    &intent_id,
                    run_id,
                    &block_id,
                    attempt,
                    completed_iter,
                    &rel_path,
                    &info,
                    &local_origin_json,
                    &in_h,
                    &pl_h,
                    is_final,
                    src_ckpt_id,
                    &target_abs,
                );
            }
        }
    }

    // 2. Per-block reconciliation: verify checkpoints, quarantine orphan PLYs, remove unreferenced temp files.
    let block_ids: Vec<(String, String, Option<String>)> = {
        let conn = open_project_db(project_dir)?;
        let mut stmt = conn
            .prepare(
                "SELECT block_id, status, final_ply_sha256
                 FROM ls_block_states WHERE run_id = ?1 ORDER BY order_index ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![run_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| e.to_string())?;
        rows.flatten().collect()
    };

    for (block_id, b_status, final_ply_sha) in block_ids {
        let b_root = block_root_dir(&run_dir, &block_id);
        // Clean unreferenced temp files in attempts/ and checkpoints/
        cleanup_temp_plys(&b_root);

        // Quarantine untracked PLY files inside block_root (outside train-dataset, eval-dataset, quarantine)
        let tracked_rels: HashSet<PathBuf> = {
            let conn = open_project_db(project_dir)?;
            let mut set = HashSet::new();
            if let Ok(mut stmt) = conn
                .prepare("SELECT rel_path FROM ls_checkpoints WHERE run_id = ?1 AND block_id = ?2")
            {
                if let Ok(rows) =
                    stmt.query_map(params![run_id, &block_id], |r| r.get::<_, String>(0))
                {
                    for rel in rows.flatten() {
                        if let Ok(sb) = validate_safe_rel_path(&rel) {
                            set.insert(b_root.join(sb));
                        }
                    }
                }
            }
            if let Ok(mut stmt) = conn.prepare(
                "SELECT target_rel_path FROM ls_commit_intents WHERE run_id = ?1 AND block_id = ?2",
            ) {
                if let Ok(rows) =
                    stmt.query_map(params![run_id, &block_id], |r| r.get::<_, String>(0))
                {
                    for rel in rows.flatten() {
                        if let Ok(sb) = validate_safe_rel_path(&rel) {
                            set.insert(b_root.join(sb));
                        }
                    }
                }
            }
            set
        };

        quarantine_orphan_plys(&b_root, &tracked_rels, &mut quarantined);

        // Recompute recoverable_iter from verified checkpoints
        let best_ckpt = find_latest_valid_block_checkpoint(
            project_dir,
            run_id,
            &block_id,
            &input_hash,
            &plan_hash,
        );
        let rec_iter = best_ckpt.as_ref().map_or(0, |c| c.completed_iter);

        let conn = open_project_db(project_dir)?;
        if b_status == "completed" {
            let final_ok = best_ckpt.as_ref().is_some_and(|checkpoint| {
                checkpoint.is_final && final_ply_sha.as_deref() == Some(&checkpoint.sha256)
            });
            if !final_ok {
                conn.execute(
                    "UPDATE ls_block_states
                     SET status = 'interrupted', recoverable_iter = ?3, error_stage = 'persistence',
                         error_message = '已完成块的输出文件缺失或校验失败，需要恢复重跑', updated_at = ?4
                     WHERE run_id = ?1 AND block_id = ?2",
                    params![run_id, &block_id, i64::from(rec_iter), &now],
                )
                .map_err(|e| e.to_string())?;
            }
        } else {
            conn.execute(
                "UPDATE ls_block_states SET recoverable_iter = ?3, updated_at = ?4
                 WHERE run_id = ?1 AND block_id = ?2",
                params![run_id, &block_id, i64::from(rec_iter), &now],
            )
            .map_err(|e| e.to_string())?;
        }
    }

    Ok(quarantined)
}

fn cleanup_temp_plys(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name != "train-dataset" && name != "eval-dataset" && name != "quarantine" {
                cleanup_temp_plys(&p);
            }
        } else if p.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with(".tmp_")
                || name.starts_with(".staging_")
                || name.ends_with(".tmp.ply")
            {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

fn quarantine_orphan_plys(
    b_root: &Path,
    tracked: &HashSet<PathBuf>,
    quarantined_out: &mut Vec<String>,
) {
    fn walk(
        cur: &Path,
        b_root: &Path,
        tracked: &HashSet<PathBuf>,
        quarantined_out: &mut Vec<String>,
    ) {
        let Ok(entries) = std::fs::read_dir(cur) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name != "train-dataset" && name != "eval-dataset" && name != "quarantine" {
                    walk(&p, b_root, tracked, quarantined_out);
                }
            } else if p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
                && !tracked.contains(&p)
            {
                let q_dir = b_root.join("quarantine");
                let _ = std::fs::create_dir_all(&q_dir);
                let fname = entry.file_name().to_string_lossy().to_string();
                let dst = q_dir.join(&fname);
                if std::fs::rename(&p, &dst).is_ok() {
                    quarantined_out.push(dst.to_string_lossy().to_string());
                } else {
                    quarantined_out.push(p.to_string_lossy().to_string());
                }
            }
        }
    }
    walk(b_root, b_root, tracked, quarantined_out);
}
