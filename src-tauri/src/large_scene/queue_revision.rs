use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{params, Transaction};

use super::delivery::write_json;
use super::queue_store::{
    block_root_dir_for_run, find_latest_valid_block_checkpoint, load_ls_persisted_plan,
    load_ls_queue_snapshot, validate_safe_rel_path, LsQueueSnapshotDto, VerifiedCheckpointRecord,
};
use crate::project_store::{allocate_next_training_version, now_iso, open_project_db};
use crate::scene_store::file_error;

pub fn prepare_retrain(
    project: &Path,
    source_run: &str,
    block_id: &str,
    check: impl Fn() -> Result<(), String>,
) -> Result<LsQueueSnapshotDto, String> {
    let source = load_ls_queue_snapshot(project, source_run)?;
    if source.status != "completed" || !source.blocks.iter().any(|b| b.block_id == block_id) {
        return Err("只能从已完成的队列选择一个块重新训练".into());
    }
    let plan = load_ls_persisted_plan(project, source_run)?;
    let source_root = project
        .join("training")
        .join(validate_safe_rel_path(source_run)?);
    let old_frozen = project
        .join("models")
        .join(validate_safe_rel_path(&source.version_id)?)
        .join("input-dataset");
    let (version_id, version_name, run_dir, model_dir) = allocate_next_training_version(project)?;
    let run_id = run_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("模型运行 ID 无效")?;
    let frozen = model_dir.join("input-dataset");
    let prepared = (|| {
        link_tree(&old_frozen, &frozen, &check)?;
        write_json(&run_dir.join("plan.json"), &plan)?;
        write_json(&model_dir.join("plan.json"), &plan)?;
        let mut retained = Vec::new();
        for block in &plan.blocks {
            check()?;
            let source_block = block_root_dir_for_run(&source_root, &block.block_id);
            let block_dir = block_root_dir_for_run(&run_dir, &block.block_id);
            link_tree(
                &source_block.join("train-dataset"),
                &block_dir.join("train-dataset"),
                &check,
            )?;
            for optional in ["eval-dataset", "masks"] {
                if source_block.join(optional).is_dir() {
                    link_tree(
                        &source_block.join(optional),
                        &block_dir.join(optional),
                        &check,
                    )?;
                }
            }
            fs::create_dir_all(block_dir.join("attempts")).map_err(file_error)?;
            if block.block_id != block_id {
                let final_point = find_latest_valid_block_checkpoint(
                    project,
                    source_run,
                    &block.block_id,
                    &plan.input_hash,
                    &plan.plan_hash,
                )
                .filter(|c| c.is_final)
                .ok_or_else(|| format!("块 {} 的原始完成结果已损坏", block.block_id))?;
                let destination = block_dir.join(validate_safe_rel_path(&final_point.rel_path)?);
                link_file(&final_point.abs_path, &destination)?;
                retained.push((final_point, destination));
            }
        }
        write_json(
            &run_dir.join("retrain-source.json"),
            &serde_json::json!({
                "sourceRunId": source_run, "retrainedBlock": block_id,
                "reusedBlocks": retained.iter().map(|(c, _)| (&c.block_id, &c.sha256)).collect::<Vec<_>>()
            }),
        )?;
        check()?;

        let now = now_iso();
        let mut conn = open_project_db(project)?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO ls_versions (version_id, version_name, geometry_run_id, mask_set_id, input_hash,
                plan_hash, calibration_fingerprint, frozen_dir, plan_json, status, created_at, updated_at)
             SELECT ?1, ?2, geometry_run_id, mask_set_id, input_hash,
                plan_hash, calibration_fingerprint, ?3, plan_json, 'confirmed', ?4, ?4
             FROM ls_versions WHERE version_id = ?5",
            params![version_id, version_name, frozen.to_string_lossy(), now, source.version_id],
        ).map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO ls_parent_runs (run_id, version_id, plan_hash, input_hash, run_dir,
                status, target_iterations, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'stopped', ?6, ?7, ?7)",
            params![
                run_id,
                version_id,
                plan.plan_hash,
                plan.input_hash,
                run_dir.to_string_lossy(),
                plan.target_iterations,
                now
            ],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO ls_block_states (run_id, block_id, order_index, status, target_iterations,
                effective_max_splats, effective_max_resolution, effective_sh_degree, preview_enabled, updated_at)
             SELECT ?1, block_id, order_index, 'pending', target_iterations,
                effective_max_splats, effective_max_resolution, effective_sh_degree, preview_enabled, ?2
             FROM ls_block_states WHERE run_id = ?3",
            params![run_id, now, source_run],
        ).map_err(|e| e.to_string())?;
        for (point, destination) in retained {
            register_retained(&tx, run_id, &point, &destination, &now)?;
        }
        tx.commit().map_err(|e| format!("登记局部重训失败：{e}"))
    })();
    if let Err(error) = prepared {
        cleanup_directory(project, &run_dir);
        cleanup_directory(project, &model_dir);
        return Err(error);
    }
    load_ls_queue_snapshot(project, run_id)
}

fn register_retained(
    tx: &Transaction<'_>,
    run: &str,
    point: &VerifiedCheckpointRecord,
    path: &Path,
    now: &str,
) -> Result<(), String> {
    let attempts = tx
        .execute(
            "INSERT INTO ls_block_attempts (run_id, block_id, attempt, session_id, status,
            max_splats, max_resolution, sh_degree, target_iterations, start_iter, completed_iter,
            recoverable_iter, created_at, updated_at)
         SELECT ?1, block_id, attempt, session_id, 'completed',
            max_splats, max_resolution, sh_degree, target_iterations, start_iter, completed_iter,
            recoverable_iter, ?2, ?2
         FROM ls_block_attempts WHERE run_id = ?3 AND block_id = ?4 AND attempt = ?5",
            params![run, now, point.run_id, point.block_id, point.attempt],
        )
        .map_err(|e| e.to_string())?;
    let checkpoints = tx.execute(
        "INSERT INTO ls_checkpoints (run_id, block_id, attempt, completed_iter, rel_path, file_bytes, splat_count,
            sh_degree, layout, local_origin_json, input_hash, plan_hash, sha256, is_final, created_at)
         SELECT ?1, block_id, attempt, completed_iter, rel_path, file_bytes, splat_count,
            sh_degree, layout, local_origin_json, input_hash, plan_hash, sha256, 1, ?2
         FROM ls_checkpoints WHERE id = ?3",
        params![run, now, point.id],
    ).map_err(|e| e.to_string())?;
    if attempts != 1 || checkpoints != 1 {
        return Err(format!("块 {} 的重用登记缺少来源", point.block_id));
    }
    tx.execute(
        "UPDATE ls_block_states SET status = 'completed', latest_attempt = ?1, completed_iter = ?2,
            recoverable_iter = ?2, final_ply_path = ?3, final_ply_sha256 = ?4, final_splat_count = ?5
         WHERE run_id = ?6 AND block_id = ?7",
        params![point.attempt, point.completed_iter, path.to_string_lossy(), point.sha256, point.splat_count, run, point.block_id],
    ).map_err(|e| e.to_string())?;
    Ok(())
}

fn link_file(source: &Path, dest: &Path) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(file_error)?;
    }
    if fs::hard_link(source, dest).is_err() {
        fs::copy(source, dest).map_err(file_error)?;
    }
    Ok(())
}

fn link_tree(
    source: &Path,
    target: &Path,
    check: &impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    fs::create_dir_all(target).map_err(file_error)?;
    let mut dirs = vec![(source.to_path_buf(), target.to_path_buf())];
    while let Some((dir, target)) = dirs.pop() {
        check()?;
        for item in fs::read_dir(dir).map_err(file_error)? {
            let item = item.map_err(file_error)?;
            let filename = item.file_name();
            let kind = item.file_type().map_err(file_error)?;
            let next = target.join(&filename);
            if kind.is_dir() {
                fs::create_dir(&next).map_err(file_error)?;
                dirs.push((item.path(), next));
            } else if kind.is_file() {
                if filename != "init.ply" {
                    link_file(&item.path(), &next)?;
                }
            } else {
                return Err(format!(
                    "冻结输入包含不支持的文件：{}",
                    item.path().display()
                ));
            }
        }
    }
    Ok(())
}

fn cleanup_directory(project: &Path, path: &PathBuf) {
    if let Ok((project, path)) = project
        .canonicalize()
        .and_then(|base| Ok((base, path.canonicalize()?)))
    {
        if path.starts_with(&project) && path != project {
            let _ = fs::remove_dir_all(path);
        }
    }
}
