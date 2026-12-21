//! LS-P1-01, LS-P1-03, LS-P1-04: Persistent SQLite storage, frozen global inputs,
//! two-phase commit intents, PLY layout & SHA-256 verification, startup crash
//! reconciliation, truncated checkpoint fallback, orphan quarantine, and
//! memory-degradation validation.

use std::path::{Component, Path, PathBuf};

use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::env_detector::sha256_file;
use crate::ply_processor::{parse_ply_header, PlyFormat};
use crate::project_store::{allocate_next_training_version, now_iso, open_project_db};

use super::analysis_preview::{
    load_large_scene_context, LargeSceneAnalysisRequest, LoadedLargeSceneContext,
};
use super::block_supervision::{
    generate_block_supervision, load_coarse_gaussians_from_ply, SupervisionConfig,
};
use super::dataset_materializer::{
    materialize_colmap_subset, DatasetRole, MaterializeSubsetRequest,
};
use super::geometry_frame::LocalOriginTransform;
use super::partition::build_candidate_partition_plan;

pub const LS_CHECKPOINT_LAYOUT_V1: &str = "brush-bin-le-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsConfirmedBlockSpec {
    pub block_id: String,
    pub order_index: usize,
    pub core_min: [f64; 3],
    pub core_max: [f64; 3],
    pub core_closed_max: [bool; 3],
    pub expanded_min: [f64; 3],
    pub expanded_max: [f64; 3],
    pub local_origin: [f64; 3],
    pub retained_image_ids: Vec<u32>,
    pub max_splats: u32,
    pub max_resolution: u32,
    pub sh_degree: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsPersistedPlan {
    pub schema_version: u32,
    pub algorithm_version: String,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub input_hash: String,
    pub plan_hash: String,
    pub calibration_fingerprint: Option<String>,
    pub eval_split_every: u32,
    pub seed: u64,
    pub target_iterations: u32,
    pub eval_image_ids: Vec<u32>,
    pub blocks: Vec<LsConfirmedBlockSpec>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LsStartQueueRequest {
    pub client_request_id: String,
    pub analysis_request: LargeSceneAnalysisRequest,
    pub expected_input_hash: String,
    pub expected_plan_hash: String,
    pub target_iterations_per_block: u32,
    #[serde(default)]
    pub calibration_trial_id: Option<String>,
    #[serde(default)]
    pub checkpoint_interval: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsDegradationOptionDto {
    pub action_kind: String,
    pub label: String,
    pub description: String,
    pub suggested_max_splats: Option<u32>,
    pub suggested_max_resolution: Option<u32>,
    pub preview_enabled: bool,
    pub requires_valid_checkpoint: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsBlockQueueItemDto {
    pub block_id: String,
    pub order_index: usize,
    pub status: String,
    pub latest_attempt: u32,
    pub completed_iter: u32,
    pub recoverable_iter: u32,
    pub target_iterations: u32,
    pub effective_max_splats: u32,
    pub effective_max_resolution: u32,
    pub effective_sh_degree: u32,
    pub recoverable_splat_count: Option<String>,
    pub recoverable_checkpoint_id: Option<String>,
    pub final_ply_path: Option<String>,
    pub final_ply_sha256: Option<String>,
    pub final_splat_count: Option<String>,
    pub error_stage: Option<String>,
    pub error_message: Option<String>,
    pub discarded_steps_if_resume: u32,
    pub degradation_options: Vec<LsDegradationOptionDto>,
    pub quarantined_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsQueueSnapshotDto {
    pub project_dir: String,
    pub version_id: String,
    pub version_name: String,
    pub run_id: String,
    pub plan_hash: String,
    pub input_hash: String,
    pub status: String,
    pub current_block_id: Option<String>,
    pub current_attempt: u32,
    pub current_session_id: Option<String>,
    pub event_seq: String,
    pub target_iterations: u32,
    pub completed_blocks: usize,
    pub total_blocks: usize,
    pub overall_percent: f64,
    pub error_message: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub blocks: Vec<LsBlockQueueItemDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsParentRunSummaryDto {
    pub version_id: String,
    pub version_name: String,
    pub run_id: String,
    pub plan_hash: String,
    pub input_hash: String,
    pub status: String,
    pub current_block_id: Option<String>,
    pub target_iterations: u32,
    pub completed_blocks: usize,
    pub total_blocks: usize,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedPlyInfo {
    pub splat_count: u64,
    pub file_bytes: u64,
    pub sh_degree: u32,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct VerifiedCheckpointRecord {
    pub id: i64,
    pub run_id: String,
    pub block_id: String,
    pub attempt: u32,
    pub completed_iter: u32,
    pub abs_path: PathBuf,
    pub rel_path: String,
    pub file_bytes: u64,
    pub splat_count: u64,
    pub sh_degree: u32,
    pub sha256: String,
    pub is_final: bool,
}

pub fn validate_safe_rel_path(rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if rel.trim().is_empty() || p.is_absolute() {
        return Err(format!("非法检查点相对路径: {rel}"));
    }
    for comp in p.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(format!("检查点路径包含越界成分: {rel}"));
        }
    }
    Ok(p.to_path_buf())
}

/// Strictly validate binary little-endian Gaussian PLY header, exact byte length,
/// required attributes, SH degree, and SHA-256 digest.
pub fn verify_ls_ply_file(path: &Path) -> Result<VerifiedPlyInfo, String> {
    if !path.is_file() {
        return Err(format!("PLY 文件不存在: {}", path.display()));
    }
    let header = parse_ply_header(&path.to_string_lossy())?;
    if !matches!(header.format, PlyFormat::BinaryLittleEndian) {
        return Err("LS 检查点必须为 binary_little_endian PLY".to_string());
    }
    if header.vertex_count == 0
        || header.opacity_idx.is_none()
        || header.scale_idx.is_none()
        || header.rot_idx.is_none()
        || !(0..3).all(|i| header.prop_names.contains(&format!("f_dc_{i}")))
    {
        return Err("PLY 缺少完整的高斯属性布局或顶点数为 0".to_string());
    }
    let stride: u64 = header.prop_sizes.iter().map(|&n| n as u64).sum();
    let expected = (header.vertex_count as u64)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(header.header_byte_len as u64))
        .ok_or_else(|| "PLY 文件长度溢出".to_string())?;
    if expected != header.file_size_bytes {
        return Err(format!(
            "PLY 文件长度不完整（预期 {expected} B，实际 {} B）",
            header.file_size_bytes
        ));
    }

    let f_rest_count = header
        .prop_names
        .iter()
        .filter(|n| n.starts_with("f_rest_"))
        .count();
    let sh_degree = match f_rest_count {
        0 => 0,
        9 => 1,
        24 => 2,
        45 => 3,
        72 => 4,
        other => {
            return Err(format!("无法识别的球谐系数数量 f_rest_={other}"));
        }
    };

    let sha256 = sha256_file(path)?;
    Ok(VerifiedPlyInfo {
        splat_count: header.vertex_count as u64,
        file_bytes: header.file_size_bytes,
        sh_degree,
        sha256,
    })
}

fn sync_file_best_effort(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let file_res = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path);
    #[cfg(not(windows))]
    let file_res = std::fs::File::open(path);

    let f = file_res.map_err(|e| format!("打开文件以刷盘失败 ({}): {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("刷盘失败 ({}): {e}", path.display()))
}

fn block_root_dir(run_dir: &Path, block_id: &str) -> PathBuf {
    run_dir.join("blocks").join(block_id)
}

pub fn block_root_dir_for_run(run_dir: &Path, block_id: &str) -> PathBuf {
    block_root_dir(run_dir, block_id)
}

pub fn find_client_request_run_id(
    project_dir: &Path,
    client_request_id: &str,
) -> Result<Option<String>, String> {
    let conn = open_project_db(project_dir)?;
    conn.query_row(
        "SELECT run_id FROM ls_parent_runs WHERE client_request_id = ?1",
        params![client_request_id],
        |r| r.get(0),
    )
    .optional()
    .map_err(|e| format!("查询重复启动请求失败: {e}"))
}

mod plan;
#[cfg(feature = "brush-native")]
pub use plan::prepare_or_get_confirmed_parent_run;

pub fn load_ls_persisted_plan(project_dir: &Path, run_id: &str) -> Result<LsPersistedPlan, String> {
    let conn = open_project_db(project_dir)?;
    let plan_json: String = conn
        .query_row(
            "SELECT v.plan_json FROM ls_versions v
             JOIN ls_parent_runs r ON r.version_id = v.version_id
             WHERE r.run_id = ?1",
            params![run_id],
            |r| r.get(0),
        )
        .map_err(|e| format!("读取大场景计划 {run_id} 失败: {e}"))?;
    serde_json::from_str(&plan_json).map_err(|e| format!("解析大场景计划失败: {e}"))
}

pub fn list_ls_parent_runs(project_dir: &Path) -> Result<Vec<LsParentRunSummaryDto>, String> {
    let conn = open_project_db(project_dir)?;
    let mut stmt = conn
        .prepare(
            "SELECT r.version_id, v.version_name, r.run_id, r.plan_hash, r.input_hash, r.status,
                    r.current_block_id, r.target_iterations, r.created_at, r.updated_at,
                    (SELECT COUNT(*) FROM ls_block_states b WHERE b.run_id = r.run_id AND b.status = 'completed') AS done_cnt,
                    (SELECT COUNT(*) FROM ls_block_states b WHERE b.run_id = r.run_id) AS tot_cnt
             FROM ls_parent_runs r
             JOIN ls_versions v ON v.version_id = r.version_id
             ORDER BY r.created_at DESC, r.rowid DESC",
        )
        .map_err(|e| format!("查询大场景父运行失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok(LsParentRunSummaryDto {
                version_id: r.get(0)?,
                version_name: r.get(1)?,
                run_id: r.get(2)?,
                plan_hash: r.get(3)?,
                input_hash: r.get(4)?,
                status: r.get(5)?,
                current_block_id: r.get(6)?,
                target_iterations: r.get::<_, i64>(7)? as u32,
                created_at: r.get(8)?,
                updated_at: r.get(9)?,
                completed_blocks: r.get::<_, i64>(10)? as usize,
                total_blocks: r.get::<_, i64>(11)? as usize,
            })
        })
        .map_err(|e| format!("读取大场景父运行列表失败: {e}"))?;
    Ok(rows.flatten().collect())
}

mod checkpoints;
#[cfg(feature = "brush-native")]
pub use checkpoints::commit_ls_checkpoint_with_intent;
pub use checkpoints::{
    find_latest_valid_block_checkpoint, reconcile_ls_run, reconcile_project_ls_runs_on_startup,
};

pub fn build_degradation_options(
    status: &str,
    error_stage: Option<&str>,
    effective_max_splats: u32,
    effective_max_resolution: u32,
    recoverable_ckpt: Option<&VerifiedCheckpointRecord>,
) -> Vec<LsDegradationOptionDto> {
    if !matches!(status, "failed" | "interrupted" | "stopped") {
        return Vec::new();
    }
    let mut opts = Vec::new();
    let ckpt_splats = recoverable_ckpt.map(|c| c.splat_count as u32);

    if error_stage == Some("gpu_memory") || status == "failed" {
        if let Some(cs) = ckpt_splats {
            opts.push(LsDegradationOptionDto {
                action_kind: "tighten_splats_no_preview".to_string(),
                label: "按已保存点数收紧上限并关闭预览".to_string(),
                description: format!(
                    "关闭实时预览，将上限设为检查点实际点数 {}（停止净增长，不得低于已保存点数）",
                    cs
                ),
                suggested_max_splats: Some(cs),
                suggested_max_resolution: Some(effective_max_resolution),
                preview_enabled: false,
                requires_valid_checkpoint: true,
            });
        }
        let lower_res = if effective_max_resolution > 1280 {
            1280
        } else if effective_max_resolution > 1024 {
            1024
        } else {
            (effective_max_resolution * 3 / 4).max(512)
        };
        opts.push(LsDegradationOptionDto {
            action_kind: "lower_resolution".to_string(),
            label: format!("降低训练分辨率至 {lower_res} 并继续"),
            description: "保持原图、相机内参与监督遮罩对齐，新建尝试记录覆盖长边".to_string(),
            suggested_max_splats: ckpt_splats.map(|cs| effective_max_splats.max(cs)),
            suggested_max_resolution: Some(lower_res),
            preview_enabled: false,
            requires_valid_checkpoint: false,
        });
        opts.push(LsDegradationOptionDto {
            action_kind: "defer_block".to_string(),
            label: "暂缓问题块，先训练其他无依赖块".to_string(),
            description: "跳过当前失败块继续队列中其余待训练块，稍后可手动调整后再试".to_string(),
            suggested_max_splats: None,
            suggested_max_resolution: None,
            preview_enabled: false,
            requires_valid_checkpoint: false,
        });
    }

    if error_stage == Some("persistence") || error_stage == Some("export") {
        opts.push(LsDegradationOptionDto {
            action_kind: "retry_commit_recovery".to_string(),
            label: "核对落盘文件并补登记/重试保存".to_string(),
            description: "扫描暂存与提交意图，文件完整则补登记，空间恢复后可重新写入".to_string(),
            suggested_max_splats: None,
            suggested_max_resolution: None,
            preview_enabled: false,
            requires_valid_checkpoint: false,
        });
    }

    if error_stage == Some("device_init") || error_stage == Some("device_lost") {
        opts.push(LsDegradationOptionDto {
            action_kind: "recheck_device".to_string(),
            label: "重新探测 GPU 设备并从最近恢复点继续".to_string(),
            description: "若硬件设备仍然失效，请先重启应用后再恢复本队列".to_string(),
            suggested_max_splats: ckpt_splats.map(|cs| effective_max_splats.max(cs)),
            suggested_max_resolution: Some(effective_max_resolution),
            preview_enabled: false,
            requires_valid_checkpoint: false,
        });
    }

    if recoverable_ckpt.is_none() {
        opts.push(LsDegradationOptionDto {
            action_kind: "retry_from_scratch_reduced".to_string(),
            label: "从本块初始状态重试".to_string(),
            description: "当前无可用恢复点，将从第 0 步重新开始本块".to_string(),
            suggested_max_splats: Some((effective_max_splats * 4 / 5).max(100_000)),
            suggested_max_resolution: Some(effective_max_resolution.min(1024)),
            preview_enabled: false,
            requires_valid_checkpoint: false,
        });
    }

    opts
}

pub fn load_ls_queue_snapshot(
    project_dir: &Path,
    run_id: &str,
) -> Result<LsQueueSnapshotDto, String> {
    let conn = open_project_db(project_dir)?;
    let (
        version_id,
        version_name,
        plan_hash,
        input_hash,
        _stored_run_dir,
        status,
        current_block_id,
        last_event_seq,
        target_iterations,
        error_message,
        created_at,
        updated_at,
    ): (
        String,
        String,
        String,
        String,
        String,
        String,
        Option<String>,
        i64,
        i64,
        Option<String>,
        String,
        String,
    ) = conn
        .query_row(
            "SELECT r.version_id, v.version_name, r.plan_hash, r.input_hash, r.run_dir,
                    r.status, r.current_block_id, r.last_event_seq, r.target_iterations,
                    r.error_message, r.created_at, r.updated_at
             FROM ls_parent_runs r
             JOIN ls_versions v ON v.version_id = r.version_id
             WHERE r.run_id = ?1",
            params![run_id],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                ))
            },
        )
        .map_err(|e| format!("读取父运行 {run_id} 失败: {e}"))?;

    let mut current_attempt = 0u32;
    let mut current_session_id = None;
    if let Some(ref cbid) = current_block_id {
        if let Ok((att, sid)) = conn.query_row(
            "SELECT attempt, session_id FROM ls_block_attempts
             WHERE run_id = ?1 AND block_id = ?2 ORDER BY attempt DESC LIMIT 1",
            params![run_id, cbid],
            |r| Ok((r.get::<_, i64>(0)? as u32, r.get::<_, String>(1)?)),
        ) {
            current_attempt = att;
            current_session_id = Some(sid);
        }
    }

    let mut stmt = conn
        .prepare(
            "SELECT block_id, order_index, status, latest_attempt, completed_iter, recoverable_iter,
                    target_iterations, effective_max_splats, effective_max_resolution, effective_sh_degree,
                    final_ply_path, final_ply_sha256, final_splat_count, error_stage, error_message
             FROM ls_block_states WHERE run_id = ?1 ORDER BY order_index ASC",
        )
        .map_err(|e| format!("查询块状态失败: {e}"))?;
    let rows = stmt
        .query_map(params![run_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? as usize,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)? as u32,
                r.get::<_, i64>(4)? as u32,
                r.get::<_, i64>(5)? as u32,
                r.get::<_, i64>(6)? as u32,
                r.get::<_, i64>(7)? as u32,
                r.get::<_, i64>(8)? as u32,
                r.get::<_, i64>(9)? as u32,
                r.get::<_, Option<String>>(10)?,
                r.get::<_, Option<String>>(11)?,
                r.get::<_, Option<i64>>(12)?,
                r.get::<_, Option<String>>(13)?,
                r.get::<_, Option<String>>(14)?,
            ))
        })
        .map_err(|e| format!("读取块状态失败: {e}"))?;

    let mut blocks = Vec::new();
    let run_dir = project_dir
        .join("training")
        .join(validate_safe_rel_path(run_id)?);
    let mut completed_blocks = 0usize;
    let mut progress_sum = 0.0f64;

    for row in rows.flatten() {
        let (
            block_id,
            order_index,
            b_status,
            latest_attempt,
            completed_iter,
            recoverable_iter,
            b_target,
            eff_splats,
            eff_res,
            eff_sh,
            _stored_final_path,
            final_ply_sha256,
            final_splat_count,
            error_stage,
            b_err,
        ) = row;

        let valid_ckpt = find_latest_valid_block_checkpoint(
            project_dir,
            run_id,
            &block_id,
            &input_hash,
            &plan_hash,
        );
        let actual_rec_iter = valid_ckpt.as_ref().map_or(0, |c| c.completed_iter);
        let discarded = completed_iter.saturating_sub(actual_rec_iter);
        let deg_opts = build_degradation_options(
            &b_status,
            error_stage.as_deref(),
            eff_splats,
            eff_res,
            valid_ckpt.as_ref(),
        );
        let q_dir = block_root_dir(&run_dir, &block_id).join("quarantine");
        let quarantined_files: Vec<String> = std::fs::read_dir(&q_dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().to_string_lossy().to_string())
            .collect();

        if b_status == "completed" {
            completed_blocks += 1;
            progress_sum += 1.0;
        } else {
            progress_sum +=
                (f64::from(completed_iter) / f64::from(b_target.max(1))).clamp(0.0, 1.0);
        }

        let final_ply_path = valid_ckpt
            .as_ref()
            .filter(|checkpoint| {
                checkpoint.is_final
                    && b_status == "completed"
                    && final_ply_sha256.as_deref() == Some(&checkpoint.sha256)
            })
            .map(|checkpoint| checkpoint.abs_path.to_string_lossy().into_owned());
        blocks.push(LsBlockQueueItemDto {
            block_id,
            order_index,
            status: b_status,
            latest_attempt,
            completed_iter,
            recoverable_iter: actual_rec_iter.max(recoverable_iter.min(actual_rec_iter)),
            target_iterations: b_target,
            effective_max_splats: eff_splats,
            effective_max_resolution: eff_res,
            effective_sh_degree: eff_sh,
            recoverable_splat_count: valid_ckpt.as_ref().map(|c| c.splat_count.to_string()),
            recoverable_checkpoint_id: valid_ckpt.as_ref().map(|c| c.id.to_string()),
            final_ply_path,
            final_ply_sha256,
            final_splat_count: final_splat_count.map(|v| v.to_string()),
            error_stage,
            error_message: b_err,
            discarded_steps_if_resume: discarded,
            degradation_options: deg_opts,
            quarantined_files,
        });
    }

    let total_blocks = blocks.len();
    let overall_percent = if total_blocks > 0 {
        (progress_sum / total_blocks as f64) * 100.0
    } else {
        0.0
    };

    Ok(LsQueueSnapshotDto {
        project_dir: project_dir.to_string_lossy().to_string(),
        version_id,
        version_name,
        run_id: run_id.to_string(),
        plan_hash,
        input_hash,
        status,
        current_block_id,
        current_attempt,
        current_session_id,
        event_seq: last_event_seq.to_string(),
        target_iterations: target_iterations as u32,
        completed_blocks,
        total_blocks,
        overall_percent,
        error_message,
        created_at,
        updated_at,
        blocks,
    })
}

/// Prepare a block's `train-dataset` for attempt `N` (staging `init.ply` if resuming from
/// a verified checkpoint matching `(input_hash, plan_hash, block_id)`, or removing stale `init.ply`
/// when starting from step 0).
pub fn prepare_block_attempt_inputs(
    project_dir: &Path,
    run_id: &str,
    block_id: &str,
    new_max_splats: u32,
    new_max_resolution: u32,
) -> Result<
    (
        u32,
        Option<VerifiedCheckpointRecord>,
        PathBuf,
        PathBuf,
        Option<PathBuf>,
    ),
    String,
> {
    let plan = load_ls_persisted_plan(project_dir, run_id)?;
    let block_spec = plan
        .blocks
        .iter()
        .find(|b| b.block_id == block_id)
        .ok_or_else(|| format!("计划中不存在块 {block_id}"))?;
    let run_dir = project_dir.join("training").join(run_id);
    let b_root = block_root_dir(&run_dir, block_id);
    let train_ds = b_root.join("train-dataset");
    let eval_ds = b_root.join("eval-dataset");
    let eval_ds_opt = eval_ds.is_dir().then_some(eval_ds);

    let ckpt = find_latest_valid_block_checkpoint(
        project_dir,
        run_id,
        block_id,
        &plan.input_hash,
        &plan.plan_hash,
    );

    let init_ply = train_ds.join("init.ply");
    let mut start_iter = 0u32;
    if let Some(ref c) = ckpt {
        if new_max_splats != 0 && u64::from(new_max_splats) < c.splat_count {
            return Err(format!(
                "不允许将高斯上限 ({new_max_splats}) 调低于已保存点数 ({})",
                c.splat_count
            ));
        }
        if c.completed_iter >= plan.target_iterations {
            return Err(format!(
                "恢复步数 ({}) 已达到或超过目标步数 ({})",
                c.completed_iter, plan.target_iterations
            ));
        }
        let tmp_init = train_ds.join(format!(".init_stage_{}.ply", std::process::id()));
        std::fs::copy(&c.abs_path, &tmp_init)
            .map_err(|e| format!("暂存恢复点 init.ply 失败: {e}"))?;
        std::fs::rename(&tmp_init, &init_ply)
            .map_err(|e| format!("发布恢复点 init.ply 失败: {e}"))?;
        start_iter = c.completed_iter;
    } else if init_ply.exists() {
        let _ = std::fs::remove_file(&init_ply);
    }

    let _ = new_max_resolution;
    let _ = block_spec;
    Ok((start_iter, ckpt, b_root, train_ds, eval_ds_opt))
}

#[cfg(test)]
pub(crate) mod tests;
