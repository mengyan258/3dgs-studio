use std::fs;
use std::path::{Path, PathBuf};

use super::analysis_preview::{
    build_partition_config, load_large_scene_context, LargeSceneAnalysisRequest,
};
use super::partition::{
    build_candidate_partition_plan, compute_plan_hash, CandidatePartitionPlan, PartitionConfig,
};
use super::queue_store::{verify_ls_ply_file, LsStartQueueRequest};
use super::trial_calibration::LargeSceneTrialReport;

pub(super) fn confirm_trial(
    project_dir: &Path,
    request: &LsStartQueueRequest,
    config: &PartitionConfig,
    plan: &mut CandidatePartitionPlan,
) -> Result<Option<PathBuf>, String> {
    let Some(trial_id) = request.calibration_trial_id.as_deref() else {
        if cfg!(test) && plan.plan_hash == request.expected_plan_hash {
            return Ok(None);
        }
        return Err("请先完成当前候选计划的试训校准".into());
    };
    if !is_trial_id(trial_id) {
        return Err("试训编号无效".into());
    }
    let dir = trials_root(project_dir).join(trial_id);
    let report = read_report(&dir)?;
    if report.trial_id != trial_id || report.input_hash != request.expected_input_hash {
        return Err("试训报告与当前输入或候选计划不符，请重新校准".into());
    }
    let coarse = validate_report(&dir, &report, config, plan)?;
    if plan.plan_hash != request.expected_plan_hash {
        return Err("校准计划哈希不匹配，请重新校准".into());
    }
    Ok(Some(coarse))
}

pub(super) fn restore_latest_trial(
    request: &LargeSceneAnalysisRequest,
) -> Result<LargeSceneTrialReport, String> {
    let context = load_large_scene_context(request)?;
    let config = build_partition_config(request);
    let mut plan = build_candidate_partition_plan(&context.model, &context.split, &config, None)?;
    let entries = fs::read_dir(trials_root(&context.project_dir)).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            "当前项目没有已保存的试训报告".to_owned()
        } else {
            format!("无法读取试训目录：{error}")
        }
    })?;
    let mut candidates: Vec<_> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_str().is_some_and(is_trial_id))
        .filter_map(|entry| {
            let path = entry.path();
            let modified = fs::metadata(path.join("trial_report.json"))
                .ok()?
                .modified()
                .ok()?;
            Some((modified, path))
        })
        .collect();
    candidates.sort_unstable_by(|a, b| b.cmp(a));

    for (_, dir) in candidates {
        let Ok(mut report) = read_report(&dir) else {
            continue;
        };
        if Some(report.trial_id.as_str()) != dir.file_name().and_then(|name| name.to_str())
            || report.input_hash != plan.input_hash
            || report.plan_diff.candidate_plan_hash != plan.plan_hash
        {
            continue;
        }
        validate_report(&dir, &report, &config, &mut plan)?;
        report
            .calibrated_analysis
            .request_id
            .clone_from(&request.request_id);
        report.trial_dir = dir.to_string_lossy().into_owned();
        report.report_path = dir.join("trial_report.json").to_string_lossy().into_owned();
        return Ok(report);
    }
    Err("没有与当前几何、Mask 和分块参数匹配的试训报告".into())
}

fn is_trial_id(trial_id: &str) -> bool {
    trial_id.starts_with("trial_")
        && trial_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn trials_root(project_dir: &Path) -> PathBuf {
    project_dir.join("training").join("ls_p0_trials")
}

fn read_report(dir: &Path) -> Result<LargeSceneTrialReport, String> {
    let data =
        fs::read(dir.join("trial_report.json")).map_err(|e| format!("无法读取试训报告：{e}"))?;
    serde_json::from_slice(&data).map_err(|e| format!("试训报告无效：{e}"))
}

fn validate_report(
    dir: &Path,
    report: &LargeSceneTrialReport,
    config: &PartitionConfig,
    plan: &mut CandidatePartitionPlan,
) -> Result<PathBuf, String> {
    if report.input_hash != plan.input_hash
        || report.plan_diff.candidate_plan_hash != plan.plan_hash
        || report.calibrated_analysis.input_hash != plan.input_hash
    {
        return Err("试训报告与当前输入或候选计划不符，请重新校准".into());
    }
    let coarse_path = dir.join("coarse.ply");
    if verify_ls_ply_file(&coarse_path)?.sha256 != report.coarse_ply_sha256 {
        return Err("试训粗模已变化，请重新校准".into());
    }
    if report.budget_table.len() != plan.blocks.len() {
        return Err("试训报告的块预算不完整".into());
    }
    for (block, row) in plan.blocks.iter_mut().zip(&report.budget_table) {
        if row.block_id != block.block_id
            || row.target_max_splats != block.budget.max_splats
            || row.target_max_resolution != block.budget.max_resolution
            || row.target_sh_degree != block.budget.sh_degree
        {
            return Err(format!("块 {} 的试训预算与候选计划不符", block.block_id));
        }
        if row.fits_budget == Some(false) {
            return Err(format!(
                "块 {} 超过本机预算，请调整参数重新校准",
                block.block_id
            ));
        }
        let bytes = |value: Option<&str>| -> Result<Option<u64>, String> {
            value
                .map(str::parse)
                .transpose()
                .map_err(|_| "报告中的显存字节数无效".into())
        };
        block.budget.measured_peak_bytes = bytes(
            row.measured_vram_delta_bytes
                .as_deref()
                .or(row.measured_cubecl_peak_bytes.as_deref()),
        )?;
        block.budget.estimated_peak_bytes = bytes(row.estimated_peak_vram_bytes.as_deref())?;
        block.budget.confidence.clone_from(&row.confidence);
    }
    let hash = compute_plan_hash(
        &plan.input_hash,
        Some(&report.calibration_fingerprint),
        config,
        plan.auto_confirm_allowed,
        &plan.blocks,
    )?;
    if hash != report.plan_diff.calibrated_plan_hash
        || hash != report.calibrated_analysis.plan_hash
        || plan.auto_confirm_allowed != report.calibrated_analysis.auto_confirm_allowed
    {
        return Err("校准计划哈希不匹配，请重新校准".into());
    }
    plan.plan_hash = hash;
    plan.calibration_fingerprint = Some(report.calibration_fingerprint.clone());
    Ok(coarse_path)
}
