//! LS-P0-08: Sequential two-block isolated trials, ordinary baseline & coarse
//! reference metering, F3 full-stage telemetry & VRAM calibration, budget table
//! synthesis, and pending-confirmation plan diffing.
//!
//! All trial data lives under `training/ls_p0_trials/` and never allocates formal
//! `model_versions` entries or modifies `project.db`.

#[cfg(feature = "brush-native")]
use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

#[cfg(feature = "brush-native")]
use crate::env_detector::probe_nvidia_gpu;
use crate::env_detector::GpuProbeInfo;

#[cfg(feature = "brush-native")]
use super::analysis_preview::{
    build_analysis_dto_from_parts, build_partition_config, estimate_block_disk_bytes,
    load_large_scene_context, LoadedLargeSceneContext,
};
use super::analysis_preview::{LargeSceneAnalysisRequest, LargeSceneAnalysisResult};
#[cfg(feature = "brush-native")]
use super::block_supervision::{
    generate_block_supervision, load_coarse_gaussians_from_ply, BlockSupervisionSummary,
    SupervisionConfig,
};
#[cfg(feature = "brush-native")]
use super::canonical_hash::CanonicalHasher;
#[cfg(feature = "brush-native")]
use super::coarse_baseline::verify_brush_loader_matches_manifest;
#[cfg(feature = "brush-native")]
use super::dataset_materializer::{
    materialize_colmap_subset, DatasetRole, MaterializeSubsetRequest,
};
#[cfg(feature = "brush-native")]
use super::geometry_frame::LocalOriginTransform;
#[cfg(feature = "brush-native")]
use super::partition::{build_candidate_partition_plan, compute_plan_hash, CandidatePartitionPlan};

#[cfg(feature = "brush-native")]
static TRIAL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LargeSceneTrialRequest {
    pub analysis_request: LargeSceneAnalysisRequest,
    #[serde(default = "default_true")]
    pub run_baseline: bool,
    #[serde(default = "default_baseline_iters")]
    pub baseline_iterations: u32,
    #[serde(default = "default_coarse_iters")]
    pub coarse_iterations: u32,
    #[serde(default = "default_coarse_res")]
    pub coarse_max_resolution: u32,
    #[serde(default = "default_coarse_splats")]
    pub coarse_max_splats: u32,
    #[serde(default = "default_coarse_sh")]
    pub coarse_sh_degree: u32,
    #[serde(default = "default_coarse_seeds")]
    pub coarse_max_seed_points: usize,
    #[serde(default = "default_block_iters")]
    pub block_trial_iterations: u32,
    #[serde(default = "default_block_refine_every")]
    pub block_refine_every: u32,
    pub block_trial_max_resolution: Option<u32>,
    pub block_trial_max_splats: Option<u32>,
    pub block_trial_sh_degree: Option<u32>,
    pub user_vram_budget_mb: Option<u64>,
    #[serde(default = "default_sample_mem_every")]
    pub sample_memory_every: u32,
}

fn default_true() -> bool {
    true
}
fn default_baseline_iters() -> u32 {
    500
}
fn default_coarse_iters() -> u32 {
    300
}
fn default_coarse_res() -> u32 {
    768
}
fn default_coarse_splats() -> u32 {
    200_000
}
fn default_coarse_sh() -> u32 {
    1
}
fn default_coarse_seeds() -> usize {
    200_000
}
fn default_block_iters() -> u32 {
    500
}
fn default_block_refine_every() -> u32 {
    150
}
fn default_sample_mem_every() -> u32 {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageSampleDto {
    pub stage: String,
    pub elapsed_ms: u64,
    pub splat_count: u32,
    pub cubecl_in_use_bytes: Option<String>,
    pub cubecl_reserved_bytes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrialRunTelemetryDto {
    pub run_label: String,
    pub role: String, // "baseline" | "coarse" | "block"
    pub block_id: Option<String>,
    pub session_id: String,
    pub train_views: u32,
    pub loader_eval_views: u32,
    pub standalone_eval_views: u32,
    pub max_resolution: u32,
    pub max_splats_limit: u32,
    pub sh_degree: u32,
    pub target_iterations: u32,
    pub refine_every: u32,
    pub final_iter: u32,
    pub initial_splat_count: u32,
    pub peak_splat_count: u32,
    pub final_splat_count: u32,
    pub refine_rounds: u32,
    pub refine_total_ms: u64,
    pub cold_start_ms: u64,
    pub normal_step_count: u64,
    pub normal_step_p50_ms: Option<f64>,
    pub normal_step_p95_ms: Option<f64>,
    pub eval_ms: u64,
    pub eval_psnr: Option<f32>,
    pub eval_ssim: Option<f32>,
    pub gpu_readback_ms: u64,
    pub cpu_encode_write_ms: u64,
    pub cleanup_ms: u64,
    pub total_elapsed_ms: u64,
    pub longest_stall_ms: Option<f64>,
    pub longest_stall_stage: Option<String>,
    pub cubecl_baseline_in_use_bytes: Option<String>,
    pub cubecl_baseline_reserved_bytes: Option<String>,
    pub cubecl_peak_in_use_bytes: Option<String>,
    pub cubecl_peak_reserved_bytes: Option<String>,
    pub cubecl_peak_stage: Option<String>,
    pub cubecl_post_cleanup_in_use_bytes: Option<String>,
    pub cubecl_post_cleanup_reserved_bytes: Option<String>,
    pub host_rss_baseline_bytes: Option<String>,
    pub host_rss_peak_bytes: Option<String>,
    pub host_rss_post_cleanup_bytes: Option<String>,
    pub device_vram_free_before_bytes: Option<String>,
    pub device_vram_peak_delta_bytes: Option<String>,
    pub device_vram_free_after_cleanup_bytes: Option<String>,
    pub output_ply_path: String,
    pub ply_size_bytes: String,
    pub stage_samples: Vec<StageSampleDto>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareBudgetSummaryDto {
    pub adapter_name: Option<String>,
    pub adapter_backend: Option<String>,
    pub driver_info: Option<String>,
    pub nvidia_smi_ok: bool,
    pub budget_source: String, // "nvidia-smi" | "user-budget" | "cubecl-only"
    pub total_vram_bytes: Option<String>,
    pub free_vram_at_start_bytes: Option<String>,
    pub reserved_margin_bytes: Option<String>,
    pub usable_vram_budget_bytes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockCalibrationBudgetRowDto {
    pub block_id: String,
    pub target_max_splats: u32,
    pub target_max_resolution: u32,
    pub target_sh_degree: u32,
    pub tested_upper_splats: u32,
    pub coverage_ratio_of_target: f64,
    pub measured_cubecl_peak_bytes: Option<String>,
    pub measured_vram_delta_bytes: Option<String>,
    pub estimated_peak_vram_bytes: Option<String>,
    pub estimated_disk_bytes: String,
    pub fits_budget: Option<bool>,
    pub confidence: String, // "calibrated-high" | "calibrated-low" | "allocator-estimated"
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanBlockDiffDto {
    pub block_id: String,
    pub candidate_train_views: usize,
    pub calibrated_retained_views: usize,
    pub candidate_estimated_vram_bytes: Option<String>,
    pub calibrated_estimated_vram_bytes: Option<String>,
    pub calibrated_confidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanDiffSummaryDto {
    pub candidate_plan_hash: String,
    pub calibrated_plan_hash: String,
    pub calibration_fingerprint: String,
    pub mask_source_before: String,
    pub mask_source_after: String,
    pub block_diffs: Vec<PlanBlockDiffDto>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LargeSceneTrialReport {
    pub trial_id: String,
    pub trial_dir: String,
    pub report_path: String,
    pub input_hash: String,
    pub calibration_fingerprint: String,
    #[serde(default)]
    pub coarse_ply_sha256: String,
    pub hardware: HardwareBudgetSummaryDto,
    pub runs: Vec<TrialRunTelemetryDto>,
    pub budget_table: Vec<BlockCalibrationBudgetRowDto>,
    pub sampling_gaps: Vec<String>,
    pub plan_diff: PlanDiffSummaryDto,
    pub calibrated_analysis: LargeSceneAnalysisResult,
    pub warnings: Vec<String>,
}

/// Sample current process resident set size (RSS) in bytes across platforms.
pub fn sample_host_rss_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut pmc: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok != 0 {
            return Some(pmc.WorkingSetSize as u64);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let rss_pages = statm
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())?;
            return Some(rss_pages.saturating_mul(4096));
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

fn mb_to_bytes(mb: f64) -> Option<u64> {
    if mb.is_finite() && mb > 0.0 {
        Some((mb * 1024.0 * 1024.0).round() as u64)
    } else {
        None
    }
}

pub fn build_hardware_budget_summary(
    gpu: &GpuProbeInfo,
    adapter_name: Option<String>,
    adapter_backend: Option<String>,
    driver_info: Option<String>,
    user_vram_budget_mb: Option<u64>,
) -> HardwareBudgetSummaryDto {
    let total_vram = gpu.vram_total_mb.and_then(mb_to_bytes);
    let free_vram = gpu.vram_free_mb.and_then(mb_to_bytes);

    let (budget_source, effective_budget_bytes) = if let Some(free_b) = free_vram {
        ("nvidia-smi".to_string(), Some(free_b))
    } else if let Some(tot_b) = total_vram {
        ("nvidia-smi".to_string(), Some(tot_b))
    } else if let Some(user_mb) = user_vram_budget_mb.filter(|&m| m > 0) {
        (
            "user-budget".to_string(),
            Some(user_mb.saturating_mul(1024 * 1024)),
        )
    } else {
        ("cubecl-only".to_string(), None)
    };

    // Reserve at least 1 GiB or 20% of available budget, whichever is larger (`2026-12-20` §4.2).
    let one_gib = 1024u64 * 1024 * 1024;
    let reserved_margin = effective_budget_bytes.map(|b| one_gib.max(b / 5));
    let usable_budget =
        effective_budget_bytes.and_then(|b| reserved_margin.map(|m| b.saturating_sub(m)));

    HardwareBudgetSummaryDto {
        adapter_name: adapter_name.or_else(|| gpu.gpu_name.clone()),
        adapter_backend,
        driver_info: driver_info.or_else(|| gpu.driver_version.clone()),
        nvidia_smi_ok: gpu.nvidia_smi_ok,
        budget_source,
        total_vram_bytes: total_vram.map(|v| v.to_string()),
        free_vram_at_start_bytes: free_vram.map(|v| v.to_string()),
        reserved_margin_bytes: reserved_margin.map(|v| v.to_string()),
        usable_vram_budget_bytes: usable_budget.map(|v| v.to_string()),
    }
}

/// Conservative GPU peak VRAM estimation from measured CubeCL / hardware trial samples.
pub fn estimate_calibrated_peak_vram(
    measured_splats: u32,
    measured_cubecl_reserved: Option<u64>,
    measured_vram_delta: Option<u64>,
    target_max_splats: u32,
    sh_degree: u32,
    usable_vram_budget_bytes: Option<u64>,
    hardware_vram_known: bool,
) -> (Option<u64>, Option<bool>, String, String) {
    // Prefer hardware delta if available and positive, otherwise CubeCL reserved peak.
    let measured_peak = match (measured_vram_delta, measured_cubecl_reserved) {
        (Some(d), Some(c)) => Some(d.max(c)),
        (Some(d), None) => Some(d),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };

    let Some(peak_bytes) = measured_peak else {
        return (
            None,
            None,
            "uncalibrated".to_string(),
            "未采集到显存或分配器峰值".to_string(),
        );
    };

    // Conservative per-splat bytes including parameters, gradients, Adam moments, and projection scratch.
    let per_splat_floor: u64 = match sh_degree {
        0 => 220,
        1 => 300,
        2 => 420,
        _ => 560,
    };
    let tested = measured_splats.max(1);
    let extra_splats = target_max_splats.saturating_sub(tested) as u64;
    let measured_slope = (peak_bytes / u64::from(tested)).max(per_splat_floor);
    let raw_projected = if target_max_splats <= tested {
        peak_bytes
    } else {
        peak_bytes
            .saturating_add(extra_splats.saturating_mul(measured_slope.min(per_splat_floor * 2)))
    };
    // Add 15% conservative headroom for allocation padding and densification spikes.
    let estimated_peak = raw_projected.saturating_add(raw_projected / 7);

    let coverage = f64::from(measured_splats) / f64::from(target_max_splats.max(1));
    let confidence = if !hardware_vram_known {
        "allocator-estimated".to_string()
    } else if coverage >= 0.70 {
        "calibrated-high".to_string()
    } else {
        "calibrated-low".to_string()
    };

    let fits_budget = usable_vram_budget_bytes.map(|budget| estimated_peak <= budget);
    let notes = if coverage < 0.70 {
        format!(
            "已测上界 {} 点（目标上限 {} 的 {:.1}%），未覆盖区间按保守斜率外推，不可判为完全安全",
            measured_splats,
            target_max_splats,
            coverage * 100.0
        )
    } else {
        format!(
            "已测 {} 点（覆盖目标 {:.1}%），含 15% 增密与对齐余量",
            measured_splats,
            coverage * 100.0
        )
    };

    (Some(estimated_peak), fits_budget, confidence, notes)
}

#[cfg(feature = "brush-native")]
pub type IsolatedSessionRunner<'a> = Box<
    dyn FnMut(
            brush_engine::TrainRequest,
        ) -> Pin<
            Box<dyn Future<Output = Result<brush_engine::EngineStateSnapshot, String>> + Send>,
        > + Send
        + 'a,
>;

#[cfg(feature = "brush-native")]
async fn run_metered_trial_session(
    runner: &mut IsolatedSessionRunner<'_>,
    role: &str,
    run_label: &str,
    block_id: Option<String>,
    session_id: String,
    dataset_dir: PathBuf,
    eval_dataset_dir: Option<PathBuf>,
    checkpoint_dir: PathBuf,
    output_ply_path: PathBuf,
    train_views: u32,
    standalone_eval_views: u32,
    max_iterations: u32,
    refine_every: u32,
    max_resolution: u32,
    max_splats: u32,
    sh_degree: u32,
    sample_memory_every: u32,
) -> Result<(TrialRunTelemetryDto, brush_engine::EngineStateSnapshot), String> {
    let rss_before = sample_host_rss_bytes();
    let gpu_before = probe_nvidia_gpu();
    let vram_free_before = gpu_before.vram_free_mb.and_then(mb_to_bytes);

    let extra_args = format!("--refine-every {}", refine_every.max(1));
    let req = brush_engine::TrainRequest {
        session_id: session_id.clone(),
        dataset_dir,
        checkpoint_dir,
        output_ply_path: output_ply_path.clone(),
        max_iterations,
        max_resolution,
        max_splats,
        sh_degree,
        eval_every: max_iterations.saturating_add(1),
        eval_split_every: None,
        seed: Some(42),
        extra_args,
        resume_config: None,
        start_iter: 0,
        eval_dataset_dir,
        sample_memory_every: Some(sample_memory_every.max(1)),
        preserve_checkpoints: false,
        checkpoint_interval: None,
    };

    let state = (runner)(req).await?;
    if state.status != brush_engine::EngineStatus::Completed {
        return Err(format!(
            "试训会话 {run_label} ({session_id}) 未完成 ({:?}): {}",
            state.status, state.message
        ));
    }

    let rss_after = sample_host_rss_bytes();
    let gpu_after = probe_nvidia_gpu();
    let vram_free_after = gpu_after.vram_free_mb.and_then(mb_to_bytes);
    let vram_peak_delta = match (vram_free_before, vram_free_after) {
        // Note: nvidia-smi polled after cleanup reflects residual delta; CubeCL peak captures mid-run peak.
        (Some(b), Some(a)) if b >= a => Some(b - a),
        _ => None,
    };

    let ply_size_bytes = std::fs::metadata(&output_ply_path)
        .map_err(|e| format!("读取试训输出 PLY 失败 ({}): {e}", output_ply_path.display()))?
        .len();

    let tel = state.telemetry.clone().unwrap_or_default();
    let mut warnings = Vec::new();
    if role == "block" && tel.refine_rounds < 2 {
        warnings.push(format!(
            "{run_label} 仅触发 {} 轮增密（F3 要求至少 2 轮，建议增大试训步数或减小 refine_every）",
            tel.refine_rounds
        ));
    }
    if state.metrics.eval_views.unwrap_or(0) != 0 {
        warnings.push(format!(
            "警告：训练加载器意外包含 {} 个内部验证视角（预期为 0）",
            state.metrics.eval_views.unwrap_or(0)
        ));
    }

    let dto = TrialRunTelemetryDto {
        run_label: run_label.to_string(),
        role: role.to_string(),
        block_id,
        session_id,
        train_views: state.metrics.train_views.unwrap_or(train_views),
        loader_eval_views: state.metrics.eval_views.unwrap_or(0),
        standalone_eval_views: tel.eval_views_evaluated.max(standalone_eval_views),
        max_resolution,
        max_splats_limit: max_splats,
        sh_degree,
        target_iterations: max_iterations,
        refine_every,
        final_iter: state.metrics.iter,
        initial_splat_count: tel.initial_splat_count,
        peak_splat_count: tel.peak_splat_count.max(state.metrics.splat_count),
        final_splat_count: state.metrics.splat_count,
        refine_rounds: tel.refine_rounds,
        refine_total_ms: tel.refine_total_ms,
        cold_start_ms: tel.cold_start_ms,
        normal_step_count: tel.normal_step_count,
        normal_step_p50_ms: tel.normal_step_p50_ms,
        normal_step_p95_ms: tel.normal_step_p95_ms,
        eval_ms: tel.eval_ms,
        eval_psnr: tel.eval_psnr,
        eval_ssim: tel.eval_ssim,
        gpu_readback_ms: tel.gpu_readback_ms,
        cpu_encode_write_ms: tel.cpu_encode_write_ms,
        cleanup_ms: tel.cleanup_ms,
        total_elapsed_ms: state.metrics.elapsed_ms,
        longest_stall_ms: tel.longest_stall_ms,
        longest_stall_stage: tel.longest_stall_stage,
        cubecl_baseline_in_use_bytes: tel.cubecl_baseline_in_use_bytes.map(|v| v.to_string()),
        cubecl_baseline_reserved_bytes: tel.cubecl_baseline_reserved_bytes.map(|v| v.to_string()),
        cubecl_peak_in_use_bytes: tel.cubecl_peak_in_use_bytes.map(|v| v.to_string()),
        cubecl_peak_reserved_bytes: tel.cubecl_peak_reserved_bytes.map(|v| v.to_string()),
        cubecl_peak_stage: tel.cubecl_peak_stage,
        cubecl_post_cleanup_in_use_bytes: tel
            .cubecl_post_cleanup_in_use_bytes
            .map(|v| v.to_string()),
        cubecl_post_cleanup_reserved_bytes: tel
            .cubecl_post_cleanup_reserved_bytes
            .map(|v| v.to_string()),
        host_rss_baseline_bytes: rss_before.map(|v| v.to_string()),
        host_rss_peak_bytes: rss_before
            .zip(rss_after)
            .map(|(a, b)| a.max(b).to_string())
            .or_else(|| rss_after.map(|v| v.to_string())),
        host_rss_post_cleanup_bytes: rss_after.map(|v| v.to_string()),
        device_vram_free_before_bytes: vram_free_before.map(|v| v.to_string()),
        device_vram_peak_delta_bytes: vram_peak_delta.map(|v| v.to_string()),
        device_vram_free_after_cleanup_bytes: vram_free_after.map(|v| v.to_string()),
        output_ply_path: output_ply_path.to_string_lossy().to_string(),
        ply_size_bytes: ply_size_bytes.to_string(),
        stage_samples: tel
            .stage_samples
            .into_iter()
            .map(|s| StageSampleDto {
                stage: s.stage,
                elapsed_ms: s.elapsed_ms,
                splat_count: s.splat_count,
                cubecl_in_use_bytes: s.cubecl_in_use_bytes.map(|v| v.to_string()),
                cubecl_reserved_bytes: s.cubecl_reserved_bytes.map(|v| v.to_string()),
            })
            .collect(),
        warnings,
    };

    Ok((dto, state))
}

#[cfg(feature = "brush-native")]
fn compute_calibration_fingerprint(
    hw: &HardwareBudgetSummaryDto,
    runs: &[TrialRunTelemetryDto],
    coarse_sha256: &str,
) -> Result<String, String> {
    let mut h = CanonicalHasher::new();
    h.write_opt_str(hw.adapter_name.as_deref());
    h.write_opt_str(hw.driver_info.as_deref());
    h.write_str(&hw.budget_source);
    h.write_str(coarse_sha256);
    h.write_u64(runs.len() as u64);
    for r in runs {
        h.write_str(&r.role);
        h.write_opt_str(r.block_id.as_deref());
        h.write_u32(r.max_resolution);
        h.write_u32(r.max_splats_limit);
        h.write_u32(r.sh_degree);
        h.write_u32(r.peak_splat_count);
        h.write_opt_str(r.cubecl_peak_reserved_bytes.as_deref());
    }
    Ok(h.finish_hex())
}

#[cfg(feature = "brush-native")]
mod pipeline;
#[cfg(feature = "brush-native")]
pub use pipeline::run_large_scene_trials_and_calibration;

#[cfg(test)]
mod tests;
