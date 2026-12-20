//! LS-P0-07: Read-only large-scene analysis, candidate partition preview,
//! camera/trajectory/bounds viewport data, cross-boundary dual-side inspection,
//! and isolated per-block supervision mask preview generation.
//!
//! Never allocates formal `model_versions` entries or modifies `project.db`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::masks::{
    check_mask_set_coverage, load_mask_set_manifest, normalize_and_write_mask_png,
    resolve_geometry_run_dataset_images, MaskEntry,
};
use crate::project_store::{get_mask_set, get_project_setting, open_project_db};
use crate::reconstruction::artifact::resolve_sparse_model_files;
use crate::reconstruction::resolve_geometry_run_dataset_dir;

use super::analysis_progress::AnalysisProgress;
use super::block_supervision::{
    generate_block_supervision_with_progress, load_coarse_gaussians_from_ply, BlockSupervisionSummary,
    BlockViewSupervisionReport, CoarseGaussian, SupervisionConfig, SupervisionStage,
};
use super::colmap_observations::{
    parse_colmap_model_dir, ColmapCamera, ColmapCameraModel, ColmapFormatPreference,
    ColmapObservationModel,
};
use super::dataset_split::{
    build_global_dataset_split, GlobalDatasetSplit, SplitImageMeta, SplitStrategy,
};
use super::geometry_frame::{
    camera_center_world, estimate_spatial_frame, run_projection_self_check,
    ProjectionSelfCheckReport,
};
use super::partition::{
    build_candidate_partition_plan, BlockBudgetEstimate, Bounds3D, CandidatePartitionPlan,
    ForcedSplit, PartitionConfig,
};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForcedSplitDto {
    pub axis: usize,
    pub coord: f64,
    pub overlap_distance: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LargeSceneAnalysisRequest {
    pub request_id: String,
    pub project_dir: String,
    pub geometry_run_id: Option<String>,
    pub mask_set_id: Option<String>,
    pub use_masks: bool,
    #[serde(default = "default_target_blocks")]
    pub target_blocks: usize,
    #[serde(default = "default_overlap_ratio")]
    pub overlap_ratio: f64,
    #[serde(default = "default_max_splats")]
    pub max_splats_per_block: u32,
    #[serde(default = "default_max_resolution")]
    pub max_resolution: u32,
    #[serde(default = "default_sh_degree")]
    pub sh_degree: u32,
    #[serde(default = "default_eval_split_every")]
    pub eval_split_every: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub forced_split: Option<ForcedSplitDto>,
    pub coarse_ply_path: Option<String>,
    #[serde(default = "default_generate_preview_masks")]
    pub generate_preview_masks: bool,
}

fn default_target_blocks() -> usize {
    2
}
fn default_overlap_ratio() -> f64 {
    0.10
}
fn default_max_splats() -> u32 {
    1_200_000
}
fn default_max_resolution() -> u32 {
    1280
}
fn default_sh_degree() -> u32 {
    2
}
fn default_eval_split_every() -> u32 {
    8
}
fn default_seed() -> u64 {
    42
}
fn default_generate_preview_masks() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Bounds3DDto {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl From<Bounds3D> for Bounds3DDto {
    fn from(b: Bounds3D) -> Self {
        Self {
            min: b.min,
            max: b.max,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreBoundsDto {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub closed_max: [bool; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraProjectionStatsDto {
    pub camera_id: u32,
    pub model: String,
    pub supported: bool,
    pub total_observations: usize,
    pub valid_projected: usize,
    pub non_positive_depth_count: usize,
    pub out_of_bounds_count: usize,
    pub unsupported_model_count: usize,
    pub valid_observation_rate: f64,
    pub median_error_px: Option<f64>,
    pub p95_error_px: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectionSummaryDto {
    pub passed: bool,
    pub systematic_bias_suspected: bool,
    pub connected_component_count: usize,
    pub global_median_error_px: Option<f64>,
    pub global_p95_error_px: Option<f64>,
    pub per_camera: Vec<CameraProjectionStatsDto>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservationSummaryDto {
    pub camera_count: usize,
    pub registered_image_count: usize,
    pub point3d_count: usize,
    pub total_2d_features: usize,
    pub valid_observation_count: usize,
    pub unmatched_2d_count: usize,
    pub missing_refs_count: usize,
    pub reliable_covisibility_available: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SparsePreviewDto {
    pub total_point_count: usize,
    pub preview_point_count: usize,
    pub positions: Vec<f32>,
    pub colors: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsPreviewCameraDto {
    pub image_id: u32,
    pub name: String,
    pub image_path: String,
    pub user_mask_path: Option<String>,
    pub role: String, // "train" | "eval"
    pub position: [f32; 3],
    pub quaternion: [f32; 4], // [qx, qy, qz, qw] camera-to-world
    pub aspect: f32,
    pub fov_y: f32,
    pub selected_block_ids: Vec<String>,
    pub is_cross_boundary: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockBudgetDto {
    pub max_splats: u32,
    pub max_resolution: u32,
    pub sh_degree: u32,
    pub estimated_ply_bytes: String,
    pub estimated_disk_bytes: String,
    pub estimated_peak_vram_bytes: Option<String>,
    pub measured_peak_vram_bytes: Option<String>,
    pub confidence: String,
    pub relative_load_score: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsImageDecisionDto {
    pub block_id: String,
    pub image_id: u32,
    pub name: String,
    pub image_path: String,
    pub user_mask_path: Option<String>,
    pub selected: bool,
    pub core_obs_count: usize,
    pub expanded_obs_count: usize,
    pub frustum_intersects: bool,
    pub reason: String,
    pub supervision_retained: Option<bool>,
    pub effective_weight_ratio: Option<f64>,
    pub core_pixel_ratio: Option<f64>,
    pub grid_coverage_ratio: Option<f64>,
    pub occluded_pixel_ratio: Option<f64>,
    pub low_confidence_pixel_ratio: Option<f64>,
    pub user_mask_zero_ratio: Option<f64>,
    pub low_confidence_flagged: bool,
    pub mask_overlay_path: Option<String>,
    pub supervision_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsPreviewBlockDto {
    pub block_id: String,
    pub parent_id: Option<String>,
    pub neighbor_ids: Vec<String>,
    pub core_bounds: CoreBoundsDto,
    pub expanded_bounds: Bounds3DDto,
    pub local_origin: [f64; 3],
    pub core_point_count: usize,
    pub expanded_point_count: usize,
    pub train_image_count: usize,
    pub retained_image_count: usize,
    pub split_reason: String,
    pub budget: BlockBudgetDto,
    pub candidate_decisions: Vec<LsImageDecisionDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsAdjacencyDto {
    pub block_a: String,
    pub block_b: String,
    pub shared_point_count: usize,
    pub shared_train_image_ids: Vec<u32>,
    pub covisible_warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsCrossBoundarySideDto {
    pub block_id: String,
    pub selected: bool,
    pub supervision_retained: Option<bool>,
    pub core_obs_count: usize,
    pub expanded_obs_count: usize,
    pub effective_weight_ratio: Option<f64>,
    pub core_pixel_ratio: Option<f64>,
    pub occluded_pixel_ratio: Option<f64>,
    pub low_confidence_flagged: bool,
    pub mask_overlay_path: Option<String>,
    pub reason: String,
    pub supervision_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LsCrossBoundaryImageDto {
    pub image_id: u32,
    pub name: String,
    pub image_path: String,
    pub user_mask_path: Option<String>,
    pub block_ids: Vec<String>,
    pub is_shared_adjacent: bool,
    pub sides: Vec<LsCrossBoundarySideDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LargeSceneAnalysisResult {
    pub request_id: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    pub input_hash: String,
    pub plan_hash: String,
    pub calibration_fingerprint: Option<String>,
    pub auto_confirm_allowed: bool,
    pub mask_source: String, // "coarse-model" | "sparse-proxy" | "none"
    pub is_calibrated: bool,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub eval_split_every: u32,
    pub seed: u64,
    pub scene_bounds: Bounds3DDto,
    pub projection_summary: ProjectionSummaryDto,
    pub observation_summary: ObservationSummaryDto,
    pub train_image_ids: Vec<u32>,
    pub eval_image_ids: Vec<u32>,
    pub frame_groups_count: usize,
    pub sparse_preview: SparsePreviewDto,
    pub cameras: Vec<LsPreviewCameraDto>,
    pub blocks: Vec<LsPreviewBlockDto>,
    pub adjacencies: Vec<LsAdjacencyDto>,
    pub cross_boundary_images: Vec<LsCrossBoundaryImageDto>,
    pub preview_cache_dir: Option<String>,
    pub warnings: Vec<String>,
}

/// Core loaded and partitioned project context reused by both LS-P0-07 preview
/// and LS-P0-08 isolated trials.
pub struct LoadedLargeSceneContext {
    pub project_dir: PathBuf,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub dataset_dir: PathBuf,
    pub src_images_dir: PathBuf,
    pub prepared_user_masks_dir: Option<PathBuf>,
    pub user_masks_by_image_id: HashMap<u32, PathBuf>,
    pub model: ColmapObservationModel,
    pub projection_report: ProjectionSelfCheckReport,
    pub split: GlobalDatasetSplit,
    pub image_path_by_id: HashMap<u32, PathBuf>,
    pub image_size_bytes_by_id: HashMap<u32, u64>,
    pub extra_warnings: Vec<String>,
}

pub fn ply_bytes_per_splat(sh_degree: u32) -> u64 {
    let sh_coeffs = 3u64 * u64::from(sh_degree + 1).pow(2);
    // 11 geometry/opacity floats (x,y,z,nx/scale/rot/opacity -> Brush exports 11 non-SH + SH floats)
    // Match `2026-12-20` §4.3: 11 + 3*(SH+1)^2 float32 values per splat
    (11 + sh_coeffs) * 4
}

pub fn estimate_block_disk_bytes(
    max_splats: u32,
    sh_degree: u32,
    selected_image_ids: &[u32],
    image_size_bytes_by_id: &HashMap<u32, u64>,
) -> (u64, u64) {
    let per_splat = ply_bytes_per_splat(sh_degree);
    let ply_bytes = u64::from(max_splats).saturating_mul(per_splat).saturating_add(2048);
    let images_bytes: u64 = selected_image_ids
        .iter()
        .map(|id| image_size_bytes_by_id.get(id).copied().unwrap_or(1_500_000))
        .sum();
    // Account for final PLY + 1 rolling checkpoint + staging temp + frozen images/masks.
    let total_disk_bytes = ply_bytes
        .saturating_mul(3)
        .saturating_add(images_bytes);
    (ply_bytes, total_disk_bytes)
}

fn colmap_intrinsics_for_preview(cam: &ColmapCamera) -> (f32, f32) {
    let w = cam.width.max(1) as f64;
    let h = cam.height.max(1) as f64;
    let aspect = (w / h) as f32;
    let fy = match cam.model {
        ColmapCameraModel::SimplePinhole
        | ColmapCameraModel::SimpleRadial
        | ColmapCameraModel::Radial
        | ColmapCameraModel::SimpleRadialFisheye
        | ColmapCameraModel::RadialFisheye => cam.params.first().copied().unwrap_or(h),
        _ => cam
            .params
            .get(1)
            .copied()
            .or_else(|| cam.params.first().copied())
            .unwrap_or(h),
    };
    let fov_y = if fy > 1.0 {
        (2.0 * (h / (2.0 * fy)).atan()).clamp(0.2, 2.3) as f32
    } else {
        0.85
    };
    (aspect, fov_y)
}

pub fn load_large_scene_context(
    req: &LargeSceneAnalysisRequest,
) -> Result<LoadedLargeSceneContext, String> {
    load_context_with_progress(req, &mut |_| {})
}

fn load_context_with_progress(
    req: &LargeSceneAnalysisRequest,
    report: &mut impl FnMut(AnalysisProgress),
) -> Result<LoadedLargeSceneContext, String> {
    report(AnalysisProgress::ReadingGeometry);
    let project_dir = PathBuf::from(&req.project_dir);
    if !project_dir.is_dir() {
        return Err(format!("项目目录不存在: {}", project_dir.display()));
    }

    let (geo_run, dataset_dir) =
        resolve_geometry_run_dataset_dir(&project_dir, req.geometry_run_id.as_deref())?;
    let (sparse_dir, _) = resolve_sparse_model_files(&dataset_dir)?;
    let (_, manifest_images) = resolve_geometry_run_dataset_images(&project_dir, &geo_run.id)?;
    let src_images_dir = dataset_dir.join("images");
    if !src_images_dir.is_dir() {
        return Err(format!("几何图像目录不存在: {}", src_images_dir.display()));
    }

    let model = parse_colmap_model_dir(&sparse_dir, ColmapFormatPreference::Auto)?;
    report(AnalysisProgress::CheckingProjection);
    let projection_report = run_projection_self_check(&model);
    let spatial_frame = estimate_spatial_frame(&model, None, None)?;

    let total = model.images.len();
    report(AnalysisProgress::PreparingImages { completed: 0, total });
    let mut extra_warnings = Vec::new();
    let effective_mask_set_id = if req.use_masks {
        if let Some(mid) = req
            .mask_set_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(mid.to_string())
        } else {
            let conn = open_project_db(&project_dir)?;
            get_project_setting(&conn, "active_mask_set_id")
        }
    } else {
        None
    };

    let mut mask_entries_by_stem: HashMap<String, MaskEntry> = HashMap::new();
    let mut invert_masks = false;
    if let Some(ref ms_id) = effective_mask_set_id {
        let coverage = check_mask_set_coverage(&project_dir, ms_id, &geo_run.id)?;
        if !coverage.complete {
            extra_warnings.push(format!(
                "MASK_MISSING: Mask 集合 {ms_id} 缺少 {} / {} 张图像的遮罩（未覆盖图像将按全白保留）",
                coverage.missing_stems.len(),
                coverage.total_images
            ));
        }
        let ms = get_mask_set(&project_dir, ms_id)?;
        let manifest = load_mask_set_manifest(&project_dir, ms_id)?;
        invert_masks = ms.invert_polarity || manifest.invert_polarity;
        for entry in manifest.entries {
            mask_entries_by_stem.insert(entry.dataset_stem.to_ascii_lowercase(), entry);
        }
    }

    let manifest_by_name: HashMap<String, &_> = manifest_images
        .iter()
        .map(|m| (m.dataset_file_name.to_ascii_lowercase(), m))
        .collect();

    let mut split_metas = Vec::with_capacity(model.images.len());
    let mut image_path_by_id = HashMap::new();
    let mut image_size_bytes_by_id = HashMap::new();
    let mut user_masks_by_image_id = HashMap::new();

    // If masks need polarity inversion, bake a read-only normalized copy in isolated cache.
    let prepared_user_masks_dir = if invert_masks && !mask_entries_by_stem.is_empty() {
        let cache_dir = project_dir
            .join("training")
            .join("ls_preview_cache")
            .join(format!("baked_user_masks_{}", effective_mask_set_id.as_deref().unwrap_or("m")));
        std::fs::create_dir_all(&cache_dir)
            .map_err(|e| format!("创建临时用户 Mask 缓存失败: {e}"))?;
        Some(cache_dir)
    } else {
        None
    };

    for (index, img) in model.images.iter().enumerate() {
        let key = img.name.to_ascii_lowercase();
        let basename_key = Path::new(&img.name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&img.name)
            .to_ascii_lowercase();
        let m_info = manifest_by_name
            .get(&key)
            .or_else(|| manifest_by_name.get(&basename_key))
            .copied();

        let disk_path = src_images_dir.join(&img.name);
        let file_len = std::fs::metadata(&disk_path).map(|m| m.len()).unwrap_or(1_500_000);
        image_path_by_id.insert(img.image_id, disk_path);
        image_size_bytes_by_id.insert(img.image_id, file_len);

        let stem = Path::new(&img.name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&img.name)
            .to_ascii_lowercase();
        let mask_entry = mask_entries_by_stem.get(&stem);
        if let Some(me) = mask_entry {
            if let Some(ref mp) = me.mask_path {
                let src_mp = PathBuf::from(mp);
                if src_mp.is_file() {
                    if let Some(ref baked_dir) = prepared_user_masks_dir {
                        let dst_mp = baked_dir.join(format!("{stem}.png"));
                        if !dst_mp.is_file() {
                            normalize_and_write_mask_png(
                                &src_mp,
                                &dst_mp,
                                me.width.max(1),
                                me.height.max(1),
                                true,
                            )?;
                        }
                        user_masks_by_image_id.insert(img.image_id, dst_mp);
                    } else {
                        user_masks_by_image_id.insert(img.image_id, src_mp);
                    }
                }
            }
        }

        let image_sha256 = m_info
            .map(|m| m.sha256.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("size:{file_len}:{}", img.name));

        split_metas.push(SplitImageMeta {
            image_id: img.image_id,
            name: img.name.clone(),
            batch_id: m_info
                .map(|m| m.batch_id.clone())
                .unwrap_or_else(|| "default".to_string()),
            frame_index: m_info.and_then(|m| m.frame_index),
            timestamp_secs: m_info.and_then(|m| m.timestamp_secs),
            image_sha256,
            mask_sha256: mask_entry.and_then(|m| m.sha256.clone()),
        });
        report(AnalysisProgress::PreparingImages { completed: index + 1, total });
    }

    report(AnalysisProgress::SplittingDataset);
    let strategy = if req.eval_split_every == 0 {
        extra_warnings.push(
            "evalSplitEvery=0：未预留全局验证集，所有已注册图像均参与训练，试训与后续评估将缺少独立验证指标。"
                .to_string(),
        );
        SplitStrategy::Explicit {
            train_image_ids: model.images.iter().map(|i| i.image_id).collect(),
            eval_image_ids: Vec::new(),
        }
    } else {
        let frac = (1.0 / f64::from(req.eval_split_every)).clamp(0.05, 0.5);
        SplitStrategy::Stratified {
            eval_fraction: frac,
            seed: req.seed,
            near_dup_distance: 0.15,
            near_dup_angle_deg: 5.0,
        }
    };

    let split = build_global_dataset_split(
        &geo_run.id,
        effective_mask_set_id.as_deref(),
        &model,
        &split_metas,
        &spatial_frame,
        strategy,
    )?;

    Ok(LoadedLargeSceneContext {
        project_dir,
        geometry_run_id: geo_run.id,
        mask_set_id: effective_mask_set_id,
        dataset_dir,
        src_images_dir,
        prepared_user_masks_dir,
        user_masks_by_image_id,
        model,
        projection_report,
        split,
        image_path_by_id,
        image_size_bytes_by_id,
        extra_warnings,
    })
}

pub fn build_partition_config(req: &LargeSceneAnalysisRequest) -> PartitionConfig {
    PartitionConfig {
        target_blocks: req.target_blocks.max(1),
        overlap_ratio: req.overlap_ratio.clamp(0.05, 0.20),
        forced_root_bounds: None,
        forced_split: req.forced_split.as_ref().map(|f| ForcedSplit {
            axis: f.axis,
            coord: f.coord,
            overlap_distance: f.overlap_distance,
        }),
        max_splats_per_block: req.max_splats_per_block,
        max_resolution: req.max_resolution,
        sh_degree: req.sh_degree,
        ..PartitionConfig::default()
    }
}

fn build_sparse_proxy_gaussians(model: &ColmapObservationModel, bounds: Bounds3D) -> Vec<CoarseGaussian> {
    let span = (bounds.max[0] - bounds.min[0])
        .max(bounds.max[1] - bounds.min[1])
        .max(bounds.max[2] - bounds.min[2])
        .max(1.0);
    let density_factor = (2000.0 / (model.points3d.len().max(1) as f64))
        .sqrt()
        .clamp(1.0, 12.0);
    let default_radius = (span * 0.015 * density_factor).clamp(0.03, span * 0.25);
    let max_pts = 80_000usize;
    let step = (model.points3d.len() / max_pts).max(1);
    model
        .points3d
        .iter()
        .step_by(step)
        .map(|p| CoarseGaussian {
            xyz: p.xyz,
            radius: default_radius,
            opacity: 0.90,
        })
        .collect()
}

fn resolve_coarse_gaussians_for_preview(
    ctx: &LoadedLargeSceneContext,
    req: &LargeSceneAnalysisRequest,
    scene_bounds: Bounds3D,
) -> (Vec<CoarseGaussian>, String, Vec<String>) {
    let mut warnings = Vec::new();
    let candidate_paths: Vec<PathBuf> = [
        req.coarse_ply_path.as_ref().map(PathBuf::from),
        Some(
            ctx.project_dir
                .join("training")
                .join("ls_p0_trials")
                .join("latest_coarse")
                .join(&ctx.split.input_hash)
                .join("coarse.ply"),
        ),
    ]
    .into_iter()
    .flatten()
    .collect();

    for p in candidate_paths {
        if p.is_file() {
            match load_coarse_gaussians_from_ply(&p) {
                Ok(gs) if !gs.is_empty() => {
                    return (gs, "coarse-model".to_string(), warnings);
                }
                Ok(_) => {
                    warnings.push(format!("粗模 PLY {} 含 0 个高斯，已回退到稀疏点代理遮罩", p.display()));
                }
                Err(e) => {
                    warnings.push(format!("读取粗模 PLY {} 失败（{e}），已回退到稀疏点代理遮罩", p.display()));
                }
            }
        }
    }

    (
        build_sparse_proxy_gaussians(&ctx.model, scene_bounds),
        "sparse-proxy".to_string(),
        warnings,
    )
}

pub fn compute_scene_bounds(plan: &CandidatePartitionPlan) -> Bounds3D {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for b in &plan.blocks {
        for a in 0..3 {
            min[a] = min[a].min(b.core_bounds.bounds.min[a]);
            max[a] = max[a].max(b.core_bounds.bounds.max[a]);
        }
    }
    if !min[0].is_finite() {
        Bounds3D {
            min: [-1.0, -1.0, -1.0],
            max: [1.0, 1.0, 1.0],
        }
    } else {
        Bounds3D { min, max }
    }
}

pub fn build_analysis_dto_from_parts(
    request_id: String,
    req: &LargeSceneAnalysisRequest,
    ctx: &LoadedLargeSceneContext,
    plan: &CandidatePartitionPlan,
    supervision_by_block: &BTreeMap<String, BlockSupervisionSummary>,
    mask_source: String,
    preview_cache_dir: Option<&Path>,
    extra_warnings: Vec<String>,
) -> LargeSceneAnalysisResult {
    let scene_bounds = compute_scene_bounds(plan);

    // Sparse preview (subsampled up to 60k points)
    let total_pt = ctx.model.points3d.len();
    let step = (total_pt / 60_000).max(1);
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    let mut preview_point_count = 0usize;
    for pt in ctx.model.points3d.iter().step_by(step) {
        positions.push(pt.xyz[0] as f32);
        positions.push(pt.xyz[1] as f32);
        positions.push(pt.xyz[2] as f32);
        colors.push(pt.rgb[0]);
        colors.push(pt.rgb[1]);
        colors.push(pt.rgb[2]);
        preview_point_count += 1;
    }

    let cam_by_id: HashMap<u32, &ColmapCamera> =
        ctx.model.cameras.iter().map(|c| (c.camera_id, c)).collect();
    let train_set: HashSet<u32> = ctx.split.train_image_ids.iter().copied().collect();

    let mut selected_blocks_by_image: HashMap<u32, Vec<String>> = HashMap::new();
    for b in &plan.blocks {
        let retained_set: Option<HashSet<u32>> = supervision_by_block
            .get(&b.block_id)
            .map(|s| s.retained_image_ids.iter().copied().collect());
        for d in &b.candidate_decisions {
            let active_in_block = d.selected
                && retained_set
                    .as_ref()
                    .map_or(true, |rs| rs.contains(&d.image_id));
            if active_in_block {
                selected_blocks_by_image
                    .entry(d.image_id)
                    .or_default()
                    .push(b.block_id.clone());
            }
        }
    }

    let mut cameras = Vec::with_capacity(ctx.model.images.len());
    for img in &ctx.model.images {
        let pos = camera_center_world(img.qvec, img.tvec).unwrap_or([0.0, 0.0, 0.0]);
        let [qw, qx, qy, qz] = img.qvec;
        let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt().max(1e-12);
        // Three.js camera-to-world quaternion [qx, qy, qz, qw] = conjugate of world-to-camera
        let quat = [
            (-qx / norm) as f32,
            (-qy / norm) as f32,
            (-qz / norm) as f32,
            (qw / norm) as f32,
        ];
        let (aspect, fov_y) = cam_by_id
            .get(&img.camera_id)
            .map(|c| colmap_intrinsics_for_preview(c))
            .unwrap_or((4.0 / 3.0, 0.85));
        let selected_block_ids = selected_blocks_by_image
            .get(&img.image_id)
            .cloned()
            .unwrap_or_default();
        let is_cross_boundary = selected_block_ids.len() >= 2;
        cameras.push(LsPreviewCameraDto {
            image_id: img.image_id,
            name: img.name.clone(),
            image_path: ctx
                .image_path_by_id
                .get(&img.image_id)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            user_mask_path: ctx
                .user_masks_by_image_id
                .get(&img.image_id)
                .map(|p| p.to_string_lossy().to_string()),
            role: if train_set.contains(&img.image_id) {
                "train".to_string()
            } else {
                "eval".to_string()
            },
            position: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            quaternion: quat,
            aspect,
            fov_y,
            selected_block_ids,
            is_cross_boundary,
        });
    }

    let mut blocks = Vec::with_capacity(plan.blocks.len());
    let mut decision_lookup: BTreeMap<(u32, String), LsImageDecisionDto> = BTreeMap::new();

    for b in &plan.blocks {
        let sup_summary = supervision_by_block.get(&b.block_id);
        let sup_by_img: HashMap<u32, &BlockViewSupervisionReport> = sup_summary
            .map(|s| s.views.iter().map(|v| (v.image_id, v)).collect())
            .unwrap_or_default();

        let (est_ply_bytes, est_disk_bytes) = estimate_block_disk_bytes(
            b.budget.max_splats,
            b.budget.sh_degree,
            &b.train_image_ids,
            &ctx.image_size_bytes_by_id,
        );

        let mut decisions = Vec::with_capacity(b.candidate_decisions.len());
        for d in &b.candidate_decisions {
            let sup = sup_by_img.get(&d.image_id).copied();
            let img_path = ctx
                .image_path_by_id
                .get(&d.image_id)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let user_mask_path = ctx
                .user_masks_by_image_id
                .get(&d.image_id)
                .map(|p| p.to_string_lossy().to_string());
            let dto = LsImageDecisionDto {
                block_id: b.block_id.clone(),
                image_id: d.image_id,
                name: d.name.clone(),
                image_path: img_path,
                user_mask_path,
                selected: d.selected,
                core_obs_count: d.core_obs_count,
                expanded_obs_count: d.expanded_obs_count,
                frustum_intersects: d.frustum_intersects,
                reason: d.reason.clone(),
                supervision_retained: sup.map(|s| s.retained),
                effective_weight_ratio: sup.map(|s| s.effective_weight_ratio),
                core_pixel_ratio: sup.map(|s| s.core_pixel_ratio),
                grid_coverage_ratio: sup.map(|s| s.grid_coverage_ratio),
                occluded_pixel_ratio: sup.map(|s| s.occluded_pixel_ratio),
                low_confidence_pixel_ratio: sup.map(|s| s.low_confidence_pixel_ratio),
                user_mask_zero_ratio: sup.map(|s| s.user_mask_zero_ratio),
                low_confidence_flagged: sup.is_some_and(|s| s.low_confidence_flagged),
                mask_overlay_path: sup.and_then(|s| s.mask_output_path.clone()),
                supervision_reason: sup.map(|s| s.reason.clone()),
            };
            decision_lookup.insert((d.image_id, b.block_id.clone()), dto.clone());
            decisions.push(dto);
        }

        let retained_image_count = sup_summary
            .map(|s| s.retained_image_ids.len())
            .unwrap_or(b.train_image_ids.len());

        blocks.push(LsPreviewBlockDto {
            block_id: b.block_id.clone(),
            parent_id: b.parent_id.clone(),
            neighbor_ids: b.neighbor_ids.clone(),
            core_bounds: CoreBoundsDto {
                min: b.core_bounds.bounds.min,
                max: b.core_bounds.bounds.max,
                closed_max: b.core_bounds.closed_max,
            },
            expanded_bounds: b.expanded_bounds.into(),
            local_origin: b.local_origin,
            core_point_count: b.core_point_ids.len(),
            expanded_point_count: b.expanded_point_ids.len(),
            train_image_count: b.train_image_ids.len(),
            retained_image_count,
            split_reason: b.split_reason.clone(),
            budget: map_budget_dto(&b.budget, est_ply_bytes, est_disk_bytes),
            candidate_decisions: decisions,
        });
    }

    let shared_adj_images: HashSet<u32> = plan
        .adjacencies
        .iter()
        .flat_map(|a| a.shared_train_image_ids.iter().copied())
        .collect();

    let mut cross_boundary_images = Vec::new();
    for cam in &cameras {
        if cam.role != "train" {
            continue;
        }
        // Include any image selected by >= 2 blocks OR appearing in shared_train_image_ids
        // OR selected in one block while having >= 1 decision in another block.
        let is_shared = shared_adj_images.contains(&cam.image_id);
        let candidate_blocks: Vec<String> = plan
            .blocks
            .iter()
            .filter(|b| {
                decision_lookup
                    .get(&(cam.image_id, b.block_id.clone()))
                    .is_some_and(|d| d.selected)
            })
            .map(|b| b.block_id.clone())
            .collect();
        if candidate_blocks.len() >= 2 || is_shared {
            let sides: Vec<LsCrossBoundarySideDto> = plan
                .blocks
                .iter()
                .filter_map(|b| {
                    decision_lookup
                        .get(&(cam.image_id, b.block_id.clone()))
                        .map(|d| LsCrossBoundarySideDto {
                            block_id: b.block_id.clone(),
                            selected: d.selected,
                            supervision_retained: d.supervision_retained,
                            core_obs_count: d.core_obs_count,
                            expanded_obs_count: d.expanded_obs_count,
                            effective_weight_ratio: d.effective_weight_ratio,
                            core_pixel_ratio: d.core_pixel_ratio,
                            occluded_pixel_ratio: d.occluded_pixel_ratio,
                            low_confidence_flagged: d.low_confidence_flagged,
                            mask_overlay_path: d.mask_overlay_path.clone(),
                            reason: d.reason.clone(),
                            supervision_reason: d.supervision_reason.clone(),
                        })
                })
                .collect();
            cross_boundary_images.push(LsCrossBoundaryImageDto {
                image_id: cam.image_id,
                name: cam.name.clone(),
                image_path: cam.image_path.clone(),
                user_mask_path: cam.user_mask_path.clone(),
                block_ids: candidate_blocks,
                is_shared_adjacent: is_shared,
                sides,
            });
        }
    }

    let mut all_warnings = ctx.extra_warnings.clone();
    all_warnings.extend(ctx.projection_report.warnings.clone());
    all_warnings.extend(plan.warnings.clone());
    all_warnings.extend(extra_warnings);

    LargeSceneAnalysisResult {
        request_id,
        schema_version: plan.schema_version,
        algorithm_version: plan.algorithm_version.clone(),
        input_hash: plan.input_hash.clone(),
        plan_hash: plan.plan_hash.clone(),
        calibration_fingerprint: plan.calibration_fingerprint.clone(),
        auto_confirm_allowed: plan.auto_confirm_allowed,
        mask_source,
        is_calibrated: plan.calibration_fingerprint.is_some(),
        geometry_run_id: ctx.geometry_run_id.clone(),
        mask_set_id: ctx.mask_set_id.clone(),
        eval_split_every: req.eval_split_every,
        seed: req.seed,
        scene_bounds: scene_bounds.into(),
        projection_summary: ProjectionSummaryDto {
            passed: ctx.projection_report.passed,
            systematic_bias_suspected: ctx.projection_report.systematic_bias_suspected,
            connected_component_count: ctx.projection_report.connected_components.len(),
            global_median_error_px: ctx.projection_report.global_median_error_px,
            global_p95_error_px: ctx.projection_report.global_p95_error_px,
            per_camera: ctx
                .projection_report
                .per_camera
                .iter()
                .map(|c| CameraProjectionStatsDto {
                    camera_id: c.camera_id,
                    model: c.model.clone(),
                    supported: c.supported,
                    total_observations: c.total_observations,
                    valid_projected: c.valid_projected,
                    non_positive_depth_count: c.non_positive_depth_count,
                    out_of_bounds_count: c.out_of_bounds_count,
                    unsupported_model_count: c.unsupported_model_count,
                    valid_observation_rate: c.valid_observation_rate,
                    median_error_px: c.median_error_px,
                    p95_error_px: c.p95_error_px,
                })
                .collect(),
            warnings: ctx.projection_report.warnings.clone(),
        },
        observation_summary: ObservationSummaryDto {
            camera_count: ctx.model.cameras.len(),
            registered_image_count: ctx.model.images.len(),
            point3d_count: ctx.model.points3d.len(),
            total_2d_features: ctx.model.diagnostics.total_feature_count,
            valid_observation_count: ctx.model.diagnostics.valid_bidirectional_count,
            unmatched_2d_count: ctx.model.diagnostics.unmatched_feature_count,
            missing_refs_count: ctx.model.diagnostics.missing_camera_refs.len()
                + ctx.model.diagnostics.missing_image_refs_in_tracks.len()
                + ctx.model.diagnostics.missing_point3d_refs.len(),
            reliable_covisibility_available: ctx.model.diagnostics.reliable_covisibility_available,
            warnings: ctx.model.diagnostics.warnings.clone(),
        },
        train_image_ids: ctx.split.train_image_ids.clone(),
        eval_image_ids: ctx.split.eval_image_ids.clone(),
        frame_groups_count: ctx.split.groups.len(),
        sparse_preview: SparsePreviewDto {
            total_point_count: total_pt,
            preview_point_count,
            positions,
            colors,
        },
        cameras,
        blocks,
        adjacencies: plan
            .adjacencies
            .iter()
            .map(|a| LsAdjacencyDto {
                block_a: a.block_a.clone(),
                block_b: a.block_b.clone(),
                shared_point_count: a.shared_point_count,
                shared_train_image_ids: a.shared_train_image_ids.clone(),
                covisible_warning: a.covisible_warning.clone(),
            })
            .collect(),
        cross_boundary_images,
        preview_cache_dir: preview_cache_dir.map(|p| p.to_string_lossy().to_string()),
        warnings: all_warnings,
    }
}

fn map_budget_dto(
    budget: &BlockBudgetEstimate,
    est_ply_bytes: u64,
    est_disk_bytes: u64,
) -> BlockBudgetDto {
    BlockBudgetDto {
        max_splats: budget.max_splats,
        max_resolution: budget.max_resolution,
        sh_degree: budget.sh_degree,
        estimated_ply_bytes: est_ply_bytes.to_string(),
        estimated_disk_bytes: est_disk_bytes.to_string(),
        estimated_peak_vram_bytes: budget.estimated_peak_bytes.map(|v| v.to_string()),
        measured_peak_vram_bytes: budget.measured_peak_bytes.map(|v| v.to_string()),
        confidence: budget.confidence.clone(),
        relative_load_score: budget.relative_load_score.to_string(),
    }
}

/// Run read-only large-scene analysis & preview generation.
/// Never allocates formal `model_versions` or mutates `project.db`.
#[cfg(test)]
pub fn analyze_large_scene_project(
    req: &LargeSceneAnalysisRequest,
) -> Result<LargeSceneAnalysisResult, String> {
    analyze_with_progress(req, |_| {})
}

pub fn analyze_with_progress(
    req: &LargeSceneAnalysisRequest,
    mut report: impl FnMut(AnalysisProgress),
) -> Result<LargeSceneAnalysisResult, String> {
    let ctx = load_context_with_progress(req, &mut report)?;
    report(AnalysisProgress::Partitioning);
    let part_cfg = build_partition_config(req);
    let plan = build_candidate_partition_plan(&ctx.model, &ctx.split, &part_cfg, None)?;
    let scene_bounds = compute_scene_bounds(&plan);

    let mut supervision_by_block = BTreeMap::new();
    let mut extra_warnings = Vec::new();
    let mut mask_source = "none".to_string();
    let mut preview_cache_dir: Option<PathBuf> = None;

    if req.generate_preview_masks {
        report(AnalysisProgress::PreparingMaskReference);
        let (coarse_gaussians, resolved_source, mut cg_warnings) =
            resolve_coarse_gaussians_for_preview(&ctx, req, scene_bounds);
        extra_warnings.append(&mut cg_warnings);
        mask_source = resolved_source;

        if !coarse_gaussians.is_empty() {
            let cache_root = ctx
                .project_dir
                .join("training")
                .join("ls_preview_cache")
                .join(format!("{}_{}", plan.plan_hash, mask_source));
            let sup_cfg = SupervisionConfig::default();

            let blocks = plan.blocks.len();
            for (index, b) in plan.blocks.iter().enumerate() {
                let block = index + 1;
                let block_mask_dir = cache_root.join("masks").join(&b.block_id);
                match generate_block_supervision_with_progress(
                    b,
                    &ctx.model,
                    &ctx.split,
                    &coarse_gaussians,
                    &ctx.user_masks_by_image_id,
                    &block_mask_dir,
                    &sup_cfg,
                    |stage, completed, total| {
                        report(match stage {
                            SupervisionStage::CheckingViews => AnalysisProgress::CheckingBlockViews {
                                block, blocks, completed, total,
                            },
                            SupervisionStage::WritingMasks => AnalysisProgress::WritingBlockMasks {
                                block, blocks, completed, total,
                            },
                        });
                    },
                ) {
                    Ok(summary) => {
                        supervision_by_block.insert(b.block_id.clone(), summary);
                    }
                    Err(e) => {
                        extra_warnings.push(format!(
                            "块 {} 预览遮罩生成受限（{}），仅保留几何选图理由",
                            b.block_id, e
                        ));
                    }
                }
            }
            preview_cache_dir = Some(cache_root);
        } else {
            extra_warnings.push("缺少稀疏三维点与粗模，暂无法生成分块遮罩叠加预览".to_string());
            mask_source = "none".to_string();
        }
    }

    report(AnalysisProgress::BuildingPreview);
    Ok(build_analysis_dto_from_parts(
        req.request_id.clone(),
        req,
        &ctx,
        &plan,
        &supervision_by_block,
        mask_source,
        preview_cache_dir.as_deref(),
        extra_warnings,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_store::{
        create_studio_project, open_project_db, CreateProjectRequest,
    };
    use image::{ImageBuffer, Rgb};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("3dgs_ls_p0_07_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn create_test_project_with_colmap(root: &Path) -> PathBuf {
        let detail = create_studio_project(CreateProjectRequest {
            name: "ls_p0_07_test".to_string(),
            parent_dir: Some(root.to_string_lossy().to_string()),
            project_type: Some("photo_only".to_string()),
            description: Some(String::new()),
        })
        .unwrap();
        let proj_dir = PathBuf::from(&detail.summary.project_dir);

        let geo_id = "colmap_001";
        let ds_dir = proj_dir.join("reconstruction").join(geo_id).join("dataset");
        let images_dir = ds_dir.join("images");
        let sparse_dir = ds_dir.join("sparse").join("0");
        std::fs::create_dir_all(&images_dir).unwrap();
        std::fs::create_dir_all(&sparse_dir).unwrap();

        std::fs::write(sparse_dir.join("cameras.txt"), "7 PINHOLE 64 48 40 40 32 24\n").unwrap();
        std::fs::write(
            sparse_dir.join("images.txt"),
            concat!(
                "11 1 0 0 0 0.5 0 0 7 left.png\n22 24 101 32 24 305\n",
                "42 1 0 0 0 -0.5 0 0 7 right.png\n22 24 101 32 24 305 42 24 9001\n",
                "87 1 0 0 0 0 0 0 7 center.png\n22 24 101 32 24 305\n",
            ),
        )
        .unwrap();
        std::fs::write(
            sparse_dir.join("points3D.txt"),
            concat!(
                "101 -1 0 4 255 0 0 0 11 0 42 0 87 0\n",
                "305 0.1 0 4 0 255 0 0 11 1 42 1 87 1\n",
                "9001 1 0 4 0 0 255 0 42 2\n",
            ),
        )
        .unwrap();

        for name in ["left.png", "right.png", "center.png"] {
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_pixel(64, 48, Rgb([120, 160, 200]));
            img.save(images_dir.join(name)).unwrap();
        }

        let conn = open_project_db(&proj_dir).unwrap();
        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, is_legacy, created_at)
             VALUES (?1, 'colmap', 'done', 'completed', 3, 3, 3, ?2, 0, '2026-12-20T00:00:00Z')",
            rusqlite::params![geo_id, proj_dir.join("reconstruction").join(geo_id).to_string_lossy().to_string()],
        )
        .unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO project_settings (key, value) VALUES ('active_geometry_run_id', ?1)",
            rusqlite::params![geo_id],
        )
        .unwrap();

        proj_dir
    }

    #[test]
    fn ls_p0_07_readonly_analysis_cross_boundary_and_zero_formal_version_allocation() {
        let root = temp_dir("readonly");
        let proj_dir = create_test_project_with_colmap(&root);

        let req = LargeSceneAnalysisRequest {
            request_id: "req_1".to_string(),
            project_dir: proj_dir.to_string_lossy().to_string(),
            geometry_run_id: Some("colmap_001".to_string()),
            mask_set_id: None,
            use_masks: false,
            target_blocks: 2,
            overlap_ratio: 0.15,
            max_splats_per_block: 1_200_000,
            max_resolution: 1280,
            sh_degree: 2,
            eval_split_every: 3,
            seed: 42,
            forced_split: Some(ForcedSplitDto {
                axis: 0,
                coord: 0.0,
                overlap_distance: Some(0.3),
            }),
            coarse_ply_path: None,
            generate_preview_masks: true,
        };

        let mut progress = Vec::new();
        let res = analyze_with_progress(&req, |step| progress.push(step)).unwrap();
        assert_eq!(res.request_id, "req_1");
        assert_eq!(res.blocks.len(), 2);
        assert_eq!(progress.first(), Some(&AnalysisProgress::ReadingGeometry));
        assert_eq!(progress.last(), Some(&AnalysisProgress::BuildingPreview));
        for index in 1..=res.blocks.len() {
            let views: Vec<_> = progress.iter().filter_map(|step| match *step {
                AnalysisProgress::CheckingBlockViews { block, blocks, completed, total }
                    if block == index && blocks == res.blocks.len() => Some((completed, total)),
                _ => None,
            }).collect();
            let &(completed, total) = views.last().unwrap();
            assert!(total > 0);
            assert_eq!(completed, total);
            assert_eq!(views.first(), Some(&(0, total)));
            assert_eq!(views.len(), total + 1);
            assert!(progress.iter().any(|step| matches!(step,
                AnalysisProgress::WritingBlockMasks { block, completed, total, .. }
                    if *block == index && completed == total && *total > 0
            )));
        }
        assert!(!res.is_calibrated);
        assert_eq!(res.mask_source, "sparse-proxy");
        assert!(res.blocks.iter().all(|b| b.budget.measured_peak_vram_bytes.is_none()));
        assert!(res.blocks.iter().all(|b| b.budget.estimated_peak_vram_bytes.is_none()));

        // Cross-boundary images must expose side-by-side masks and reasons for both blocks.
        assert!(!res.cross_boundary_images.is_empty());
        let cb = &res.cross_boundary_images[0];
        assert_eq!(cb.sides.len(), 2);
        assert_ne!(
            cb.sides[0].mask_overlay_path,
            cb.sides[1].mask_overlay_path
        );
        for side in &cb.sides {
            assert!(
                side.mask_overlay_path
                    .as_deref()
                    .is_some_and(|p| Path::new(p).is_file()),
                "preview mask overlay file should exist in isolated preview cache"
            );
        }

        // Formal model_versions table & models/ directory must remain untouched (0 versions allocated).
        let conn = open_project_db(&proj_dir).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        let models_entries = std::fs::read_dir(proj_dir.join("models"))
            .map(|it| it.count())
            .unwrap_or(0);
        assert_eq!(models_entries, 0);

        // Changing input parameters changes planHash / inputHash.
        let mut req2 = req.clone();
        req2.max_resolution = 1024;
        let res2 = analyze_large_scene_project(&req2).unwrap();
        assert_ne!(res.plan_hash, res2.plan_hash);

        let _ = std::fs::remove_dir_all(&root);
    }
}
