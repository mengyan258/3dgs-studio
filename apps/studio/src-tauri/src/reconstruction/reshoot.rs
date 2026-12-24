//! CAP-P3-11 & CAP-P3-12: Studio gap/reshoot guidance and factual geometry
//! run comparison report.
//!
//! Ranked strictly per `Android智能采集与3DGS精度提升实施方案.md`:
//! 1. `disconnected_region`: multiple COLMAP sub-models or disconnected/isolated
//!    covisibility clusters across batches/regions.
//! 2. `weak_link`: low shared-point bridge edges or suspicious trajectory jumps.
//! 3. `local_gap`: unregistered images, unextracted features, low observation
//!    counts, or high reprojection error.
//!
//! Comparison reports (CAP-P3-12) strictly present factual geometric metrics
//! and mark conclusions `improved` / `no_improvement` / `regressed` /
//! `inconclusive` without claiming rendering/metric-scale gains without held-out
//! views or independent scale references.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::large_scene::colmap_observations::{
    parse_colmap_model_dir, ColmapFormatPreference, ColmapObservationModel,
};
use crate::project_store::get_recon_run;
use crate::reconstruction::artifact::{resolve_sparse_model_files, GeometryQualityReport, InputManifest};
use crate::reconstruction::diagnostics::{analyze_geometry_diagnostics, GeometryDiagnosticsReport};
use crate::reconstruction::priors::{load_prior_plan, PriorSummary};
use crate::reconstruction::registration::{load_registration_report, GeometryRegistrationReport};
use crate::reconstruction::resolve_dataset_dir_for_run;

const WEAK_COVISIBILITY_EDGE_POINTS: usize = 25;
const LOW_OBSERVATION_THRESHOLD: usize = 25;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReshootCategory {
    DisconnectedRegion,
    WeakLink,
    LocalGap,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReshootReferenceFrame {
    pub batch_id: String,
    pub original_file_name: String,
    pub dataset_file_name: String,
    pub preview_path: String,
    pub role: String, // "side_a" | "side_b" | "target"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReshootSuggestion {
    pub suggestion_id: String,
    pub category: ReshootCategory,
    /// Lower number = higher priority (`1` disconnected, `2` weak link, `3` local gap).
    pub priority: u8,
    pub title: String,
    pub reason: String,
    pub reshoot_direction: String,
    pub verify_condition: String,
    pub reference_frames: Vec<ReshootReferenceFrame>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CovisibilitySummary {
    pub registered_images: usize,
    pub component_count: usize,
    pub largest_component_size: usize,
    pub largest_component_ratio: f64,
    pub weak_edges_count: usize,
    pub cross_batch_edges_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReshootGuidanceReport {
    pub run_id: String,
    pub engine: String,
    pub covisibility: CovisibilitySummary,
    pub disconnected_count: usize,
    pub weak_link_count: usize,
    pub local_gap_count: usize,
    pub suggestions: Vec<ReshootSuggestion>,
    pub warnings: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunMetricSnapshot {
    pub run_id: String,
    pub engine: String,
    pub total_input_images: usize,
    pub registered_images: usize,
    pub registration_rate: f64,
    pub point_count: usize,
    pub mean_reproj_error: Option<f64>,
    pub component_count: usize,
    pub largest_component_ratio: f64,
    pub elapsed_secs: Option<f64>,
    pub prior_summary: Option<PriorSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryRunComparison {
    pub baseline: RunMetricSnapshot,
    pub candidate: RunMetricSnapshot,
    pub delta_registered: i64,
    pub delta_registration_rate: f64,
    pub delta_points: i64,
    pub delta_mean_reproj_error: Option<f64>,
    pub delta_components: i64,
    /// `"improved"` | `"no_improvement"` | `"regressed"` | `"inconclusive"`
    pub verdict: String,
    pub summary: String,
    pub disclaimer: String,
}

/// Computes image-pair shared valid bidirectional 3D points and connected components.
pub fn analyze_covisibility(
    model: &ColmapObservationModel,
    batch_by_name: &HashMap<String, String>,
) -> (CovisibilitySummary, Vec<(u32, u32, usize)>) {
    let img_ids: Vec<u32> = model.images.iter().map(|i| i.image_id).collect();
    if img_ids.is_empty() {
        return (
            CovisibilitySummary {
                registered_images: 0,
                component_count: 0,
                largest_component_size: 0,
                largest_component_ratio: 0.0,
                weak_edges_count: 0,
                cross_batch_edges_count: 0,
            },
            Vec::new(),
        );
    }

    let name_by_id: HashMap<u32, &str> = model
        .images
        .iter()
        .map(|i| (i.image_id, i.name.as_str()))
        .collect();

    // Group observing images by 3D point.
    let mut imgs_by_pt: HashMap<u64, Vec<u32>> = HashMap::new();
    for obs in &model.valid_observations {
        imgs_by_pt
            .entry(obs.point3d_id)
            .or_default()
            .push(obs.image_id);
    }

    let mut pair_weights: HashMap<(u32, u32), usize> = HashMap::new();
    for mut list in imgs_by_pt.into_values() {
        list.sort_unstable();
        list.dedup();
        if list.len() < 2 || list.len() > 64 {
            continue;
        }
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                *pair_weights.entry((list[i], list[j])).or_default() += 1;
            }
        }
    }

    let mut adj: HashMap<u32, Vec<u32>> = img_ids.iter().map(|&id| (id, Vec::new())).collect();
    let mut weak_edges = Vec::new();
    let mut cross_batch_edges = 0usize;

    for (&(a, b), &w) in &pair_weights {
        let ba = name_by_id.get(&a).and_then(|n| batch_by_name.get(*n));
        let bb = name_by_id.get(&b).and_then(|n| batch_by_name.get(*n));
        if ba.is_some() && bb.is_some() && ba != bb {
            cross_batch_edges += 1;
        }
        if w >= WEAK_COVISIBILITY_EDGE_POINTS {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        } else if w >= 3 {
            weak_edges.push((a, b, w));
        }
    }
    weak_edges.sort_by_key(|&(_, _, w)| w);

    // BFS connected components
    let mut visited: BTreeSet<u32> = BTreeSet::new();
    let mut component_sizes: Vec<usize> = Vec::new();
    for &start in &img_ids {
        if !visited.insert(start) {
            continue;
        }
        let mut q = VecDeque::new();
        q.push_back(start);
        let mut size = 0usize;
        while let Some(u) = q.pop_front() {
            size += 1;
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if visited.insert(v) {
                        q.push_back(v);
                    }
                }
            }
        }
        component_sizes.push(size);
    }

    let largest = component_sizes.iter().copied().max().unwrap_or(0);
    let ratio = largest as f64 / img_ids.len() as f64;

    (
        CovisibilitySummary {
            registered_images: img_ids.len(),
            component_count: component_sizes.len(),
            largest_component_size: largest,
            largest_component_ratio: ratio,
            weak_edges_count: weak_edges.len(),
            cross_batch_edges_count: cross_batch_edges,
        },
        weak_edges,
    )
}

/// Pure report builder (unit-testable with synthetic COLMAP models).
pub fn build_reshoot_guidance_report(
    run_id: &str,
    engine: &str,
    model: &ColmapObservationModel,
    dataset_images_dir: &Path,
    manifest: Option<&InputManifest>,
    registration: Option<&GeometryRegistrationReport>,
    diagnostics: &GeometryDiagnosticsReport,
) -> ReshootGuidanceReport {
    let mut batch_by_name: HashMap<String, String> = HashMap::new();
    let mut orig_by_name: HashMap<String, String> = HashMap::new();
    if let Some(m) = manifest {
        for img in &m.images {
            batch_by_name.insert(img.dataset_file_name.clone(), img.batch_id.clone());
            orig_by_name.insert(img.dataset_file_name.clone(), img.original_file_name.clone());
        }
    }

    let (cov, weak_edges) = analyze_covisibility(model, &batch_by_name);
    let img_by_id: HashMap<u32, _> = model.images.iter().map(|i| (i.image_id, i)).collect();
    let mut suggestions: Vec<ReshootSuggestion> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let ref_frame_for = |name: &str, role: &str| ReshootReferenceFrame {
        batch_id: batch_by_name
            .get(name)
            .cloned()
            .unwrap_or_else(|| "default".to_string()),
        original_file_name: orig_by_name
            .get(name)
            .cloned()
            .unwrap_or_else(|| name.to_string()),
        dataset_file_name: name.to_string(),
        preview_path: dataset_images_dir.join(name).to_string_lossy().to_string(),
        role: role.to_string(),
    };

    // 1. Disconnected regions (sub-models or unlinked covisibility clusters)
    if let Some(reg) = registration {
        if reg.other_model_count > 0 {
            let mut by_model: BTreeMap<String, Vec<ReshootReferenceFrame>> = BTreeMap::new();
            for img in &reg.images {
                if img.status == "other_model" {
                    let mid = img.model_ids.first().cloned().unwrap_or_else(|| "other".to_string());
                    let entry = by_model.entry(mid).or_default();
                    if entry.len() < 2 {
                        entry.push(ReshootReferenceFrame {
                            batch_id: img.batch_id.clone(),
                            original_file_name: img.original_file_name.clone(),
                            dataset_file_name: img.dataset_file_name.clone(),
                            preview_path: img.preview_path.clone(),
                            role: "side_b".to_string(),
                        });
                    }
                }
            }
            for (mid, mut refs) in by_model {
                if let Some(anchor) = reg.images.iter().find(|i| i.status == "registered") {
                    refs.insert(
                        0,
                        ReshootReferenceFrame {
                            batch_id: anchor.batch_id.clone(),
                            original_file_name: anchor.original_file_name.clone(),
                            dataset_file_name: anchor.dataset_file_name.clone(),
                            preview_path: anchor.preview_path.clone(),
                            role: "side_a".to_string(),
                        },
                    );
                }
                suggestions.push(ReshootSuggestion {
                    suggestion_id: format!("disc_model_{mid}"),
                    category: ReshootCategory::DisconnectedRegion,
                    priority: 1,
                    title: format!("存在独立子模型 sparse/{mid}，未与主模型连通"),
                    reason: "两侧缺少足够的共同静态结构观测，重建被拆分为独立坐标系".to_string(),
                    reshoot_direction: "回到主模型与该子模型的交界处（如门洞、转角或地标），从两侧多个位置补拍同时包含双方固定物的过渡照片".to_string(),
                    verify_condition: "新建补拍会话导入后，两个区域的相机出现在同一主模型且跨界共同观测稳定".to_string(),
                    reference_frames: refs,
                });
            }
        }
    }

    if cov.component_count > 1 && cov.registered_images >= 2 {
        suggestions.push(ReshootSuggestion {
            suggestion_id: "disc_covis".to_string(),
            category: ReshootCategory::DisconnectedRegion,
            priority: 1,
            title: format!("共视图存在 {} 个弱连通/断开集群", cov.component_count),
            reason: format!(
                "最大强共视连通分量仅占 {:.0}%（{}/{} 张，边阈值 >= {} 个共享 3D 点）",
                cov.largest_component_ratio * 100.0,
                cov.largest_component_size,
                cov.registered_images,
                WEAK_COVISIBILITY_EDGE_POINTS
            ),
            reshoot_direction: "补拍连接各集群交界的斜向过渡帧，避免只靠单一视角衔接".to_string(),
            verify_condition: "新版本强共视连通分量减少至 1 或主分量占比显著提高".to_string(),
            reference_frames: Vec::new(),
        });
    }

    // 2. Weak links (suspicious trajectory jumps & weakest cross-frame edges)
    for seg in diagnostics.segments.iter().filter(|s| s.is_suspicious).take(8) {
        suggestions.push(ReshootSuggestion {
            suggestion_id: format!("weak_seg_{}", seg.segment_id),
            category: ReshootCategory::WeakLink,
            priority: 2,
            title: format!("薄弱连接：{} ↔ {}", seg.from_original_name, seg.to_original_name),
            reason: seg.reasons.join("；"),
            reshoot_direction: "在这两张参照图之间增加中间过渡机位，保持双方可见的固定结构并避免原地大幅旋转".to_string(),
            verify_condition: "相邻步长与旋转变化收敛至中位范围，有效观测点数恢复".to_string(),
            reference_frames: vec![
                ref_frame_for(&seg.from_name, "side_a"),
                ref_frame_for(&seg.to_name, "side_b"),
            ],
        });
    }

    for &(a, b, w) in weak_edges.iter().take(4) {
        if let (Some(ia), Some(ib)) = (img_by_id.get(&a), img_by_id.get(&b)) {
            let ba = batch_by_name.get(&ia.name);
            let bb = batch_by_name.get(&ib.name);
            if ba != bb {
                suggestions.push(ReshootSuggestion {
                    suggestion_id: format!("weak_cross_{a}_{b}"),
                    category: ReshootCategory::WeakLink,
                    priority: 2,
                    title: format!("跨会话弱连接：{} ↔ {}（仅 {} 个共享点）", ia.name, ib.name, w),
                    reason: format!("跨批次共享双向观测仅 {w} 点，低于建议阈值 {WEAK_COVISIBILITY_EDGE_POINTS}"),
                    reshoot_direction: "在两会话交界处重拍已知固定地标，增加两侧重叠视角".to_string(),
                    verify_condition: "跨会话共享 3D 点数明显增加且无错连重影".to_string(),
                    reference_frames: vec![
                        ref_frame_for(&ia.name, "side_a"),
                        ref_frame_for(&ib.name, "side_b"),
                    ],
                });
            }
        }
    }

    // 3. Local gaps (unregistered / not-extracted / low-observation / high-reproj frames)
    if let Some(reg) = registration {
        for img in reg
            .images
            .iter()
            .filter(|i| i.status == "unregistered" || i.status == "not_extracted")
            .take(12)
        {
            suggestions.push(ReshootSuggestion {
                suggestion_id: format!("gap_unreg_{}", img.media_id),
                category: ReshootCategory::LocalGap,
                priority: 3,
                title: format!(
                    "未注册照片：{}（{}）",
                    img.original_file_name,
                    if img.status == "not_extracted" { "未提取特征" } else { "匹配不足" }
                ),
                reason: "可能是画面模糊、弱纹理、反光遮挡或与相邻视角跨度过大".to_string(),
                reshoot_direction: "回到该图所在位置，稳定对焦并带入相邻已注册照片里的固定边缘或物体补拍".to_string(),
                verify_condition: "新会话对应照片成功注册进主模型且重投影残差正常".to_string(),
                reference_frames: vec![ReshootReferenceFrame {
                    batch_id: img.batch_id.clone(),
                    original_file_name: img.original_file_name.clone(),
                    dataset_file_name: img.dataset_file_name.clone(),
                    preview_path: img.preview_path.clone(),
                    role: "target".to_string(),
                }],
            });
        }
    }

    for metric in diagnostics
        .images
        .iter()
        .filter(|m| m.valid_observations < LOW_OBSERVATION_THRESHOLD)
        .take(8)
    {
        suggestions.push(ReshootSuggestion {
            suggestion_id: format!("gap_lowobs_{}", metric.image_id),
            category: ReshootCategory::LocalGap,
            priority: 3,
            title: format!("局部稀疏观测：{}（仅 {} 点）", metric.original_file_name, metric.valid_observations),
            reason: "稀疏点偏少可能是弱纹理墙面/反光面或视角单一，先列为候选缺口".to_string(),
            reshoot_direction: "如该位置属于目标可见面，请从不同斜角带入周围固定纹理补拍".to_string(),
            verify_condition: "该区域有效观测点数提高且渲染检查无明显破洞".to_string(),
            reference_frames: vec![ref_frame_for(&metric.name, "target")],
        });
    }

    if suggestions.is_empty() {
        warnings.push("当前几何统计未检测到显著断开或薄弱边；这不代表绝对尺寸精度或保留视角画质已验证，请在漫游视角人工复核".to_string());
    }

    suggestions.sort_by_key(|s| s.priority);
    let disconnected_count = suggestions
        .iter()
        .filter(|s| s.category == ReshootCategory::DisconnectedRegion)
        .count();
    let weak_link_count = suggestions
        .iter()
        .filter(|s| s.category == ReshootCategory::WeakLink)
        .count();
    let local_gap_count = suggestions
        .iter()
        .filter(|s| s.category == ReshootCategory::LocalGap)
        .count();

    ReshootGuidanceReport {
        run_id: run_id.to_string(),
        engine: engine.to_string(),
        covisibility: cov,
        disconnected_count,
        weak_link_count,
        local_gap_count,
        suggestions,
        warnings,
        note: "补拍请新建会话并导入，基于新几何版本复测，保留旧模型与冻结训练输入不变".to_string(),
    }
}

/// Loads a completed geometry run and computes its ranked reshoot guidance report.
pub fn load_reshoot_guidance_report(
    project_dir: &Path,
    run_id: &str,
) -> Result<ReshootGuidanceReport, String> {
    let run = get_recon_run(project_dir, run_id)?;
    if run.status != "completed" {
        return Err(format!("几何版本 {} 尚未完成（状态: {}）", run.id, run.status));
    }
    let run_root = PathBuf::from(&run.output_dir);
    let dataset_dir = resolve_dataset_dir_for_run(&run)?;
    let (sparse_dir, is_bin) = resolve_sparse_model_files(&dataset_dir)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;
    let manifest: Option<InputManifest> = std::fs::read_to_string(run_root.join("input-manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let registration = if run.engine == "colmap" {
        load_registration_report(project_dir, run_id).ok()
    } else {
        None
    };
    let diagnostics = analyze_geometry_diagnostics(
        run_id,
        &model,
        &dataset_dir.join("images"),
        manifest.as_ref(),
    );
    Ok(build_reshoot_guidance_report(
        run_id,
        &run.engine,
        &model,
        &dataset_dir.join("images"),
        manifest.as_ref(),
        registration.as_ref(),
        &diagnostics,
    ))
}

fn load_metric_snapshot(project_dir: &Path, run_id: &str) -> Result<RunMetricSnapshot, String> {
    let run = get_recon_run(project_dir, run_id)?;
    if run.status != "completed" {
        return Err(format!("几何版本 {} 尚未完成（状态: {}）", run.id, run.status));
    }
    let run_root = PathBuf::from(&run.output_dir);
    let dataset_dir = resolve_dataset_dir_for_run(&run)?;
    let (sparse_dir, is_bin) = resolve_sparse_model_files(&dataset_dir)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;
    let manifest: Option<InputManifest> = std::fs::read_to_string(run_root.join("input-manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let mut batch_by_name = HashMap::new();
    if let Some(m) = &manifest {
        for img in &m.images {
            batch_by_name.insert(img.dataset_file_name.clone(), img.batch_id.clone());
        }
    }
    let (cov, _) = analyze_covisibility(&model, &batch_by_name);
    let q: Option<GeometryQualityReport> = run
        .quality_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok());
    let total = q
        .as_ref()
        .map(|r| r.total_input_images)
        .unwrap_or(run.image_count);
    let reg = model.images.len();
    let rate = if total > 0 { reg as f64 / total as f64 } else { 0.0 };
    let prior_summary = load_prior_plan(&run_root).map(|p| p.summary());

    Ok(RunMetricSnapshot {
        run_id: run.id,
        engine: run.engine,
        total_input_images: total,
        registered_images: reg,
        registration_rate: rate,
        point_count: model.points3d.len(),
        mean_reproj_error: q.as_ref().and_then(|r| r.mean_reproj_error),
        component_count: cov.component_count,
        largest_component_ratio: cov.largest_component_ratio,
        elapsed_secs: q.as_ref().map(|r| r.elapsed_secs),
        prior_summary,
    })
}

/// CAP-P3-12: Side-by-side factual comparison of two completed geometry runs.
pub fn compare_geometry_runs(
    project_dir: &Path,
    baseline_run_id: &str,
    candidate_run_id: &str,
) -> Result<GeometryRunComparison, String> {
    let base = load_metric_snapshot(project_dir, baseline_run_id)?;
    let cand = load_metric_snapshot(project_dir, candidate_run_id)?;

    let delta_reg = cand.registered_images as i64 - base.registered_images as i64;
    let delta_rate = cand.registration_rate - base.registration_rate;
    let delta_pts = cand.point_count as i64 - base.point_count as i64;
    let delta_reproj = match (base.mean_reproj_error, cand.mean_reproj_error) {
        (Some(b), Some(c)) => Some(c - b),
        _ => None,
    };
    let delta_comp = cand.component_count as i64 - base.component_count as i64;

    let (verdict, summary) = if delta_reg > 0 && delta_comp <= 0 {
        (
            "improved",
            format!(
                "注册数 +{delta_reg}（{:.1}% → {:.1}%），连通分量变化 {delta_comp:+}，点云 {delta_pts:+}",
                base.registration_rate * 100.0,
                cand.registration_rate * 100.0
            ),
        )
    } else if delta_reg < 0 || delta_comp > 0 {
        (
            "regressed",
            format!(
                "注册数 {delta_reg:+}（{:.1}% → {:.1}%），连通分量变化 {delta_comp:+}，点云 {delta_pts:+}",
                base.registration_rate * 100.0,
                cand.registration_rate * 100.0
            ),
        )
    } else if delta_reg == 0 && delta_comp == 0 {
        if let Some(dr) = delta_reproj {
            if dr < -0.05 {
                ("improved", format!("注册数与连通性持平，平均重投影误差下降 {:.3} px", -dr))
            } else if dr > 0.05 {
                ("regressed", format!("注册数与连通性持平，平均重投影误差上升 {:.3} px", dr))
            } else {
                ("no_improvement", "几何注册率、连通性与重投影误差无明显变化".to_string())
            }
        } else {
            ("no_improvement", "几何注册率与连通性无明显变化".to_string())
        }
    } else {
        ("inconclusive", "指标变化方向不一致，需结合保留视角人工复核".to_string())
    };

    Ok(GeometryRunComparison {
        baseline: base,
        candidate: cand,
        delta_registered: delta_reg,
        delta_registration_rate: delta_rate,
        delta_points: delta_pts,
        delta_mean_reproj_error: delta_reproj,
        delta_components: delta_comp,
        verdict: verdict.to_string(),
        summary,
        disclaimer: "仅反映当前输入数据的几何统计对比，不含独立保留视角 PSNR/SSIM/LPIPS 或绝对控制点尺度误差；注册或点数更多不能单独证明最终画质或尺寸精度提升".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        ColmapCamera, ColmapCameraModel, ColmapImage, ColmapModelFormat,
        ColmapObservationDiagnostics, ColmapPoint3D, ValidObservation,
    };

    fn empty_diag() -> ColmapObservationDiagnostics {
        ColmapObservationDiagnostics {
            camera_count: 1,
            image_count: 0,
            point3d_count: 0,
            total_feature_count: 0,
            unmatched_feature_count: 0,
            matched_feature_count: 0,
            total_track_entries: 0,
            valid_bidirectional_count: 0,
            reliable_covisibility_available: true,
            missing_camera_refs: Vec::new(),
            missing_point3d_refs: Vec::new(),
            missing_image_refs_in_tracks: Vec::new(),
            out_of_bounds_point2d_refs: Vec::new(),
            bidirectional_mismatches: Vec::new(),
            unsupported_camera_models: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn covisibility_detects_disconnected_clusters_and_ranks_priority_order() {
        let images = vec![
            ColmapImage {
                image_id: 1,
                qvec: [1.0, 0.0, 0.0, 0.0],
                tvec: [0.0, 0.0, 0.0],
                camera_id: 1,
                name: "batch_001_000001.jpg".into(),
                points2d: Vec::new(),
            },
            ColmapImage {
                image_id: 2,
                qvec: [1.0, 0.0, 0.0, 0.0],
                tvec: [1.0, 0.0, 0.0],
                camera_id: 1,
                name: "batch_001_000002.jpg".into(),
                points2d: Vec::new(),
            },
            ColmapImage {
                image_id: 3,
                qvec: [1.0, 0.0, 0.0, 0.0],
                tvec: [10.0, 0.0, 0.0],
                camera_id: 1,
                name: "batch_002_000001.jpg".into(),
                points2d: Vec::new(),
            },
        ];
        // Images 1 & 2 share 30 points (strong link); image 3 shares only 4 points with 2 (weak cross-batch link).
        let mut obs = Vec::new();
        let mut pts = Vec::new();
        for pid in 1..=30u64 {
            pts.push(ColmapPoint3D {
                point3d_id: pid,
                xyz: [0.0, 0.0, 2.0],
                rgb: [128, 128, 128],
                error: 0.5,
                track: Vec::new(),
            });
            obs.push(ValidObservation { image_id: 1, point2d_idx: 0, point3d_id: pid });
            obs.push(ValidObservation { image_id: 2, point2d_idx: 0, point3d_id: pid });
        }
        for pid in 31..=34u64 {
            pts.push(ColmapPoint3D {
                point3d_id: pid,
                xyz: [5.0, 0.0, 2.0],
                rgb: [128, 128, 128],
                error: 0.5,
                track: Vec::new(),
            });
            obs.push(ValidObservation { image_id: 2, point2d_idx: 0, point3d_id: pid });
            obs.push(ValidObservation { image_id: 3, point2d_idx: 0, point3d_id: pid });
        }

        let model = ColmapObservationModel {
            format: ColmapModelFormat::Text,
            cameras: vec![ColmapCamera {
                camera_id: 1,
                model: ColmapCameraModel::Pinhole,
                width: 640,
                height: 480,
                params: vec![500.0, 500.0, 320.0, 240.0],
            }],
            images,
            points3d: pts,
            valid_observations: obs,
            diagnostics: empty_diag(),
        };

        let mut batch_map = HashMap::new();
        batch_map.insert("batch_001_000001.jpg".to_string(), "batch_001".to_string());
        batch_map.insert("batch_001_000002.jpg".to_string(), "batch_001".to_string());
        batch_map.insert("batch_002_000001.jpg".to_string(), "batch_002".to_string());

        let (cov, weak) = analyze_covisibility(&model, &batch_map);
        assert_eq!(cov.component_count, 2);
        assert_eq!(cov.largest_component_size, 2);
        assert_eq!(cov.cross_batch_edges_count, 1);
        assert_eq!(weak.len(), 1);

        let diag = analyze_geometry_diagnostics("geo_001", &model, Path::new("."), None);
        let report = build_reshoot_guidance_report("geo_001", "colmap", &model, Path::new("."), None, None, &diag);
        assert!(report.disconnected_count >= 1);
        assert!(report.weak_link_count >= 1);
        assert_eq!(report.suggestions[0].category, ReshootCategory::DisconnectedRegion);
    }
}
