//! LS-P0-04: Load-balanced recursive binary partitioning, unique core ownership,
//! overlap expansion, candidate training-image selection, and canonical plan hashing.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::canonical_hash::CanonicalHasher;
use super::colmap_observations::{ColmapCamera, ColmapImage, ColmapObservationModel};
use super::dataset_split::{GlobalDatasetSplit, TrainingObservationView};
use super::geometry_frame::{camera_center_world, project_world_point, quat_to_rot_matrix};

pub const LS_PLAN_SCHEMA_VERSION: u32 = 1;
pub const LS_PARTITION_ALGORITHM_VERSION: &str = "ls-p0-partition-v1";

/// Axis-aligned 3D bounding box in double precision (`f64`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds3D {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Bounds3D {
    pub fn contains_closed(&self, p: [f64; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.min[a] && p[a] <= self.max[a])
    }

    pub fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }
}

/// Core region bounds with half-open internal split boundaries and closed outer faces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoreBounds {
    pub bounds: Bounds3D,
    /// `true` on axes whose `max` face is an outer scene boundary (closed `<= max`),
    /// `false` on axes bounded by an internal split plane (half-open `< max`).
    pub closed_max: [bool; 3],
}

impl CoreBounds {
    pub fn contains(&self, p: [f64; 3]) -> bool {
        (0..3).all(|a| {
            p[a] >= self.bounds.min[a]
                && if self.closed_max[a] {
                    p[a] <= self.bounds.max[a]
                } else {
                    p[a] < self.bounds.max[a]
                }
        })
    }
}

/// Optional forced split specification (e.g., F2 verification fixture).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForcedSplit {
    pub axis: usize,
    pub coord: f64,
    /// Optional explicit overlap extension distance into adjacent region.
    pub overlap_distance: Option<f64>,
}

/// Configuration for generating a candidate block partition plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionConfig {
    pub target_blocks: usize,
    /// Overlap extension ratio relative to adjacent block extent (`0.05..=0.20`).
    pub overlap_ratio: f64,
    pub forced_root_bounds: Option<Bounds3D>,
    pub forced_split: Option<ForcedSplit>,
    pub min_train_views_per_block: usize,
    pub min_covisible_views_per_edge: usize,
    pub max_splats_per_block: u32,
    pub max_resolution: u32,
    pub sh_degree: u32,
}

impl Default for PartitionConfig {
    fn default() -> Self {
        Self {
            target_blocks: 2,
            overlap_ratio: 0.10,
            forced_root_bounds: None,
            forced_split: None,
            min_train_views_per_block: 12,
            min_covisible_views_per_edge: 3,
            max_splats_per_block: 1_200_000,
            max_resolution: 1280,
            sh_degree: 2,
        }
    }
}

/// Per-training-image selection decision and diagnostic reason for a block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateImageDecision {
    pub image_id: u32,
    pub name: String,
    pub selected: bool,
    pub core_obs_count: usize,
    pub expanded_obs_count: usize,
    pub frustum_intersects: bool,
    pub reason: String,
}

/// Budget entry matching `数据与恢复.md`: unknown memory stays `None` (never zero).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockBudgetEstimate {
    pub max_splats: u32,
    pub max_resolution: u32,
    pub sh_degree: u32,
    pub estimated_peak_bytes: Option<u64>,
    pub measured_peak_bytes: Option<u64>,
    pub confidence: String,
    pub relative_load_score: u64,
}

/// One leaf training block inside a candidate plan.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanBlock {
    pub block_id: String,
    pub parent_id: Option<String>,
    pub neighbor_ids: Vec<String>,
    pub core_bounds: CoreBounds,
    pub expanded_bounds: Bounds3D,
    pub local_origin: [f64; 3],
    pub core_point_ids: Vec<u64>,
    pub expanded_point_ids: Vec<u64>,
    pub train_image_ids: Vec<u32>,
    pub candidate_decisions: Vec<CandidateImageDecision>,
    pub budget: BlockBudgetEstimate,
    pub split_reason: String,
}

/// Shared covisibility metrics across an adjacent pair of leaf blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockAdjacency {
    pub block_a: String,
    pub block_b: String,
    pub shared_point_count: usize,
    pub shared_train_image_ids: Vec<u32>,
    pub covisible_warning: Option<String>,
}

/// Candidate large-scene partition plan.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePartitionPlan {
    pub schema_version: u32,
    pub algorithm_version: String,
    pub input_hash: String,
    pub plan_hash: String,
    pub calibration_fingerprint: Option<String>,
    pub auto_confirm_allowed: bool,
    pub blocks: Vec<PlanBlock>,
    pub adjacencies: Vec<BlockAdjacency>,
    pub warnings: Vec<String>,
}

struct WeightedPoint {
    id: u64,
    xyz: [f64; 3],
    weight: f64,
}

#[derive(Clone)]
struct SplitNode {
    block_id: String,
    parent_id: Option<String>,
    core_bounds: CoreBounds,
    expanded_bounds: Bounds3D,
    split_reason: String,
}

fn compute_point_weights(
    model: &ColmapObservationModel,
    train_view: &TrainingObservationView,
) -> Vec<WeightedPoint> {
    let mut errors: Vec<f64> = model
        .points3d
        .iter()
        .filter(|p| p.error.is_finite() && p.error >= 0.0)
        .map(|p| p.error)
        .collect();
    errors.sort_by(f64::total_cmp);
    let err_p95 = if errors.is_empty() {
        f64::INFINITY
    } else {
        let idx = ((errors.len() - 1) as f64 * 0.95).ceil() as usize;
        errors[idx.min(errors.len() - 1)].max(2.0)
    };

    model
        .points3d
        .iter()
        .map(|pt| {
            let obs = train_view.point_train_obs_count.get(&pt.point3d_id).copied().unwrap_or(0);
            let mut w = (obs as f64).max(0.25);
            if pt.error > err_p95 {
                w *= 0.25;
            }
            WeightedPoint {
                id: pt.point3d_id,
                xyz: pt.xyz,
                weight: w,
            }
        })
        .collect()
}

fn compute_root_bounds(
    points: &[WeightedPoint],
    images: &[&ColmapImage],
    forced: Option<Bounds3D>,
) -> Result<Bounds3D, String> {
    if let Some(b) = forced {
        for a in 0..3 {
            if !b.min[a].is_finite() || !b.max[a].is_finite() || b.min[a] > b.max[a] {
                return Err(format!("强制场景边界无效: axis {a} [{}, {}]", b.min[a], b.max[a]));
            }
        }
        return Ok(b);
    }

    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut any = false;

    for pt in points {
        any = true;
        for a in 0..3 {
            min[a] = min[a].min(pt.xyz[a]);
            max[a] = max[a].max(pt.xyz[a]);
        }
    }
    for img in images {
        let c = camera_center_world(img.qvec, img.tvec)?;
        any = true;
        for a in 0..3 {
            min[a] = min[a].min(c[a]);
            max[a] = max[a].max(c[a]);
        }
    }
    if !any {
        return Err("没有可用于估算场景边界的三维点或相机位姿".to_string());
    }
    // Expand degenerate zero-span axes slightly so outer closed bounds remain valid.
    for a in 0..3 {
        if (max[a] - min[a]).abs() < 1e-9 {
            min[a] -= 0.5;
            max[a] += 0.5;
        }
    }
    Ok(Bounds3D { min, max })
}

fn choose_split_plane(
    node: &SplitNode,
    points: &[WeightedPoint],
    point_train_images: &HashMap<u64, BTreeSet<u32>>,
    forced: Option<ForcedSplit>,
) -> Result<(usize, f64, String), String> {
    if let Some(f) = forced {
        if f.axis >= 3 {
            return Err(format!("非法切分轴: {}", f.axis));
        }
        if !f.coord.is_finite()
            || f.coord <= node.core_bounds.bounds.min[f.axis]
            || f.coord >= node.core_bounds.bounds.max[f.axis]
        {
            return Err(format!(
                "强制切面坐标 {} 必须在父块范围 ({}, {}) 内",
                f.coord,
                node.core_bounds.bounds.min[f.axis],
                node.core_bounds.bounds.max[f.axis]
            ));
        }
        return Ok((f.axis, f.coord, format!("按指定切面 axis={} coord={:.4} 划分", f.axis, f.coord)));
    }

    // Prefer horizontal ground axes (X=0, Y=1) first; fall back to Z=2 only if horizontal span is negligible.
    let spans = [
        node.core_bounds.bounds.max[0] - node.core_bounds.bounds.min[0],
        node.core_bounds.bounds.max[1] - node.core_bounds.bounds.min[1],
        node.core_bounds.bounds.max[2] - node.core_bounds.bounds.min[2],
    ];
    let axis = if spans[0] >= spans[1] && spans[0] > 1e-6 {
        0
    } else if spans[1] > 1e-6 {
        1
    } else {
        2
    };

    let mut local_pts: Vec<&WeightedPoint> = points
        .iter()
        .filter(|p| node.core_bounds.contains(p.xyz))
        .collect();
    if local_pts.is_empty() {
        let mid = 0.5 * (node.core_bounds.bounds.min[axis] + node.core_bounds.bounds.max[axis]);
        return Ok((axis, mid, format!("区域内无点，按轴 {axis} 几何中点 {mid:.4} 二分")));
    }

    local_pts.sort_by(|a, b| a.xyz[axis].total_cmp(&b.xyz[axis]).then_with(|| a.id.cmp(&b.id)));
    let total_w: f64 = local_pts.iter().map(|p| p.weight).sum();
    let band_half = (spans[axis] * 0.05).max(1e-6);

    // Evaluate quantile candidates between 30% and 70% of cumulative weight.
    let quantiles = [0.35, 0.45, 0.50, 0.55, 0.65];
    let mut best: Option<(f64, u64, f64)> = None;

    for &q in &quantiles {
        let target_w = total_w * q;
        let mut acc = 0.0;
        let mut coord = 0.5 * (node.core_bounds.bounds.min[axis] + node.core_bounds.bounds.max[axis]);
        for p in &local_pts {
            acc += p.weight;
            if acc >= target_w {
                coord = p.xyz[axis];
                break;
            }
        }
        let min_bound = node.core_bounds.bounds.min[axis] + spans[axis] * 0.1;
        let max_bound = node.core_bounds.bounds.max[axis] - spans[axis] * 0.1;
        coord = coord.clamp(min_bound, max_bound);

        let mut left_w = 0.0;
        let mut right_w = 0.0;
        let mut cut_density = 0.0;
        let mut left_imgs = BTreeSet::new();
        let mut right_imgs = BTreeSet::new();

        for p in &local_pts {
            if p.xyz[axis] < coord {
                left_w += p.weight;
                if let Some(imgs) = point_train_images.get(&p.id) {
                    left_imgs.extend(imgs.iter().copied());
                }
            } else {
                right_w += p.weight;
                if let Some(imgs) = point_train_images.get(&p.id) {
                    right_imgs.extend(imgs.iter().copied());
                }
            }
            if (p.xyz[axis] - coord).abs() <= band_half {
                cut_density += p.weight;
            }
        }

        let shared_views = left_imgs.intersection(&right_imgs).count() as f64;
        let max_side = left_w.max(right_w) / total_w.max(1e-9);
        let cut_penalty = cut_density / total_w.max(1e-9);
        let covis_bonus = (shared_views.min(12.0)) * 0.02;
        let score = max_side + 0.35 * cut_penalty - covis_bonus;
        let key = coord.to_bits();

        let replace = match best {
            None => true,
            Some((best_score, best_bits, _)) => {
                score < best_score - 1e-12
                    || ((score - best_score).abs() <= 1e-12 && key < best_bits)
            }
        };
        if replace {
            best = Some((score, key, coord));
        }
    }

    let coord = best.map(|(_, _, c)| c).unwrap_or_else(|| {
        0.5 * (node.core_bounds.bounds.min[axis] + node.core_bounds.bounds.max[axis])
    });
    Ok((
        axis,
        coord,
        format!("按加权负载与共视评分沿轴 {axis} 于 {coord:.4} 二分"),
    ))
}

fn image_frustum_intersects_bounds(
    cam: &ColmapCamera,
    img: &ColmapImage,
    bounds: &Bounds3D,
) -> bool {
    let Ok(center) = camera_center_world(img.qvec, img.tvec) else {
        return false;
    };
    if bounds.contains_closed(center) {
        return true;
    }

    // Check if any AABB corner or center projects inside the image in front of the camera.
    for xi in 0..=1 {
        for yi in 0..=1 {
            for zi in 0..=1 {
                let corner = [
                    if xi == 0 { bounds.min[0] } else { bounds.max[0] },
                    if yi == 0 { bounds.min[1] } else { bounds.max[1] },
                    if zi == 0 { bounds.min[2] } else { bounds.max[2] },
                ];
                if let Ok(proj) = project_world_point(cam, img.qvec, img.tvec, corner) {
                    if proj.in_image_bounds {
                        return true;
                    }
                }
            }
        }
    }
    if let Ok(proj) = project_world_point(cam, img.qvec, img.tvec, bounds.center()) {
        if proj.in_image_bounds {
            return true;
        }
    }

    // Also test if camera forward ray enters the AABB (slab method) when close/looking at block.
    let Ok(r) = quat_to_rot_matrix(img.qvec) else {
        return false;
    };
    let dir = r[2];
    let mut tmin = 0.0f64;
    let mut tmax = f64::INFINITY;
    for a in 0..3 {
        if dir[a].abs() < 1e-12 {
            if center[a] < bounds.min[a] || center[a] > bounds.max[a] {
                return false;
            }
        } else {
            let inv = 1.0 / dir[a];
            let mut t1 = (bounds.min[a] - center[a]) * inv;
            let mut t2 = (bounds.max[a] - center[a]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    tmax >= 0.0
}

fn blocks_adjacent(a: &CoreBounds, b: &CoreBounds) -> bool {
    const EPS: f64 = 1e-9;
    let mut touching_axes = 0usize;
    for axis in 0..3 {
        let touch = (a.bounds.max[axis] - b.bounds.min[axis]).abs() <= EPS
            || (b.bounds.max[axis] - a.bounds.min[axis]).abs() <= EPS;
        let overlap = a.bounds.min[axis] <= b.bounds.max[axis] + EPS
            && b.bounds.min[axis] <= a.bounds.max[axis] + EPS;
        if !overlap {
            return false;
        }
        if touch {
            touching_axes += 1;
        }
    }
    touching_axes >= 1
}

/// Generate a deterministic two-block (or target-count) candidate plan using ONLY training views.
pub fn build_candidate_partition_plan(
    model: &ColmapObservationModel,
    split: &GlobalDatasetSplit,
    config: &PartitionConfig,
    calibration_fingerprint: Option<&str>,
) -> Result<CandidatePartitionPlan, String> {
    if config.target_blocks == 0 {
        return Err("target_blocks 必须大于 0".to_string());
    }
    if !config.overlap_ratio.is_finite() || !(0.0..=0.5).contains(&config.overlap_ratio) {
        return Err(format!("overlap_ratio 非法: {}", config.overlap_ratio));
    }

    let train_view = TrainingObservationView::from_model(model, &split.train_image_ids);
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        model.cameras.iter().map(|c| (c.camera_id, c)).collect();
    let train_images: Vec<&ColmapImage> = model
        .images
        .iter()
        .filter(|i| train_view.train_image_ids.contains(&i.image_id))
        .collect();

    let mut point_train_images: HashMap<u64, BTreeSet<u32>> = HashMap::new();
    for &obs in &train_view.valid_observations {
        point_train_images
            .entry(obs.point3d_id)
            .or_default()
            .insert(obs.image_id);
    }

    let weighted_points = compute_point_weights(model, &train_view);
    let root_bounds = compute_root_bounds(&weighted_points, &train_images, config.forced_root_bounds)?;

    let mut leaves = vec![SplitNode {
        block_id: "root".to_string(),
        parent_id: None,
        core_bounds: CoreBounds {
            bounds: root_bounds,
            closed_max: [true, true, true],
        },
        expanded_bounds: root_bounds,
        split_reason: "初始根节点".to_string(),
    }];

    let mut warnings = model.diagnostics.warnings.clone();
    let mut is_first_split = true;

    while leaves.len() < config.target_blocks {
        // Pick the leaf with largest training point weight to split next (deterministic tie-break by block_id).
        let (split_idx, _) = leaves
            .iter()
            .enumerate()
            .map(|(idx, node)| {
                let load: f64 = weighted_points
                    .iter()
                    .filter(|p| node.core_bounds.contains(p.xyz))
                    .map(|p| p.weight)
                    .sum();
                (idx, load)
            })
            .max_by(|(ia, la), (ib, lb)| {
                la.total_cmp(lb).then_with(|| leaves[*ib].block_id.cmp(&leaves[*ia].block_id))
            })
            .unwrap();

        let parent = leaves.remove(split_idx);
        let forced_here = if is_first_split { config.forced_split } else { None };
        is_first_split = false;

        let (axis, coord, reason) =
            choose_split_plane(&parent, &weighted_points, &point_train_images, forced_here)?;

        let left_extent = coord - parent.core_bounds.bounds.min[axis];
        let right_extent = parent.core_bounds.bounds.max[axis] - coord;
        let overlap_left = forced_here
            .and_then(|f| f.overlap_distance)
            .unwrap_or_else(|| right_extent * config.overlap_ratio);
        let overlap_right = forced_here
            .and_then(|f| f.overlap_distance)
            .unwrap_or_else(|| left_extent * config.overlap_ratio);

        if overlap_left >= right_extent * 0.5 || overlap_right >= left_extent * 0.5 {
            warnings.push(format!(
                "块 {} 在轴 {axis} 的重叠带接近或超过核心区一半，已停止继续二分，建议合块或调整重叠比例",
                parent.block_id
            ));
            leaves.insert(split_idx, parent);
            break;
        }

        let mut left_core = parent.core_bounds;
        left_core.bounds.max[axis] = coord;
        left_core.closed_max[axis] = false;

        let mut right_core = parent.core_bounds;
        right_core.bounds.min[axis] = coord;

        // A descendant still needs the overlap across its ancestor's split faces.
        let mut left_exp = parent.expanded_bounds;
        left_exp.max[axis] = (coord + overlap_left).min(root_bounds.max[axis]);

        let mut right_exp = parent.expanded_bounds;
        right_exp.min[axis] = (coord - overlap_right).max(root_bounds.min[axis]);

        let (left_id, right_id) = if parent.block_id == "root" {
            ("0".to_string(), "1".to_string())
        } else {
            (format!("{}0", parent.block_id), format!("{}1", parent.block_id))
        };

        leaves.push(SplitNode {
            block_id: left_id,
            parent_id: Some(parent.block_id.clone()),
            core_bounds: left_core,
            expanded_bounds: left_exp,
            split_reason: format!("{reason}（低坐标侧）"),
        });
        leaves.push(SplitNode {
            block_id: right_id,
            parent_id: Some(parent.block_id),
            core_bounds: right_core,
            expanded_bounds: right_exp,
            split_reason: format!("{reason}（高坐标侧）"),
        });
    }

    leaves.sort_by(|a, b| a.block_id.cmp(&b.block_id));

    // Map training image -> valid observed 3D points.
    let mut img_observed_points: HashMap<u32, Vec<u64>> = HashMap::new();
    for &obs in &train_view.valid_observations {
        img_observed_points
            .entry(obs.image_id)
            .or_default()
            .push(obs.point3d_id);
    }
    let point_xyz_by_id: HashMap<u64, [f64; 3]> = model
        .points3d
        .iter()
        .map(|p| (p.point3d_id, p.xyz))
        .collect();

    // Compute neighbor graph & adjacencies.
    let mut neighbor_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for leaf in &leaves {
        neighbor_map.insert(leaf.block_id.clone(), Vec::new());
    }
    let mut adjacencies = Vec::new();
    for i in 0..leaves.len() {
        for j in (i + 1)..leaves.len() {
            let a = &leaves[i];
            let b = &leaves[j];
            if blocks_adjacent(&a.core_bounds, &b.core_bounds) {
                neighbor_map.get_mut(&a.block_id).unwrap().push(b.block_id.clone());
                neighbor_map.get_mut(&b.block_id).unwrap().push(a.block_id.clone());

                let mut shared_pts = 0usize;
                let mut imgs_a = BTreeSet::new();
                let mut imgs_b = BTreeSet::new();
                for pt in &model.points3d {
                    let in_a_exp = a.expanded_bounds.contains_closed(pt.xyz);
                    let in_b_exp = b.expanded_bounds.contains_closed(pt.xyz);
                    if in_a_exp && in_b_exp {
                        if let Some(timgs) = point_train_images.get(&pt.point3d_id) {
                            if !timgs.is_empty() {
                                shared_pts += 1;
                                if a.core_bounds.contains(pt.xyz) {
                                    imgs_a.extend(timgs.iter().copied());
                                }
                                if b.core_bounds.contains(pt.xyz) {
                                    imgs_b.extend(timgs.iter().copied());
                                }
                                if !a.core_bounds.contains(pt.xyz) && !b.core_bounds.contains(pt.xyz) {
                                    imgs_a.extend(timgs.iter().copied());
                                    imgs_b.extend(timgs.iter().copied());
                                }
                            }
                        }
                    }
                }
                // Count training views that observe points in both A's and B's expanded regions.
                let shared_train_image_ids: Vec<u32> = imgs_a.intersection(&imgs_b).copied().collect();
                let covisible_warning = if shared_train_image_ids.len() < config.min_covisible_views_per_edge {
                    let msg = format!(
                        "相邻块 {} 与 {} 共视训练视角仅 {} 个（建议至少 {} 个）",
                        a.block_id,
                        b.block_id,
                        shared_train_image_ids.len(),
                        config.min_covisible_views_per_edge
                    );
                    warnings.push(msg.clone());
                    Some(msg)
                } else {
                    None
                };

                adjacencies.push(BlockAdjacency {
                    block_a: a.block_id.clone(),
                    block_b: b.block_id.clone(),
                    shared_point_count: shared_pts,
                    shared_train_image_ids,
                    covisible_warning,
                });
            }
        }
    }

    let mut blocks = Vec::with_capacity(leaves.len());
    let mut empty_block_views = false;

    for leaf in leaves {
        let mut core_point_ids = Vec::new();
        let mut expanded_point_ids = Vec::new();
        for pt in &model.points3d {
            if leaf.core_bounds.contains(pt.xyz) {
                core_point_ids.push(pt.point3d_id);
            }
            if leaf.expanded_bounds.contains_closed(pt.xyz) {
                expanded_point_ids.push(pt.point3d_id);
            }
        }

        let mut train_image_ids = Vec::new();
        let mut candidate_decisions = Vec::with_capacity(train_images.len());
        for img in &train_images {
            let mut core_obs = 0usize;
            let mut exp_obs = 0usize;
            if let Some(pts) = img_observed_points.get(&img.image_id) {
                for pid in pts {
                    if let Some(&xyz) = point_xyz_by_id.get(pid) {
                        if leaf.core_bounds.contains(xyz) {
                            core_obs += 1;
                        }
                        if leaf.expanded_bounds.contains_closed(xyz) {
                            exp_obs += 1;
                        }
                    }
                }
            }
            let frustum_intersects = cam_by_id
                .get(&img.camera_id)
                .is_some_and(|cam| image_frustum_intersects_bounds(cam, img, &leaf.expanded_bounds));

            let selected = exp_obs > 0 || frustum_intersects;
            let reason = if exp_obs > 0 {
                format!("命中核心区观测 {core_obs} 条、扩展区观测 {exp_obs} 条")
            } else if frustum_intersects {
                "视锥与扩展区相交（无直接三维观测，保留作候选）".to_string()
            } else {
                "扩展区内无有效观测且视锥不相交，已排除".to_string()
            };

            if selected {
                train_image_ids.push(img.image_id);
            }
            candidate_decisions.push(CandidateImageDecision {
                image_id: img.image_id,
                name: img.name.clone(),
                selected,
                core_obs_count: core_obs,
                expanded_obs_count: exp_obs,
                frustum_intersects,
                reason,
            });
        }

        if train_image_ids.len() < config.min_train_views_per_block {
            warnings.push(format!(
                "块 {} 有效训练视角仅 {} 个（建议至少 {} 个）",
                leaf.block_id,
                train_image_ids.len(),
                config.min_train_views_per_block
            ));
        }
        if train_image_ids.is_empty() {
            empty_block_views = true;
        }

        let neighbor_ids = neighbor_map.remove(&leaf.block_id).unwrap_or_default();
        let local_origin = leaf.core_bounds.bounds.center();
        let relative_load_score = (expanded_point_ids.len() as u64) * 100 + (train_image_ids.len() as u64);

        blocks.push(PlanBlock {
            block_id: leaf.block_id,
            parent_id: leaf.parent_id,
            neighbor_ids,
            core_bounds: leaf.core_bounds,
            expanded_bounds: leaf.expanded_bounds,
            local_origin,
            core_point_ids,
            expanded_point_ids,
            train_image_ids,
            candidate_decisions,
            budget: BlockBudgetEstimate {
                max_splats: config.max_splats_per_block,
                max_resolution: config.max_resolution,
                sh_degree: config.sh_degree,
                estimated_peak_bytes: None,
                measured_peak_bytes: None,
                confidence: if calibration_fingerprint.is_some() {
                    "calibrated".to_string()
                } else {
                    "uncalibrated".to_string()
                },
                relative_load_score,
            },
            split_reason: leaf.split_reason,
        });
    }

    let zero_covis_edge = adjacencies.iter().any(|a| a.shared_train_image_ids.is_empty());
    let auto_confirm_allowed =
        model.diagnostics.reliable_covisibility_available && !empty_block_views && !zero_covis_edge;

    let plan_hash = compute_plan_hash(
        &split.input_hash,
        calibration_fingerprint,
        config,
        auto_confirm_allowed,
        &blocks,
    )?;

    Ok(CandidatePartitionPlan {
        schema_version: LS_PLAN_SCHEMA_VERSION,
        algorithm_version: LS_PARTITION_ALGORITHM_VERSION.to_string(),
        input_hash: split.input_hash.clone(),
        plan_hash,
        calibration_fingerprint: calibration_fingerprint.map(str::to_string),
        auto_confirm_allowed,
        blocks,
        adjacencies,
        warnings,
    })
}

pub fn compute_plan_hash(
    input_hash: &str,
    calibration_fingerprint: Option<&str>,
    config: &PartitionConfig,
    auto_confirm_allowed: bool,
    blocks: &[PlanBlock],
) -> Result<String, String> {
    let mut h = CanonicalHasher::new();
    h.write_u32(LS_PLAN_SCHEMA_VERSION);
    h.write_str(LS_PARTITION_ALGORITHM_VERSION);
    h.write_str(input_hash);
    h.write_opt_str(calibration_fingerprint);
    h.write_u64(config.target_blocks as u64);
    h.write_f64(config.overlap_ratio)?;
    h.write_u32(config.max_splats_per_block);
    h.write_u32(config.max_resolution);
    h.write_u32(config.sh_degree);
    h.write_bool(auto_confirm_allowed);

    h.write_u64(blocks.len() as u64);
    for b in blocks {
        h.write_str(&b.block_id);
        h.write_opt_str(b.parent_id.as_deref());
        h.write_u64(b.neighbor_ids.len() as u64);
        for n in &b.neighbor_ids {
            h.write_str(n);
        }
        h.write_f64_slice(&b.core_bounds.bounds.min)?;
        h.write_f64_slice(&b.core_bounds.bounds.max)?;
        for &c in &b.core_bounds.closed_max {
            h.write_bool(c);
        }
        h.write_f64_slice(&b.expanded_bounds.min)?;
        h.write_f64_slice(&b.expanded_bounds.max)?;
        h.write_f64_slice(&b.local_origin)?;
        h.write_opt_u64(b.budget.estimated_peak_bytes);
        h.write_opt_u64(b.budget.measured_peak_bytes);
        h.write_u64(b.train_image_ids.len() as u64);
        for &id in &b.train_image_ids {
            h.write_u32(id);
        }
        h.write_u64(b.candidate_decisions.len() as u64);
        for d in &b.candidate_decisions {
            h.write_u32(d.image_id);
            h.write_bool(d.selected);
            h.write_str(&d.reason);
        }
    }

    Ok(h.finish_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        parse_colmap_model_dir, ColmapFormatPreference,
    };
    use crate::large_scene::dataset_split::{
        build_global_dataset_split, SplitImageMeta, SplitStrategy,
    };
    use crate::large_scene::geometry_frame::SpatialFrame;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("3dgs_ls_p0_04_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn setup_f1_split(dir: &std::path::Path, no_tracks: bool) -> (ColmapObservationModel, GlobalDatasetSplit) {
        std::fs::write(dir.join("cameras.txt"), "7 PINHOLE 640 480 400 400 320 240\n").unwrap();
        if no_tracks {
            std::fs::write(
                dir.join("images.txt"),
                concat!(
                    "11 1 0 0 0 0.5 0 0 7 left.png\n270 240 -1\n",
                    "42 1 0 0 0 -0.5 0 0 7 right.png\n170 240 -1\n",
                    "87 1 0 0 0 0 0 0 7 center.png\n220 240 -1\n",
                ),
            )
            .unwrap();
            std::fs::write(
                dir.join("points3D.txt"),
                "101 -1 0 4 255 0 0 0\n305 0 0 4 0 255 0 0\n9001 1 0 4 0 0 255 0\n",
            )
            .unwrap();
        } else {
            std::fs::write(
                dir.join("images.txt"),
                concat!(
                    "11 1 0 0 0 0.5 0 0 7 left.png\n",
                    "270 240 101 10 10 -1 370 240 305 470 240 9001\n",
                    "42 1 0 0 0 -0.5 0 0 7 right.png\n",
                    "170 240 101 270 240 305 370 240 9001\n",
                    "87 1 0 0 0 0 0 0 7 center.png\n",
                    "220 240 101 320 240 305 420 240 9001\n",
                ),
            )
            .unwrap();
            std::fs::write(
                dir.join("points3D.txt"),
                concat!(
                    "101 -1 0 4 255 0 0 0 11 0 42 0 87 0\n",
                    "305 0 0 4 0 255 0 0 11 2 42 1 87 1\n",
                    "9001 1 0 4 0 0 255 0 11 3 42 2 87 2\n",
                ),
            )
            .unwrap();
        }

        let model = parse_colmap_model_dir(dir, ColmapFormatPreference::Text).unwrap();
        let metas = vec![
            SplitImageMeta {
                image_id: 11,
                name: "left.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(0),
                timestamp_secs: None,
                image_sha256: "h11".into(),
                mask_sha256: None,
            },
            SplitImageMeta {
                image_id: 42,
                name: "right.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(1),
                timestamp_secs: None,
                image_sha256: "h42".into(),
                mask_sha256: None,
            },
            SplitImageMeta {
                image_id: 87,
                name: "center.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(2),
                timestamp_secs: None,
                image_sha256: "h87".into(),
                mask_sha256: None,
            },
        ];
        let split = build_global_dataset_split(
            "geom_f2",
            None,
            &model,
            &metas,
            &SpatialFrame::default(),
            SplitStrategy::Explicit {
                train_image_ids: vec![11, 42],
                eval_image_ids: vec![87],
            },
        )
        .unwrap();
        (model, split)
    }

    #[test]
    fn ls_p0_04_f2_forced_split_unique_core_and_outer_edges() {
        let dir = temp_dir("f2_forced");
        let (model, split) = setup_f1_split(&dir, false);

        let cfg = PartitionConfig {
            forced_root_bounds: Some(Bounds3D {
                min: [-2.0, -1.0, 0.0],
                max: [2.0, 1.0, 6.0],
            }),
            forced_split: Some(ForcedSplit {
                axis: 0,
                coord: 0.0,
                overlap_distance: Some(0.2),
            }),
            ..PartitionConfig::default()
        };

        let plan = build_candidate_partition_plan(&model, &split, &cfg, None).unwrap();
        assert_eq!(plan.blocks.len(), 2);
        let a = &plan.blocks[0];
        let b = &plan.blocks[1];
        assert_eq!(a.block_id, "0");
        assert_eq!(b.block_id, "1");

        // Core ownership: A has 101, B has 305 and 9001.
        assert_eq!(a.core_point_ids, vec![101]);
        assert_eq!(b.core_point_ids, vec![305, 9001]);

        // Point 305 (x=0) is inside BOTH expanded regions, while core owner is ONLY B.
        assert!(a.expanded_point_ids.contains(&305));
        assert!(b.expanded_point_ids.contains(&305));

        // Outer edges x=-2 and x=2 are closed and uniquely owned.
        assert!(a.core_bounds.contains([-2.0, 0.0, 4.0]));
        assert!(!b.core_bounds.contains([-2.0, 0.0, 4.0]));
        assert!(!a.core_bounds.contains([2.0, 0.0, 4.0]));
        assert!(b.core_bounds.contains([2.0, 0.0, 4.0]));

        // Both training images 11 and 42 are candidates; eval image 87 never enters any train list.
        assert_eq!(a.train_image_ids, vec![11, 42]);
        assert_eq!(b.train_image_ids, vec![11, 42]);
        assert!(!a.train_image_ids.contains(&87));
        assert!(!b.train_image_ids.contains(&87));

        // Uncalibrated VRAM fields stay None (not 0).
        assert_eq!(a.budget.estimated_peak_bytes, None);
        assert_eq!(a.budget.measured_peak_bytes, None);

        // F1 sample has fewer than 12 views/block and fewer than 3 covisible views/edge -> warnings emitted.
        assert!(!plan.warnings.is_empty());
        assert_eq!(plan.adjacencies.len(), 1);
        assert!(plan.adjacencies[0].covisible_warning.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ls_p0_04_f2_free_split_repeatability_and_no_observation_gate() {
        let dir = temp_dir("f2_free");
        let (model, split) = setup_f1_split(&dir, false);
        let cfg = PartitionConfig::default();

        let p1 = build_candidate_partition_plan(&model, &split, &cfg, None).unwrap();
        let p2 = build_candidate_partition_plan(&model, &split, &cfg, None).unwrap();

        assert_eq!(p1.plan_hash, p2.plan_hash);
        assert_eq!(p1.blocks, p2.blocks);
        assert_eq!(p1.adjacencies, p2.adjacencies);

        // Without reliable observations, auto_confirm_allowed must be false.
        let dir_empty = temp_dir("f2_no_obs");
        let (model_empty, split_empty) = setup_f1_split(&dir_empty, true);
        let p_empty = build_candidate_partition_plan(&model_empty, &split_empty, &cfg, None).unwrap();
        assert!(!p_empty.auto_confirm_allowed);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_empty);
    }
}
