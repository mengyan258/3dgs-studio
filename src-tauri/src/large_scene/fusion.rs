use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::colmap_observations::{parse_colmap_model_dir, ColmapFormatPreference};
use super::partition::{Bounds3D, CoreBounds};
use super::queue_store::{LsConfirmedBlockSpec, LsPersistedPlan};
use crate::scene_export::ExportInput;

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct SeamReport {
    pub blocks: [String; 2],
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub shared_training_views: usize,
    pub baseline_training_anchors: usize,
    pub missing_training_anchors: usize,
    pub repaired_training_anchors: usize,
    pub validation_anchors: usize,
    pub baseline_validation_anchors: usize,
    pub fused_validation_anchors: usize,
}

pub(super) struct FusionSelection {
    pub seams: Vec<SeamReport>,
    pub additions: BTreeSet<(String, usize)>,
    pub outside_validation_anchors: usize,
    pub outside_covered: usize,
}

pub(super) fn core(block: &LsConfirmedBlockSpec) -> CoreBounds {
    CoreBounds {
        bounds: Bounds3D {
            min: block.core_min,
            max: block.core_max,
        },
        closed_max: block.core_closed_max,
    }
}

pub(super) fn world(block: &LsConfirmedBlockSpec, local: [f32; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| f64::from(local[axis]) + block.local_origin[axis])
}

#[derive(Clone)]
struct Anchor {
    xyz: [f64; 3],
    train: bool,
    eval: bool,
    covered: bool,
    candidate: Option<(f64, String, usize)>,
}

struct Seam {
    report: SeamReport,
    bounds: Bounds3D,
    common: HashSet<u32>,
}

fn seams(blocks: &[LsConfirmedBlockSpec]) -> Vec<Seam> {
    let mut seams = Vec::new();
    for (index, a) in blocks.iter().enumerate() {
        for b in &blocks[index + 1..] {
            let face = (0..3).any(|axis| {
                a.core_max[axis] == b.core_min[axis] || b.core_max[axis] == a.core_min[axis]
            });
            let overlap = (0..3).all(|axis| {
                a.core_min[axis] <= b.core_max[axis] && b.core_min[axis] <= a.core_max[axis]
            });
            if !face || !overlap {
                continue;
            }
            let min = std::array::from_fn(|i| a.expanded_min[i].max(b.expanded_min[i]));
            let max = std::array::from_fn(|i| a.expanded_max[i].min(b.expanded_max[i]));
            let a_views: HashSet<_> = a.retained_image_ids.iter().copied().collect();
            let common: HashSet<_> = b
                .retained_image_ids
                .iter()
                .copied()
                .filter(|id| a_views.contains(id))
                .collect();
            seams.push(Seam {
                report: SeamReport {
                    blocks: [a.block_id.clone(), b.block_id.clone()],
                    bounds_min: min,
                    bounds_max: max,
                    shared_training_views: common.len(),
                    ..Default::default()
                },
                bounds: Bounds3D { min, max },
                common,
            });
        }
    }
    seams
}

fn neighbors([x, y, z]: [i64; 3]) -> impl Iterator<Item = [i64; 3]> {
    (-1..=1).flat_map(move |dx| {
        (-1..=1).flat_map(move |dy| {
            (-1..=1).map(move |dz| {
                [
                    x.saturating_add(dx),
                    y.saturating_add(dy),
                    z.saturating_add(dz),
                ]
            })
        })
    })
}

pub(super) fn select(
    plan: &LsPersistedPlan,
    frozen: &Path,
    inputs: &[ExportInput],
    check: &impl Fn() -> Result<(), String>,
) -> Result<FusionSelection, String> {
    let model = parse_colmap_model_dir(
        &frozen.join("sparse").join("0"),
        ColmapFormatPreference::Binary,
    )?;
    let mut seams = seams(&plan.blocks);
    let eval_ids: HashSet<_> = plan.eval_image_ids.iter().copied().collect();
    let mut observations = BTreeMap::<u64, HashSet<u32>>::new();
    for observation in &model.valid_observations {
        observations
            .entry(observation.point3d_id)
            .or_default()
            .insert(observation.image_id);
    }
    let extent = (0..3)
        .map(|i| {
            let min = plan
                .blocks
                .iter()
                .map(|b| b.core_min[i])
                .fold(f64::INFINITY, f64::min);
            let max = plan
                .blocks
                .iter()
                .map(|b| b.core_max[i])
                .fold(f64::NEG_INFINITY, f64::max);
            max - min
        })
        .fold(0.0, f64::max);
    let radius = (extent * 0.0005).max(1e-8);
    let cell = |p: [f64; 3]| p.map(|v| (v / radius).floor() as i64);
    let mut grid = HashMap::<[i64; 3], Vec<usize>>::new();
    let mut anchors = Vec::<(Option<usize>, Anchor)>::new();
    for point in &model.points3d {
        let Some(views) = observations.get(&point.point3d_id) else {
            continue;
        };
        let seam = seams
            .iter()
            .position(|s| s.bounds.contains_closed(point.xyz));
        let train = seam.is_some_and(|i| seams[i].common.intersection(views).count() >= 2);
        let eval = !views.is_disjoint(&eval_ids);
        if train || eval {
            grid.entry(cell(point.xyz)).or_default().push(anchors.len());
            anchors.push((
                seam,
                Anchor {
                    xyz: point.xyz,
                    train,
                    eval,
                    covered: false,
                    candidate: None,
                },
            ));
        }
    }
    for (input, block) in inputs.iter().zip(&plan.blocks) {
        let mut index = 0;
        input.ply.rows(|row| {
            if index % 4096 == 0 {
                check()?;
            }
            let position = world(
                block,
                [
                    row[input.ply.core[0]],
                    row[input.ply.core[1]],
                    row[input.ply.core[2]],
                ],
            );
            let kept = core(block).contains(position);
            if row[input.ply.core[10]] >= -2.197_224_6 {
                for key in neighbors(cell(position)) {
                    for &anchor_id in grid.get(&key).into_iter().flatten() {
                        let (seam, anchor) = &mut anchors[anchor_id];
                        let distance = (0..3)
                            .map(|i| (position[i] - anchor.xyz[i]).powi(2))
                            .sum::<f64>();
                        if distance > radius * radius {
                            continue;
                        }
                        if kept {
                            anchor.covered = true;
                        } else if anchor.train
                            && seam.is_some_and(|i| {
                                seams[i].report.blocks.contains(&block.block_id)
                                    && seams[i].bounds.contains_closed(position)
                            })
                            && anchor.candidate.as_ref().is_none_or(|old| {
                                (distance, &block.block_id, index) < (old.0, &old.1, old.2)
                            })
                        {
                            anchor.candidate = Some((distance, block.block_id.clone(), index));
                        }
                    }
                }
            }
            index += 1;
            Ok(())
        })?;
    }
    let mut additions = BTreeSet::new();
    let mut outside_validation_anchors = 0;
    let mut outside_covered = 0;
    for (seam, anchor) in &anchors {
        if let Some(i) = *seam {
            let report = &mut seams[i].report;
            if anchor.train {
                if anchor.covered {
                    report.baseline_training_anchors += 1;
                } else {
                    report.missing_training_anchors += 1;
                    if let Some((_, block, row)) = &anchor.candidate {
                        additions.insert((block.clone(), *row));
                        report.repaired_training_anchors += 1;
                    }
                }
            }
            if anchor.eval {
                report.validation_anchors += 1;
                report.baseline_validation_anchors += usize::from(anchor.covered);
                report.fused_validation_anchors += usize::from(anchor.covered);
            }
        } else if anchor.eval {
            outside_validation_anchors += 1;
            outside_covered += usize::from(anchor.covered);
        }
    }
    if !additions.is_empty() {
        let mut repaired_eval = BTreeSet::new();
        for (input, block) in inputs.iter().zip(&plan.blocks) {
            let chosen: BTreeSet<_> = additions
                .range((block.block_id.clone(), 0)..=(block.block_id.clone(), usize::MAX))
                .map(|(_, row)| *row)
                .collect();
            if chosen.is_empty() {
                continue;
            }
            let mut index = 0;
            input.ply.rows(|row| {
                if index % 4096 == 0 {
                    check()?;
                }
                if chosen.contains(&index) {
                    let position = world(
                        block,
                        [
                            row[input.ply.core[0]],
                            row[input.ply.core[1]],
                            row[input.ply.core[2]],
                        ],
                    );
                    for key in neighbors(cell(position)) {
                        for &id in grid.get(&key).into_iter().flatten() {
                            let (seam, anchor) = &anchors[id];
                            if seam.is_some()
                                && anchor.eval
                                && !anchor.covered
                                && (0..3)
                                    .map(|i| (position[i] - anchor.xyz[i]).powi(2))
                                    .sum::<f64>()
                                    <= radius * radius
                            {
                                repaired_eval.insert(id);
                            }
                        }
                    }
                }
                index += 1;
                Ok(())
            })?;
        }
        for id in repaired_eval {
            if let Some(i) = anchors[id].0 {
                seams[i].report.fused_validation_anchors += 1;
            }
        }
    }
    Ok(FusionSelection {
        seams: seams.into_iter().map(|s| s.report).collect(),
        additions,
        outside_validation_anchors,
        outside_covered,
    })
}
