//! LS-P0-03: Global deterministic train/eval image splitting, near-duplicate frame
//! grouping, training-only observation filtering, and canonical input fingerprinting.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::canonical_hash::CanonicalHasher;
use super::colmap_observations::{ColmapObservationModel, ValidObservation};
use super::geometry_frame::{camera_center_world, camera_forward_world, ScaleSource, SpatialFrame};

/// Metadata for one registered image used during global splitting and input hashing.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitImageMeta {
    pub image_id: u32,
    pub name: String,
    pub batch_id: String,
    pub frame_index: Option<i64>,
    pub timestamp_secs: Option<f64>,
    /// Content hash of the frozen image file (or normalized placeholder in synthetic tests).
    pub image_sha256: String,
    /// Optional content hash of the matching mask file.
    pub mask_sha256: Option<String>,
}

/// Strategy for assigning registered images to global training and evaluation sets.
#[derive(Debug, Clone, PartialEq)]
pub enum SplitStrategy {
    /// Explicit disjoint lists (e.g., F2 fixture or user-locked evaluation set).
    Explicit {
        train_image_ids: Vec<u32>,
        eval_image_ids: Vec<u32>,
    },
    /// Deterministic stratified sampling over near-duplicate frame groups.
    Stratified {
        eval_fraction: f64,
        seed: u64,
        near_dup_distance: f64,
        near_dup_angle_deg: f64,
    },
}

/// A cluster of adjacent/near-duplicate frames that must stay together in train or eval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameGroup {
    pub group_id: u32,
    pub batch_id: String,
    pub image_ids: Vec<u32>,
}

/// Canonical global train/eval manifest and input fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalDatasetSplit {
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub seed: u64,
    pub spatial_frame: SpatialFrame,
    pub groups: Vec<FrameGroup>,
    pub train_image_ids: Vec<u32>,
    pub eval_image_ids: Vec<u32>,
    pub input_hash: String,
}

/// Filtered view of COLMAP observations containing ONLY training-set images.
///
/// Evaluation images are excluded from point weights, coverage, and block scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingObservationView {
    pub train_image_ids: BTreeSet<u32>,
    pub valid_observations: Vec<ValidObservation>,
    pub point_train_obs_count: BTreeMap<u64, usize>,
}

impl TrainingObservationView {
    pub fn from_model(model: &ColmapObservationModel, train_image_ids: &[u32]) -> Self {
        let train_set: BTreeSet<u32> = train_image_ids.iter().copied().collect();
        let mut valid_observations = Vec::new();
        let mut point_train_obs_count: BTreeMap<u64, usize> = BTreeMap::new();

        for &obs in &model.valid_observations {
            if train_set.contains(&obs.image_id) {
                valid_observations.push(obs);
                *point_train_obs_count.entry(obs.point3d_id).or_insert(0) += 1;
            }
        }

        Self {
            train_image_ids: train_set,
            valid_observations,
            point_train_obs_count,
        }
    }
}

struct ImagePoseRecord<'a> {
    meta: &'a SplitImageMeta,
    center: [f64; 3],
    forward: [f64; 3],
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    dot3(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

fn group_frames(
    records: &[ImagePoseRecord<'_>],
    near_dup_distance: f64,
    near_dup_angle_deg: f64,
) -> Vec<FrameGroup> {
    if records.is_empty() {
        return Vec::new();
    }

    let mut groups: Vec<FrameGroup> = Vec::new();
    let mut cur_ids = vec![records[0].meta.image_id];
    let mut cur_batch = records[0].meta.batch_id.clone();
    let mut prev = &records[0];

    for rec in &records[1..] {
        let same_batch = rec.meta.batch_id == cur_batch;
        let close_pose = dist3(prev.center, rec.center) <= near_dup_distance
            && angle_deg(prev.forward, rec.forward) <= near_dup_angle_deg;
        let consecutive_frame = match (prev.meta.frame_index, rec.meta.frame_index) {
            (Some(a), Some(b)) => (b - a).abs() <= 1,
            _ => true,
        };

        if same_batch && close_pose && consecutive_frame {
            cur_ids.push(rec.meta.image_id);
        } else {
            cur_ids.sort_unstable();
            let group_id = cur_ids[0];
            groups.push(FrameGroup {
                group_id,
                batch_id: cur_batch,
                image_ids: std::mem::take(&mut cur_ids),
            });
            cur_batch = rec.meta.batch_id.clone();
            cur_ids = vec![rec.meta.image_id];
        }
        prev = rec;
    }

    cur_ids.sort_unstable();
    let group_id = cur_ids[0];
    groups.push(FrameGroup {
        group_id,
        batch_id: cur_batch,
        image_ids: cur_ids,
    });
    groups
}

/// Deterministic 64-bit mixing function so group scoring does not depend on platform PRNGs.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Build global train/eval manifest and canonical input SHA-256 fingerprint.
pub fn build_global_dataset_split(
    geometry_run_id: &str,
    mask_set_id: Option<&str>,
    model: &ColmapObservationModel,
    image_metas: &[SplitImageMeta],
    spatial_frame: &SpatialFrame,
    strategy: SplitStrategy,
) -> Result<GlobalDatasetSplit, String> {
    if geometry_run_id.trim().is_empty() {
        return Err("geometry_run_id 不能为空".to_string());
    }

    let meta_by_id: HashMap<u32, &SplitImageMeta> = image_metas
        .iter()
        .map(|m| (m.image_id, m))
        .collect();
    if meta_by_id.len() != image_metas.len() {
        return Err("素材元数据中存在重复的 image_id".to_string());
    }

    let mut records = Vec::with_capacity(model.images.len());
    for img in &model.images {
        let meta = meta_by_id.get(&img.image_id).copied().ok_or_else(|| {
            format!("已注册图像 {} ({}) 缺少对应的素材元数据", img.image_id, img.name)
        })?;
        if meta.name != img.name {
            return Err(format!(
                "图像 {} 名称不一致: 模型为 {}，素材为 {}",
                img.image_id, img.name, meta.name
            ));
        }
        let center = camera_center_world(img.qvec, img.tvec)?;
        let forward = camera_forward_world(img.qvec)?;
        records.push(ImagePoseRecord {
            meta,
            center,
            forward,
        });
    }

    // Canonical trajectory ordering independent of caller slice permutation.
    records.sort_by(|a, b| {
        a.meta
            .batch_id
            .cmp(&b.meta.batch_id)
            .then_with(|| a.meta.frame_index.unwrap_or(i64::MAX).cmp(&b.meta.frame_index.unwrap_or(i64::MAX)))
            .then_with(|| a.meta.name.cmp(&b.meta.name))
            .then_with(|| a.meta.image_id.cmp(&b.meta.image_id))
    });

    let valid_ids: HashSet<u32> = model.images.iter().map(|i| i.image_id).collect();
    let (seed, groups, mut train_image_ids, mut eval_image_ids) = match strategy {
        SplitStrategy::Explicit {
            train_image_ids,
            eval_image_ids,
        } => {
            let train_set: BTreeSet<u32> = train_image_ids.iter().copied().collect();
            let eval_set: BTreeSet<u32> = eval_image_ids.iter().copied().collect();
            for &id in train_set.iter().chain(eval_set.iter()) {
                if !valid_ids.contains(&id) {
                    return Err(format!("显式划分引用了不存在的图像 ID: {id}"));
                }
            }
            if let Some(dup) = train_set.intersection(&eval_set).next() {
                return Err(format!("训练与验证集合必须互斥，图像 {dup} 同时出现在两个集合中"));
            }
            let groups = group_frames(&records, 0.0, 0.0);
            (
                0u64,
                groups,
                train_set.into_iter().collect::<Vec<_>>(),
                eval_set.into_iter().collect::<Vec<_>>(),
            )
        }
        SplitStrategy::Stratified {
            eval_fraction,
            seed,
            near_dup_distance,
            near_dup_angle_deg,
        } => {
            if !eval_fraction.is_finite() || !(0.0..1.0).contains(&eval_fraction) {
                return Err(format!("非法验证集比例 eval_fraction: {eval_fraction}"));
            }
            let groups = group_frames(&records, near_dup_distance.max(0.0), near_dup_angle_deg.max(0.0));
            let total_imgs = records.len();
            let target_eval = if eval_fraction > 0.0 && groups.len() > 1 {
                ((total_imgs as f64) * eval_fraction).round().max(1.0) as usize
            } else {
                0
            };

            // Stratify across trajectory order by dividing groups into `target_eval` strata
            // and picking one group per stratum deterministically via seed + group_id.
            let mut eval_group_indices = BTreeSet::new();
            if target_eval > 0 && groups.len() > 1 {
                let num_strata = target_eval.min(groups.len() - 1);
                let mut eval_img_count = 0usize;
                for s in 0..num_strata {
                    let start = s * groups.len() / num_strata;
                    let end = ((s + 1) * groups.len() / num_strata).max(start + 1);
                    let mut best_idx = None;
                    let mut best_score = u64::MAX;
                    for (idx, g) in groups.iter().enumerate().take(end).skip(start) {
                        if eval_group_indices.contains(&idx) {
                            continue;
                        }
                        // Ensure at least one group stays in training.
                        if eval_group_indices.len() + 1 >= groups.len() {
                            continue;
                        }
                        let score = splitmix64(seed ^ (g.group_id as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                        if score < best_score {
                            best_score = score;
                            best_idx = Some(idx);
                        }
                    }
                    if let Some(chosen) = best_idx {
                        if eval_img_count + groups[chosen].image_ids.len() < total_imgs {
                            eval_group_indices.insert(chosen);
                            eval_img_count += groups[chosen].image_ids.len();
                        }
                    }
                }
            }

            let mut train = Vec::new();
            let mut eval = Vec::new();
            for (idx, g) in groups.iter().enumerate() {
                if eval_group_indices.contains(&idx) {
                    eval.extend_from_slice(&g.image_ids);
                } else {
                    train.extend_from_slice(&g.image_ids);
                }
            }
            (seed, groups, train, eval)
        }
    };

    train_image_ids.sort_unstable();
    train_image_ids.dedup();
    eval_image_ids.sort_unstable();
    eval_image_ids.dedup();

    if train_image_ids.is_empty() {
        return Err("全局训练集不能为空".to_string());
    }

    let input_hash = compute_input_hash(
        geometry_run_id,
        mask_set_id,
        seed,
        spatial_frame,
        model,
        image_metas,
        &train_image_ids,
        &eval_image_ids,
    )?;

    Ok(GlobalDatasetSplit {
        geometry_run_id: geometry_run_id.to_string(),
        mask_set_id: mask_set_id.map(str::to_string),
        seed,
        spatial_frame: spatial_frame.clone(),
        groups,
        train_image_ids,
        eval_image_ids,
        input_hash,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_input_hash(
    geometry_run_id: &str,
    mask_set_id: Option<&str>,
    seed: u64,
    spatial_frame: &SpatialFrame,
    model: &ColmapObservationModel,
    image_metas: &[SplitImageMeta],
    train_image_ids: &[u32],
    eval_image_ids: &[u32],
) -> Result<String, String> {
    let mut h = CanonicalHasher::new();
    h.write_str("ls-input-v1");
    h.write_str(geometry_run_id);
    h.write_opt_str(mask_set_id);
    h.write_u64(seed);

    h.write_u8(match spatial_frame.scale_source {
        ScaleSource::SceneUnits => 0,
        ScaleSource::CalibratedMetric => 1,
    });
    h.write_opt_f64(spatial_frame.units_per_meter)?;
    h.write_f64_slice(&spatial_frame.origin)?;
    for row in &spatial_frame.axes {
        h.write_f64_slice(row)?;
    }

    // Sorted image manifest entries (independent of input slice order).
    let mut sorted_metas: Vec<&SplitImageMeta> = image_metas.iter().collect();
    sorted_metas.sort_by_key(|m| m.image_id);
    h.write_u64(sorted_metas.len() as u64);
    for meta in sorted_metas {
        h.write_u32(meta.image_id);
        h.write_str(&meta.name);
        h.write_str(&meta.image_sha256);
        h.write_opt_str(meta.mask_sha256.as_deref());
    }

    // Canonical geometry summary (cameras, poses, points, verified observations).
    h.write_u64(model.cameras.len() as u64);
    for cam in &model.cameras {
        h.write_u32(cam.camera_id);
        h.write_str(cam.model.as_str());
        h.write_u32(cam.width);
        h.write_u32(cam.height);
        h.write_f64_slice(&cam.params)?;
    }
    h.write_u64(model.images.len() as u64);
    for img in &model.images {
        h.write_u32(img.image_id);
        h.write_u32(img.camera_id);
        h.write_f64_slice(&img.qvec)?;
        h.write_f64_slice(&img.tvec)?;
    }
    h.write_u64(model.points3d.len() as u64);
    for pt in &model.points3d {
        h.write_u64(pt.point3d_id);
        h.write_f64_slice(&pt.xyz)?;
    }
    h.write_u64(model.valid_observations.len() as u64);
    for obs in &model.valid_observations {
        h.write_u32(obs.image_id);
        h.write_u32(obs.point2d_idx);
        h.write_u64(obs.point3d_id);
    }

    h.write_u64(train_image_ids.len() as u64);
    for &id in train_image_ids {
        h.write_u32(id);
    }
    h.write_u64(eval_image_ids.len() as u64);
    for &id in eval_image_ids {
        h.write_u32(id);
    }

    Ok(h.finish_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        parse_colmap_model_dir, ColmapFormatPreference,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("3dgs_ls_p0_03_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_f1_model(dir: &std::path::Path) {
        std::fs::write(dir.join("cameras.txt"), "7 PINHOLE 640 480 400 400 320 240\n").unwrap();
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

    #[test]
    fn ls_p0_03_f2_explicit_split_and_eval_exclusion() {
        let dir = temp_dir("f2_explicit");
        write_f1_model(&dir);
        let model = parse_colmap_model_dir(&dir, ColmapFormatPreference::Text).unwrap();

        let metas = vec![
            SplitImageMeta {
                image_id: 11,
                name: "left.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(0),
                timestamp_secs: None,
                image_sha256: "hash_11".into(),
                mask_sha256: None,
            },
            SplitImageMeta {
                image_id: 42,
                name: "right.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(1),
                timestamp_secs: None,
                image_sha256: "hash_42".into(),
                mask_sha256: None,
            },
            SplitImageMeta {
                image_id: 87,
                name: "center.png".into(),
                batch_id: "b1".into(),
                frame_index: Some(2),
                timestamp_secs: None,
                image_sha256: "hash_87".into(),
                mask_sha256: None,
            },
        ];

        let split = build_global_dataset_split(
            "geom_001",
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

        assert_eq!(split.train_image_ids, vec![11, 42]);
        assert_eq!(split.eval_image_ids, vec![87]);

        let view = TrainingObservationView::from_model(&model, &split.train_image_ids);
        assert_eq!(view.valid_observations.len(), 6);
        assert!(view.valid_observations.iter().all(|o| o.image_id != 87));
        assert_eq!(view.point_train_obs_count[&101], 2);
        assert_eq!(view.point_train_obs_count[&305], 2);
        assert_eq!(view.point_train_obs_count[&9001], 2);

        // Permuting metadata order must yield identical input hash & split.
        let mut metas_rev = metas.clone();
        metas_rev.reverse();
        let split_rev = build_global_dataset_split(
            "geom_001",
            None,
            &model,
            &metas_rev,
            &SpatialFrame::default(),
            SplitStrategy::Explicit {
                train_image_ids: vec![42, 11],
                eval_image_ids: vec![87],
            },
        )
        .unwrap();
        assert_eq!(split.input_hash, split_rev.input_hash);
        assert_eq!(split.train_image_ids, split_rev.train_image_ids);

        // Overlapping train/eval must be rejected.
        assert!(build_global_dataset_split(
            "geom_001",
            None,
            &model,
            &metas,
            &SpatialFrame::default(),
            SplitStrategy::Explicit {
                train_image_ids: vec![11, 87],
                eval_image_ids: vec![87],
            },
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ls_p0_03_near_duplicate_grouping_and_permutation_invariance() {
        // Construct 12 images in 4 groups of 3 near-duplicate frames along a street trajectory.
        let dir = temp_dir("groups");
        std::fs::write(dir.join("cameras.txt"), "1 PINHOLE 640 480 400 400 320 240\n").unwrap();
        let mut imgs_txt = String::new();
        let mut metas = Vec::new();
        for g in 0..4u32 {
            for k in 0..3u32 {
                let id = 100 + g * 10 + k;
                let x = (g as f64) * 5.0 + (k as f64) * 0.02; // near duplicates within 0.04
                let name = format!("frame_{id:03}.png");
                imgs_txt.push_str(&format!("{id} 1 0 0 0 {x} 0 0 1 {name}\n\n"));
                metas.push(SplitImageMeta {
                    image_id: id,
                    name,
                    batch_id: "street".into(),
                    frame_index: Some((g * 3 + k) as i64),
                    timestamp_secs: None,
                    image_sha256: format!("sha_{id}"),
                    mask_sha256: None,
                });
            }
        }
        std::fs::write(dir.join("images.txt"), imgs_txt).unwrap();
        std::fs::write(dir.join("points3D.txt"), "").unwrap();

        let model = parse_colmap_model_dir(&dir, ColmapFormatPreference::Text).unwrap();
        let strategy = SplitStrategy::Stratified {
            eval_fraction: 0.25,
            seed: 42,
            near_dup_distance: 0.1,
            near_dup_angle_deg: 5.0,
        };

        let s1 = build_global_dataset_split(
            "geom_street",
            Some("mask_1"),
            &model,
            &metas,
            &SpatialFrame::default(),
            strategy.clone(),
        )
        .unwrap();

        assert_eq!(s1.groups.len(), 4);
        assert!(!s1.eval_image_ids.is_empty());

        // Every group must stay wholly in train OR wholly in eval (never split across sets).
        let train_set: HashSet<u32> = s1.train_image_ids.iter().copied().collect();
        let eval_set: HashSet<u32> = s1.eval_image_ids.iter().copied().collect();
        for group in &s1.groups {
            let in_train = group.image_ids.iter().filter(|id| train_set.contains(id)).count();
            let in_eval = group.image_ids.iter().filter(|id| eval_set.contains(id)).count();
            assert!(
                (in_train == group.image_ids.len() && in_eval == 0)
                    || (in_eval == group.image_ids.len() && in_train == 0),
                "group {} was split across train/eval",
                group.group_id
            );
        }

        // Reordering metadata slice must produce identical split and hash.
        let mut metas_shuffled = metas.clone();
        metas_shuffled.reverse();
        let s2 = build_global_dataset_split(
            "geom_street",
            Some("mask_1"),
            &model,
            &metas_shuffled,
            &SpatialFrame::default(),
            strategy,
        )
        .unwrap();
        assert_eq!(s1.train_image_ids, s2.train_image_ids);
        assert_eq!(s1.eval_image_ids, s2.eval_image_ids);
        assert_eq!(s1.input_hash, s2.input_hash);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
