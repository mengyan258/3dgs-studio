//! Isolated frozen COLMAP subset materializer for LS baseline, coarse model,
//! block trials, and standalone evaluation sets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::colmap_observations::{
    ColmapCamera, ColmapCameraModel, ColmapImage, ColmapObservationModel, ColmapPoint3D,
};
use super::geometry_frame::LocalOriginTransform;

/// Role of a materialized disposable LS dataset directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DatasetRole {
    Baseline,
    CoarseModel,
    BlockTrain { block_id: String },
    StandaloneEval,
}

/// Manifest written inside every disposable materialized LS dataset (`ls-dataset-manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaterializedDatasetManifest {
    pub schema_version: u32,
    pub role: DatasetRole,
    pub input_hash: String,
    pub selected_image_ids: Vec<u32>,
    pub selected_image_names: Vec<String>,
    pub camera_count: usize,
    pub point_count: usize,
    pub local_origin: [f64; 3],
    pub has_masks: bool,
    pub dataset_dir: String,
}

/// Parameters controlling how an isolated COLMAP dataset copy is materialized.
#[derive(Debug, Clone)]
pub struct MaterializeSubsetRequest<'a> {
    pub role: DatasetRole,
    pub input_hash: &'a str,
    pub model: &'a ColmapObservationModel,
    pub selected_image_ids: &'a [u32],
    pub src_images_dir: &'a Path,
    pub src_masks_dir: Option<&'a Path>,
    pub target_dir: &'a Path,
    pub local_origin: Option<LocalOriginTransform>,
    /// Optional cap on seed points via spatial grid stratification (e.g., 200_000 for coarse model).
    pub max_seed_points: Option<usize>,
    /// Optional spatial bounds filter applied before seed subsampling (e.g., block expanded bounds).
    pub point_bounds: Option<([f64; 3], [f64; 3])>,
}

fn colmap_model_id(model: ColmapCameraModel) -> i32 {
    match model {
        ColmapCameraModel::SimplePinhole => 0,
        ColmapCameraModel::Pinhole => 1,
        ColmapCameraModel::SimpleRadial => 2,
        ColmapCameraModel::Radial => 3,
        ColmapCameraModel::OpenCv => 4,
        ColmapCameraModel::OpenCvFisheye => 5,
        ColmapCameraModel::FullOpenCv => 6,
        ColmapCameraModel::Fov => 7,
        ColmapCameraModel::SimpleRadialFisheye => 8,
        ColmapCameraModel::RadialFisheye => 9,
        ColmapCameraModel::ThinPrismFisheye => 10,
        ColmapCameraModel::RadTanThinPrismFisheye => 11,
    }
}

/// Deterministic spatial-grid stratified subsampling so every region retains seed points.
pub fn stratified_subsample_points<'a>(
    points: &[&'a ColmapPoint3D],
    max_points: usize,
) -> Vec<&'a ColmapPoint3D> {
    if max_points == 0 {
        return Vec::new();
    }
    if points.len() <= max_points {
        return points.to_vec();
    }

    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in points {
        for a in 0..3 {
            min[a] = min[a].min(p.xyz[a]);
            max[a] = max[a].max(p.xyz[a]);
        }
    }

    const GRID: usize = 16;
    let mut buckets: BTreeMap<(usize, usize, usize), Vec<&'a ColmapPoint3D>> = BTreeMap::new();
    for &p in points {
        let mut cell = [0usize; 3];
        for a in 0..3 {
            let span = max[a] - min[a];
            cell[a] = if span <= 1e-12 {
                0
            } else {
                (((p.xyz[a] - min[a]) / span) * (GRID as f64 - 1e-9))
                    .floor()
                    .clamp(0.0, (GRID - 1) as f64) as usize
            };
        }
        buckets
            .entry((cell[0], cell[1], cell[2]))
            .or_default()
            .push(p);
    }

    for list in buckets.values_mut() {
        list.sort_by_key(|p| p.point3d_id);
    }

    let mut selected = Vec::with_capacity(max_points);
    let mut cursor = 0usize;
    while selected.len() < max_points {
        let mut added_in_round = false;
        for list in buckets.values() {
            if let Some(&pt) = list.get(cursor) {
                selected.push(pt);
                added_in_round = true;
                if selected.len() >= max_points {
                    break;
                }
            }
        }
        if !added_in_round {
            break;
        }
        cursor += 1;
    }

    selected.sort_by_key(|p| p.point3d_id);
    selected
}

fn find_source_mask_for_image(masks_dir: &Path, image_rel_name: &str) -> Option<PathBuf> {
    let rel_path = Path::new(image_rel_name);
    let stem = rel_path.file_stem()?.to_str()?;
    let parent = rel_path.parent();
    let base_dir = match parent {
        Some(p) if !p.as_os_str().is_empty() => masks_dir.join(p),
        _ => masks_dir.to_path_buf(),
    };
    for ext in ["png", "PNG", "jpg", "JPG", "jpeg", "JPEG"] {
        let cand = base_dir.join(format!("{stem}.{ext}"));
        if cand.is_file() {
            return Some(cand);
        }
        let cand_mask = base_dir.join(format!("{stem}.mask.{ext}"));
        if cand_mask.is_file() {
            return Some(cand_mask);
        }
    }
    None
}

fn materialize_file(src: &Path, dst: &Path, independent_copy: bool) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("创建目录失败 ({}): {e}", parent.display()))?;
    }
    if independent_copy || std::fs::hard_link(src, dst).is_err() {
        std::fs::copy(src, dst).map_err(|e| {
            format!(
                "复制文件失败 ({} -> {}): {e}",
                src.display(),
                dst.display()
            )
        })?;
    }
    Ok(())
}

fn write_cameras_bin(path: &Path, cameras: &[&ColmapCamera]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 cameras.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(cameras.len() as u64).to_le_bytes())
        .map_err(|e| format!("写入 cameras.bin 失败: {e}"))?;
    for c in cameras {
        w.write_all(&c.camera_id.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&colmap_model_id(c.model).to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&(c.width as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(c.height as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        for p in &c.params {
            w.write_all(&p.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 cameras.bin 失败: {e}"))
}

fn write_images_bin(
    path: &Path,
    images: &[&ColmapImage],
    kept_point_ids: &HashSet<u64>,
    origin: Option<&LocalOriginTransform>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 images.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(images.len() as u64).to_le_bytes())
        .map_err(|e| format!("写入 images.bin 失败: {e}"))?;
    for img in images {
        let tvec = match origin {
            Some(xform) => xform.world_to_local_tvec(img.qvec, img.tvec)?,
            None => img.tvec,
        };
        w.write_all(&img.image_id.to_le_bytes()).map_err(|e| e.to_string())?;
        for q in img.qvec {
            w.write_all(&q.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for t in tvec {
            w.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&img.camera_id.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(img.name.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&[0u8]).map_err(|e| e.to_string())?;
        w.write_all(&(img.points2d.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for p2d in &img.points2d {
            w.write_all(&p2d.x.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&p2d.y.to_le_bytes()).map_err(|e| e.to_string())?;
            let id_out = match p2d.point3d_id {
                Some(pid) if kept_point_ids.contains(&pid) => pid,
                _ => u64::MAX,
            };
            w.write_all(&id_out.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 images.bin 失败: {e}"))
}

fn write_points3d_bin(
    path: &Path,
    points: &[&ColmapPoint3D],
    selected_image_ids: &HashSet<u32>,
    origin: Option<&LocalOriginTransform>,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 points3D.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(points.len() as u64).to_le_bytes())
        .map_err(|e| format!("写入 points3D.bin 失败: {e}"))?;
    for pt in points {
        let xyz = match origin {
            Some(xform) => xform.world_to_local_point(pt.xyz),
            None => pt.xyz,
        };
        let filtered_track: Vec<_> = pt
            .track
            .iter()
            .filter(|t| selected_image_ids.contains(&t.image_id))
            .collect();
        w.write_all(&pt.point3d_id.to_le_bytes()).map_err(|e| e.to_string())?;
        for v in xyz {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&pt.rgb).map_err(|e| e.to_string())?;
        w.write_all(&pt.error.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(filtered_track.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for tr in filtered_track {
            w.write_all(&tr.image_id.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&tr.point2d_idx.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 points3D.bin 失败: {e}"))
}

/// Materialize a disposable frozen COLMAP dataset containing ONLY `selected_image_ids`.
pub fn materialize_colmap_subset(
    req: &MaterializeSubsetRequest<'_>,
) -> Result<MaterializedDatasetManifest, String> {
    materialize_subset(req, false)
}

pub fn freeze_colmap_subset(
    req: &MaterializeSubsetRequest<'_>,
) -> Result<MaterializedDatasetManifest, String> {
    materialize_subset(req, true)
}

fn materialize_subset(
    req: &MaterializeSubsetRequest<'_>,
    independent_copy: bool,
) -> Result<MaterializedDatasetManifest, String> {
    if req.selected_image_ids.is_empty() {
        return Err("物化子集时 selected_image_ids 不能为空".to_string());
    }
    if !req.src_images_dir.is_dir() {
        return Err(format!("源图像目录不存在: {}", req.src_images_dir.display()));
    }

    let selected_set: HashSet<u32> = req.selected_image_ids.iter().copied().collect();
    let img_by_id: HashMap<u32, &ColmapImage> =
        req.model.images.iter().map(|i| (i.image_id, i)).collect();
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        req.model.cameras.iter().map(|c| (c.camera_id, c)).collect();

    let mut selected_images: Vec<&ColmapImage> = Vec::with_capacity(selected_set.len());
    let mut needed_cam_ids = HashSet::new();
    for &id in req.selected_image_ids {
        let img = img_by_id
            .get(&id)
            .copied()
            .ok_or_else(|| format!("selected_image_ids 包含未知图像 ID: {id}"))?;
        if !cam_by_id.contains_key(&img.camera_id) {
            return Err(format!("图像 {} 引用了缺失的 camera_id {}", img.image_id, img.camera_id));
        }
        needed_cam_ids.insert(img.camera_id);
        selected_images.push(img);
    }
    selected_images.sort_by_key(|i| i.image_id);
    selected_images.dedup_by_key(|i| i.image_id);

    let mut selected_cameras: Vec<&ColmapCamera> = needed_cam_ids
        .into_iter()
        .filter_map(|cid| cam_by_id.get(&cid).copied())
        .collect();
    selected_cameras.sort_by_key(|c| c.camera_id);

    let candidate_points: Vec<&ColmapPoint3D> = req
        .model
        .points3d
        .iter()
        .filter(|pt| match req.point_bounds {
            Some((bmin, bmax)) => (0..3).all(|a| pt.xyz[a] >= bmin[a] && pt.xyz[a] <= bmax[a]),
            None => true,
        })
        .collect();
    let selected_points = match req.max_seed_points {
        Some(cap) => stratified_subsample_points(&candidate_points, cap),
        None => candidate_points,
    };
    let kept_point_ids: HashSet<u64> = selected_points.iter().map(|p| p.point3d_id).collect();

    if req.target_dir.exists() {
        std::fs::remove_dir_all(req.target_dir)
            .map_err(|e| format!("清理旧试验数据集目录失败: {e}"))?;
    }
    let dst_images = req.target_dir.join("images");
    let dst_sparse = req.target_dir.join("sparse/0");
    std::fs::create_dir_all(&dst_images).map_err(|e| format!("创建图像目录失败: {e}"))?;
    std::fs::create_dir_all(&dst_sparse).map_err(|e| format!("创建 sparse/0 失败: {e}"))?;

    let mut has_masks = false;
    for img in &selected_images {
        let src_img = req.src_images_dir.join(&img.name);
        if !src_img.is_file() {
            return Err(format!("源图像文件缺失: {}", src_img.display()));
        }
        let dst_img = dst_images.join(&img.name);
        materialize_file(&src_img, &dst_img, independent_copy)?;

        if let Some(masks_dir) = req.src_masks_dir {
            if let Some(src_mask) = find_source_mask_for_image(masks_dir, &img.name) {
                let rel = Path::new(&img.name);
                let stem = rel
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| format!("非法图像文件名: {}", img.name))?;
                let mut dst_mask = req.target_dir.join("masks");
                if let Some(parent) = rel.parent() {
                    if !parent.as_os_str().is_empty() {
                        dst_mask = dst_mask.join(parent);
                    }
                }
                dst_mask = dst_mask.join(format!("{stem}.png"));
                materialize_file(&src_mask, &dst_mask, independent_copy)?;
                has_masks = true;
            }
        }
    }

    write_cameras_bin(&dst_sparse.join("cameras.bin"), &selected_cameras)?;
    write_images_bin(
        &dst_sparse.join("images.bin"),
        &selected_images,
        &kept_point_ids,
        req.local_origin.as_ref(),
    )?;
    write_points3d_bin(
        &dst_sparse.join("points3D.bin"),
        &selected_points,
        &selected_set,
        req.local_origin.as_ref(),
    )?;

    let manifest = MaterializedDatasetManifest {
        schema_version: 1,
        role: req.role.clone(),
        input_hash: req.input_hash.to_string(),
        selected_image_ids: selected_images.iter().map(|i| i.image_id).collect(),
        selected_image_names: selected_images.iter().map(|i| i.name.clone()).collect(),
        camera_count: selected_cameras.len(),
        point_count: selected_points.len(),
        local_origin: req
            .local_origin
            .map(|o| o.local_origin)
            .unwrap_or([0.0, 0.0, 0.0]),
        has_masks,
        dataset_dir: req.target_dir.to_string_lossy().to_string(),
    };

    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("序列化 ls-dataset-manifest.json 失败: {e}"))?;
    std::fs::write(req.target_dir.join("ls-dataset-manifest.json"), json)
        .map_err(|e| format!("写入 ls-dataset-manifest.json 失败: {e}"))?;

    Ok(manifest)
}
