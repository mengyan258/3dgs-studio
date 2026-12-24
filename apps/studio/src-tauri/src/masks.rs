use crate::env_detector::sha256_file;
use crate::project_store::{
    get_mask_set, get_recon_run, now_iso, open_project_db, register_mask_set_record, MaskSet,
};
use crate::reconstruction::artifact::{
    resolve_sparse_model_files, sha256_bytes, InputManifest, InputManifestImage,
};
use crate::reconstruction::resolve_dataset_dir_for_run;
use image::{ImageDecoder, GrayImage, ImageBuffer, Luma};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskEntry {
    pub media_id: Option<i64>,
    pub batch_id: Option<String>,
    pub original_file_name: Option<String>,
    pub dataset_file_name: String,
    pub dataset_stem: String,
    pub image_path: String,
    pub mask_path: Option<String>,
    pub width: u32,
    pub height: u32,
    pub mask_width: Option<u32>,
    pub mask_height: Option<u32>,
    pub sha256: Option<String>,
    pub source_tag: String, // "imported" | "sam2" | "white_fill" | "edited" | "missing"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskSetManifest {
    pub schema_version: u32,
    pub mask_set_id: String,
    pub name: String,
    pub source_type: String,
    pub geometry_run_id: Option<String>,
    pub invert_polarity: bool,
    pub entries: Vec<MaskEntry>,
    pub unmatched_source_files: Vec<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskCoverageReport {
    pub mask_set_id: String,
    pub total_images: usize,
    pub covered_images: usize,
    pub missing_stems: Vec<String>,
    pub complete: bool,
}

/// Resolve the dataset directory and image list (with stems + dimensions) for any geometry run (including legacy).
pub fn resolve_geometry_run_dataset_images(
    project_dir: &Path,
    geometry_run_id: &str,
) -> Result<(PathBuf, Vec<InputManifestImage>), String> {
    let run = get_recon_run(project_dir, geometry_run_id)?;
    let run_root = PathBuf::from(&run.output_dir);
    let dataset_dir = resolve_dataset_dir_for_run(&run)?;

    let manifest_path = run_root.join("input-manifest.json");
    if manifest_path.is_file() {
        let raw = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("读取 input-manifest.json 失败: {e}"))?;
        let manifest: InputManifest = serde_json::from_str(&raw)
            .map_err(|e| format!("解析 input-manifest.json 失败: {e}"))?;
        return Ok((dataset_dir, manifest.images));
    }

    // Legacy fallback: scan dataset_dir/images and cross-reference media_items in DB
    let images_dir = dataset_dir.join("images");
    if !images_dir.is_dir() {
        return Err(format!("几何运行图像目录不存在: {}", images_dir.display()));
    }
    let mut db_lookup: HashMap<String, (i64, String, String, Option<i64>, Option<f64>)> =
        HashMap::new();
    if let Ok(conn) = open_project_db(project_dir) {
        if let Ok(mut stmt) = conn.prepare(
            "SELECT id, batch_id, file_name, frame_index, timestamp_secs FROM media_items",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<i64>>(3)?,
                    r.get::<_, Option<f64>>(4)?,
                ))
            }) {
                for row in rows.flatten() {
                    let key = format!("{}_{}", row.1, row.2).to_ascii_lowercase();
                    db_lookup.insert(key, row);
                }
            }
        }
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(&images_dir)
        .map_err(|e| format!("读取数据集图片目录失败: {e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut images = Vec::with_capacity(files.len());
    for (idx, p) in files.into_iter().enumerate() {
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image.jpg")
            .to_string();
        let stem = p
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        let (w, h) = image::image_dimensions(&p).unwrap_or((0, 0));
        let db_hit = db_lookup.get(&fname.to_ascii_lowercase());
        images.push(InputManifestImage {
            media_id: db_hit.map(|d| d.0).unwrap_or((idx + 1) as i64),
            batch_id: db_hit
                .map(|d| d.1.clone())
                .unwrap_or_else(|| "legacy".to_string()),
            original_file_name: db_hit.map(|d| d.2.clone()).unwrap_or_else(|| fname.clone()),
            dataset_file_name: fname,
            dataset_stem: stem,
            source_path: p.to_string_lossy().to_string(),
            frame_index: db_hit.and_then(|d| d.3),
            timestamp_secs: db_hit.and_then(|d| d.4),
            width: w,
            height: h,
            sha256: String::new(),
            sharpness_score: None,
            dhash: None,
        });
    }
    Ok((dataset_dir, images))
}

fn allocate_mask_set_dir(project_dir: &Path, prefix: &str) -> Result<(String, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let mut num: i64 = conn
        .query_row("SELECT COUNT(*) FROM mask_sets", [], |r| r.get(0))
        .unwrap_or(0)
        + 1;
    loop {
        let id = format!("mask_{:03}_{}", num, prefix);
        let exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM mask_sets WHERE id = ?1",
                params![&id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let dir = project_dir.join("masks/sets").join(&id);
        if exists == 0 && !dir.exists() {
            std::fs::create_dir_all(dir.join("masks"))
                .map_err(|e| format!("创建 Mask 集合目录失败: {e}"))?;
            return Ok((id, dir));
        }
        num += 1;
    }
}

/// Normalize an arbitrary input mask image to an 8-bit grayscale PNG (`0` = ignore, `255` = keep),
/// using nearest-neighbor resizing if dimensions differ from the target image.
pub fn normalize_and_write_mask_png(
    src_mask: &Path,
    dest_mask: &Path,
    target_w: u32,
    target_h: u32,
    invert_input: bool,
) -> Result<(), String> {
    let dyn_img = image::open(src_mask)
        .map_err(|e| format!("无法打开 Mask 图片 {}: {e}", src_mask.display()))?;

    let mut gray: GrayImage = if dyn_img.color().has_alpha() {
        // Check if RGB has variation vs pure white/black with alpha
        let rgba = dyn_img.to_rgba8();
        let mut alpha_varies = false;
        let first_a = rgba.pixels().next().map(|p| p[3]).unwrap_or(255);
        for p in rgba.pixels() {
            if p[3] != first_a {
                alpha_varies = true;
                break;
            }
        }
        if alpha_varies {
            ImageBuffer::from_fn(rgba.width(), rgba.height(), |x, y| {
                Luma([rgba.get_pixel(x, y)[3]])
            })
        } else {
            dyn_img.to_luma8()
        }
    } else {
        dyn_img.to_luma8()
    };

    if target_w > 0 && target_h > 0 && (gray.width() != target_w || gray.height() != target_h) {
        // Discrete mask scaling MUST use nearest-neighbor
        gray = image::imageops::resize(
            &gray,
            target_w,
            target_h,
            image::imageops::FilterType::Nearest,
        );
    }

    if invert_input {
        for p in gray.pixels_mut() {
            p[0] = 255 - p[0];
        }
    }

    if let Some(parent) = dest_mask.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建 Mask 目录失败: {e}"))?;
    }
    gray.save_with_format(dest_mask, image::ImageFormat::Png)
        .map_err(|e| format!("保存灰度 Mask PNG 失败: {e}"))?;
    Ok(())
}

fn write_solid_white_mask_png(dest_mask: &Path, w: u32, h: u32) -> Result<(), String> {
    let img: GrayImage = ImageBuffer::from_pixel(w.max(1), h.max(1), Luma([255u8]));
    if let Some(parent) = dest_mask.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建 Mask 目录失败: {e}"))?;
    }
    img.save_with_format(dest_mask, image::ImageFormat::Png)
        .map_err(|e| format!("生成全白 Mask 失败: {e}"))
}

fn save_mask_manifest_and_register(
    project_dir: &Path,
    mask_set_dir: &Path,
    manifest: &MaskSetManifest,
    tool_info_json: Option<String>,
) -> Result<MaskSet, String> {
    let manifest_path = mask_set_dir.join("manifest.json");
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|e| format!("序列化 Mask manifest 失败: {e}"))?;
    std::fs::write(&manifest_path, &json)
        .map_err(|e| format!("写入 Mask manifest.json 失败: {e}"))?;
    let manifest_hash = sha256_bytes(json.as_bytes());
    let covered_count = manifest
        .entries
        .iter()
        .filter(|e| e.mask_path.is_some())
        .count();

    let ms = MaskSet {
        id: manifest.mask_set_id.clone(),
        name: manifest.name.clone(),
        source_type: manifest.source_type.clone(),
        geometry_run_id: manifest.geometry_run_id.clone(),
        invert_polarity: manifest.invert_polarity,
        mask_dir: mask_set_dir.join("masks").to_string_lossy().to_string(),
        manifest_path: manifest_path.to_string_lossy().to_string(),
        manifest_hash,
        covered_count,
        total_count: manifest.entries.len(),
        tool_info_json,
        created_at: manifest.created_at.clone(),
    };
    register_mask_set_record(project_dir, &ms)?;
    Ok(ms)
}

/// Import an external folder of masks and bind them to a geometry run's `input-manifest.json`.
/// Handles cross-batch duplicate original filenames via `datasetStem`, `<batchId>_<origStem>`, or unambiguous `origStem`.
pub fn import_external_mask_folder(
    project_dir: &Path,
    geometry_run_id: &str,
    source_mask_dir: &Path,
    name: Option<&str>,
    invert_input: bool,
) -> Result<MaskSet, String> {
    if !source_mask_dir.is_dir() {
        return Err(format!("Mask 目录不存在: {}", source_mask_dir.display()));
    }
    let (dataset_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let ds_images_dir = dataset_dir.join("images");

    let mut source_files: Vec<PathBuf> = std::fs::read_dir(source_mask_dir)
        .map_err(|e| format!("读取 Mask 目录失败: {e}"))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| matches!(e.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff"))
                    .unwrap_or(false)
        })
        .collect();
    source_files.sort();
    if source_files.is_empty() {
        return Err("所选 Mask 目录中未找到支持的图片文件 (png/jpg/webp/tif)".to_string());
    }

    // Build lookup maps for matching
    let mut by_ds_stem: HashMap<String, PathBuf> = HashMap::new();
    let mut by_orig_stem_counts: HashMap<String, usize> = HashMap::new();
    for img in &images {
        let orig_stem = Path::new(&img.original_file_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        *by_orig_stem_counts.entry(orig_stem).or_insert(0) += 1;
    }

    let mut matched_paths: HashSet<PathBuf> = HashSet::new();
    for f in &source_files {
        let stem = f
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let cleaned_stem = stem.strip_suffix("_mask").unwrap_or(&stem).to_string();
        by_ds_stem.entry(stem).or_insert_with(|| f.clone());
        by_ds_stem.entry(cleaned_stem).or_insert_with(|| f.clone());
    }

    let (mask_set_id, mask_set_dir) = allocate_mask_set_dir(project_dir, "import")?;
    let masks_out_dir = mask_set_dir.join("masks");
    let mut entries = Vec::with_capacity(images.len());

    for img in &images {
        let ds_stem_lc = img.dataset_stem.to_ascii_lowercase();
        let batch_orig_stem_lc = format!(
            "{}_{}",
            img.batch_id,
            Path::new(&img.original_file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
        )
        .to_ascii_lowercase();
        let orig_stem_lc = Path::new(&img.original_file_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let src_hit = by_ds_stem
            .get(&ds_stem_lc)
            .or_else(|| by_ds_stem.get(&batch_orig_stem_lc))
            .or_else(|| {
                // Only match by original filename stem if it is unique across all batches
                if by_orig_stem_counts.get(&orig_stem_lc).copied().unwrap_or(0) == 1 {
                    by_ds_stem.get(&orig_stem_lc)
                } else {
                    None
                }
            })
            .cloned();

        let ds_img_path = ds_images_dir.join(&img.dataset_file_name);
        let (target_w, target_h) = if img.width > 0 && img.height > 0 {
            (img.width, img.height)
        } else {
            image::image_dimensions(&ds_img_path).unwrap_or((0, 0))
        };

        if let Some(src_mask) = src_hit {
            matched_paths.insert(src_mask.clone());
            let dest_mask = masks_out_dir.join(format!("{}.png", img.dataset_stem));
            normalize_and_write_mask_png(&src_mask, &dest_mask, target_w, target_h, invert_input)?;
            let sha = sha256_file(&dest_mask).ok();
            let (mw, mh) = image::image_dimensions(&dest_mask).unwrap_or((target_w, target_h));
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: Some(dest_mask.to_string_lossy().to_string()),
                width: target_w,
                height: target_h,
                mask_width: Some(mw),
                mask_height: Some(mh),
                sha256: sha,
                source_tag: "imported".to_string(),
            });
        } else {
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: None,
                width: target_w,
                height: target_h,
                mask_width: None,
                mask_height: None,
                sha256: None,
                source_tag: "missing".to_string(),
            });
        }
    }

    let unmatched: Vec<String> = source_files
        .into_iter()
        .filter(|p| !matched_paths.contains(p))
        .map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string())
        .collect();

    let manifest = MaskSetManifest {
        schema_version: 1,
        mask_set_id: mask_set_id.clone(),
        name: name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("外部导入 Mask ({})", mask_set_id)),
        source_type: "imported".to_string(),
        geometry_run_id: Some(geometry_run_id.to_string()),
        invert_polarity: false, // already baked during import normalization if requested
        entries,
        unmatched_source_files: unmatched,
        created_at: now_iso(),
    };

    save_mask_manifest_and_register(project_dir, &mask_set_dir, &manifest, None)
}

pub fn load_mask_set_manifest(project_dir: &Path, mask_set_id: &str) -> Result<MaskSetManifest, String> {
    let ms = get_mask_set(project_dir, mask_set_id)?;
    let raw = std::fs::read_to_string(&ms.manifest_path)
        .map_err(|e| format!("读取 Mask manifest 失败: {e}"))?;
    serde_json::from_str::<MaskSetManifest>(&raw)
        .map_err(|e| format!("解析 Mask manifest 失败: {e}"))
}

pub fn check_mask_set_coverage(
    project_dir: &Path,
    mask_set_id: &str,
    geometry_run_id: &str,
) -> Result<MaskCoverageReport, String> {
    let (_ds_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let manifest = load_mask_set_manifest(project_dir, mask_set_id)?;
    let mut mask_map: HashMap<String, PathBuf> = HashMap::new();
    for e in &manifest.entries {
        if let Some(ref mp) = e.mask_path {
            let p = PathBuf::from(mp);
            if p.is_file() {
                mask_map.insert(e.dataset_stem.to_ascii_lowercase(), p);
            }
        }
    }
    let mut missing = Vec::new();
    let mut covered = 0usize;
    for img in &images {
        if mask_map.contains_key(&img.dataset_stem.to_ascii_lowercase()) {
            covered += 1;
        } else {
            missing.push(img.dataset_file_name.clone());
        }
    }
    Ok(MaskCoverageReport {
        mask_set_id: mask_set_id.to_string(),
        total_images: images.len(),
        covered_images: covered,
        complete: missing.is_empty() && !images.is_empty(),
        missing_stems: missing,
    })
}

/// Fill any missing frames in `base_mask_set_id` with solid white (255 = keep) grayscale PNGs,
/// saving as a brand-new immutable mask set version.
pub fn create_white_filled_mask_set(
    project_dir: &Path,
    base_mask_set_id: &str,
    geometry_run_id: &str,
) -> Result<MaskSet, String> {
    let base_manifest = load_mask_set_manifest(project_dir, base_mask_set_id)?;
    let (dataset_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let ds_images_dir = dataset_dir.join("images");

    let mut base_map: HashMap<String, MaskEntry> = HashMap::new();
    for e in base_manifest.entries {
        base_map.insert(e.dataset_stem.to_ascii_lowercase(), e);
    }

    let (new_id, new_dir) = allocate_mask_set_dir(project_dir, "filled")?;
    let masks_out_dir = new_dir.join("masks");
    let mut new_entries = Vec::with_capacity(images.len());

    for img in &images {
        let ds_img_path = ds_images_dir.join(&img.dataset_file_name);
        let (w, h) = if img.width > 0 && img.height > 0 {
            (img.width, img.height)
        } else {
            image::image_dimensions(&ds_img_path).unwrap_or((1, 1))
        };
        let dest_mask = masks_out_dir.join(format!("{}.png", img.dataset_stem));

        let mut source_tag = "white_fill".to_string();
        if let Some(existing) = base_map.get(&img.dataset_stem.to_ascii_lowercase()) {
            if let Some(ref src_p_str) = existing.mask_path {
                let src_p = Path::new(src_p_str);
                if src_p.is_file() {
                    std::fs::copy(src_p, &dest_mask)
                        .map_err(|e| format!("复制已有 Mask 失败: {e}"))?;
                    source_tag = existing.source_tag.clone();
                } else {
                    write_solid_white_mask_png(&dest_mask, w, h)?;
                }
            } else {
                write_solid_white_mask_png(&dest_mask, w, h)?;
            }
        } else {
            write_solid_white_mask_png(&dest_mask, w, h)?;
        }

        let sha = sha256_file(&dest_mask).ok();
        new_entries.push(MaskEntry {
            media_id: Some(img.media_id),
            batch_id: Some(img.batch_id.clone()),
            original_file_name: Some(img.original_file_name.clone()),
            dataset_file_name: img.dataset_file_name.clone(),
            dataset_stem: img.dataset_stem.clone(),
            image_path: ds_img_path.to_string_lossy().to_string(),
            mask_path: Some(dest_mask.to_string_lossy().to_string()),
            width: w,
            height: h,
            mask_width: Some(w),
            mask_height: Some(h),
            sha256: sha,
            source_tag,
        });
    }

    let manifest = MaskSetManifest {
        schema_version: 1,
        mask_set_id: new_id.clone(),
        name: format!("{} (补全全白)", base_manifest.name),
        source_type: "completed".to_string(),
        geometry_run_id: Some(geometry_run_id.to_string()),
        invert_polarity: base_manifest.invert_polarity,
        entries: new_entries,
        unmatched_source_files: Vec::new(),
        created_at: now_iso(),
    };
    save_mask_manifest_and_register(project_dir, &new_dir, &manifest, None)
}

/// Create a new Mask Set version with inverted polarity (or clone & update one edited frame PNG).
pub fn clone_mask_set_with_edit(
    project_dir: &Path,
    base_mask_set_id: Option<&str>,
    geometry_run_id: &str,
    dataset_stem: &str,
    png_bytes: &[u8],
    new_name: Option<&str>,
) -> Result<MaskSet, String> {
    let (dataset_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let ds_images_dir = dataset_dir.join("images");

    let mut base_map: HashMap<String, MaskEntry> = HashMap::new();
    let mut base_invert = false;
    let mut base_name = "手动编辑 Mask".to_string();
    if let Some(base_id) = base_mask_set_id {
        if let Ok(bm) = load_mask_set_manifest(project_dir, base_id) {
            base_invert = bm.invert_polarity;
            base_name = bm.name;
            for e in bm.entries {
                base_map.insert(e.dataset_stem.to_ascii_lowercase(), e);
            }
        }
    }

    let (new_id, new_dir) = allocate_mask_set_dir(project_dir, "edit")?;
    let masks_out_dir = new_dir.join("masks");
    let target_stem_lc = dataset_stem.to_ascii_lowercase();
    let mut entries = Vec::with_capacity(images.len());

    for img in &images {
        let ds_img_path = ds_images_dir.join(&img.dataset_file_name);
        let (w, h) = if img.width > 0 && img.height > 0 {
            (img.width, img.height)
        } else {
            image::image_dimensions(&ds_img_path).unwrap_or((1, 1))
        };
        let dest_mask = masks_out_dir.join(format!("{}.png", img.dataset_stem));

        if img.dataset_stem.to_ascii_lowercase() == target_stem_lc {
            let decoded = image::load_from_memory(png_bytes)
                .map_err(|e| format!("解析编辑 Mask PNG 失败: {e}"))?;
            let mut gray = decoded.to_luma8();
            if w > 0 && h > 0 && (gray.width() != w || gray.height() != h) {
                gray = image::imageops::resize(&gray, w, h, image::imageops::FilterType::Nearest);
            }
            gray.save_with_format(&dest_mask, image::ImageFormat::Png)
                .map_err(|e| format!("保存编辑 Mask 失败: {e}"))?;
            let sha = sha256_file(&dest_mask).ok();
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: Some(dest_mask.to_string_lossy().to_string()),
                width: w,
                height: h,
                mask_width: Some(w),
                mask_height: Some(h),
                sha256: sha,
                source_tag: "edited".to_string(),
            });
        } else if let Some(existing) = base_map.get(&img.dataset_stem.to_ascii_lowercase()) {
            if let Some(ref src_p_str) = existing.mask_path {
                let src_p = Path::new(src_p_str);
                if src_p.is_file() {
                    std::fs::copy(src_p, &dest_mask)
                        .map_err(|e| format!("复制 Mask 失败: {e}"))?;
                    let sha = sha256_file(&dest_mask).ok();
                    entries.push(MaskEntry {
                        mask_path: Some(dest_mask.to_string_lossy().to_string()),
                        sha256: sha,
                        ..existing.clone()
                    });
                    continue;
                }
            }
            entries.push(existing.clone());
        } else {
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: None,
                width: w,
                height: h,
                mask_width: None,
                mask_height: None,
                sha256: None,
                source_tag: "missing".to_string(),
            });
        }
    }

    let manifest = MaskSetManifest {
        schema_version: 1,
        mask_set_id: new_id.clone(),
        name: new_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{} (修正版)", base_name)),
        source_type: "edited".to_string(),
        geometry_run_id: Some(geometry_run_id.to_string()),
        invert_polarity: base_invert,
        entries,
        unmatched_source_files: Vec::new(),
        created_at: now_iso(),
    };
    save_mask_manifest_and_register(project_dir, &new_dir, &manifest, None)
}

/// Create a brand-new immutable Mask Set version with toggled polarity,
/// preserving the original Mask Set and all historical model references intact.
pub fn toggle_mask_set_polarity(project_dir: &Path, mask_set_id: &str, invert: bool) -> Result<MaskSet, String> {
    let base_manifest = load_mask_set_manifest(project_dir, mask_set_id)?;
    let base_ms = get_mask_set(project_dir, mask_set_id)?;
    if base_manifest.invert_polarity == invert {
        return Ok(base_ms);
    }

    let (new_id, new_dir) = allocate_mask_set_dir(project_dir, "invert")?;
    let masks_out_dir = new_dir.join("masks");
    let mut new_entries = Vec::with_capacity(base_manifest.entries.len());

    for entry in &base_manifest.entries {
        if let Some(ref src_p_str) = entry.mask_path {
            let src_p = Path::new(src_p_str);
            if src_p.is_file() {
                let dest_mask = masks_out_dir.join(format!("{}.png", entry.dataset_stem));
                std::fs::copy(src_p, &dest_mask)
                    .map_err(|e| format!("复制 Mask 文件失败 ({}): {e}", entry.dataset_stem))?;
                let sha = sha256_file(&dest_mask).ok();
                new_entries.push(MaskEntry {
                    mask_path: Some(dest_mask.to_string_lossy().to_string()),
                    sha256: sha,
                    ..entry.clone()
                });
                continue;
            }
        }
        new_entries.push(entry.clone());
    }

    let new_name = if invert {
        format!("{} (反相)", base_manifest.name)
    } else {
        format!("{} (还原正相)", base_manifest.name)
    };

    let manifest = MaskSetManifest {
        schema_version: 1,
        mask_set_id: new_id,
        name: new_name,
        source_type: "inverted".to_string(),
        geometry_run_id: base_manifest.geometry_run_id,
        invert_polarity: invert,
        entries: new_entries,
        unmatched_source_files: base_manifest.unmatched_source_files,
        created_at: now_iso(),
    };
    save_mask_manifest_and_register(project_dir, &new_dir, &manifest, base_ms.tool_info_json)
}

/// Register masks produced in `out_masks_dir` (e.g. by SAM 2) into a new immutable `MaskSet`.
pub fn register_generated_mask_dir(
    project_dir: &Path,
    geometry_run_id: &str,
    name: &str,
    source_type: &str,
    mask_set_id: &str,
    mask_set_dir: &Path,
    tool_info_json: Option<String>,
) -> Result<MaskSet, String> {
    let (dataset_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let ds_images_dir = dataset_dir.join("images");
    let masks_dir = mask_set_dir.join("masks");
    let mut entries = Vec::with_capacity(images.len());

    for img in &images {
        let ds_img_path = ds_images_dir.join(&img.dataset_file_name);
        let (w, h) = if img.width > 0 && img.height > 0 {
            (img.width, img.height)
        } else {
            image::image_dimensions(&ds_img_path).unwrap_or((1, 1))
        };
        let mpath = masks_dir.join(format!("{}.png", img.dataset_stem));
        if mpath.is_file() {
            // Validate dimensions and grayscale PNG
            let (mw, mh) = image::image_dimensions(&mpath).unwrap_or((0, 0));
            if w > 0 && h > 0 && (mw != w || mh != h) {
                normalize_and_write_mask_png(&mpath, &mpath, w, h, false)?;
            }
            let sha = sha256_file(&mpath).ok();
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: Some(mpath.to_string_lossy().to_string()),
                width: w,
                height: h,
                mask_width: Some(w),
                mask_height: Some(h),
                sha256: sha,
                source_tag: source_type.to_string(),
            });
        } else {
            entries.push(MaskEntry {
                media_id: Some(img.media_id),
                batch_id: Some(img.batch_id.clone()),
                original_file_name: Some(img.original_file_name.clone()),
                dataset_file_name: img.dataset_file_name.clone(),
                dataset_stem: img.dataset_stem.clone(),
                image_path: ds_img_path.to_string_lossy().to_string(),
                mask_path: None,
                width: w,
                height: h,
                mask_width: None,
                mask_height: None,
                sha256: None,
                source_tag: "missing".to_string(),
            });
        }
    }

    let manifest = MaskSetManifest {
        schema_version: 1,
        mask_set_id: mask_set_id.to_string(),
        name: name.to_string(),
        source_type: source_type.to_string(),
        geometry_run_id: Some(geometry_run_id.to_string()),
        invert_polarity: false,
        entries,
        unmatched_source_files: Vec::new(),
        created_at: now_iso(),
    };
    save_mask_manifest_and_register(project_dir, mask_set_dir, &manifest, tool_info_json)
}

/// Construct an isolated, immutable training dataset snapshot at `models/<version>/input-dataset/`
/// freezing images, sparse/0 geometry, and optionally `masks/<dataset_stem>.png` (with polarity baked
/// to Brush v0.3.0 convention: 0 = ignore, 255 = keep).
pub fn materialize_training_input_dataset(
    project_dir: &Path,
    model_dir: &Path,
    geometry_run_id: &str,
    mask_set_id: Option<&str>,
) -> Result<(PathBuf, serde_json::Value), String> {
    let (src_dataset_dir, images) = resolve_geometry_run_dataset_images(project_dir, geometry_run_id)?;
    let src_images_dir = src_dataset_dir.join("images");
    if !src_images_dir.is_dir() {
        return Err(format!("几何数据集图像目录不存在: {}", src_images_dir.display()));
    }

    let input_ds = model_dir.join("input-dataset");
    if input_ds.exists() {
        let _ = std::fs::remove_dir_all(&input_ds);
    }
    let dst_images = input_ds.join("images");
    let dst_sparse = input_ds.join("sparse/0");
    std::fs::create_dir_all(&dst_images).map_err(|e| format!("创建训练输入图像目录失败: {e}"))?;
    std::fs::create_dir_all(&dst_sparse).map_err(|e| format!("创建训练输入稀疏目录失败: {e}"))?;

    // Copy sparse model (applying locked coordinate alignment once when present), or transforms.json for legacy.
    let transforms = src_dataset_dir.join("transforms.json");
    let mut alignment_summary = serde_json::Value::Null;
    if let Ok((src_sparse, is_bin)) = resolve_sparse_model_files(&src_dataset_dir) {
        let run = get_recon_run(project_dir, geometry_run_id)?;
        let run_root = PathBuf::from(&run.output_dir);
        let src_hashes = crate::reconstruction::alignment::compute_sparse_dir_hashes(&src_sparse, is_bin)?;
        let (active_alignment, hash_mismatch) =
            crate::reconstruction::alignment::load_active_alignment_record(&run_root, &src_hashes)?;
        if hash_mismatch {
            return Err(
                "ALIGNMENT_HASH_MISMATCH:几何版本的源稀疏文件已变更，当前坐标校正记录与源文件哈希不匹配，请先在「03 几何重建」重新确认校正后再训练"
                    .to_string(),
            );
        }

        if let Some(rec) = active_alignment {
            if rec.is_identity {
                let files = if is_bin {
                    ["cameras.bin", "images.bin", "points3D.bin"]
                } else {
                    ["cameras.txt", "images.txt", "points3D.txt"]
                };
                for f in files {
                    std::fs::copy(src_sparse.join(f), dst_sparse.join(f))
                        .map_err(|e| format!("复制稀疏模型文件 {f} 失败: {e}"))?;
                }
            } else {
                let verify = crate::reconstruction::alignment::write_aligned_sparse_copy(
                    &src_sparse,
                    &dst_sparse,
                    is_bin,
                    rec.rotation,
                    rec.translation,
                )?;
                let frozen_rec_path = input_ds.join("alignment.json");
                let frozen_json = serde_json::json!({
                    "record": rec,
                    "verification": verify,
                    "fingerprint": crate::reconstruction::alignment::record_fingerprint(&rec),
                });
                let frozen_str = serde_json::to_string_pretty(&frozen_json)
                    .map_err(|e| format!("序列化冻结校正信息失败: {e}"))?;
                crate::reconstruction::alignment::write_json_atomic(&frozen_rec_path, &frozen_str)?;
            }
            alignment_summary = serde_json::json!({
                "revision": rec.revision,
                "basis": rec.basis.as_str(),
                "isIdentity": rec.is_identity,
                "fingerprint": crate::reconstruction::alignment::record_fingerprint(&rec),
                "dataUpTarget": rec.data_up_target,
                "displayFlipConvention": rec.display_flip_convention,
                "manualEulerDeg": rec.manual_euler_deg,
                "pivot": rec.pivot,
                "rotation": rec.rotation,
                "translation": rec.translation,
            });
        } else {
            let files = if is_bin {
                ["cameras.bin", "images.bin", "points3D.bin"]
            } else {
                ["cameras.txt", "images.txt", "points3D.txt"]
            };
            for f in files {
                std::fs::copy(src_sparse.join(f), dst_sparse.join(f))
                    .map_err(|e| format!("复制稀疏模型文件 {f} 失败: {e}"))?;
            }
        }
    } else if transforms.is_file() {
        std::fs::copy(&transforms, input_ds.join("transforms.json"))
            .map_err(|e| format!("复制 transforms.json 失败: {e}"))?;
    } else {
        return Err("选定几何版本缺少有效的稀疏模型文件".to_string());
    }

    // Materialize images
    for img in &images {
        let src_img = src_images_dir.join(&img.dataset_file_name);
        if !src_img.is_file() {
            return Err(format!("训练输入图片缺失: {}", src_img.display()));
        }
        let dst_img = dst_images.join(&img.dataset_file_name);
        if std::fs::hard_link(&src_img, &dst_img).is_err() {
            std::fs::copy(&src_img, &dst_img)
                .map_err(|e| format!("物化训练输入图片失败: {e}"))?;
        }
    }

    // Materialize masks if enabled
    let mut mask_summary = serde_json::Value::Null;
    if let Some(ms_id) = mask_set_id.map(str::trim).filter(|s| !s.is_empty()) {
        let coverage = check_mask_set_coverage(project_dir, ms_id, geometry_run_id)?;
        if !coverage.complete {
            return Err(format!(
                "MASK_MISSING:Mask 集合 {} 缺少 {} / {} 张训练图片的 Mask（例如: {}）。请在 Mask 管理中补全为全白 Mask 或完善分割后再启动训练。",
                ms_id,
                coverage.missing_stems.len(),
                coverage.total_images,
                coverage
                    .missing_stems
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }

        let ms = get_mask_set(project_dir, ms_id)?;
        let manifest = load_mask_set_manifest(project_dir, ms_id)?;
        let dst_masks = input_ds.join("masks");
        std::fs::create_dir_all(&dst_masks)
            .map_err(|e| format!("创建训练输入 masks 目录失败: {e}"))?;

        let entry_map: HashMap<String, MaskEntry> = manifest
            .entries
            .into_iter()
            .map(|e| (e.dataset_stem.to_ascii_lowercase(), e))
            .collect();

        for img in &images {
            let entry = entry_map
                .get(&img.dataset_stem.to_ascii_lowercase())
                .ok_or_else(|| format!("Mask 映射缺失: {}", img.dataset_file_name))?;
            let src_mask_str = entry
                .mask_path
                .as_deref()
                .ok_or_else(|| format!("Mask 文件缺失: {}", img.dataset_file_name))?;
            let src_mask = Path::new(src_mask_str);
            let dst_mask = dst_masks.join(format!("{}.png", img.dataset_stem));

            let (tw, th) = if img.width > 0 && img.height > 0 {
                (img.width, img.height)
            } else {
                image::image_dimensions(dst_images.join(&img.dataset_file_name)).unwrap_or((0, 0))
            };

            // Verify dimensions & bake polarity inversion into final grayscale PNG (0=ignore, 255=keep)
            let (mw, mh) = image::image_dimensions(src_mask)
                .map_err(|e| format!("读取 Mask 尺寸失败 ({}): {e}", src_mask.display()))?;
            if tw > 0 && th > 0 && (mw != tw || mh != th) {
                return Err(format!(
                    "Mask {} 尺寸 ({mw}x{mh}) 与训练图片 ({tw}x{th}) 不一致",
                    img.dataset_stem
                ));
            }
            if ms.invert_polarity {
                normalize_and_write_mask_png(src_mask, &dst_mask, tw, th, true)?;
            } else {
                let is_ready_l8_png = src_mask
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("png"))
                    .unwrap_or(false)
                    && image::ImageReader::open(src_mask)
                        .ok()
                        .and_then(|r| r.into_decoder().ok())
                        .map(|d| d.color_type() == image::ColorType::L8)
                        .unwrap_or(false);
                if is_ready_l8_png {
                    if std::fs::hard_link(src_mask, &dst_mask).is_err() {
                        std::fs::copy(src_mask, &dst_mask)
                            .map_err(|e| format!("复制 Mask 文件失败: {e}"))?;
                    }
                } else {
                    normalize_and_write_mask_png(src_mask, &dst_mask, tw, th, false)?;
                }
            }
        }

        mask_summary = serde_json::json!({
            "maskSetId": ms.id,
            "maskSetName": ms.name,
            "manifestHash": ms.manifest_hash,
            "invertPolarity": ms.invert_polarity,
            "coveredCount": coverage.covered_images,
        });
    }

    let summary = serde_json::json!({
        "geometryRunId": geometry_run_id,
        "imageCount": images.len(),
        "inputDatasetDir": input_ds.to_string_lossy().to_string(),
        "mask": mask_summary,
        "alignment": alignment_summary,
    });
    Ok((input_ds, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_store::{create_studio_project, CreateProjectRequest};

    #[test]
    fn test_mask_import_missing_blocking_fill_white_and_polarity_materialization() {
        let base = std::env::temp_dir().join(format!("3dgs_mask_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let proj = create_studio_project(CreateProjectRequest {
            name: "mask_demo".to_string(),
            parent_dir: Some(base.to_string_lossy().to_string()),
            project_type: None,
            description: None,
        })
        .unwrap();
        let proj_dir = PathBuf::from(&proj.summary.project_dir);

        // Create a geometry run with 2 images from different batches sharing the same original filename!
        let run_dir = proj_dir.join("reconstruction/runs/geo_001_vggt");
        let ds_images = run_dir.join("dataset/images");
        let ds_sparse = run_dir.join("dataset/sparse/0");
        std::fs::create_dir_all(&ds_images).unwrap();
        std::fs::create_dir_all(&ds_sparse).unwrap();

        image::RgbImage::new(8, 6).save(ds_images.join("batch_001_img.jpg")).unwrap();
        image::RgbImage::new(8, 6).save(ds_images.join("batch_002_img.jpg")).unwrap();
        std::fs::write(ds_sparse.join("cameras.txt"), "1 PINHOLE 8 6 10 10 4 3\n").unwrap();
        std::fs::write(
            ds_sparse.join("images.txt"),
            "1 1 0 0 0 0 0 0 1 batch_001_img.jpg\n0 0 -1\n2 1 0 0 0 1 0 0 1 batch_002_img.jpg\n0 0 -1\n",
        )
        .unwrap();
        std::fs::write(ds_sparse.join("points3D.txt"), "1 0 0 2 255 255 255 0\n").unwrap();

        let manifest = InputManifest {
            schema_version: 1,
            run_id: "geo_001_vggt".to_string(),
            created_at: now_iso(),
            image_count: 2,
            manifest_sha256: "abc".to_string(),
            images: vec![
                InputManifestImage {
                    media_id: 1,
                    batch_id: "batch_001".to_string(),
                    original_file_name: "img.jpg".to_string(),
                    dataset_file_name: "batch_001_img.jpg".to_string(),
                    dataset_stem: "batch_001_img".to_string(),
                    source_path: ds_images.join("batch_001_img.jpg").to_string_lossy().to_string(),
                    frame_index: Some(1),
                    timestamp_secs: None,
                    width: 8,
                    height: 6,
                    sha256: "h1".to_string(),
                    sharpness_score: None,
                    dhash: None,
                },
                InputManifestImage {
                    media_id: 2,
                    batch_id: "batch_002".to_string(),
                    original_file_name: "img.jpg".to_string(),
                    dataset_file_name: "batch_002_img.jpg".to_string(),
                    dataset_stem: "batch_002_img".to_string(),
                    source_path: ds_images.join("batch_002_img.jpg").to_string_lossy().to_string(),
                    frame_index: Some(1),
                    timestamp_secs: None,
                    width: 8,
                    height: 6,
                    sha256: "h2".to_string(),
                    sharpness_score: None,
                    dhash: None,
                },
            ],
        };
        std::fs::write(
            run_dir.join("input-manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        {
            let conn = open_project_db(&proj_dir).unwrap();
            conn.execute(
                "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, is_legacy, created_at)
                 VALUES ('geo_001_vggt', 'vggt', 'vggt', 'completed', 2, 2, 1, ?1, 0, ?2)",
                params![run_dir.to_string_lossy().to_string(), now_iso()],
            )
            .unwrap();
        }

        // External mask folder has ONLY batch_001_img.png (different size 4x3 to test nearest-neighbor!)
        let ext_masks = base.join("ext_masks");
        std::fs::create_dir_all(&ext_masks).unwrap();
        let m1: GrayImage = ImageBuffer::from_pixel(4, 3, Luma([0u8])); // black (ignore)
        m1.save(ext_masks.join("batch_001_img.png")).unwrap();

        let ms = import_external_mask_folder(&proj_dir, "geo_001_vggt", &ext_masks, Some("test"), false).unwrap();
        assert_eq!(ms.covered_count, 1);
        assert_eq!(ms.total_count, 2);

        // Training start MUST block when mask coverage is incomplete
        let model_dir = proj_dir.join("models/version_001");
        std::fs::create_dir_all(&model_dir).unwrap();
        let blocked = materialize_training_input_dataset(&proj_dir, &model_dir, "geo_001_vggt", Some(&ms.id));
        assert!(blocked.is_err());
        assert!(blocked.unwrap_err().contains("MASK_MISSING"));

        // Fill missing frames with white & enable polarity inversion -> MUST create a new immutable version
        let filled = create_white_filled_mask_set(&proj_dir, &ms.id, "geo_001_vggt").unwrap();
        assert_eq!(filled.covered_count, 2);
        assert!(!filled.invert_polarity);
        let filled_hash_before = filled.manifest_hash.clone();

        // Materialize model_dir with filled (non-inverted)
        let (input_ds_filled, _summary_filled) =
            materialize_training_input_dataset(&proj_dir, &model_dir, "geo_001_vggt", Some(&filled.id)).unwrap();
        let filled_m1_before = image::open(input_ds_filled.join("masks/batch_001_img.png"))
            .unwrap()
            .to_luma8();
        assert_eq!(filled_m1_before.get_pixel(0, 0)[0], 0);

        // Inverting polarity must generate a new MaskSet ID and leave `filled` untouched
        let inverted = toggle_mask_set_polarity(&proj_dir, &filled.id, true).unwrap();
        assert_ne!(inverted.id, filled.id);
        assert!(inverted.invert_polarity);
        assert_ne!(inverted.mask_dir, filled.mask_dir);

        let filled_after = get_mask_set(&proj_dir, &filled.id).unwrap();
        assert!(!filled_after.invert_polarity);
        assert_eq!(filled_after.manifest_hash, filled_hash_before);

        let model_dir_inv = proj_dir.join("models/version_002");
        std::fs::create_dir_all(&model_dir_inv).unwrap();
        let (input_ds, _summary) =
            materialize_training_input_dataset(&proj_dir, &model_dir_inv, "geo_001_vggt", Some(&inverted.id)).unwrap();
        let out_m1 = image::open(input_ds.join("masks/batch_001_img.png")).unwrap().to_luma8();
        let out_m2 = image::open(input_ds.join("masks/batch_002_img.png")).unwrap().to_luma8();
        assert_eq!((out_m1.width(), out_m1.height()), (8, 6));
        assert_eq!(out_m1.get_pixel(0, 0)[0], 255); // inverted from 0 -> 255
        assert_eq!(out_m2.get_pixel(0, 0)[0], 0);   // inverted from 255 -> 0

        // Editing a frame must also generate a new MaskSet version and leave previous versions unchanged
        let mut png_bytes = Vec::new();
        let edit_img: GrayImage = ImageBuffer::from_pixel(8, 6, Luma([128u8]));
        edit_img
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let edited = clone_mask_set_with_edit(
            &proj_dir,
            Some(&inverted.id),
            "geo_001_vggt",
            "batch_001_img",
            &png_bytes,
            None,
        )
        .unwrap();
        assert_ne!(edited.id, inverted.id);
        assert_ne!(edited.id, filled.id);
        assert!(edited.invert_polarity);
        let inverted_after = get_mask_set(&proj_dir, &inverted.id).unwrap();
        assert_eq!(inverted_after.manifest_hash, inverted.manifest_hash);
        // Historical model_dir input-dataset remains intact
        let filled_m1_still = image::open(input_ds_filled.join("masks/batch_001_img.png"))
            .unwrap()
            .to_luma8();
        assert_eq!(filled_m1_still.get_pixel(0, 0)[0], 0);

        let _ = std::fs::remove_dir_all(&base);
    }
}
