use crate::colmap_parser::{parse_sparse_model_dir, ColmapSparseSnapshot};
use crate::env_detector::sha256_file;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

pub const ARTIFACT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputManifestImage {
    pub media_id: i64,
    pub batch_id: String,
    pub original_file_name: String,
    pub dataset_file_name: String,
    pub dataset_stem: String,
    pub source_path: String,
    pub frame_index: Option<i64>,
    pub timestamp_secs: Option<f64>,
    pub width: u32,
    pub height: u32,
    pub sha256: String,
    pub sharpness_score: Option<f64>,
    pub dhash: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputManifest {
    pub schema_version: u32,
    pub run_id: String,
    pub created_at: String,
    pub image_count: usize,
    pub manifest_sha256: String,
    pub images: Vec<InputManifestImage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactToolInfo {
    pub engine_commit: Option<String>,
    pub python_version: Option<String>,
    pub pytorch_version: Option<String>,
    pub pycolmap_version: Option<String>,
    pub colmap_version: Option<String>,
    pub checkpoint_id: Option<String>,
    pub checkpoint_path: Option<String>,
    pub checkpoint_sha256: Option<String>,
    pub checkpoint_license: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactHashes {
    pub input_manifest_sha256: String,
    pub config_sha256: String,
    pub sparse_files_sha256: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactPaths {
    pub dataset_root: String,
    pub images_dir: String,
    pub sparse_dir: String,
    pub cameras_file: String,
    pub images_file: String,
    pub points3d_file: String,
    pub raw_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactImageRecord {
    pub media_id: i64,
    pub batch_id: String,
    pub original_file_name: String,
    pub dataset_file_name: String,
    pub width: u32,
    pub height: u32,
    pub resize_scale: f64,
    pub crop_rect: Option<[u32; 4]>,
    pub undistorted: bool,
    pub intrinsics_transform: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryQualityReport {
    pub schema_version: u32,
    pub run_id: String,
    pub engine: String,
    pub used_ba: bool,
    pub scale_status: String,
    pub registered_images: usize,
    pub total_input_images: usize,
    pub coverage_ratio: f64,
    pub point_count: usize,
    pub mean_reproj_error: Option<f64>,
    pub reproj_error_available: bool,
    pub reproj_error_source: String,
    pub elapsed_secs: f64,
    pub peak_vram_mb: Option<f64>,
    pub trajectory_warnings: Vec<String>,
    pub validation_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryArtifact {
    pub schema_version: u32,
    pub run_id: String,
    pub engine: String,
    pub created_at: String,
    pub tool_info: ArtifactToolInfo,
    pub hashes: ArtifactHashes,
    pub paths: ArtifactPaths,
    pub images: Vec<ArtifactImageRecord>,
    pub camera_model: String,
    pub distortion_status: String,
    pub pose_convention: String,
    pub camera_axes: String,
    pub matrix_storage: String,
    pub scale_status: String,
    pub world_normalization_transform: [[f64; 4]; 4],
    pub used_ba: bool,
    pub validation_status: String,
    pub validation_errors: Vec<String>,
    pub quality_metrics: GeometryQualityReport,
}

pub fn identity_4x4() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Strictly resolve a relative path inside `root`, rejecting absolute paths, drive prefixes, and `..` escapes.
pub fn resolve_safe_relative_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return Err("相对路径不能为空".to_string());
    }
    // Artifact manifests can be opened on a different OS than the one that created
    // them. Treat backslashes as separators and reject Windows drive prefixes even
    // on Unix, where `C:\...` or `..\...` would otherwise be ordinary file names.
    let normalized = trimmed.replace('\\', "/");
    let has_windows_drive_prefix = normalized
        .as_bytes()
        .first()
        .is_some_and(|byte| byte.is_ascii_alphabetic())
        && normalized.as_bytes().get(1) == Some(&b':');
    let rel_path = Path::new(&normalized);
    if rel_path.is_absolute() || has_windows_drive_prefix {
        return Err(format!("禁止使用绝对路径: {trimmed}"));
    }
    let mut joined = root.to_path_buf();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(seg) => joined.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("路径越界或包含非法跳转组件: {trimmed}"));
            }
        }
    }
    Ok(joined)
}

#[derive(Debug, Clone)]
struct ParsedCamMeta {
    model_name: String,
    width: u32,
    height: u32,
    params: Vec<f64>,
}

#[derive(Debug, Clone)]
struct ParsedImgMeta {
    name: String,
    camera_id: u32,
    qvec: [f64; 4],
    tvec: [f64; 3],
}

fn read_u32_le<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32_le<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f64_le<R: Read>(r: &mut R) -> std::io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_c_string<R: Read>(r: &mut R) -> std::io::Result<String> {
    let mut bytes = Vec::with_capacity(64);
    let mut b = [0u8; 1];
    loop {
        r.read_exact(&mut b)?;
        if b[0] == 0 {
            break;
        }
        bytes.push(b[0]);
        if bytes.len() > 4096 {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

fn model_name_and_count(model_id: i32) -> Result<(&'static str, usize), String> {
    match model_id {
        0 => Ok(("SIMPLE_PINHOLE", 3)),
        1 => Ok(("PINHOLE", 4)),
        2 => Ok(("SIMPLE_RADIAL", 4)),
        3 => Ok(("RADIAL", 5)),
        4 => Ok(("OPENCV", 8)),
        5 => Ok(("OPENCV_FISHEYE", 8)),
        6 => Ok(("FULL_OPENCV", 12)),
        7 => Ok(("FOV", 5)),
        8 => Ok(("SIMPLE_RADIAL_FISHEYE", 4)),
        9 => Ok(("RADIAL_FISHEYE", 5)),
        10 => Ok(("THIN_PRISM_FISHEYE", 12)),
        11 => Ok(("RAD_TAN_THIN_PRISM_FISHEYE", 16)),
        _ => Err(format!("未知的 COLMAP 相机模型 ID: {model_id}")),
    }
}

fn read_cameras_meta_bin(path: &Path) -> Result<HashMap<u32, ParsedCamMeta>, String> {
    let file = File::open(path).map_err(|e| format!("打开 cameras.bin 失败: {e}"))?;
    let mut r = BufReader::new(file);
    let n = read_u64_le(&mut r).map_err(|e| format!("读取 cameras.bin 失败: {e}"))?;
    let mut map = HashMap::new();
    for _ in 0..n {
        let id = read_u32_le(&mut r).map_err(|e| format!("读取 camera_id 失败: {e}"))?;
        let model_id = read_i32_le(&mut r).map_err(|e| format!("读取 model_id 失败: {e}"))?;
        let w = read_u64_le(&mut r).map_err(|e| format!("读取 width 失败: {e}"))? as u32;
        let h = read_u64_le(&mut r).map_err(|e| format!("读取 height 失败: {e}"))? as u32;
        let (model_name, pcnt) = model_name_and_count(model_id)?;
        let mut params = Vec::with_capacity(pcnt);
        for _ in 0..pcnt {
            params.push(read_f64_le(&mut r).map_err(|e| format!("读取相机内参失败: {e}"))?);
        }
        map.insert(
            id,
            ParsedCamMeta {
                model_name: model_name.to_string(),
                width: w,
                height: h,
                params,
            },
        );
    }
    Ok(map)
}

fn read_cameras_meta_txt(path: &Path) -> Result<HashMap<u32, ParsedCamMeta>, String> {
    let file = File::open(path).map_err(|e| format!("打开 cameras.txt 失败: {e}"))?;
    let mut map = HashMap::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() < 5 {
            return Err(format!("cameras.txt 行格式损坏: {t}"));
        }
        let id: u32 = parts[0].parse().map_err(|_| format!("非法 camera_id: {}", parts[0]))?;
        let model_name = parts[1].to_string();
        let w: u32 = parts[2].parse().map_err(|_| format!("非法 width: {}", parts[2]))?;
        let h: u32 = parts[3].parse().map_err(|_| format!("非法 height: {}", parts[3]))?;
        let params: Vec<f64> = parts[4..]
            .iter()
            .map(|s| s.parse::<f64>().map_err(|_| format!("非法内参数值: {s}")))
            .collect::<Result<Vec<_>, _>>()?;
        map.insert(
            id,
            ParsedCamMeta {
                model_name,
                width: w,
                height: h,
                params,
            },
        );
    }
    Ok(map)
}

fn read_images_meta_bin(path: &Path) -> Result<Vec<ParsedImgMeta>, String> {
    let file = File::open(path).map_err(|e| format!("打开 images.bin 失败: {e}"))?;
    let mut r = BufReader::new(file);
    let n = read_u64_le(&mut r).map_err(|e| format!("读取 images.bin 失败: {e}"))?;
    let mut list = Vec::with_capacity(n.min(4096) as usize);
    for _ in 0..n {
        let _image_id = read_u32_le(&mut r).map_err(|e| format!("读取 image_id 失败: {e}"))?;
        let qw = read_f64_le(&mut r).map_err(|e| format!("读取 qw 失败: {e}"))?;
        let qx = read_f64_le(&mut r).map_err(|e| format!("读取 qx 失败: {e}"))?;
        let qy = read_f64_le(&mut r).map_err(|e| format!("读取 qy 失败: {e}"))?;
        let qz = read_f64_le(&mut r).map_err(|e| format!("读取 qz 失败: {e}"))?;
        let tx = read_f64_le(&mut r).map_err(|e| format!("读取 tx 失败: {e}"))?;
        let ty = read_f64_le(&mut r).map_err(|e| format!("读取 ty 失败: {e}"))?;
        let tz = read_f64_le(&mut r).map_err(|e| format!("读取 tz 失败: {e}"))?;
        let camera_id = read_u32_le(&mut r).map_err(|e| format!("读取 camera_id 失败: {e}"))?;
        let name = read_c_string(&mut r).map_err(|e| format!("读取图像名失败: {e}"))?;
        let num_pts2d = read_u64_le(&mut r).map_err(|e| format!("读取 points2D 数量失败: {e}"))?;
        let skip = num_pts2d
            .checked_mul(24)
            .ok_or_else(|| "points2D 数量溢出".to_string())?;
        std::io::copy(&mut r.by_ref().take(skip), &mut std::io::sink())
            .map_err(|e| format!("读取 points2D 失败: {e}"))?;
        list.push(ParsedImgMeta {
            name,
            camera_id,
            qvec: [qw, qx, qy, qz],
            tvec: [tx, ty, tz],
        });
    }
    Ok(list)
}

fn read_images_meta_txt(path: &Path) -> Result<Vec<ParsedImgMeta>, String> {
    let file = File::open(path).map_err(|e| format!("打开 images.txt 失败: {e}"))?;
    let mut list = Vec::new();
    let mut expect_pts = false;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if expect_pts {
            expect_pts = false;
            continue;
        }
        expect_pts = true;
        let parts: Vec<&str> = t.split_whitespace().collect();
        if parts.len() < 10 {
            return Err(format!("images.txt 位姿行损坏: {t}"));
        }
        let qw: f64 = parts[1].parse().map_err(|_| format!("非法 qw: {}", parts[1]))?;
        let qx: f64 = parts[2].parse().map_err(|_| format!("非法 qx: {}", parts[2]))?;
        let qy: f64 = parts[3].parse().map_err(|_| format!("非法 qy: {}", parts[3]))?;
        let qz: f64 = parts[4].parse().map_err(|_| format!("非法 qz: {}", parts[4]))?;
        let tx: f64 = parts[5].parse().map_err(|_| format!("非法 tx: {}", parts[5]))?;
        let ty: f64 = parts[6].parse().map_err(|_| format!("非法 ty: {}", parts[6]))?;
        let tz: f64 = parts[7].parse().map_err(|_| format!("非法 tz: {}", parts[7]))?;
        let camera_id: u32 = parts[8].parse().map_err(|_| format!("非法 camera_id: {}", parts[8]))?;
        let name = parts[9..].join(" ");
        list.push(ParsedImgMeta {
            name,
            camera_id,
            qvec: [qw, qx, qy, qz],
            tvec: [tx, ty, tz],
        });
    }
    Ok(list)
}

pub fn resolve_sparse_model_files(dataset_dir: &Path) -> Result<(PathBuf, bool), String> {
    let candidates = [dataset_dir.join("sparse/0"), dataset_dir.join("sparse")];
    for dir in candidates {
        if dir.join("cameras.bin").is_file()
            && dir.join("images.bin").is_file()
            && dir.join("points3D.bin").is_file()
        {
            return Ok((dir, true));
        }
        if dir.join("cameras.txt").is_file()
            && dir.join("images.txt").is_file()
            && dir.join("points3D.txt").is_file()
        {
            return Ok((dir, false));
        }
    }
    Err(format!(
        "目录 {} 下未找到完整的 COLMAP sparse/0 或 sparse 模型文件",
        dataset_dir.display()
    ))
}

pub fn validate_sparse_dataset(
    run_id: &str,
    dataset_dir: &Path,
    engine: &str,
    used_ba: bool,
    total_input_images: usize,
    elapsed_secs: f64,
    peak_vram_mb: Option<f64>,
) -> Result<(GeometryQualityReport, ColmapSparseSnapshot, String, HashMap<String, String>), String> {
    let images_dir = dataset_dir.join("images");
    if !images_dir.is_dir() {
        return Err(format!("数据集 images 目录不存在: {}", images_dir.display()));
    }

    let (sparse_dir, is_bin) = resolve_sparse_model_files(dataset_dir)?;
    let (cam_file, img_file, pts_file) = if is_bin {
        (
            sparse_dir.join("cameras.bin"),
            sparse_dir.join("images.bin"),
            sparse_dir.join("points3D.bin"),
        )
    } else {
        (
            sparse_dir.join("cameras.txt"),
            sparse_dir.join("images.txt"),
            sparse_dir.join("points3D.txt"),
        )
    };

    let cams = if is_bin {
        read_cameras_meta_bin(&cam_file)?
    } else {
        read_cameras_meta_txt(&cam_file)?
    };
    let imgs = if is_bin {
        read_images_meta_bin(&img_file)?
    } else {
        read_images_meta_txt(&img_file)?
    };

    if imgs.is_empty() {
        return Err("注册相机数为 0，无法用于 3DGS 训练".to_string());
    }

    let mut cam_model_name = String::from("UNKNOWN");
    for (idx, img) in imgs.iter().enumerate() {
        let cam = cams.get(&img.camera_id).ok_or_else(|| {
            format!("图片 {} 引用了不存在的 camera_id={}", img.name, img.camera_id)
        })?;
        if idx == 0 {
            cam_model_name = cam.model_name.clone();
        } else if cam_model_name != cam.model_name {
            cam_model_name = "MIXED".to_owned();
        }
        if cam.width == 0 || cam.height == 0 {
            return Err(format!("相机 {} 分辨率无效: {}x{}", img.name, cam.width, cam.height));
        }
        if cam.params.iter().any(|p| !p.is_finite()) {
            return Err(format!("相机 {} 内参包含 NaN/Inf", img.name));
        }
        if img.qvec.iter().any(|v| !v.is_finite()) || img.tvec.iter().any(|v| !v.is_finite()) {
            return Err(format!("图片 {} 位姿包含 NaN/Inf", img.name));
        }
        let qnorm = img.qvec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if qnorm < 1e-8 {
            return Err(format!("图片 {} 四元数范数为 0", img.name));
        }

        // Reject missing images & mismatched dimensions
        let img_rel = img.name.trim_start_matches(['/', '\\']);
        let img_path = resolve_safe_relative_path(&images_dir, img_rel)?;
        if !img_path.is_file() {
            return Err(format!("稀疏模型引用的图片缺失: {}", img.name));
        }
        let (actual_w, actual_h) = image::image_dimensions(&img_path).map_err(|e| {
            format!("无法读取图片分辨率 ({}): {e}", img_path.display())
        })?;
        if actual_w != cam.width || actual_h != cam.height {
            return Err(format!(
                "图片 {} 实际分辨率 ({actual_w}x{actual_h}) 与相机内参分辨率 ({}x{}) 不一致",
                img.name, cam.width, cam.height
            ));
        }
    }

    // Parse full snapshot for 3D preview & point checks
    let snap = parse_sparse_model_dir(&sparse_dir, "final", "0", total_input_images)?;
    if snap.point_count == 0 {
        return Err("初始稀疏点云点数为 0，校验失败".to_string());
    }
    if snap.positions.iter().any(|v| !v.is_finite()) {
        return Err("点云坐标存在 NaN/Inf，校验失败".to_string());
    }

    // Trajectory anomaly hints (non-blocking warnings)
    let mut trajectory_warnings = Vec::new();
    if snap.cameras.len() >= 3 {
        let mut dists = Vec::with_capacity(snap.cameras.len() - 1);
        for w in snap.cameras.windows(2) {
            let dx = (w[1].position[0] - w[0].position[0]) as f64;
            let dy = (w[1].position[1] - w[0].position[1]) as f64;
            let dz = (w[1].position[2] - w[0].position[2]) as f64;
            dists.push((dx * dx + dy * dy + dz * dz).sqrt());
        }
        let mut sorted = dists.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        if med > 1e-7 {
            let spikes = dists.iter().filter(|d| **d > med * 6.0).count();
            if spikes > 0 {
                trajectory_warnings.push(format!(
                    "检测到 {spikes} 处相邻相机位姿步长突变（超过中位步长 6 倍）"
                ));
            }
        } else {
            trajectory_warnings.push("相邻相机位姿几乎重合（可能存在静止帧或纯旋转）".to_string());
        }
    }
    if total_input_images > 0 && snap.registered_images < total_input_images {
        trajectory_warnings.push(format!(
            "输入 {total_input_images} 张图片，实际注册 {} 张",
            snap.registered_images
        ));
    }

    let reproj_available = engine == "colmap" || (engine == "vggt" && used_ba);
    let mean_reproj_error = if reproj_available && snap.mean_reproj_error.is_finite() && snap.mean_reproj_error > 0.0 {
        Some(snap.mean_reproj_error)
    } else if reproj_available && engine == "colmap" && snap.mean_reproj_error.is_finite() {
        Some(snap.mean_reproj_error)
    } else {
        None
    };
    let reproj_source = if engine == "colmap" {
        "colmap_triangulation".to_string()
    } else if used_ba && mean_reproj_error.is_some() {
        "pycolmap_ba".to_string()
    } else {
        "unavailable_feedforward".to_string()
    };

    let mut sparse_hashes = HashMap::new();
    for f in [&cam_file, &img_file, &pts_file] {
        if let Some(name) = f.file_name().and_then(|n| n.to_str()) {
            sparse_hashes.insert(name.to_string(), sha256_file(f)?);
        }
    }

    let denom = total_input_images.max(snap.registered_images).max(1);
    let report = GeometryQualityReport {
        schema_version: ARTIFACT_SCHEMA_VERSION,
        run_id: run_id.to_string(),
        engine: engine.to_string(),
        used_ba,
        scale_status: "relative".to_string(),
        registered_images: snap.registered_images,
        total_input_images: denom,
        coverage_ratio: (snap.registered_images as f64) / (denom as f64),
        point_count: snap.point_count,
        mean_reproj_error,
        reproj_error_available: mean_reproj_error.is_some(),
        reproj_error_source: reproj_source,
        elapsed_secs,
        peak_vram_mb,
        trajectory_warnings,
        validation_status: "passed".to_string(),
    };

    Ok((report, snap, cam_model_name, sparse_hashes))
}

pub fn load_artifact_and_verify_paths(artifact_path: &Path) -> Result<(GeometryArtifact, PathBuf), String> {
    let run_root = artifact_path
        .parent()
        .ok_or_else(|| "无效的 artifact.json 路径".to_string())?
        .to_path_buf();
    let raw = std::fs::read_to_string(artifact_path)
        .map_err(|e| format!("读取 artifact.json 失败: {e}"))?;
    let artifact: GeometryArtifact = serde_json::from_str(&raw)
        .map_err(|e| format!("解析 artifact.json 失败: {e}"))?;

    // Verify all relative paths remain confined inside run_root
    let _ = resolve_safe_relative_path(&run_root, &artifact.paths.dataset_root)?;
    let _ = resolve_safe_relative_path(&run_root, &artifact.paths.images_dir)?;
    let _ = resolve_safe_relative_path(&run_root, &artifact.paths.sparse_dir)?;
    let cam_p = resolve_safe_relative_path(&run_root, &artifact.paths.cameras_file)?;
    let img_p = resolve_safe_relative_path(&run_root, &artifact.paths.images_file)?;
    let pts_p = resolve_safe_relative_path(&run_root, &artifact.paths.points3d_file)?;
    if !cam_p.is_file() || !img_p.is_file() || !pts_p.is_file() {
        return Err("artifact.json 引用的稀疏重建文件缺失".to_string());
    }
    if let Some(ref raw_rel) = artifact.paths.raw_dir {
        let _ = resolve_safe_relative_path(&run_root, raw_rel)?;
    }

    let dataset_dir = resolve_safe_relative_path(&run_root, &artifact.paths.dataset_root)?;
    Ok((artifact, dataset_dir))
}

/// Deduplicate dataset filenames & stems so Brush's stem-based mask lookup never collides across batches or extensions.
pub fn assign_unique_dataset_filenames(entries: &[(i64, String, String)]) -> Vec<(String, String)> {
    // Input: (media_id, batch_id, original_file_name)
    // Output: (dataset_file_name, dataset_stem)
    let mut used_stems: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(entries.len());
    for (media_id, batch_id, orig_name) in entries {
        let p = Path::new(orig_name);
        let orig_stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("img")
            .replace(' ', "_");
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("jpg")
            .to_ascii_lowercase();
        let base_stem = format!("{batch_id}_{orig_stem}");
        let unique_stem = if used_stems.insert(base_stem.to_ascii_lowercase()) {
            base_stem
        } else {
            let candidate = format!("{base_stem}_m{media_id}");
            used_stems.insert(candidate.to_ascii_lowercase());
            candidate
        };
        let fname = format!("{unique_stem}.{ext}");
        out.push((fname, unique_stem));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_safe_relative_path_rejects_escapes() {
        let root = Path::new(r"D:\tmp\run_001");
        assert!(resolve_safe_relative_path(root, "dataset/sparse/0").is_ok());
        assert!(resolve_safe_relative_path(root, "../other/file").is_err());
        assert!(resolve_safe_relative_path(root, r"..\other\file").is_err());
        assert!(resolve_safe_relative_path(root, r"C:\Windows\System32").is_err());
        assert!(resolve_safe_relative_path(root, r"\\server\share\file").is_err());
        assert!(resolve_safe_relative_path(root, "/etc/passwd").is_err());
        assert!(resolve_safe_relative_path(root, "").is_err());
    }

    #[test]
    fn test_unique_dataset_stems_handle_cross_batch_and_ext_collisions() {
        let entries = vec![
            (1, "batch_001".to_string(), "frame_001.jpg".to_string()),
            (2, "batch_001".to_string(), "frame_001.png".to_string()),
            (3, "batch_002".to_string(), "frame_001.jpg".to_string()),
        ];
        let res = assign_unique_dataset_filenames(&entries);
        assert_eq!(res[0], ("batch_001_frame_001.jpg".to_string(), "batch_001_frame_001".to_string()));
        assert_eq!(res[1], ("batch_001_frame_001_m2.png".to_string(), "batch_001_frame_001_m2".to_string()));
        assert_eq!(res[2], ("batch_002_frame_001.jpg".to_string(), "batch_002_frame_001".to_string()));
    }

    #[test]
    fn test_validate_sparse_dataset_text_and_rejects_bad_cases() {
        let base = std::env::temp_dir().join(format!("3dgs_art_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let images_dir = base.join("dataset/images");
        let sparse_dir = base.join("dataset/sparse/0");
        std::fs::create_dir_all(&images_dir).unwrap();
        std::fs::create_dir_all(&sparse_dir).unwrap();

        // Create a real 16x12 PNG
        let img = image::RgbImage::new(16, 12);
        img.save(images_dir.join("b1_img1.png")).unwrap();

        std::fs::write(
            sparse_dir.join("cameras.txt"),
            "1 PINHOLE 16 12 10.0 10.0 8.0 6.0\n",
        )
        .unwrap();
        std::fs::write(
            sparse_dir.join("images.txt"),
            "1 1 0 0 0 0 0 0 1 b1_img1.png\n0 0 -1\n",
        )
        .unwrap();
        std::fs::write(
            sparse_dir.join("points3D.txt"),
            "1 0.1 0.2 1.5 255 128 64 0.42 1 0\n",
        )
        .unwrap();

        let ok = validate_sparse_dataset("run_1", &base.join("dataset"), "vggt", false, 1, 1.5, Some(1200.0));
        assert!(ok.is_ok(), "expected ok, got: {:?}", ok.err());
        let (report, snap, cam_model, _) = ok.unwrap();
        assert_eq!(cam_model, "PINHOLE");
        assert_eq!(snap.registered_images, 1);
        assert_eq!(snap.point_count, 1);
        assert!(!report.reproj_error_available);
        assert_eq!(report.mean_reproj_error, None);

        // Now test resolution mismatch rejection
        std::fs::write(
            sparse_dir.join("cameras.txt"),
            "1 PINHOLE 32 24 10.0 10.0 8.0 6.0\n",
        )
        .unwrap();
        let bad_res = validate_sparse_dataset("run_1", &base.join("dataset"), "vggt", false, 1, 1.5, None);
        assert!(bad_res.is_err());

        // Restore camera, test NaN pose rejection
        std::fs::write(
            sparse_dir.join("cameras.txt"),
            "1 PINHOLE 16 12 10.0 10.0 8.0 6.0\n",
        )
        .unwrap();
        let mut f = File::create(sparse_dir.join("images.txt")).unwrap();
        writeln!(f, "1 NaN 0 0 0 0 0 0 1 b1_img1.png\n0 0 -1").unwrap();
        let bad_pose = validate_sparse_dataset("run_1", &base.join("dataset"), "colmap", false, 1, 1.5, None);
        assert!(bad_pose.is_err());

        // Restore pose, test missing image rejection
        std::fs::write(
            sparse_dir.join("images.txt"),
            "1 1 0 0 0 0 0 0 1 missing.png\n0 0 -1\n",
        )
        .unwrap();
        let missing = validate_sparse_dataset("run_1", &base.join("dataset"), "colmap", false, 1, 1.5, None);
        assert!(missing.is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}
