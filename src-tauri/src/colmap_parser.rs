use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapCameraPose {
    pub image_id: u32,
    pub name: String,
    pub position: [f32; 3],
    pub quaternion: [f32; 4], // [qx, qy, qz, qw] camera-to-world
    pub aspect: f32,
    pub fov_y: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapSparseSnapshot {
    pub stage: String, // "snapshot" | "final"
    pub snapshot_id: String,
    pub run_id: Option<String>,
    pub project_dir: Option<String>,
    pub engine: Option<String>,
    pub registered_images: usize,
    pub total_images: usize,
    pub point_count: usize,
    pub mean_reproj_error: f64,
    pub reproj_error_available: bool,
    pub reproj_error_source: String,
    pub cameras: Vec<ColmapCameraPose>,
    pub positions: Vec<f32>,
    pub colors: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapProgressPayload {
    pub phase: String, // "feature_extraction" | "feature_matching" | "mapper" | "done"
    pub phase_label: String,
    pub phase_percent: f32,
    pub overall_percent: f32,
    pub processed: usize,
    pub total: usize,
    pub registered_images: usize,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone, Copy)]
struct CameraIntrinsics {
    aspect: f32,
    fov_y: f32,
}

fn camera_model_param_count(model_id: i32) -> Option<usize> {
    match model_id {
        0 => Some(3),  // SIMPLE_PINHOLE
        1 => Some(4),  // PINHOLE
        2 => Some(4),  // SIMPLE_RADIAL
        3 => Some(5),  // RADIAL
        4 => Some(8),  // OPENCV
        5 => Some(8),  // OPENCV_FISHEYE
        6 => Some(12), // FULL_OPENCV
        7 => Some(5),  // FOV
        8 => Some(4),  // SIMPLE_RADIAL_FISHEYE
        9 => Some(5),  // RADIAL_FISHEYE
        10 => Some(12), // THIN_PRISM_FISHEYE
        11 => Some(16), // RAD_TAN_THIN_PRISM_FISHEYE
        _ => None,
    }
}

fn intrinsics_from_params(model_id: i32, width: u64, height: u64, params: &[f64]) -> CameraIntrinsics {
    let w = (width.max(1)) as f64;
    let h = (height.max(1)) as f64;
    let aspect = (w / h) as f32;
    let fy = match model_id {
        0 | 2 | 3 | 8 | 9 => params.first().copied().unwrap_or(h),
        _ => params.get(1).copied().or_else(|| params.first().copied()).unwrap_or(h),
    };
    let fov_y = if fy > 1.0 {
        (2.0 * (h / (2.0 * fy)).atan()).clamp(0.2, 2.3) as f32
    } else {
        0.85
    };
    CameraIntrinsics { aspect, fov_y }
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

fn quat_rotate_vec(qw: f64, qx: f64, qy: f64, qz: f64, vx: f64, vy: f64, vz: f64) -> [f64; 3] {
    let ix = qw * vx + qy * vz - qz * vy;
    let iy = qw * vy + qz * vx - qx * vz;
    let iz = qw * vz + qx * vy - qy * vx;
    let iw = -qx * vx - qy * vy - qz * vz;

    [
        ix * qw + iw * -qx + iy * -qz - iz * -qy,
        iy * qw + iw * -qy + iz * -qx - ix * -qz,
        iz * qw + iw * -qz + ix * -qy - iy * -qx,
    ]
}

fn colmap_pose_to_c2w(qw: f64, qx: f64, qy: f64, qz: f64, tx: f64, ty: f64, tz: f64) -> ([f32; 3], [f32; 4]) {
    let norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    let (qw, qx, qy, qz) = if norm > 1e-12 {
        (qw / norm, qx / norm, qy / norm, qz / norm)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    // C = -R^T * t = -rotate(q*, t)
    let r = quat_rotate_vec(qw, -qx, -qy, -qz, tx, ty, tz);
    let pos = [-r[0] as f32, -r[1] as f32, -r[2] as f32];
    // Three.js quaternion [x, y, z, w] for camera-to-world (q*)
    let quat = [-qx as f32, -qy as f32, -qz as f32, qw as f32];
    (pos, quat)
}

fn parse_cameras_bin(path: &Path) -> Result<HashMap<u32, CameraIntrinsics>, String> {
    let file = File::open(path).map_err(|e| format!("打开 cameras.bin 失败: {e}"))?;
    let mut r = BufReader::new(file);
    let num_cameras = read_u64_le(&mut r).map_err(|e| format!("读取 cameras.bin 数量失败: {e}"))?;
    let mut map = HashMap::with_capacity(num_cameras.min(1024) as usize);

    for _ in 0..num_cameras {
        let camera_id = read_u32_le(&mut r).map_err(|e| format!("读取 camera_id 失败: {e}"))?;
        let model_id = read_i32_le(&mut r).map_err(|e| format!("读取 model_id 失败: {e}"))?;
        let width = read_u64_le(&mut r).map_err(|e| format!("读取 width 失败: {e}"))?;
        let height = read_u64_le(&mut r).map_err(|e| format!("读取 height 失败: {e}"))?;
        let param_count = camera_model_param_count(model_id)
            .ok_or_else(|| format!("未知的 COLMAP 相机模型 ID: {model_id}"))?;
        let mut params = Vec::with_capacity(param_count);
        for _ in 0..param_count {
            params.push(read_f64_le(&mut r).map_err(|e| format!("读取相机参数失败: {e}"))?);
        }
        map.insert(camera_id, intrinsics_from_params(model_id, width, height, &params));
    }
    Ok(map)
}

pub fn read_registered_images(model_dir: &Path) -> Result<Vec<ColmapCameraPose>, String> {
    let cameras = HashMap::new();
    if model_dir.join("images.bin").is_file() {
        parse_images_bin(&model_dir.join("images.bin"), &cameras)
    } else if model_dir.join("images.txt").is_file() {
        parse_images_txt(&model_dir.join("images.txt"), &cameras)
    } else {
        Err(format!("未找到已注册图像列表: {}", model_dir.display()))
    }
}

fn parse_images_bin(
    path: &Path,
    cameras: &HashMap<u32, CameraIntrinsics>,
) -> Result<Vec<ColmapCameraPose>, String> {
    let file = File::open(path).map_err(|e| format!("打开 images.bin 失败: {e}"))?;
    let mut r = BufReader::new(file);
    let num_images = read_u64_le(&mut r).map_err(|e| format!("读取 images.bin 数量失败: {e}"))?;
    let mut poses = Vec::with_capacity(num_images.min(4096) as usize);

    for _ in 0..num_images {
        let image_id = read_u32_le(&mut r).map_err(|e| format!("读取 image_id 失败: {e}"))?;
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

        let skip_bytes = num_pts2d
            .checked_mul(24)
            .ok_or_else(|| "points2D 数量溢出".to_string())?;
        std::io::copy(&mut r.by_ref().take(skip_bytes), &mut std::io::sink())
            .map_err(|e| format!("跳过 points2D 失败: {e}"))?;

        let (position, quaternion) = colmap_pose_to_c2w(qw, qx, qy, qz, tx, ty, tz);
        let intr = cameras.get(&camera_id).copied().unwrap_or(CameraIntrinsics {
            aspect: 1.5,
            fov_y: 0.85,
        });
        poses.push(ColmapCameraPose {
            image_id,
            name,
            position,
            quaternion,
            aspect: intr.aspect,
            fov_y: intr.fov_y,
        });
    }

    poses.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.image_id.cmp(&b.image_id)));
    Ok(poses)
}

fn parse_points3d_bin(path: &Path) -> Result<(usize, f64, bool, Vec<f32>, Vec<u8>), String> {
    let file = File::open(path).map_err(|e| format!("打开 points3D.bin 失败: {e}"))?;
    let mut r = BufReader::new(file);
    let num_points = read_u64_le(&mut r).map_err(|e| format!("读取 points3D.bin 数量失败: {e}"))? as usize;

    let max_preview = 250_000usize;
    let stride = if num_points > max_preview {
        (num_points / max_preview).max(1)
    } else {
        1
    };
    let cap = (num_points / stride).min(max_preview) + 16;
    let mut positions = Vec::with_capacity(cap * 3);
    let mut colors = Vec::with_capacity(cap * 3);
    let mut error_sum = 0.0f64;
    let mut valid_err_cnt = 0usize;

    for idx in 0..num_points {
        let _point_id = read_u64_le(&mut r).map_err(|e| format!("读取 point3D_id 失败: {e}"))?;
        let x = read_f64_le(&mut r).map_err(|e| format!("读取 x 失败: {e}"))?;
        let y = read_f64_le(&mut r).map_err(|e| format!("读取 y 失败: {e}"))?;
        let z = read_f64_le(&mut r).map_err(|e| format!("读取 z 失败: {e}"))?;
        let mut rgb = [0u8; 3];
        r.read_exact(&mut rgb).map_err(|e| format!("读取 rgb 失败: {e}"))?;
        let error = read_f64_le(&mut r).map_err(|e| format!("读取 error 失败: {e}"))?;
        let track_len = read_u64_le(&mut r).map_err(|e| format!("读取 track_length 失败: {e}"))?;

        let skip_bytes = track_len
            .checked_mul(8)
            .ok_or_else(|| "track_length 溢出".to_string())?;
        std::io::copy(&mut r.by_ref().take(skip_bytes), &mut std::io::sink())
            .map_err(|e| format!("跳过 track 失败: {e}"))?;

        if track_len > 0 && error.is_finite() && error >= 0.0 {
            error_sum += error;
            valid_err_cnt += 1;
        }
        if idx % stride == 0 && x.is_finite() && y.is_finite() && z.is_finite() {
            positions.push(x as f32);
            positions.push(y as f32);
            positions.push(z as f32);
            colors.push(rgb[0]);
            colors.push(rgb[1]);
            colors.push(rgb[2]);
        }
    }

    let (mean_error, err_avail) = if valid_err_cnt > 0 {
        (error_sum / (valid_err_cnt as f64), true)
    } else {
        (0.0, false)
    };
    Ok((num_points, mean_error, err_avail, positions, colors))
}

fn model_id_from_name(name: &str) -> i32 {
    match name {
        "SIMPLE_PINHOLE" => 0,
        "PINHOLE" => 1,
        "SIMPLE_RADIAL" => 2,
        "RADIAL" => 3,
        "OPENCV" => 4,
        "OPENCV_FISHEYE" => 5,
        "FULL_OPENCV" => 6,
        "FOV" => 7,
        "SIMPLE_RADIAL_FISHEYE" => 8,
        "RADIAL_FISHEYE" => 9,
        "THIN_PRISM_FISHEYE" => 10,
        _ => 4,
    }
}

fn parse_cameras_txt(path: &Path) -> Result<HashMap<u32, CameraIntrinsics>, String> {
    let file = File::open(path).map_err(|e| format!("打开 cameras.txt 失败: {e}"))?;
    let mut map = HashMap::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 5 {
            continue;
        }
        let camera_id: u32 = parts[0].parse().unwrap_or(0);
        let model_id = model_id_from_name(parts[1]);
        let width: u64 = parts[2].parse().unwrap_or(1920);
        let height: u64 = parts[3].parse().unwrap_or(1080);
        let params: Vec<f64> = parts[4..].iter().filter_map(|s| s.parse().ok()).collect();
        map.insert(camera_id, intrinsics_from_params(model_id, width, height, &params));
    }
    Ok(map)
}

fn parse_images_txt(
    path: &Path,
    cameras: &HashMap<u32, CameraIntrinsics>,
) -> Result<Vec<ColmapCameraPose>, String> {
    let file = File::open(path).map_err(|e| format!("打开 images.txt 失败: {e}"))?;
    let mut poses = Vec::new();
    let mut expect_points_line = false;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        if expect_points_line {
            expect_points_line = false;
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        expect_points_line = true;
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 10 {
            continue;
        }
        let image_id: u32 = parts[0].parse().unwrap_or(0);
        let qw: f64 = parts[1].parse().unwrap_or(1.0);
        let qx: f64 = parts[2].parse().unwrap_or(0.0);
        let qy: f64 = parts[3].parse().unwrap_or(0.0);
        let qz: f64 = parts[4].parse().unwrap_or(0.0);
        let tx: f64 = parts[5].parse().unwrap_or(0.0);
        let ty: f64 = parts[6].parse().unwrap_or(0.0);
        let tz: f64 = parts[7].parse().unwrap_or(0.0);
        let camera_id: u32 = parts[8].parse().unwrap_or(0);
        let name = parts[9..].join(" ");
        let (position, quaternion) = colmap_pose_to_c2w(qw, qx, qy, qz, tx, ty, tz);
        let intr = cameras.get(&camera_id).copied().unwrap_or(CameraIntrinsics {
            aspect: 1.5,
            fov_y: 0.85,
        });
        poses.push(ColmapCameraPose {
            image_id,
            name,
            position,
            quaternion,
            aspect: intr.aspect,
            fov_y: intr.fov_y,
        });
    }
    poses.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.image_id.cmp(&b.image_id)));
    Ok(poses)
}

fn parse_points3d_txt(path: &Path) -> Result<(usize, f64, bool, Vec<f32>, Vec<u8>), String> {
    let file = File::open(path).map_err(|e| format!("打开 points3D.txt 失败: {e}"))?;
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    let mut count = 0usize;
    let mut error_sum = 0.0f64;
    let mut valid_err_cnt = 0usize;

    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 8 {
            continue;
        }
        let x: f32 = parts[1].parse().unwrap_or(0.0);
        let y: f32 = parts[2].parse().unwrap_or(0.0);
        let z: f32 = parts[3].parse().unwrap_or(0.0);
        let r: u8 = parts[4].parse().unwrap_or(200);
        let g: u8 = parts[5].parse().unwrap_or(200);
        let b: u8 = parts[6].parse().unwrap_or(200);
        let err: f64 = parts[7].parse().unwrap_or(-1.0);
        let has_track = parts.len() >= 10;
        if has_track && err.is_finite() && err >= 0.0 {
            error_sum += err;
            valid_err_cnt += 1;
        }
        if x.is_finite() && y.is_finite() && z.is_finite() {
            positions.push(x);
            positions.push(y);
            positions.push(z);
            colors.push(r);
            colors.push(g);
            colors.push(b);
            count += 1;
        }
    }
    let (mean_error, err_avail) = if valid_err_cnt > 0 {
        (error_sum / (valid_err_cnt as f64), true)
    } else {
        (0.0, false)
    };
    Ok((count, mean_error, err_avail, positions, colors))
}

pub fn parse_sparse_model_dir(
    model_dir: &Path,
    stage: &str,
    snapshot_id: &str,
    total_images: usize,
) -> Result<ColmapSparseSnapshot, String> {
    let cameras_bin = model_dir.join("cameras.bin");
    let images_bin = model_dir.join("images.bin");
    let points_bin = model_dir.join("points3D.bin");

    let (cameras, poses, (point_count, mean_reproj_error, reproj_error_available, positions, colors)) =
        if cameras_bin.is_file() && images_bin.is_file() && points_bin.is_file() {
            let cams = parse_cameras_bin(&cameras_bin)?;
            let imgs = parse_images_bin(&images_bin, &cams)?;
            let pts = parse_points3d_bin(&points_bin)?;
            (cams, imgs, pts)
        } else {
            let cameras_txt = model_dir.join("cameras.txt");
            let images_txt = model_dir.join("images.txt");
            let points_txt = model_dir.join("points3D.txt");
            if cameras_txt.is_file() && images_txt.is_file() && points_txt.is_file() {
                let cams = parse_cameras_txt(&cameras_txt)?;
                let imgs = parse_images_txt(&images_txt, &cams)?;
                let pts = parse_points3d_txt(&points_txt)?;
                (cams, imgs, pts)
            } else {
                return Err(format!("目录 {} 下未找到完整的 COLMAP 模型文件", model_dir.display()));
            }
        };

    let _ = cameras;
    let registered_images = poses.len();
    let total = if total_images > 0 {
        total_images
    } else {
        registered_images
    };

    Ok(ColmapSparseSnapshot {
        stage: stage.to_string(),
        snapshot_id: snapshot_id.to_string(),
        run_id: None,
        project_dir: None,
        engine: None,
        registered_images,
        total_images: total,
        point_count,
        mean_reproj_error,
        reproj_error_available,
        reproj_error_source: if reproj_error_available {
            "observations".to_string()
        } else {
            "unavailable".to_string()
        },
        cameras: poses,
        positions,
        colors,
    })
}

pub fn find_latest_snapshot_dir(snapshot_root: &Path) -> Option<(PathBuf, String, SystemTime)> {
    if !snapshot_root.is_dir() {
        return None;
    }

    let mut candidates: Vec<(PathBuf, String, SystemTime)> = Vec::new();
    let check_dir = |dir: &Path, id: String, out: &mut Vec<(PathBuf, String, SystemTime)>| {
        let cam = dir.join("cameras.bin");
        let img = dir.join("images.bin");
        let pts = dir.join("points3D.bin");
        if cam.is_file() && img.is_file() && pts.is_file() {
            if let (Ok(m_img), Ok(m_pts)) = (img.metadata(), pts.metadata()) {
                if m_img.len() >= 8 && m_pts.len() >= 8 {
                    let mtime = m_pts
                        .modified()
                        .or_else(|_| m_img.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    out.push((dir.to_path_buf(), id, mtime));
                }
            }
        }
    };

    check_dir(snapshot_root, "root".to_string(), &mut candidates);
    if let Ok(entries) = std::fs::read_dir(snapshot_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("snap")
                    .to_string();
                check_dir(&p, name, &mut candidates);
            }
        }
    }

    candidates.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.cmp(&b.1)));
    candidates.pop()
}

pub fn load_sparse_snapshot_from_dataset_dir(dataset_dir: &Path) -> Result<ColmapSparseSnapshot, String> {
    let images_dir = dataset_dir.join("images");
    let total_images = std::fs::read_dir(&images_dir)
        .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
        .unwrap_or(0);

    let sparse_root = dataset_dir.join("sparse");
    if sparse_root.is_dir() {
        let mut best: Option<ColmapSparseSnapshot> = None;
        if let Ok(entries) = std::fs::read_dir(&sparse_root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let id = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("0")
                        .to_string();
                    if let Ok(snap) = parse_sparse_model_dir(&p, "final", &id, total_images) {
                        let better = match &best {
                            Some(b) => {
                                (snap.registered_images, snap.point_count)
                                    > (b.registered_images, b.point_count)
                            }
                            None => true,
                        };
                        if better {
                            best = Some(snap);
                        }
                    }
                }
            }
        }
        if let Some(b) = best {
            return Ok(b);
        }
        return parse_sparse_model_dir(&sparse_root, "final", "sparse", total_images);
    }
    Err("尚未生成稀疏几何重建结果".to_string())
}

#[allow(dead_code)]
pub fn load_project_sparse_snapshot(project_dir: &Path) -> Result<ColmapSparseSnapshot, String> {
    load_sparse_snapshot_from_dataset_dir(&project_dir.join("reconstruction/colmap"))
}

pub fn promote_largest_sparse_model_in_dir(dataset_dir: &Path) -> Result<ColmapSparseSnapshot, String> {
    let best = load_sparse_snapshot_from_dataset_dir(dataset_dir)?;
    if best.snapshot_id != "0" && best.snapshot_id != "sparse" {
        let sparse_root = dataset_dir.join("sparse");
        let best_dir = sparse_root.join(&best.snapshot_id);
        let zero_dir = sparse_root.join("0");
        let tmp_dir = sparse_root.join("_swap_tmp");
        if best_dir.is_dir() {
            if zero_dir.is_dir() {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                if std::fs::rename(&zero_dir, &tmp_dir).is_ok() {
                    if std::fs::rename(&best_dir, &zero_dir).is_ok() {
                        let _ = std::fs::rename(&tmp_dir, &best_dir);
                    } else {
                        let _ = std::fs::rename(&tmp_dir, &zero_dir);
                    }
                }
            } else {
                let _ = std::fs::rename(&best_dir, &zero_dir);
            }
        }
    }
    Ok(best)
}

#[allow(dead_code)]
pub fn promote_largest_sparse_model(project_dir: &Path) -> Result<ColmapSparseSnapshot, String> {
    promote_largest_sparse_model_in_dir(&project_dir.join("reconstruction/colmap"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_sample_bin_model(dir: &Path) {
        use std::io::Write;
        std::fs::create_dir_all(dir).unwrap();
        // cameras.bin: 1 PINHOLE camera (id=1, model=1, w=640, h=480, params=[500,500,320,240])
        let mut cam = std::fs::File::create(dir.join("cameras.bin")).unwrap();
        cam.write_all(&1u64.to_le_bytes()).unwrap();
        cam.write_all(&1u32.to_le_bytes()).unwrap();
        cam.write_all(&1i32.to_le_bytes()).unwrap();
        cam.write_all(&640u64.to_le_bytes()).unwrap();
        cam.write_all(&480u64.to_le_bytes()).unwrap();
        for v in [500.0f64, 500.0, 320.0, 240.0] {
            cam.write_all(&v.to_le_bytes()).unwrap();
        }

        // images.bin: 1 image
        let mut img = std::fs::File::create(dir.join("images.bin")).unwrap();
        img.write_all(&1u64.to_le_bytes()).unwrap();
        img.write_all(&1u32.to_le_bytes()).unwrap();
        for v in [1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
            img.write_all(&v.to_le_bytes()).unwrap();
        }
        img.write_all(&1u32.to_le_bytes()).unwrap();
        img.write_all(b"frame_001.jpg\0").unwrap();
        img.write_all(&0u64.to_le_bytes()).unwrap();

        // points3D.bin: 1 point with 1 track
        let mut pts = std::fs::File::create(dir.join("points3D.bin")).unwrap();
        pts.write_all(&1u64.to_le_bytes()).unwrap();
        pts.write_all(&1u64.to_le_bytes()).unwrap();
        for v in [0.1f64, 0.2, 2.0] {
            pts.write_all(&v.to_le_bytes()).unwrap();
        }
        pts.write_all(&[10u8, 20, 30]).unwrap();
        pts.write_all(&0.5f64.to_le_bytes()).unwrap();
        pts.write_all(&1u64.to_le_bytes()).unwrap();
        pts.write_all(&1u32.to_le_bytes()).unwrap();
        pts.write_all(&0u32.to_le_bytes()).unwrap();
    }

    #[test]
    fn test_parse_sparse_bin_and_txt_and_subdirs() {
        let base = std::env::temp_dir().join(format!("3dgs_colmap_parser_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        // Case 1: binary under sparse/0
        let ds1 = base.join("ds1");
        write_sample_bin_model(&ds1.join("sparse/0"));
        let s1 = load_sparse_snapshot_from_dataset_dir(&ds1).unwrap();
        assert_eq!(s1.registered_images, 1);
        assert_eq!(s1.point_count, 1);
        assert!(s1.reproj_error_available);
        assert!((s1.mean_reproj_error - 0.5).abs() < 1e-6);

        // Case 2: text directly under sparse/
        let ds2 = base.join("ds2");
        std::fs::create_dir_all(ds2.join("sparse")).unwrap();
        std::fs::write(ds2.join("sparse/cameras.txt"), "1 PINHOLE 640 480 500 500 320 240\n").unwrap();
        std::fs::write(ds2.join("sparse/images.txt"), "1 1 0 0 0 0 0 1 1 img.jpg\n0 0 -1\n").unwrap();
        std::fs::write(ds2.join("sparse/points3D.txt"), "1 0 0 2 255 255 255 0\n").unwrap();
        let s2 = load_sparse_snapshot_from_dataset_dir(&ds2).unwrap();
        assert_eq!(s2.snapshot_id, "sparse");
        assert!(!s2.reproj_error_available); // no track entries -> unavailable

        let _ = std::fs::remove_dir_all(&base);
    }
}
