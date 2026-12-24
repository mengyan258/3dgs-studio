//! LS-P0-06: Coarse-model depth & opacity rendering, per-block supervision mask
//! generation, view fine-filtering, and occlusion / low-confidence diagnostics.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use image::{GrayImage, ImageBuffer};
use serde::{Deserialize, Serialize};

use super::colmap_observations::{ColmapCamera, ColmapCameraModel, ColmapImage, ColmapObservationModel};
use super::dataset_split::GlobalDatasetSplit;
use super::geometry_frame::quat_to_rot_matrix;
use super::partition::{Bounds3D, CoreBounds, PlanBlock};

/// Coarse Gaussian primitive extracted from `coarse.ply` for CPU depth/opacity estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoarseGaussian {
    pub xyz: [f64; 3],
    pub radius: f64,
    pub opacity: f64,
}

/// Confidence classification of coarse-model depth at a pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarsePixelConfidence {
    Reliable,
    LowOpacity,
    MixedDepth,
}

/// Per-pixel coarse depth estimate at supervision resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoarseDepthPixel {
    pub dominant_depth: f64,
    pub total_alpha: f64,
    pub depth_std: f64,
    pub confidence: CoarsePixelConfidence,
}

/// Coarse depth + opacity map for a single training view.
#[derive(Debug, Clone)]
pub struct CoarseDepthMap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<CoarseDepthPixel>,
}

/// Configuration for block supervision mask synthesis and view fine-filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct SupervisionConfig {
    pub coarse_eval_max_side: u32,
    pub min_coarse_opacity: f64,
    pub max_depth_spread_ratio: f64,
    pub min_effective_weight_ratio: f64,
    pub wide_fov_min_effective_pixels: usize,
}

impl Default for SupervisionConfig {
    fn default() -> Self {
        Self {
            coarse_eval_max_side: 160,
            min_coarse_opacity: 0.25,
            max_depth_spread_ratio: 0.35,
            min_effective_weight_ratio: 0.01,
            wide_fov_min_effective_pixels: 1024,
        }
    }
}

/// Per-view supervision, occlusion, and fine-filtering report for a specific block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockViewSupervisionReport {
    pub block_id: String,
    pub image_id: u32,
    pub name: String,
    pub retained: bool,
    pub effective_weight_ratio: f64,
    pub effective_pixel_sum: f64,
    pub core_pixel_ratio: f64,
    pub grid_coverage_ratio: f64,
    pub occluded_pixel_ratio: f64,
    pub low_confidence_pixel_ratio: f64,
    pub user_mask_zero_ratio: f64,
    pub low_confidence_flagged: bool,
    pub mask_output_path: Option<String>,
    pub reason: String,
}

/// Aggregate block supervision summary across all candidate training views.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockSupervisionSummary {
    pub block_id: String,
    pub retained_image_ids: Vec<u32>,
    pub skipped_image_ids: Vec<u32>,
    pub views: Vec<BlockViewSupervisionReport>,
}

/// Load world-space `CoarseGaussian` entries from an ASCII or little-endian binary `.ply`.
pub fn load_coarse_gaussians_from_ply(ply_path: &Path) -> Result<Vec<CoarseGaussian>, String> {
    let file = File::open(ply_path).map_err(|e| format!("打开粗模 PLY 失败: {e}"))?;
    let mut reader = BufReader::new(file);

    let mut header_lines = Vec::new();
    let mut vertex_count = 0usize;
    let mut is_binary_le = false;
    let mut props: Vec<String> = Vec::new();
    let mut in_vertex = false;

    loop {
        let mut line_bytes = Vec::new();
        let n = std::io::BufRead::read_until(&mut reader, b'\n', &mut line_bytes)
            .map_err(|e| format!("读取 PLY 头失败: {e}"))?;
        if n == 0 {
            return Err("PLY 头未以 end_header 结束".to_string());
        }
        let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
        if line == "end_header" {
            break;
        }
        if line.starts_with("format binary_little_endian") {
            is_binary_le = true;
        } else if let Some(rest) = line.strip_prefix("element ") {
            let mut parts = rest.split_whitespace();
            let elem = parts.next().unwrap_or("");
            in_vertex = elem == "vertex";
            if in_vertex {
                vertex_count = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| "PLY vertex 计数无效".to_string())?;
            }
        } else if in_vertex && line.starts_with("property ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 && parts[1] == "float" {
                props.push(parts[2].to_string());
            } else {
                return Err(format!("粗模 PLY 仅支持 float 顶点属性，实际: {line}"));
            }
        }
        header_lines.push(line);
    }

    let idx_of = |name: &str| props.iter().position(|p| p == name);
    let ix = idx_of("x").ok_or("PLY 缺少 x 属性")?;
    let iy = idx_of("y").ok_or("PLY 缺少 y 属性")?;
    let iz = idx_of("z").ok_or("PLY 缺少 z 属性")?;
    let is0 = idx_of("scale_0").ok_or("PLY 缺少 scale_0 属性")?;
    let is1 = idx_of("scale_1").ok_or("PLY 缺少 scale_1 属性")?;
    let is2 = idx_of("scale_2").ok_or("PLY 缺少 scale_2 属性")?;
    let io = idx_of("opacity").ok_or("PLY 缺少 opacity 属性")?;

    let mut out = Vec::with_capacity(vertex_count.min(500_000));
    if is_binary_le {
        let mut row = vec![0u8; props.len() * 4];
        for _ in 0..vertex_count {
            reader
                .read_exact(&mut row)
                .map_err(|e| format!("读取二进制 PLY 顶点失败: {e}"))?;
            let get = |idx: usize| -> f64 {
                let b = idx * 4;
                f32::from_le_bytes([row[b], row[b + 1], row[b + 2], row[b + 3]]) as f64
            };
            let s = get(is0).max(get(is1)).max(get(is2)).exp().clamp(1e-4, 10.0);
            let opacity = 1.0 / (1.0 + (-get(io)).exp());
            out.push(CoarseGaussian {
                xyz: [get(ix), get(iy), get(iz)],
                radius: s,
                opacity,
            });
        }
    } else {
        let mut text = String::new();
        reader
            .read_to_string(&mut text)
            .map_err(|e| format!("读取 ASCII PLY 失败: {e}"))?;
        for line in text.lines().take(vertex_count) {
            let vals: Vec<f64> = line
                .split_whitespace()
                .filter_map(|t| t.parse::<f64>().ok())
                .collect();
            if vals.len() < props.len() {
                return Err("ASCII PLY 顶点字段不足".to_string());
            }
            let s = vals[is0].max(vals[is1]).max(vals[is2]).exp().clamp(1e-4, 10.0);
            let opacity = 1.0 / (1.0 + (-vals[io]).exp());
            out.push(CoarseGaussian {
                xyz: [vals[ix], vals[iy], vals[iz]],
                radius: s,
                opacity,
            });
        }
    }
    Ok(out)
}

fn pinhole_focal_and_pp(cam: &ColmapCamera) -> Result<(f64, f64, f64, f64), String> {
    match cam.model {
        ColmapCameraModel::SimplePinhole | ColmapCameraModel::SimpleRadial | ColmapCameraModel::Radial => {
            Ok((cam.params[0], cam.params[0], cam.params[1], cam.params[2]))
        }
        ColmapCameraModel::Pinhole | ColmapCameraModel::OpenCv | ColmapCameraModel::FullOpenCv => {
            Ok((cam.params[0], cam.params[1], cam.params[2], cam.params[3]))
        }
        other => Err(format!("粗模深度反投影暂不支持镜头模型 {}", other.as_str())),
    }
}

/// Render a CPU coarse depth and opacity map for one view from `CoarseGaussian`s.
pub fn render_coarse_depth_map(
    gaussians: &[CoarseGaussian],
    cam: &ColmapCamera,
    img: &ColmapImage,
    cfg: &SupervisionConfig,
) -> Result<CoarseDepthMap, String> {
    let (fx0, fy0, cx0, cy0) = pinhole_focal_and_pp(cam)?;
    let max_dim = cam.width.max(cam.height).max(1);
    let scale = if max_dim > cfg.coarse_eval_max_side {
        cfg.coarse_eval_max_side as f64 / max_dim as f64
    } else {
        1.0
    };
    let sw = ((cam.width as f64 * scale).round() as u32).max(1);
    let sh = ((cam.height as f64 * scale).round() as u32).max(1);
    let sx = sw as f64 / cam.width as f64;
    let sy = sh as f64 / cam.height as f64;
    let (fx, fy, cx, cy) = (fx0 * sx, fy0 * sy, cx0 * sx, cy0 * sy);

    let r = quat_to_rot_matrix(img.qvec)?;
    let t = img.tvec;

    struct ProjectedSplat {
        u: f64,
        v: f64,
        z: f64,
        rad: f64,
        opacity: f64,
    }

    let mut projected = Vec::new();
    for g in gaussians {
        let xc = r[0][0] * g.xyz[0] + r[0][1] * g.xyz[1] + r[0][2] * g.xyz[2] + t[0];
        let yc = r[1][0] * g.xyz[0] + r[1][1] * g.xyz[1] + r[1][2] * g.xyz[2] + t[1];
        let zc = r[2][0] * g.xyz[0] + r[2][1] * g.xyz[1] + r[2][2] * g.xyz[2] + t[2];
        if zc <= 1e-4 {
            continue;
        }
        let u = fx * (xc / zc) + cx;
        let v = fy * (yc / zc) + cy;
        let rad = ((g.radius * fx.max(fy)) / zc).clamp(0.75, 24.0);
        if u + rad < 0.0 || u - rad >= sw as f64 || v + rad < 0.0 || v - rad >= sh as f64 {
            continue;
        }
        projected.push(ProjectedSplat {
            u,
            v,
            z: zc,
            rad,
            opacity: g.opacity.clamp(0.0, 1.0),
        });
    }
    projected.sort_by(|a, b| a.z.total_cmp(&b.z));

    #[derive(Clone, Default)]
    struct Accum {
        transmittance: f64,
        w_sum: f64,
        wz_sum: f64,
        wz2_sum: f64,
        best_w: f64,
        best_z: f64,
    }

    let mut accums = vec![
        Accum {
            transmittance: 1.0,
            ..Accum::default()
        };
        (sw * sh) as usize
    ];

    for sp in &projected {
        let x0 = (sp.u - sp.rad).floor().max(0.0) as u32;
        let x1 = (sp.u + sp.rad).ceil().min((sw - 1) as f64) as u32;
        let y0 = (sp.v - sp.rad).floor().max(0.0) as u32;
        let y1 = (sp.v + sp.rad).ceil().min((sh - 1) as f64) as u32;
        let inv_2sig2 = 2.0 / (sp.rad * sp.rad).max(1e-6);

        for py in y0..=y1 {
            for px in x0..=x1 {
                let acc = &mut accums[(py * sw + px) as usize];
                if acc.transmittance < 0.01 {
                    continue;
                }
                let dx = (px as f64 + 0.5) - sp.u;
                let dy = (py as f64 + 0.5) - sp.v;
                let d2 = dx * dx + dy * dy;
                if d2 > sp.rad * sp.rad {
                    continue;
                }
                let a = (sp.opacity * (-d2 * inv_2sig2).exp()).clamp(0.0, 0.99);
                if a < 1e-3 {
                    continue;
                }
                let w = acc.transmittance * a;
                acc.transmittance *= 1.0 - a;
                acc.w_sum += w;
                acc.wz_sum += w * sp.z;
                acc.wz2_sum += w * sp.z * sp.z;
                if w > acc.best_w {
                    acc.best_w = w;
                    acc.best_z = sp.z;
                }
            }
        }
    }

    let pixels = accums
        .into_iter()
        .map(|acc| {
            let total_alpha = (1.0 - acc.transmittance).clamp(0.0, 1.0);
            if acc.w_sum <= 1e-6 || total_alpha < cfg.min_coarse_opacity {
                let dom = if acc.w_sum > 1e-6 { acc.best_z } else { 0.0 };
                CoarseDepthPixel {
                    dominant_depth: dom,
                    total_alpha,
                    depth_std: 0.0,
                    confidence: CoarsePixelConfidence::LowOpacity,
                }
            } else {
                let mean_z = acc.wz_sum / acc.w_sum;
                let var_z = (acc.wz2_sum / acc.w_sum - mean_z * mean_z).max(0.0);
                let depth_std = var_z.sqrt();
                let spread_ratio = depth_std / mean_z.max(1e-6);
                let confidence = if spread_ratio > cfg.max_depth_spread_ratio {
                    CoarsePixelConfidence::MixedDepth
                } else {
                    CoarsePixelConfidence::Reliable
                };
                CoarseDepthPixel {
                    dominant_depth: acc.best_z,
                    total_alpha,
                    depth_std,
                    confidence,
                }
            }
        })
        .collect();

    Ok(CoarseDepthMap {
        width: sw,
        height: sh,
        pixels,
    })
}

fn backproject_world_point(
    cam: &ColmapCamera,
    rot_w2c: &[[f64; 3]; 3],
    tvec: [f64; 3],
    u: f64,
    v: f64,
    depth: f64,
) -> Result<[f64; 3], String> {
    let (fx, fy, cx, cy) = pinhole_focal_and_pp(cam)?;
    let xc = ((u - cx) / fx) * depth;
    let yc = ((v - cy) / fy) * depth;
    let zc = depth;
    // X_world = R^T * (X_cam - t)
    let dx = xc - tvec[0];
    let dy = yc - tvec[1];
    let dz = zc - tvec[2];
    Ok([
        rot_w2c[0][0] * dx + rot_w2c[1][0] * dy + rot_w2c[2][0] * dz,
        rot_w2c[0][1] * dx + rot_w2c[1][1] * dy + rot_w2c[2][1] * dz,
        rot_w2c[0][2] * dx + rot_w2c[1][2] * dy + rot_w2c[2][2] * dz,
    ])
}

/// Spatial block weight: 1.0 in core, smoothstep feather to 0.0 across overlap band, 0.0 outside.
fn spatial_block_weight(core: &CoreBounds, expanded: &Bounds3D, world_xyz: [f64; 3]) -> f64 {
    if core.contains(world_xyz) {
        return 1.0;
    }
    if !expanded.contains_closed(world_xyz) {
        return 0.0;
    }
    let mut t = 0.0f64;
    for a in 0..3 {
        if world_xyz[a] < core.bounds.min[a] {
            let band = (core.bounds.min[a] - expanded.min[a]).max(1e-9);
            t = t.max((core.bounds.min[a] - world_xyz[a]) / band);
        } else if world_xyz[a] >= core.bounds.max[a] {
            let band = (expanded.max[a] - core.bounds.max[a]).max(1e-9);
            t = t.max((world_xyz[a] - core.bounds.max[a]) / band);
        }
    }
    let t = t.clamp(0.0, 1.0);
    // Smoothstep falloff: 1 at core edge -> 0 at outer overlap edge.
    1.0 - (3.0 * t * t - 2.0 * t * t * t)
}

fn load_validated_user_mask(
    mask_path: &Path,
    expected_w: u32,
    expected_h: u32,
) -> Result<Vec<f64>, String> {
    let img = image::open(mask_path)
        .map_err(|e| format!("读取用户 Mask 失败 ({}): {e}", mask_path.display()))?;
    if img.width() != expected_w || img.height() != expected_h {
        return Err(format!(
            "Mask {} 尺寸 ({}x{}) 与图像尺寸 ({}x{}) 不一致",
            mask_path.display(),
            img.width(),
            img.height(),
            expected_w,
            expected_h
        ));
    }
    let gray = img.into_luma8();
    Ok(gray.pixels().map(|p| p.0[0] as f64 / 255.0).collect())
}

/// Generate independent per-block supervision masks and view fine-filtering reports.
pub fn generate_block_supervision(
    block: &PlanBlock,
    model: &ColmapObservationModel,
    split: &GlobalDatasetSplit,
    coarse_gaussians: &[CoarseGaussian],
    user_masks_by_image_id: &HashMap<u32, PathBuf>,
    out_masks_dir: &Path,
    cfg: &SupervisionConfig,
) -> Result<BlockSupervisionSummary, String> {
    generate_block_supervision_with_progress(
        block, model, split, coarse_gaussians, user_masks_by_image_id, out_masks_dir, cfg,
        |_, _, _| {},
    )
}

pub(super) enum SupervisionStage {
    CheckingViews,
    WritingMasks,
}

pub(super) fn generate_block_supervision_with_progress(
    block: &PlanBlock,
    model: &ColmapObservationModel,
    split: &GlobalDatasetSplit,
    coarse_gaussians: &[CoarseGaussian],
    user_masks_by_image_id: &HashMap<u32, PathBuf>,
    out_masks_dir: &Path,
    cfg: &SupervisionConfig,
    mut report_progress: impl FnMut(SupervisionStage, usize, usize),
) -> Result<BlockSupervisionSummary, String> {
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        model.cameras.iter().map(|c| (c.camera_id, c)).collect();
    let img_by_id: HashMap<u32, &ColmapImage> =
        model.images.iter().map(|i| (i.image_id, i)).collect();

    std::fs::create_dir_all(out_masks_dir)
        .map_err(|e| format!("创建块 Mask 输出目录失败: {e}"))?;

    struct PendingView {
        report: BlockViewSupervisionReport,
        grid_mask: u64,
        out_path: PathBuf,
        bytes: Vec<u8>,
        w: u32,
        h: u32,
    }

    let mut pending: Vec<PendingView> = Vec::new();
    let block_center = block.core_bounds.bounds.center();

    let total_views = block.train_image_ids.len();
    report_progress(SupervisionStage::CheckingViews, 0, total_views);
    for (index, &image_id) in block.train_image_ids.iter().enumerate() {
        let img = img_by_id
            .get(&image_id)
            .copied()
            .ok_or_else(|| format!("块 {} 引用了未知训练图 {image_id}", block.block_id))?;
        let cam = cam_by_id
            .get(&img.camera_id)
            .copied()
            .ok_or_else(|| format!("图像 {image_id} 引用了未知相机 {}", img.camera_id))?;

        let user_mask = if let Some(mpath) = user_masks_by_image_id.get(&image_id) {
            Some(load_validated_user_mask(mpath, cam.width, cam.height)?)
        } else {
            None
        };

        let depth_map = render_coarse_depth_map(coarse_gaussians, cam, img, cfg)?;
        let rot_w2c = quat_to_rot_matrix(img.qvec)?;
        let cam_center = {
            let mut c = [0.0; 3];
            for a in 0..3 {
                c[a] = -(rot_w2c[0][a] * img.tvec[0]
                    + rot_w2c[1][a] * img.tvec[1]
                    + rot_w2c[2][a] * img.tvec[2]);
            }
            c
        };
        let dist_to_block = ((block_center[0] - cam_center[0]).powi(2)
            + (block_center[1] - cam_center[1]).powi(2)
            + (block_center[2] - cam_center[2]).powi(2))
        .sqrt();

        let (w, h) = (cam.width, cam.height);
        let total_px = (w * h) as f64;
        let mut out_bytes = vec![0u8; (w * h) as usize];
        let mut weight_sum = 0.0f64;
        let mut core_px = 0usize;
        let mut occluded_px = 0usize;
        let mut low_conf_px = 0usize;
        let mut user_zero_px = 0usize;
        let mut grid_weights = [0.0f64; 64];
        let mut grid_counts = [0usize; 64];

        for py in 0..h {
            let sy = ((py as f64 + 0.5) / h as f64 * depth_map.height as f64)
                .floor()
                .clamp(0.0, (depth_map.height - 1) as f64) as u32;
            for px in 0..w {
                let sx = ((px as f64 + 0.5) / w as f64 * depth_map.width as f64)
                    .floor()
                    .clamp(0.0, (depth_map.width - 1) as f64) as u32;
                let idx = (py * w + px) as usize;
                let u_w = user_mask.as_ref().map_or(1.0, |m| m[idx]);
                if u_w <= 1e-6 {
                    user_zero_px += 1;
                    out_bytes[idx] = 0;
                    continue;
                }

                let cpx = depth_map.pixels[(sy * depth_map.width + sx) as usize];
                let b_w = match cpx.confidence {
                    CoarsePixelConfidence::LowOpacity => {
                        low_conf_px += 1;
                        // Unseen by coarse model: keep conservative weight if depth sample exists inside block, else 0.
                        if cpx.dominant_depth > 1e-4 {
                            let xyz = backproject_world_point(
                                cam,
                                &rot_w2c,
                                img.tvec,
                                px as f64 + 0.5,
                                py as f64 + 0.5,
                                cpx.dominant_depth,
                            )?;
                            if block.core_bounds.contains(xyz) {
                                core_px += 1;
                            }
                            spatial_block_weight(&block.core_bounds, &block.expanded_bounds, xyz)
                        } else {
                            0.0
                        }
                    }
                    CoarsePixelConfidence::MixedDepth => {
                        low_conf_px += 1;
                        let xyz = backproject_world_point(
                            cam,
                            &rot_w2c,
                            img.tvec,
                            px as f64 + 0.5,
                            py as f64 + 0.5,
                            cpx.dominant_depth,
                        )?;
                        if block.core_bounds.contains(xyz) {
                            core_px += 1;
                        }
                        spatial_block_weight(&block.core_bounds, &block.expanded_bounds, xyz)
                    }
                    CoarsePixelConfidence::Reliable => {
                        let xyz = backproject_world_point(
                            cam,
                            &rot_w2c,
                            img.tvec,
                            px as f64 + 0.5,
                            py as f64 + 0.5,
                            cpx.dominant_depth,
                        )?;
                        if block.core_bounds.contains(xyz) {
                            core_px += 1;
                        }
                        let sw = spatial_block_weight(&block.core_bounds, &block.expanded_bounds, xyz);
                        if sw <= 1e-6 && cpx.dominant_depth < dist_to_block {
                            occluded_px += 1;
                        }
                        sw
                    }
                };

                let final_w = (u_w * b_w).clamp(0.0, 1.0);
                weight_sum += final_w;
                out_bytes[idx] = (final_w * 255.0).round() as u8;

                let gx = ((px * 8) / w.max(1)).min(7) as usize;
                let gy = ((py * 8) / h.max(1)).min(7) as usize;
                let cell = gy * 8 + gx;
                grid_weights[cell] += final_w;
                grid_counts[cell] += 1;
            }
        }

        let mut grid_mask = 0u64;
        let mut covered_cells = 0usize;
        for c in 0..64 {
            if grid_counts[c] > 0 && (grid_weights[c] / grid_counts[c] as f64) > 0.05 {
                grid_mask |= 1u64 << c;
                covered_cells += 1;
            }
        }

        let effective_weight_ratio = weight_sum / total_px;
        let core_pixel_ratio = core_px as f64 / total_px;
        let grid_coverage_ratio = covered_cells as f64 / 64.0;
        let occluded_pixel_ratio = occluded_px as f64 / total_px;
        let low_confidence_pixel_ratio = low_conf_px as f64 / total_px;
        let user_mask_zero_ratio = user_zero_px as f64 / total_px;
        let low_confidence_flagged = low_confidence_pixel_ratio > 0.25;

        let wide_fov_keep = weight_sum >= cfg.wide_fov_min_effective_pixels as f64 && covered_cells > 0;
        let (retained, reason) = if user_zero_px == (w * h) as usize {
            (false, "用户 Mask 为全黑，已跳过该训练视角".to_string())
        } else if effective_weight_ratio < cfg.min_effective_weight_ratio && !wide_fov_keep {
            if occluded_pixel_ratio > 0.5 {
                (false, format!("前景遮挡占比 {:.1}% 且有效监督不足，已剔除", occluded_pixel_ratio * 100.0))
            } else {
                (false, format!("有效监督权重占比 {:.2}% 过低，已跳过", effective_weight_ratio * 100.0))
            }
        } else if effective_weight_ratio < cfg.min_effective_weight_ratio && wide_fov_keep {
            (true, format!("宽视野保留：绝对有效像素 {:.0}，网格覆盖 {:.1}%", weight_sum, grid_coverage_ratio * 100.0))
        } else if low_confidence_flagged {
            (true, format!("保留（含 {:.1}% 低置信度像素：粗模稀疏或透明混叠，已标定复核）", low_confidence_pixel_ratio * 100.0))
        } else {
            (true, format!("有效监督 {:.1}%，核心区占比 {:.1}%", effective_weight_ratio * 100.0, core_pixel_ratio * 100.0))
        };

        let stem = Path::new(&img.name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("frame");
        let mut out_path = out_masks_dir.to_path_buf();
        if let Some(parent) = Path::new(&img.name).parent() {
            if !parent.as_os_str().is_empty() {
                out_path = out_path.join(parent);
            }
        }
        out_path = out_path.join(format!("{stem}.png"));

        pending.push(PendingView {
            report: BlockViewSupervisionReport {
                block_id: block.block_id.clone(),
                image_id,
                name: img.name.clone(),
                retained,
                effective_weight_ratio,
                effective_pixel_sum: weight_sum,
                core_pixel_ratio,
                grid_coverage_ratio,
                occluded_pixel_ratio,
                low_confidence_pixel_ratio,
                user_mask_zero_ratio,
                low_confidence_flagged,
                mask_output_path: retained.then(|| out_path.to_string_lossy().to_string()),
                reason,
            },
            grid_mask,
            out_path,
            bytes: out_bytes,
            w,
            h,
        });
        report_progress(SupervisionStage::CheckingViews, index + 1, total_views);
    }

    // Deduplicate redundant near-duplicate frames within the same FrameGroup if they add no uncovered grid cells.
    let mut group_by_img: BTreeMap<u32, u32> = BTreeMap::new();
    for g in &split.groups {
        for &id in &g.image_ids {
            group_by_img.insert(id, g.group_id);
        }
    }
    let mut indices_by_group: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, pv) in pending.iter().enumerate() {
        if pv.report.retained {
            if let Some(&gid) = group_by_img.get(&pv.report.image_id) {
                indices_by_group.entry(gid).or_default().push(idx);
            }
        }
    }
    for indices in indices_by_group.values_mut() {
        if indices.len() <= 1 {
            continue;
        }
        indices.sort_by(|&a, &b| {
            pending[b]
                .report
                .effective_weight_ratio
                .total_cmp(&pending[a].report.effective_weight_ratio)
                .then_with(|| pending[a].report.image_id.cmp(&pending[b].report.image_id))
        });
        let mut union_mask = 0u64;
        for (pos, &idx) in indices.iter().enumerate() {
            let gm = pending[idx].grid_mask;
            if pos > 0 && (gm & !union_mask) == 0 {
                pending[idx].report.retained = false;
                pending[idx].report.mask_output_path = None;
                pending[idx].report.reason = "近重复帧且未补充新的网格覆盖区域，已去冗余跳过".to_string();
            } else {
                union_mask |= gm;
            }
        }
    }

    let mut retained_image_ids = Vec::new();
    let mut skipped_image_ids = Vec::new();
    let mut views = Vec::with_capacity(pending.len());
    let total_masks = pending.iter().filter(|view| view.report.retained).count();
    report_progress(SupervisionStage::WritingMasks, 0, total_masks);

    for pv in pending {
        if pv.report.retained {
            if let Some(parent) = pv.out_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建 Mask 子目录失败: {e}"))?;
            }
            let gray: GrayImage = ImageBuffer::from_raw(pv.w, pv.h, pv.bytes)
                .ok_or_else(|| "构造块监督 Mask 缓冲失败".to_string())?;
            gray.save(&pv.out_path)
                .map_err(|e| format!("写入块监督 Mask 失败 ({}): {e}", pv.out_path.display()))?;
            retained_image_ids.push(pv.report.image_id);
            report_progress(SupervisionStage::WritingMasks, retained_image_ids.len(), total_masks);
        } else {
            skipped_image_ids.push(pv.report.image_id);
        }
        views.push(pv.report);
    }

    Ok(BlockSupervisionSummary {
        block_id: block.block_id.clone(),
        retained_image_ids,
        skipped_image_ids,
        views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use crate::large_scene::colmap_observations::{
        parse_colmap_model_dir, ColmapFormatPreference,
    };
    use crate::large_scene::dataset_split::{
        build_global_dataset_split, SplitImageMeta, SplitStrategy,
    };
    use crate::large_scene::geometry_frame::SpatialFrame;
    use crate::large_scene::partition::{
        build_candidate_partition_plan, ForcedSplit, PartitionConfig,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("3dgs_ls_p0_06_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn setup_f2_two_blocks(root: &Path) -> (ColmapObservationModel, GlobalDatasetSplit, Vec<PlanBlock>) {
        let sparse = root.join("sparse");
        std::fs::create_dir_all(&sparse).unwrap();
        std::fs::write(sparse.join("cameras.txt"), "7 PINHOLE 64 48 40 40 32 24\n").unwrap();
        std::fs::write(
            sparse.join("images.txt"),
            concat!(
                "11 1 0 0 0 0.5 0 0 7 left.png\n27 24 101\n",
                "42 1 0 0 0 -0.5 0 0 7 right.png\n17 24 101\n",
                "87 1 0 0 0 0 0 0 7 center.png\n22 24 101\n",
            ),
        )
        .unwrap();
        std::fs::write(
            sparse.join("points3D.txt"),
            concat!(
                "101 -1 0 4 255 0 0 0 11 0 42 0 87 0\n",
                "305 0 0 4 0 255 0 0\n",
                "9001 1 0 4 0 0 255 0\n",
            ),
        )
        .unwrap();

        let model = parse_colmap_model_dir(&sparse, ColmapFormatPreference::Text).unwrap();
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
            "geom_f2_sup",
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
        let cfg = PartitionConfig {
            forced_root_bounds: Some(Bounds3D {
                min: [-2.0, -1.0, 2.0],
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
        (model, split, plan.blocks)
    }

    #[test]
    fn ls_p0_06_f2_masks_independent_per_block_occlusion_and_low_confidence() {
        let root = temp_dir("sup");
        let (model, split, blocks) = setup_f2_two_blocks(&root);
        let sup_cfg = SupervisionConfig::default();

        // Populate coarse Gaussians densely across Block 0 (x=-1, z=4) and Block 1 (x=1, z=4).
        let mut coarse = Vec::new();
        for ix in -8..=8 {
            for iy in -4..=4 {
                coarse.push(CoarseGaussian {
                    xyz: [(ix as f64) * 0.25, (iy as f64) * 0.25, 4.0],
                    radius: 0.35,
                    opacity: 0.95,
                });
            }
        }

        // Case A: Image 11 serves BOTH Block 0 and Block 1 with completely independent weights!
        let masks_empty = HashMap::new();
        let sum_a = generate_block_supervision(
            &blocks[0],
            &model,
            &split,
            &coarse,
            &masks_empty,
            &root.join("block_0/masks"),
            &sup_cfg,
        )
        .unwrap();
        let sum_b = generate_block_supervision(
            &blocks[1],
            &model,
            &split,
            &coarse,
            &masks_empty,
            &root.join("block_1/masks"),
            &sup_cfg,
        )
        .unwrap();

        let mask_a = image::open(root.join("block_0/masks/left.png")).unwrap().into_luma8();
        let mask_b = image::open(root.join("block_1/masks/left.png")).unwrap().into_luma8();
        assert_ne!(mask_a.as_raw(), mask_b.as_raw());
        // Pixel (22, 24) back-projects near x_world=-1.5 (Block 0); pixel (47, 24) back-projects near x_world=+1.0 (Block 1).
        assert!(mask_a.get_pixel(22, 24).0[0] > 200);
        assert_eq!(mask_a.get_pixel(47, 24).0[0], 0);
        assert_eq!(mask_b.get_pixel(22, 24).0[0], 0);
        assert!(mask_b.get_pixel(47, 24).0[0] > 200);
        assert!(sum_a.retained_image_ids.contains(&11));
        assert!(sum_b.retained_image_ids.contains(&11));

        // Case B: User mask variants on image 11:
        // 1) All-black user mask -> skipped cleanly.
        let black_path = root.join("u_black.png");
        GrayImage::from_pixel(64, 48, Luma([0])).save(&black_path).unwrap();
        let mut m_black = HashMap::new();
        m_black.insert(11u32, black_path);
        let sum_black = generate_block_supervision(
            &blocks[0],
            &model,
            &split,
            &coarse,
            &m_black,
            &root.join("black/masks"),
            &sup_cfg,
        )
        .unwrap();
        assert!(!sum_black.retained_image_ids.contains(&11));
        assert!(sum_black.skipped_image_ids.contains(&11));

        // 2) Wrong dimensions -> explicit error locating image/mask dimensions.
        let bad_dim_path = root.join("u_bad_dim.png");
        GrayImage::from_pixel(32, 32, Luma([255])).save(&bad_dim_path).unwrap();
        let mut m_bad = HashMap::new();
        m_bad.insert(11u32, bad_dim_path);
        let err = generate_block_supervision(
            &blocks[0],
            &model,
            &split,
            &coarse,
            &m_bad,
            &root.join("bad/masks"),
            &sup_cfg,
        )
        .unwrap_err();
        assert!(err.contains("32x32") && err.contains("64x48"), "{err}");

        // 3) Half-width user mask (keep left half x < 32 only) -> zeroes right half while keeping left half of Block 0.
        let half_path = root.join("u_half.png");
        let half_img: GrayImage = ImageBuffer::from_fn(64, 48, |x, _| Luma([if x < 32 { 255u8 } else { 0u8 }]));
        half_img.save(&half_path).unwrap();
        let mut m_half = HashMap::new();
        m_half.insert(11u32, half_path);
        let sum_half = generate_block_supervision(
            &blocks[0],
            &model,
            &split,
            &coarse,
            &m_half,
            &root.join("half/masks"),
            &sup_cfg,
        )
        .unwrap();
        assert!(sum_half.retained_image_ids.contains(&11));
        let half_out = image::open(root.join("half/masks/left.png")).unwrap().into_luma8();
        assert!(half_out.get_pixel(22, 24).0[0] > 200);
        assert_eq!(half_out.get_pixel(40, 24).0[0], 0);

        // Case C: Foreground occluder in front of Block 1 (at z = 1.0, outside Block 1 z in [2, 6])
        // blocks distant supervision on Block 1!
        let mut occluded_coarse = coarse.clone();
        for ix in -8..=8 {
            for iy in -6..=6 {
                occluded_coarse.push(CoarseGaussian {
                    xyz: [(ix as f64) * 0.15, (iy as f64) * 0.15, 1.0],
                    radius: 0.25,
                    opacity: 0.99,
                });
            }
        }
        let sum_occ = generate_block_supervision(
            &blocks[1],
            &model,
            &split,
            &occluded_coarse,
            &masks_empty,
            &root.join("occ/masks"),
            &sup_cfg,
        )
        .unwrap();
        let rep11 = sum_occ.views.iter().find(|v| v.image_id == 11).unwrap();
        assert!(!rep11.retained);
        assert!(rep11.occluded_pixel_ratio > 0.5);

        // Case D: Transparent multi-depth mixing (half opaque wall at z=2.5 + background at z=5.5) -> low confidence flagged.
        let mut mixed_coarse = Vec::new();
        for ix in -8..=8 {
            for iy in -4..=4 {
                mixed_coarse.push(CoarseGaussian {
                    xyz: [(ix as f64) * 0.25, (iy as f64) * 0.25, 2.5],
                    radius: 0.35,
                    opacity: 0.5,
                });
                mixed_coarse.push(CoarseGaussian {
                    xyz: [(ix as f64) * 0.25, (iy as f64) * 0.25, 5.5],
                    radius: 0.45,
                    opacity: 0.9,
                });
            }
        }
        let sum_mix = generate_block_supervision(
            &blocks[0],
            &model,
            &split,
            &mixed_coarse,
            &masks_empty,
            &root.join("mix/masks"),
            &sup_cfg,
        )
        .unwrap();
        let rep_mix = sum_mix.views.iter().find(|v| v.image_id == 11).unwrap();
        assert!(rep_mix.low_confidence_flagged);
        assert!(rep_mix.low_confidence_pixel_ratio > 0.25);

        let _ = std::fs::remove_dir_all(&root);
    }
}
