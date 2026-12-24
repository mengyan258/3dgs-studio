use crate::ply_processor::{parse_ply_header, read_f32_at, PlyFormat, PlyHeaderInfo};
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const SH_C0: f32 = 0.28209479177387814;
const SPZ_MAGIC: u32 = 0x5053_474E; // "NGSP" little-endian (1347635022)
const SPZ_VERSION: u32 = 2;
const SPZ_COLOR_SCALE: f32 = 0.15;

const KSPLAT_HEADER_SIZE: usize = 4096;
const KSPLAT_SECTION_HEADER_SIZE: usize = 1024;
const KSPLAT_BUCKET_BLOCK_SIZE: f32 = 5.0;
const KSPLAT_BUCKET_SIZE: usize = 256;
const KSPLAT_SCALE_RANGE: u32 = 32767;
const KSPLAT_DEFAULT_SH_HALF_RANGE: f32 = 1.5;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportModelRequest {
    pub src_path: String,
    pub dest_path: String,
    pub format: String, // "ply" | "spz" | "splat" | "ksplat"
    pub sh_degree: Option<u8>,
    pub min_opacity: Option<f32>,
    pub ksplat_compression_level: Option<u8>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportModelResult {
    pub output_path: String,
    pub format: String,
    pub original_count: usize,
    pub exported_count: usize,
    pub source_size_bytes: u64,
    pub output_size_bytes: u64,
    pub sh_degree: u8,
}

struct SplatCloud {
    original_count: usize,
    source_sh_degree: u8,
    positions: Vec<[f32; 3]>,
    log_scales: Vec<[f32; 3]>,
    rotations: Vec<[f32; 4]>, // normalized [w, x, y, z]
    opacities: Vec<f32>,      // linear [0..1]
    raw_opacities: Vec<f32>,  // logit
    f_dc: Vec<[f32; 3]>,
    /// Channel-major rest SH per splat: [R_0..rest, G_0..rest, B_0..rest]
    f_rest: Vec<f32>,
    rest_per_channel: usize,
}

impl SplatCloud {
    fn len(&self) -> usize {
        self.positions.len()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

#[inline]
fn rest_coeffs_for_degree(deg: u8) -> usize {
    match deg {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    }
}

fn detect_sh_indices(header: &PlyHeaderInfo) -> (Option<[usize; 3]>, Option<[usize; 3]>, bool, Vec<usize>, u8) {
    let find_prop = |name: &str| header.prop_names.iter().position(|n| n == name);

    let dc_idx = match (find_prop("f_dc_0"), find_prop("f_dc_1"), find_prop("f_dc_2")) {
        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
        _ => None,
    };

    let (rgb_idx, rgb_is_u8) = match (
        find_prop("red").or_else(|| find_prop("r")),
        find_prop("green").or_else(|| find_prop("g")),
        find_prop("blue").or_else(|| find_prop("b")),
    ) {
        (Some(r), Some(g), Some(b)) => {
            let is_u8 = matches!(header.prop_types[r].as_str(), "uchar" | "uint8");
            (Some([r, g, b]), is_u8)
        }
        _ => (None, false),
    };

    let mut rest_indices = Vec::new();
    let mut k = 0usize;
    while let Some(idx) = find_prop(&format!("f_rest_{k}")) {
        rest_indices.push(idx);
        k += 1;
    }
    let rest_per_ch = rest_indices.len() / 3;
    let sh_degree = if rest_per_ch >= 15 {
        3
    } else if rest_per_ch >= 8 {
        2
    } else if rest_per_ch >= 3 {
        1
    } else {
        0
    };

    (dc_idx, rgb_idx, rgb_is_u8, rest_indices, sh_degree)
}

fn load_splat_cloud(
    src_path: &str,
    target_sh_override: Option<u8>,
    min_opacity: Option<f32>,
) -> Result<(PlyHeaderInfo, SplatCloud), String> {
    let header = parse_ply_header(src_path)?;
    let (dc_idx, rgb_idx, rgb_is_u8, rest_indices, src_sh_degree) = detect_sh_indices(&header);
    let src_rest_per_ch = rest_indices.len() / 3;
    let out_sh_degree = target_sh_override
        .unwrap_or(src_sh_degree)
        .min(src_sh_degree)
        .min(3);
    let out_rest_per_ch = rest_coeffs_for_degree(out_sh_degree);
    let min_alpha = min_opacity.filter(|v| *v > 0.0);

    let mut positions = Vec::with_capacity(header.vertex_count);
    let mut log_scales = Vec::with_capacity(header.vertex_count);
    let mut rotations = Vec::with_capacity(header.vertex_count);
    let mut opacities = Vec::with_capacity(header.vertex_count);
    let mut raw_opacities = Vec::with_capacity(header.vertex_count);
    let mut f_dc = Vec::with_capacity(header.vertex_count);
    let mut f_rest = Vec::with_capacity(header.vertex_count * out_rest_per_ch * 3);

    let file = File::open(src_path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    // Skip header bytes
    let mut header_skip = vec![0u8; header.header_byte_len];
    reader
        .read_exact(&mut header_skip)
        .map_err(|e| format!("读取 PLY 文件头失败: {e}"))?;

    let mut push_vertex = |get_val: &dyn Fn(usize) -> f32| {
        let raw_op = header.opacity_idx.map(get_val).unwrap_or(10.0);
        let alpha = sigmoid(raw_op);
        if let Some(min_a) = min_alpha {
            if alpha < min_a {
                return;
            }
        }

        let pos = [
            get_val(header.x_idx),
            get_val(header.y_idx),
            get_val(header.z_idx),
        ];
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return;
        }

        let scales = if let Some([s0, s1, s2]) = header.scale_idx {
            [get_val(s0), get_val(s1), get_val(s2)]
        } else {
            [-4.605_17, -4.605_17, -4.605_17] // ln(0.01)
        };

        let mut rot = if let Some([r0, r1, r2, r3]) = header.rot_idx {
            [get_val(r0), get_val(r1), get_val(r2), get_val(r3)]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        let norm = (rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2] + rot[3] * rot[3]).sqrt();
        if norm > 1e-12 && norm.is_finite() {
            rot = [rot[0] / norm, rot[1] / norm, rot[2] / norm, rot[3] / norm];
        } else {
            rot = [1.0, 0.0, 0.0, 0.0];
        }

        let dc = if let Some([d0, d1, d2]) = dc_idx {
            [get_val(d0), get_val(d1), get_val(d2)]
        } else if let Some([r, g, b]) = rgb_idx {
            let denom = if rgb_is_u8 { 255.0 } else { 1.0 };
            [
                (get_val(r) / denom - 0.5) / SH_C0,
                (get_val(g) / denom - 0.5) / SH_C0,
                (get_val(b) / denom - 0.5) / SH_C0,
            ]
        } else {
            [0.0, 0.0, 0.0]
        };

        positions.push(pos);
        log_scales.push(scales);
        rotations.push(rot);
        opacities.push(alpha);
        raw_opacities.push(raw_op);
        f_dc.push(dc);

        if out_rest_per_ch > 0 {
            for ch in 0..3 {
                let ch_base = ch * src_rest_per_ch;
                for k in 0..out_rest_per_ch {
                    f_rest.push(get_val(rest_indices[ch_base + k]));
                }
            }
        }
    };

    match header.format {
        PlyFormat::BinaryLittleEndian => {
            let stride: usize = header.prop_sizes.iter().sum();
            let mut row_buf = vec![0u8; stride];
            for _ in 0..header.vertex_count {
                reader
                    .read_exact(&mut row_buf)
                    .map_err(|e| format!("读取 PLY 顶点数据失败: {e}"))?;
                push_vertex(&|idx| {
                    read_f32_at(&row_buf, header.prop_offsets[idx], &header.prop_types[idx])
                });
            }
        }
        PlyFormat::Ascii => {
            for _ in 0..header.vertex_count {
                let mut line = String::new();
                loop {
                    line.clear();
                    let n = reader
                        .read_line(&mut line)
                        .map_err(|e| format!("读取 ASCII PLY 行失败: {e}"))?;
                    if n == 0 {
                        return Err("ASCII PLY 顶点数据行数不足".to_string());
                    }
                    if !line.trim().is_empty() {
                        break;
                    }
                }
                let cols: Vec<f32> = line
                    .split_whitespace()
                    .map(|t| t.parse::<f32>().unwrap_or(0.0))
                    .collect();
                if cols.len() < header.prop_names.len() {
                    return Err("ASCII PLY 顶点列数不足".to_string());
                }
                push_vertex(&|idx| cols[idx]);
            }
        }
    }

    let cloud = SplatCloud {
        original_count: header.vertex_count,
        source_sh_degree: out_sh_degree,
        positions,
        log_scales,
        rotations,
        opacities,
        raw_opacities,
        f_dc,
        f_rest,
        rest_per_channel: out_rest_per_ch,
    };

    Ok((header, cloud))
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // NaN or Inf
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }

    let exp_unbiased = exp - 127;
    if exp_unbiased > 15 {
        // Overflow to +/- Inf (or max finite 0x7BFF)
        return sign | 0x7C00;
    }
    if exp_unbiased >= -14 {
        let half_exp = ((exp_unbiased + 15) as u16) << 10;
        let round_bit = (mant >> 12) & 1;
        let half_mant = (mant >> 13) as u16;
        let mut res = sign | half_exp | half_mant;
        if round_bit != 0 && ((mant & 0x0FFF) != 0 || (half_mant & 1) != 0) {
            res = res.wrapping_add(1);
        }
        return res;
    }
    if exp_unbiased >= -24 {
        // Subnormal half
        let shift = (-14 - exp_unbiased) as u32;
        let mant_with_hidden = mant | 0x0080_0000;
        let half_mant = (mant_with_hidden >> (13 + shift)) as u16;
        let rem_mask = (1u32 << (13 + shift)) - 1;
        let half_way = 1u32 << (12 + shift);
        let rem = mant_with_hidden & rem_mask;
        let mut res = sign | half_mant;
        if rem > half_way || (rem == half_way && (half_mant & 1) != 0) {
            res = res.wrapping_add(1);
        }
        return res;
    }
    sign
}

fn write_ply_filtered(cloud: &SplatCloud, writer: &mut BufWriter<File>) -> Result<(), String> {
    let mut header = String::new();
    header.push_str("ply\n");
    header.push_str("format binary_little_endian 1.0\n");
    header.push_str(&format!("element vertex {}\n", cloud.len()));
    for prop in [
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2",
        "rot_3", "f_dc_0", "f_dc_1", "f_dc_2",
    ] {
        header.push_str(&format!("property float {prop}\n"));
    }
    let total_rest = cloud.rest_per_channel * 3;
    for i in 0..total_rest {
        header.push_str(&format!("property float f_rest_{i}\n"));
    }
    header.push_str("end_header\n");

    writer
        .write_all(header.as_bytes())
        .map_err(|e| format!("写入 PLY 文件头失败: {e}"))?;

    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        let s = cloud.log_scales[i];
        let r = cloud.rotations[i];
        let dc = cloud.f_dc[i];
        let fields = [
            p[0],
            p[1],
            p[2],
            s[0],
            s[1],
            s[2],
            cloud.raw_opacities[i],
            r[0],
            r[1],
            r[2],
            r[3],
            dc[0],
            dc[1],
            dc[2],
        ];
        for v in fields {
            writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| format!("写入 PLY 数据失败: {e}"))?;
        }
        if total_rest > 0 {
            let base = i * total_rest;
            for &v in &cloud.f_rest[base..base + total_rest] {
                writer
                    .write_all(&v.to_le_bytes())
                    .map_err(|e| format!("写入 PLY SH 数据失败: {e}"))?;
            }
        }
    }
    Ok(())
}

fn write_splat(cloud: &SplatCloud, writer: &mut BufWriter<File>) -> Result<(), String> {
    for i in 0..cloud.len() {
        let p = cloud.positions[i];
        let ls = cloud.log_scales[i];
        let dc = cloud.f_dc[i];
        let r = cloud.rotations[i];

        for v in p {
            writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| format!("写入 SPLAT 位置失败: {e}"))?;
        }
        for v in ls {
            let lin = v.clamp(-20.0, 20.0).exp();
            writer
                .write_all(&lin.to_le_bytes())
                .map_err(|e| format!("写入 SPLAT 缩放失败: {e}"))?;
        }
        let rgba = [
            ((0.5 + SH_C0 * dc[0]) * 255.0).round().clamp(0.0, 255.0) as u8,
            ((0.5 + SH_C0 * dc[1]) * 255.0).round().clamp(0.0, 255.0) as u8,
            ((0.5 + SH_C0 * dc[2]) * 255.0).round().clamp(0.0, 255.0) as u8,
            (cloud.opacities[i] * 255.0).round().clamp(0.0, 255.0) as u8,
        ];
        writer
            .write_all(&rgba)
            .map_err(|e| format!("写入 SPLAT 颜色失败: {e}"))?;

        let rot_u8 = [
            (r[0] * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8,
            (r[1] * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8,
            (r[2] * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8,
            (r[3] * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8,
        ];
        writer
            .write_all(&rot_u8)
            .map_err(|e| format!("写入 SPLAT 旋转失败: {e}"))?;
    }
    Ok(())
}

fn choose_spz_fractional_bits(positions: &[[f32; 3]]) -> u8 {
    let mut max_abs = 0.0_f32;
    for p in positions {
        max_abs = max_abs.max(p[0].abs()).max(p[1].abs()).max(p[2].abs());
    }
    let mut fb: u8 = 12;
    while fb > 1 && (max_abs * ((1u32 << fb) as f32)) > 8_388_607.0 {
        fb -= 1;
    }
    fb
}

#[inline]
fn quantize_spz_sh(val: f32, bucket_size: f32) -> u8 {
    let scaled = (val * 128.0 + 128.0).clamp(0.0, 255.0);
    let q = (scaled / bucket_size).round() * bucket_size;
    q.clamp(0.0, 255.0) as u8
}

fn write_spz(cloud: &SplatCloud, file: File) -> Result<(), String> {
    let n = cloud.len();
    let num_points = u32::try_from(n).map_err(|_| "高斯点数超出 SPZ u32 上限".to_string())?;
    let fractional_bits = choose_spz_fractional_bits(&cloud.positions);
    let pos_scale = (1u32 << fractional_bits) as f32;
    let sh_dim = cloud.rest_per_channel;

    let mut encoder = GzEncoder::new(BufWriter::with_capacity(1 << 20, file), Compression::default());

    // 16-byte SPZ v2 header
    encoder
        .write_all(&SPZ_MAGIC.to_le_bytes())
        .map_err(|e| format!("写入 SPZ 头失败: {e}"))?;
    encoder
        .write_all(&SPZ_VERSION.to_le_bytes())
        .map_err(|e| format!("写入 SPZ 版本失败: {e}"))?;
    encoder
        .write_all(&num_points.to_le_bytes())
        .map_err(|e| format!("写入 SPZ 点数失败: {e}"))?;
    encoder
        .write_all(&[cloud.source_sh_degree, fractional_bits, 0u8, 0u8])
        .map_err(|e| format!("写入 SPZ 元数据失败: {e}"))?;

    // 1. positions (SoA, 3 bytes * 3 axes per point)
    for p in &cloud.positions {
        for &coord in p {
            let fixed = (coord * pos_scale).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            let bytes = fixed.to_le_bytes();
            encoder
                .write_all(&bytes[0..3])
                .map_err(|e| format!("写入 SPZ 位置失败: {e}"))?;
        }
    }

    // 2. alphas
    for &a in &cloud.opacities {
        let u = (a * 255.0).round().clamp(0.0, 255.0) as u8;
        encoder
            .write_all(&[u])
            .map_err(|e| format!("写入 SPZ 透明度失败: {e}"))?;
    }

    // 3. colors (DC)
    for dc in &cloud.f_dc {
        let rgb = [
            ((0.5 + SPZ_COLOR_SCALE * dc[0]) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((0.5 + SPZ_COLOR_SCALE * dc[1]) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
            ((0.5 + SPZ_COLOR_SCALE * dc[2]) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8,
        ];
        encoder
            .write_all(&rgb)
            .map_err(|e| format!("写入 SPZ 颜色失败: {e}"))?;
    }

    // 4. scales (log_scale = u8 / 16.0 - 10.0)
    for ls in &cloud.log_scales {
        let su = [
            ((ls[0] + 10.0) * 16.0).round().clamp(0.0, 255.0) as u8,
            ((ls[1] + 10.0) * 16.0).round().clamp(0.0, 255.0) as u8,
            ((ls[2] + 10.0) * 16.0).round().clamp(0.0, 255.0) as u8,
        ];
        encoder
            .write_all(&su)
            .map_err(|e| format!("写入 SPZ 缩放失败: {e}"))?;
    }

    // 5. rotations (xyz, with w >= 0 hemisphere fold)
    for r in &cloud.rotations {
        let sign = if r[0] < 0.0 { -1.0 } else { 1.0 };
        let xyz = [
            ((r[1] * sign + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8,
            ((r[2] * sign + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8,
            ((r[3] * sign + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8,
        ];
        encoder
            .write_all(&xyz)
            .map_err(|e| format!("写入 SPZ 旋转失败: {e}"))?;
    }

    // 6. SH (interleaved RGB per basis: point i -> coeff k -> channel j)
    if sh_dim > 0 {
        let total_rest = sh_dim * 3;
        for i in 0..n {
            let base = i * total_rest;
            for k in 0..sh_dim {
                let bucket = if k < 3 { 8.0 } else { 16.0 };
                let rgb = [
                    quantize_spz_sh(cloud.f_rest[base + k], bucket),
                    quantize_spz_sh(cloud.f_rest[base + sh_dim + k], bucket),
                    quantize_spz_sh(cloud.f_rest[base + sh_dim * 2 + k], bucket),
                ];
                encoder
                    .write_all(&rgb)
                    .map_err(|e| format!("写入 SPZ SH 失败: {e}"))?;
            }
        }
    }

    encoder
        .finish()
        .map_err(|e| format!("完成 SPZ gzip 压缩失败: {e}"))?
        .flush()
        .map_err(|e| format!("刷新 SPZ 文件缓冲失败: {e}"))?;
    Ok(())
}

struct KsplatBucket {
    center: [f32; 3],
    splats: Vec<usize>,
}

fn write_ksplat(
    cloud: &SplatCloud,
    compression_level: u8,
    writer: &mut BufWriter<File>,
) -> Result<(), String> {
    let comp_level = if compression_level == 2 { 2u16 } else { 1u16 };
    // KSplat SplatBuffer v0.1 supports SH degree 0, 1, or 2
    let sh_degree = cloud.source_sh_degree.min(2);
    let sh_components = match sh_degree {
        0 => 0usize,
        1 => 9usize,
        _ => 24usize,
    };
    let bytes_per_sh_comp = if comp_level == 1 { 2usize } else { 1usize };
    // center(6) + scale(6) + rot(8) + color(4) + sh
    let bytes_per_splat = 24 + sh_components * bytes_per_sh_comp;

    let n = cloud.len();
    let mut min_pt = [0.0_f32; 3];
    let mut max_pt = [0.0_f32; 3];
    for (i, p) in cloud.positions.iter().enumerate() {
        if i == 0 {
            min_pt = *p;
            max_pt = *p;
        } else {
            for c in 0..3 {
                if p[c] < min_pt[c] {
                    min_pt[c] = p[c];
                }
                if p[c] > max_pt[c] {
                    max_pt[c] = p[c];
                }
            }
        }
    }
    let scene_center = if n > 0 {
        [
            (min_pt[0] + max_pt[0]) * 0.5,
            (min_pt[1] + max_pt[1]) * 0.5,
            (min_pt[2] + max_pt[2]) * 0.5,
        ]
    } else {
        [0.0; 3]
    };

    // Compute 8-bit SH min/max range (matches SplatBuffer.generateFromUncompressedSplatArrays)
    let mut min_sh: Option<f32> = None;
    let mut max_sh: Option<f32> = None;
    if sh_degree > 0 {
        let src_rest = cloud.rest_per_channel;
        let coeffs_to_scan = if sh_degree == 1 { 3 } else { 8 };
        for i in 0..n {
            let base = i * src_rest * 3;
            for ch in 0..3 {
                for k in 0..coeffs_to_scan {
                    let v = cloud.f_rest[base + ch * src_rest + k];
                    min_sh = Some(min_sh.map_or(v, |m| m.min(v)));
                    max_sh = Some(max_sh.map_or(v, |m| m.max(v)));
                }
            }
        }
    }
    let min_sh = min_sh.filter(|v| *v != 0.0).unwrap_or(-KSPLAT_DEFAULT_SH_HALF_RANGE);
    let mut max_sh = max_sh.filter(|v| *v != 0.0).unwrap_or(KSPLAT_DEFAULT_SH_HALF_RANGE);
    if max_sh <= min_sh || (max_sh - min_sh) < 1e-6 {
        max_sh = min_sh + 1.0;
    }

    // Spatial bucketing matching SplatBuffer.computeBucketsForUncompressedSplatArray
    let block_size = KSPLAT_BUCKET_BLOCK_SIZE;
    let half_block = block_size * 0.5;
    let mut full_buckets: Vec<KsplatBucket> = Vec::new();
    let mut partial_map: HashMap<(i64, i64, i64), KsplatBucket> = HashMap::new();
    let mut partial_keys: Vec<(i64, i64, i64)> = Vec::new();

    for (i, p) in cloud.positions.iter().enumerate() {
        let bx = ((p[0] - min_pt[0]) / block_size).floor() as i64;
        let by = ((p[1] - min_pt[1]) / block_size).floor() as i64;
        let bz = ((p[2] - min_pt[2]) / block_size).floor() as i64;
        let key = (bx, by, bz);

        if !partial_map.contains_key(&key) {
            let center = [
                bx as f32 * block_size + min_pt[0] + half_block,
                by as f32 * block_size + min_pt[1] + half_block,
                bz as f32 * block_size + min_pt[2] + half_block,
            ];
            partial_map.insert(
                key,
                KsplatBucket {
                    center,
                    splats: Vec::new(),
                },
            );
            partial_keys.push(key);
        }

        let bucket = partial_map.get_mut(&key).unwrap();
        bucket.splats.push(i);
        if bucket.splats.len() >= KSPLAT_BUCKET_SIZE {
            let full = partial_map.remove(&key).unwrap();
            full_buckets.push(full);
        }
    }

    let mut partial_buckets: Vec<KsplatBucket> = Vec::new();
    for key in partial_keys {
        if let Some(b) = partial_map.remove(&key) {
            partial_buckets.push(b);
        }
    }

    let full_bucket_count = full_buckets.len() as u32;
    let partially_filled_count = partial_buckets.len() as u32;
    let total_buckets = full_buckets.len() + partial_buckets.len();
    let bucket_meta_bytes = partial_buckets.len() * 4;
    let bucket_data_bytes = total_buckets * 12 + bucket_meta_bytes;
    let section_data_bytes = n * bytes_per_splat;
    let section_size_bytes = (bucket_data_bytes + section_data_bytes) as u32;
    let total_splat_u32 = u32::try_from(n).map_err(|_| "高斯点数超出 KSplat u32 上限".to_string())?;

    // 1. Write 4096-byte Header
    let mut header = vec![0u8; KSPLAT_HEADER_SIZE];
    header[0] = 0; // versionMajor
    header[1] = 1; // versionMinor
    header[4..8].copy_from_slice(&1u32.to_le_bytes()); // maxSectionCount
    header[8..12].copy_from_slice(&1u32.to_le_bytes()); // sectionCount
    header[12..16].copy_from_slice(&total_splat_u32.to_le_bytes()); // maxSplatCount
    header[16..20].copy_from_slice(&total_splat_u32.to_le_bytes()); // splatCount
    header[20..22].copy_from_slice(&comp_level.to_le_bytes());
    header[24..28].copy_from_slice(&scene_center[0].to_le_bytes());
    header[28..32].copy_from_slice(&scene_center[1].to_le_bytes());
    header[32..36].copy_from_slice(&scene_center[2].to_le_bytes());
    header[36..40].copy_from_slice(&min_sh.to_le_bytes());
    header[40..44].copy_from_slice(&max_sh.to_le_bytes());
    writer
        .write_all(&header)
        .map_err(|e| format!("写入 KSplat 主头失败: {e}"))?;

    // 2. Write 1024-byte Section Header
    let mut sec_header = vec![0u8; KSPLAT_SECTION_HEADER_SIZE];
    sec_header[0..4].copy_from_slice(&total_splat_u32.to_le_bytes());
    sec_header[4..8].copy_from_slice(&total_splat_u32.to_le_bytes());
    sec_header[8..12].copy_from_slice(&(KSPLAT_BUCKET_SIZE as u32).to_le_bytes());
    sec_header[12..16].copy_from_slice(&(total_buckets as u32).to_le_bytes());
    sec_header[16..20].copy_from_slice(&block_size.to_le_bytes());
    sec_header[20..22].copy_from_slice(&12u16.to_le_bytes()); // BucketStorageSizeBytes
    sec_header[24..28].copy_from_slice(&KSPLAT_SCALE_RANGE.to_le_bytes());
    sec_header[28..32].copy_from_slice(&section_size_bytes.to_le_bytes());
    sec_header[32..36].copy_from_slice(&full_bucket_count.to_le_bytes());
    sec_header[36..40].copy_from_slice(&partially_filled_count.to_le_bytes());
    sec_header[40..42].copy_from_slice(&(sh_degree as u16).to_le_bytes());
    writer
        .write_all(&sec_header)
        .map_err(|e| format!("写入 KSplat 段头失败: {e}"))?;

    // 3. Write partially filled bucket lengths
    for pb in &partial_buckets {
        writer
            .write_all(&(pb.splats.len() as u32).to_le_bytes())
            .map_err(|e| format!("写入 KSplat bucket 元数据失败: {e}"))?;
    }

    // 4. Write all bucket centers (full then partial)
    for b in full_buckets.iter().chain(partial_buckets.iter()) {
        for c in b.center {
            writer
                .write_all(&c.to_le_bytes())
                .map_err(|e| format!("写入 KSplat bucket 中心失败: {e}"))?;
        }
    }

    // 5. Write bucket-ordered splats
    let scale_factor = KSPLAT_SCALE_RANGE as f32 / half_block;
    let max_offset_u16 = (KSPLAT_SCALE_RANGE * 2 + 1) as f32;
    let sh_range = max_sh - min_sh;
    let src_rest = cloud.rest_per_channel;

    for b in full_buckets.iter().chain(partial_buckets.iter()) {
        for &idx in &b.splats {
            let p = cloud.positions[idx];
            let ls = cloud.log_scales[idx];
            let r = cloud.rotations[idx];
            let dc = cloud.f_dc[idx];

            // center (3 * u16)
            for c in 0..3 {
                let off = ((p[c] - b.center[c]) * scale_factor).round() + KSPLAT_SCALE_RANGE as f32;
                let u = off.clamp(0.0, max_offset_u16) as u16;
                writer
                    .write_all(&u.to_le_bytes())
                    .map_err(|e| format!("写入 KSplat 位置失败: {e}"))?;
            }
            // scale (3 * f16)
            for c in 0..3 {
                let lin = ls[c].clamp(-20.0, 20.0).exp();
                writer
                    .write_all(&f32_to_f16(lin).to_le_bytes())
                    .map_err(|e| format!("写入 KSplat 缩放失败: {e}"))?;
            }
            // rotation (4 * f16, [w, x, y, z])
            for c in 0..4 {
                writer
                    .write_all(&f32_to_f16(r[c]).to_le_bytes())
                    .map_err(|e| format!("写入 KSplat 旋转失败: {e}"))?;
            }
            // color (4 * u8)
            let rgba = [
                ((0.5 + SH_C0 * dc[0]) * 255.0).floor().clamp(0.0, 255.0) as u8,
                ((0.5 + SH_C0 * dc[1]) * 255.0).floor().clamp(0.0, 255.0) as u8,
                ((0.5 + SH_C0 * dc[2]) * 255.0).floor().clamp(0.0, 255.0) as u8,
                (cloud.opacities[idx] * 255.0).floor().clamp(0.0, 255.0) as u8,
            ];
            writer
                .write_all(&rgba)
                .map_err(|e| format!("写入 KSplat 颜色失败: {e}"))?;

            // SH degree 1 (9 comps) then degree 2 (15 comps), channel-major per degree band
            if sh_degree >= 1 {
                let base = idx * src_rest * 3;
                let mut write_sh_val = |v: f32| -> Result<(), String> {
                    if comp_level == 1 {
                        writer
                            .write_all(&f32_to_f16(v).to_le_bytes())
                            .map_err(|e| format!("写入 KSplat SH 失败: {e}"))
                    } else {
                        let q = ((v.clamp(min_sh, max_sh) - min_sh) / sh_range * 255.0)
                            .floor()
                            .clamp(0.0, 255.0) as u8;
                        writer
                            .write_all(&[q])
                            .map_err(|e| format!("写入 KSplat SH 失败: {e}"))
                    }
                };
                for ch in 0..3 {
                    for k in 0..3 {
                        write_sh_val(cloud.f_rest[base + ch * src_rest + k])?;
                    }
                }
                if sh_degree >= 2 {
                    for ch in 0..3 {
                        for k in 3..8 {
                            write_sh_val(cloud.f_rest[base + ch * src_rest + k])?;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn temp_output_path(dest: &Path) -> Result<PathBuf, String> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| "无效的输出文件路径".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("创建导出目录失败: {e}"))?;
    let fname = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.tmp");
    Ok(parent.join(format!(".tmp_{}_{}", std::process::id(), fname)))
}

pub fn export_model_file(req: &ExportModelRequest) -> Result<ExportModelResult, String> {
    let src = Path::new(&req.src_path);
    if !src.is_file() {
        return Err(format!("源文件不存在: {}", src.display()));
    }
    let source_size_bytes = std::fs::metadata(src)
        .map_err(|e| format!("读取源文件信息失败: {e}"))?
        .len();

    let format = req.format.trim().to_ascii_lowercase();
    if !matches!(format.as_str(), "ply" | "spz" | "splat" | "ksplat") {
        return Err(format!("不支持的导出格式: {}", req.format));
    }

    let dest = Path::new(&req.dest_path);
    let tmp_path = temp_output_path(dest)?;

    // Fast path for unmodified .ply copy
    if format == "ply" && req.min_opacity.unwrap_or(0.0) <= 0.0 && req.sh_degree.is_none() {
        let header = parse_ply_header(&req.src_path)?;
        let (_, _, _, _, src_sh) = detect_sh_indices(&header);
        if let Err(e) = std::fs::copy(src, &tmp_path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("复制 PLY 文件失败: {e}"));
        }
        if dest.exists() {
            let _ = std::fs::remove_file(dest);
        }
        std::fs::rename(&tmp_path, dest).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("保存导出文件失败: {e}")
        })?;
        let output_size_bytes = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        return Ok(ExportModelResult {
            output_path: dest.to_string_lossy().to_string(),
            format,
            original_count: header.vertex_count,
            exported_count: header.vertex_count,
            source_size_bytes,
            output_size_bytes,
            sh_degree: src_sh,
        });
    }

    let target_sh = if format == "splat" {
        Some(0)
    } else if format == "ksplat" {
        req.sh_degree.map(|d| d.min(2)).or(Some(2))
    } else {
        req.sh_degree
    };

    let (_header, cloud) = load_splat_cloud(&req.src_path, target_sh, req.min_opacity)?;
    let exported_sh_degree = match format.as_str() {
        "splat" => 0,
        "ksplat" => cloud.source_sh_degree.min(2),
        _ => cloud.source_sh_degree,
    };

    let write_res: Result<(), String> = (|| {
        let file = File::create(&tmp_path).map_err(|e| format!("创建临时导出文件失败: {e}"))?;
        match format.as_str() {
            "ply" => {
                let mut w = BufWriter::with_capacity(1 << 20, file);
                write_ply_filtered(&cloud, &mut w)?;
                w.flush().map_err(|e| format!("刷新 PLY 缓冲失败: {e}"))?;
            }
            "splat" => {
                let mut w = BufWriter::with_capacity(1 << 20, file);
                write_splat(&cloud, &mut w)?;
                w.flush().map_err(|e| format!("刷新 SPLAT 缓冲失败: {e}"))?;
            }
            "spz" => {
                write_spz(&cloud, file)?;
            }
            "ksplat" => {
                let mut w = BufWriter::with_capacity(1 << 20, file);
                write_ksplat(&cloud, req.ksplat_compression_level.unwrap_or(1), &mut w)?;
                w.flush().map_err(|e| format!("刷新 KSplat 缓冲失败: {e}"))?;
            }
            _ => unreachable!(),
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&tmp_path, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("保存导出文件失败: {e}")
    })?;

    let output_size_bytes = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    Ok(ExportModelResult {
        output_path: dest.to_string_lossy().to_string(),
        format,
        original_count: cloud.original_count,
        exported_count: cloud.len(),
        source_size_bytes,
        output_size_bytes,
        sh_degree: exported_sh_degree,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;

    fn write_sample_ply(path: &Path) {
        let mut header = String::from(
            "ply\nformat binary_little_endian 1.0\nelement vertex 3\n\
             property float x\nproperty float y\nproperty float z\n\
             property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
             property float opacity\n\
             property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
             property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
        );
        for i in 0..45 {
            header.push_str(&format!("property float f_rest_{i}\n"));
        }
        header.push_str("end_header\n");

        let mut bytes = header.into_bytes();
        // 3 splats: one very transparent (opacity = -5.0 -> ~0.0067), two opaque
        let opacities = [2.5_f32, -5.0_f32, 1.0_f32];
        for (idx, &op) in opacities.iter().enumerate() {
            let x = idx as f32 * 1.5;
            let y = -0.5_f32;
            let z = 0.25_f32;
            let vals = [
                x, y, z, // pos
                -3.0, -2.5, -2.0, // log scale
                op,   // opacity logit
                1.0, 0.1, -0.2, 0.05, // rot (w, x, y, z)
                0.5, -0.3, 0.2, // f_dc
            ];
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            for k in 0..45 {
                let sh = ((k as f32) * 0.01) - 0.2;
                bytes.extend_from_slice(&sh.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn test_f32_to_f16_conversions() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    }

    #[test]
    fn test_export_spz_splat_ksplat_and_opacity_filter() {
        let base = std::env::temp_dir().join(format!("3dgs_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let src_ply = base.join("input.ply");
        write_sample_ply(&src_ply);

        // 1. Export SPZ (filter out opacity < 0.05 -> keeps 2 of 3 splats)
        let out_spz = base.join("out.spz");
        let spz_res = export_model_file(&ExportModelRequest {
            src_path: src_ply.to_string_lossy().to_string(),
            dest_path: out_spz.to_string_lossy().to_string(),
            format: "spz".to_string(),
            sh_degree: Some(3),
            min_opacity: Some(0.05),
            ksplat_compression_level: None,
        })
        .unwrap();
        assert_eq!(spz_res.original_count, 3);
        assert_eq!(spz_res.exported_count, 2);
        assert_eq!(spz_res.sh_degree, 3);

        // Verify SPZ gzip + 16-byte header + exact section size
        let gz_bytes = std::fs::read(&out_spz).unwrap();
        let mut raw_spz = Vec::new();
        GzDecoder::new(&gz_bytes[..]).read_to_end(&mut raw_spz).unwrap();
        assert_eq!(u32::from_le_bytes(raw_spz[0..4].try_into().unwrap()), SPZ_MAGIC);
        assert_eq!(u32::from_le_bytes(raw_spz[4..8].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(raw_spz[8..12].try_into().unwrap()), 2);
        assert_eq!(raw_spz[12], 3); // sh_degree
        let expected_spz_raw_len = 16 + 2 * (9 + 1 + 3 + 3 + 3 + 15 * 3);
        assert_eq!(raw_spz.len(), expected_spz_raw_len);

        // 2. Export SPLAT (fixed 32 bytes/splat)
        let out_splat = base.join("out.splat");
        let splat_res = export_model_file(&ExportModelRequest {
            src_path: src_ply.to_string_lossy().to_string(),
            dest_path: out_splat.to_string_lossy().to_string(),
            format: "splat".to_string(),
            sh_degree: None,
            min_opacity: None,
            ksplat_compression_level: None,
        })
        .unwrap();
        assert_eq!(splat_res.exported_count, 3);
        assert_eq!(splat_res.output_size_bytes, 3 * 32);

        // 3. Export KSPLAT (level 1, SH capped at 2 -> 72 bytes/splat; level 2 -> 48 bytes/splat)
        let out_ksplat1 = base.join("out1.ksplat");
        let ks1_res = export_model_file(&ExportModelRequest {
            src_path: src_ply.to_string_lossy().to_string(),
            dest_path: out_ksplat1.to_string_lossy().to_string(),
            format: "ksplat".to_string(),
            sh_degree: Some(3),
            min_opacity: None,
            ksplat_compression_level: Some(1),
        })
        .unwrap();
        assert_eq!(ks1_res.sh_degree, 2);
        let ks1_bytes = std::fs::read(&out_ksplat1).unwrap();
        assert_eq!(ks1_bytes[0], 0);
        assert_eq!(ks1_bytes[1], 1);
        assert_eq!(u16::from_le_bytes(ks1_bytes[20..22].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(ks1_bytes[16..20].try_into().unwrap()), 3);

        let out_ksplat2 = base.join("out2.ksplat");
        let ks2_res = export_model_file(&ExportModelRequest {
            src_path: src_ply.to_string_lossy().to_string(),
            dest_path: out_ksplat2.to_string_lossy().to_string(),
            format: "ksplat".to_string(),
            sh_degree: Some(2),
            min_opacity: Some(0.05),
            ksplat_compression_level: Some(2),
        })
        .unwrap();
        assert_eq!(ks2_res.exported_count, 2);
        let ks2_bytes = std::fs::read(&out_ksplat2).unwrap();
        assert_eq!(u16::from_le_bytes(ks2_bytes[20..22].try_into().unwrap()), 2);
        assert!(ks2_bytes.len() > 4096 + 1024);

        let _ = std::fs::remove_dir_all(&base);
    }
}
