use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlyBounds {
    pub vertex_count: usize,
    pub format: String,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistBucket {
    pub label: String,
    pub min_val: f32,
    pub max_val: f32,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlyStats {
    pub vertex_count: usize,
    pub file_size_bytes: u64,
    pub format: String,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub centroid: [f32; 3],
    pub avg_radius: f32,
    pub std_radius: f32,
    pub has_opacity: bool,
    pub has_scale: bool,
    pub has_rotation: bool,
    pub property_names: Vec<String>,
    pub min_opacity_prob: f32,
    pub max_opacity_prob: f32,
    pub mean_opacity_prob: f32,
    pub opacity_hist: Vec<HistBucket>,
    pub min_scale_exp: f32,
    pub max_scale_exp: f32,
    pub p95_scale_exp: f32,
    pub p99_scale_exp: f32,
    pub scale_hist: Vec<HistBucket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CropResult {
    pub original_count: usize,
    pub kept_count: usize,
    pub output_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CropBox {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlyTransform {
    pub translate: [f32; 3],
    pub rotate_deg: [f32; 3],
    pub scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarqueeStep {
    pub kind: String, // "rect" | "invert"
    pub clip_matrix: Option<[f32; 16]>,
    pub ndc_min: Option<[f32; 2]>,
    pub ndc_max: Option<[f32; 2]>,
    pub op: Option<String>, // "replace" | "add" | "subtract"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarqueeDeleteAction {
    pub steps: Vec<MarqueeStep>,
    #[serde(default)]
    pub delete_unselected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessPlyRequest {
    pub input_path: String,
    pub output_path: Option<String>,
    pub project_dir: Option<String>,
    pub register_version: bool,
    pub version_name: Option<String>,
    pub crop_box: Option<CropBox>,
    pub min_opacity_prob: Option<f32>,
    pub min_scale_exp: Option<f32>,
    pub max_scale_exp: Option<f32>,
    pub max_outlier_sigma: Option<f32>,
    pub transform: Option<PlyTransform>,
    #[serde(default)]
    pub marquee_ops: Option<Vec<MarqueeDeleteAction>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessPlyResult {
    pub original_count: usize,
    pub kept_count: usize,
    pub removed_by_bounds: usize,
    pub removed_by_opacity: usize,
    pub removed_by_scale: usize,
    pub removed_by_outlier: usize,
    pub removed_by_marquee: usize,
    pub output_path: String,
    pub file_size_bytes: u64,
}

#[derive(Debug, Clone)]
pub(crate) enum PlyFormat {
    BinaryLittleEndian,
    Ascii,
}

#[derive(Debug, Clone)]
pub(crate) struct PlyHeaderInfo {
    pub(crate) format: PlyFormat,
    pub(crate) vertex_count: usize,
    pub(crate) file_size_bytes: u64,
    pub(crate) x_idx: usize,
    pub(crate) y_idx: usize,
    pub(crate) z_idx: usize,
    pub(crate) opacity_idx: Option<usize>,
    pub(crate) scale_idx: Option<[usize; 3]>,
    pub(crate) rot_idx: Option<[usize; 4]>,
    pub(crate) prop_names: Vec<String>,
    pub(crate) prop_sizes: Vec<usize>,
    pub(crate) prop_offsets: Vec<usize>,
    pub(crate) prop_types: Vec<String>,
    pub(crate) header_lines: Vec<String>,
    pub(crate) header_byte_len: usize,
}

fn prop_byte_size(ty: &str) -> Result<usize, String> {
    match ty {
        "char" | "int8" | "uchar" | "uint8" => Ok(1),
        "short" | "int16" | "ushort" | "uint16" => Ok(2),
        "int" | "int32" | "uint" | "uint32" | "float" | "float32" => Ok(4),
        "double" | "float64" => Ok(8),
        other => Err(format!("Unsupported PLY property type: {other}")),
    }
}

pub(crate) fn parse_ply_header(path: &str) -> Result<PlyHeaderInfo, String> {
    let file = File::open(path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
    let file_size_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut reader = BufReader::new(file);

    let mut header_lines = Vec::new();
    let mut header_byte_len = 0usize;
    let mut format = None;
    let mut vertex_count = 0usize;
    let mut in_vertex_element = false;
    let mut prop_names = Vec::new();
    let mut prop_sizes = Vec::new();
    let mut prop_types = Vec::new();

    loop {
        let mut buf = Vec::new();
        let n = reader.by_ref().take((64 * 1024 - header_byte_len) as u64)
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("读取 PLY 头失败: {e}"))?;
        if n == 0 {
            return Err("PLY 文件头不完整（缺少 end_header）".to_string());
        }
        header_byte_len += n;
        let line = String::from_utf8_lossy(&buf)
            .trim_end_matches(&['\r', '\n'][..])
            .to_string();

        let parts: Vec<&str> = line.split_whitespace().collect();
        if !parts.is_empty() {
            match parts[0] {
                "format" if parts.len() >= 2 => {
                    format = match parts[1] {
                        "binary_little_endian" => Some(PlyFormat::BinaryLittleEndian),
                        "ascii" => Some(PlyFormat::Ascii),
                        other => return Err(format!("暂不支持的 PLY 格式: {other}")),
                    };
                }
                "element" if parts.len() >= 3 => {
                    if parts[1] == "vertex" {
                        vertex_count = parts[2]
                            .parse::<usize>()
                            .map_err(|_| "无效的 vertex 数量".to_string())?;
                        in_vertex_element = true;
                    } else {
                        if in_vertex_element {
                            return Err("暂不支持包含多个 element 的 PLY 文件处理".to_string());
                        }
                        in_vertex_element = false;
                    }
                }
                "property" if in_vertex_element && parts.len() >= 3 => {
                    if parts[1] == "list" {
                        return Err("暂不支持 list 类型的 vertex property".to_string());
                    }
                    let sz = prop_byte_size(parts[1])?;
                    prop_types.push(parts[1].to_string());
                    prop_sizes.push(sz);
                    prop_names.push(parts[2].to_string());
                }
                _ => {}
            }
        }

        header_lines.push(line.clone());
        if line == "end_header" {
            break;
        }
    }

    let format = format.ok_or_else(|| "PLY 文件缺少 format 声明".to_string())?;
    let find_prop = |name: &str| prop_names.iter().position(|n| n == name);

    let x_idx = find_prop("x").ok_or_else(|| "PLY 缺少 x 属性".to_string())?;
    let y_idx = find_prop("y").ok_or_else(|| "PLY 缺少 y 属性".to_string())?;
    let z_idx = find_prop("z").ok_or_else(|| "PLY 缺少 z 属性".to_string())?;
    let opacity_idx = find_prop("opacity");
    let scale_idx = match (find_prop("scale_0"), find_prop("scale_1"), find_prop("scale_2")) {
        (Some(s0), Some(s1), Some(s2)) => Some([s0, s1, s2]),
        _ => None,
    };
    let rot_idx = match (
        find_prop("rot_0"),
        find_prop("rot_1"),
        find_prop("rot_2"),
        find_prop("rot_3"),
    ) {
        (Some(r0), Some(r1), Some(r2), Some(r3)) => Some([r0, r1, r2, r3]),
        _ => None,
    };

    let mut prop_offsets = Vec::with_capacity(prop_sizes.len());
    let mut acc = 0usize;
    for sz in &prop_sizes {
        prop_offsets.push(acc);
        acc += sz;
    }

    Ok(PlyHeaderInfo {
        format,
        vertex_count,
        file_size_bytes,
        x_idx,
        y_idx,
        z_idx,
        opacity_idx,
        scale_idx,
        rot_idx,
        prop_names,
        prop_sizes,
        prop_offsets,
        prop_types,
        header_lines,
        header_byte_len,
    })
}

#[inline]
pub(crate) fn read_f32_at(buf: &[u8], offset: usize, ty: &str) -> f32 {
    match ty {
        "float" | "float32" => f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()),
        "double" | "float64" => {
            f64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap()) as f32
        }
        "uchar" | "uint8" => buf[offset] as f32,
        "char" | "int8" => (buf[offset] as i8) as f32,
        _ => 0.0,
    }
}

#[inline]
fn write_f32_at(buf: &mut [u8], offset: usize, ty: &str, val: f32) {
    match ty {
        "float" | "float32" => {
            buf[offset..offset + 4].copy_from_slice(&val.to_le_bytes());
        }
        "double" | "float64" => {
            buf[offset..offset + 8].copy_from_slice(&(val as f64).to_le_bytes());
        }
        _ => {}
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

pub fn inspect_ply_bounds(path: &str) -> Result<PlyBounds, String> {
    let stats = analyze_ply_stats(path)?;
    Ok(PlyBounds {
        vertex_count: stats.vertex_count,
        format: stats.format,
        min_x: stats.min_x,
        max_x: stats.max_x,
        min_y: stats.min_y,
        max_y: stats.max_y,
        min_z: stats.min_z,
        max_z: stats.max_z,
    })
}

pub fn analyze_ply_stats(path: &str) -> Result<PlyStats, String> {
    let info = parse_ply_header(path)?;

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_z = 0.0f64;
    let mut finite_count = 0usize;

    let mut min_op = f32::INFINITY;
    let mut max_op = f32::NEG_INFINITY;
    let mut sum_op = 0.0f64;
    let mut op_bins = [0usize; 10];

    let mut min_log_s = f32::INFINITY;
    let mut max_log_s = f32::NEG_INFINITY;

    // Pass 1: Bounds, centroid, opacity stats/histogram, log-scale range
    {
        let mut file = File::open(path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
        let mut discard = vec![0u8; info.header_byte_len];
        file.read_exact(&mut discard)
            .map_err(|e| format!("跳过 PLY 头失败: {e}"))?;

        match info.format {
            PlyFormat::BinaryLittleEndian => {
                let stride: usize = info.prop_sizes.iter().sum();
                let mut reader = BufReader::with_capacity(1024 * 1024, file);
                let mut row = vec![0u8; stride];
                for _ in 0..info.vertex_count {
                    if reader.read_exact(&mut row).is_err() {
                        break;
                    }
                    let x = read_f32_at(&row, info.prop_offsets[info.x_idx], &info.prop_types[info.x_idx]);
                    let y = read_f32_at(&row, info.prop_offsets[info.y_idx], &info.prop_types[info.y_idx]);
                    let z = read_f32_at(&row, info.prop_offsets[info.z_idx], &info.prop_types[info.z_idx]);
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                        min_z = min_z.min(z);
                        max_z = max_z.max(z);
                        sum_x += x as f64;
                        sum_y += y as f64;
                        sum_z += z as f64;
                        finite_count += 1;
                    }
                    if let Some(oi) = info.opacity_idx {
                        let raw = read_f32_at(&row, info.prop_offsets[oi], &info.prop_types[oi]);
                        if raw.is_finite() {
                            let p = sigmoid(raw);
                            min_op = min_op.min(p);
                            max_op = max_op.max(p);
                            sum_op += p as f64;
                            let b = ((p * 10.0).floor() as usize).min(9);
                            op_bins[b] += 1;
                        }
                    }
                    if let Some([s0, s1, s2]) = info.scale_idx {
                        let v0 = read_f32_at(&row, info.prop_offsets[s0], &info.prop_types[s0]);
                        let v1 = read_f32_at(&row, info.prop_offsets[s1], &info.prop_types[s1]);
                        let v2 = read_f32_at(&row, info.prop_offsets[s2], &info.prop_types[s2]);
                        let m = v0.max(v1).max(v2);
                        if m.is_finite() {
                            min_log_s = min_log_s.min(m);
                            max_log_s = max_log_s.max(m);
                        }
                    }
                }
            }
            PlyFormat::Ascii => {
                let reader = BufReader::new(file);
                for line in reader.lines().take(info.vertex_count).flatten() {
                    let cols: Vec<&str> = line.split_whitespace().collect();
                    if let (Some(xs), Some(ys), Some(zs)) = (
                        cols.get(info.x_idx),
                        cols.get(info.y_idx),
                        cols.get(info.z_idx),
                    ) {
                        if let (Ok(x), Ok(y), Ok(z)) =
                            (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                        {
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                min_x = min_x.min(x);
                                max_x = max_x.max(x);
                                min_y = min_y.min(y);
                                max_y = max_y.max(y);
                                min_z = min_z.min(z);
                                max_z = max_z.max(z);
                                sum_x += x as f64;
                                sum_y += y as f64;
                                sum_z += z as f64;
                                finite_count += 1;
                            }
                        }
                    }
                    if let Some(oi) = info.opacity_idx {
                        if let Some(Ok(raw)) = cols.get(oi).map(|s| s.parse::<f32>()) {
                            if raw.is_finite() {
                                let p = sigmoid(raw);
                                min_op = min_op.min(p);
                                max_op = max_op.max(p);
                                sum_op += p as f64;
                                let b = ((p * 10.0).floor() as usize).min(9);
                                op_bins[b] += 1;
                            }
                        }
                    }
                    if let Some([s0, s1, s2]) = info.scale_idx {
                        if let (Some(Ok(v0)), Some(Ok(v1)), Some(Ok(v2))) = (
                            cols.get(s0).map(|s| s.parse::<f32>()),
                            cols.get(s1).map(|s| s.parse::<f32>()),
                            cols.get(s2).map(|s| s.parse::<f32>()),
                        ) {
                            let m = v0.max(v1).max(v2);
                            if m.is_finite() {
                                min_log_s = min_log_s.min(m);
                                max_log_s = max_log_s.max(m);
                            }
                        }
                    }
                }
            }
        }
    }

    if !min_x.is_finite() {
        min_x = -5.0;
        max_x = 5.0;
        min_y = -5.0;
        max_y = 5.0;
        min_z = -5.0;
        max_z = 5.0;
    }

    let denom = finite_count.max(1) as f64;
    let centroid = [
        (sum_x / denom) as f32,
        (sum_y / denom) as f32,
        (sum_z / denom) as f32,
    ];

    // Pass 2: Radius distribution around centroid + fine scale histogram for percentiles
    let mut sum_r = 0.0f64;
    let mut sum_r2 = 0.0f64;
    let mut scale_fine_bins = [0usize; 500];
    let mut scale_total = 0usize;
    let log_span = (max_log_s - min_log_s).max(1e-4);

    if finite_count > 0 {
        let mut file = File::open(path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
        let mut discard = vec![0u8; info.header_byte_len];
        file.read_exact(&mut discard)
            .map_err(|e| format!("跳过 PLY 头失败: {e}"))?;

        match info.format {
            PlyFormat::BinaryLittleEndian => {
                let stride: usize = info.prop_sizes.iter().sum();
                let mut reader = BufReader::with_capacity(1024 * 1024, file);
                let mut row = vec![0u8; stride];
                for _ in 0..info.vertex_count {
                    if reader.read_exact(&mut row).is_err() {
                        break;
                    }
                    let x = read_f32_at(&row, info.prop_offsets[info.x_idx], &info.prop_types[info.x_idx]);
                    let y = read_f32_at(&row, info.prop_offsets[info.y_idx], &info.prop_types[info.y_idx]);
                    let z = read_f32_at(&row, info.prop_offsets[info.z_idx], &info.prop_types[info.z_idx]);
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        let dx = (x - centroid[0]) as f64;
                        let dy = (y - centroid[1]) as f64;
                        let dz = (z - centroid[2]) as f64;
                        let r2 = dx * dx + dy * dy + dz * dz;
                        sum_r += r2.sqrt();
                        sum_r2 += r2;
                    }
                    if let Some([s0, s1, s2]) = info.scale_idx {
                        if min_log_s.is_finite() {
                            let v0 = read_f32_at(&row, info.prop_offsets[s0], &info.prop_types[s0]);
                            let v1 = read_f32_at(&row, info.prop_offsets[s1], &info.prop_types[s1]);
                            let v2 = read_f32_at(&row, info.prop_offsets[s2], &info.prop_types[s2]);
                            let m = v0.max(v1).max(v2);
                            if m.is_finite() {
                                let norm = ((m - min_log_s) / log_span).clamp(0.0, 0.9999);
                                let b = (norm * 500.0) as usize;
                                scale_fine_bins[b.min(499)] += 1;
                                scale_total += 1;
                            }
                        }
                    }
                }
            }
            PlyFormat::Ascii => {
                let reader = BufReader::new(file);
                for line in reader.lines().take(info.vertex_count).flatten() {
                    let cols: Vec<&str> = line.split_whitespace().collect();
                    if let (Some(xs), Some(ys), Some(zs)) = (
                        cols.get(info.x_idx),
                        cols.get(info.y_idx),
                        cols.get(info.z_idx),
                    ) {
                        if let (Ok(x), Ok(y), Ok(z)) =
                            (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                        {
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                let dx = (x - centroid[0]) as f64;
                                let dy = (y - centroid[1]) as f64;
                                let dz = (z - centroid[2]) as f64;
                                let r2 = dx * dx + dy * dy + dz * dz;
                                sum_r += r2.sqrt();
                                sum_r2 += r2;
                            }
                        }
                    }
                    if let Some([s0, s1, s2]) = info.scale_idx {
                        if min_log_s.is_finite() {
                            if let (Some(Ok(v0)), Some(Ok(v1)), Some(Ok(v2))) = (
                                cols.get(s0).map(|s| s.parse::<f32>()),
                                cols.get(s1).map(|s| s.parse::<f32>()),
                                cols.get(s2).map(|s| s.parse::<f32>()),
                            ) {
                                let m = v0.max(v1).max(v2);
                                if m.is_finite() {
                                    let norm = ((m - min_log_s) / log_span).clamp(0.0, 0.9999);
                                    let b = (norm * 500.0) as usize;
                                    scale_fine_bins[b.min(499)] += 1;
                                    scale_total += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let avg_r = sum_r / denom;
    let var_r = (sum_r2 / denom - avg_r * avg_r).max(0.0);
    let std_r = var_r.sqrt();

    let opacity_hist: Vec<HistBucket> = if info.opacity_idx.is_some() {
        (0..10)
            .map(|i| {
                let lo = i as f32 * 0.1;
                let hi = (i + 1) as f32 * 0.1;
                HistBucket {
                    label: format!("{lo:.1}-{hi:.1}"),
                    min_val: lo,
                    max_val: hi,
                    count: op_bins[i],
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let (min_scale_exp, max_scale_exp, p95_scale_exp, p99_scale_exp, scale_hist) =
        if info.scale_idx.is_some() && scale_total > 0 && min_log_s.is_finite() {
            let mut acc = 0usize;
            let mut p95_log = max_log_s;
            let mut p99_log = max_log_s;
            let mut got95 = false;
            let mut got99 = false;
            let mut coarse = [0usize; 10];
            for (idx, &cnt) in scale_fine_bins.iter().enumerate() {
                coarse[(idx * 10) / 500] += cnt;
                acc += cnt;
                let frac = acc as f64 / scale_total as f64;
                let log_val = min_log_s + ((idx as f32 + 0.5) / 500.0) * log_span;
                if !got95 && frac >= 0.95 {
                    p95_log = log_val;
                    got95 = true;
                }
                if !got99 && frac >= 0.99 {
                    p99_log = log_val;
                    got99 = true;
                }
            }
            let hist = (0..10)
                .map(|i| {
                    let l0 = min_log_s + (i as f32 / 10.0) * log_span;
                    let l1 = min_log_s + ((i + 1) as f32 / 10.0) * log_span;
                    let e0 = l0.exp();
                    let e1 = l1.exp();
                    HistBucket {
                        label: format!("{e0:.3}"),
                        min_val: e0,
                        max_val: e1,
                        count: coarse[i],
                    }
                })
                .collect();
            (
                min_log_s.exp(),
                max_log_s.exp(),
                p95_log.exp(),
                p99_log.exp(),
                hist,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, Vec::new())
        };

    Ok(PlyStats {
        vertex_count: info.vertex_count,
        file_size_bytes: info.file_size_bytes,
        format: match info.format {
            PlyFormat::BinaryLittleEndian => "binary_little_endian".to_string(),
            PlyFormat::Ascii => "ascii".to_string(),
        },
        min_x,
        max_x,
        min_y,
        max_y,
        min_z,
        max_z,
        centroid,
        avg_radius: avg_r as f32,
        std_radius: std_r as f32,
        has_opacity: info.opacity_idx.is_some(),
        has_scale: info.scale_idx.is_some(),
        has_rotation: info.rot_idx.is_some(),
        property_names: info.prop_names,
        min_opacity_prob: if min_op.is_finite() { min_op } else { 0.0 },
        max_opacity_prob: if max_op.is_finite() { max_op } else { 1.0 },
        mean_opacity_prob: if info.opacity_idx.is_some() && info.vertex_count > 0 {
            (sum_op / info.vertex_count as f64) as f32
        } else {
            1.0
        },
        opacity_hist,
        min_scale_exp,
        max_scale_exp,
        p95_scale_exp,
        p99_scale_exp,
        scale_hist,
    })
}

/// Euler XYZ (in degrees) -> Quaternion [w, x, y, z] matching Three.js Euler('XYZ')
fn euler_xyz_deg_to_quat(deg: [f32; 3]) -> [f32; 4] {
    let rx = (deg[0].to_radians()) * 0.5;
    let ry = (deg[1].to_radians()) * 0.5;
    let rz = (deg[2].to_radians()) * 0.5;

    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    [
        cx * cy * cz - sx * sy * sz, // w
        sx * cy * cz + cx * sy * sz, // x
        cx * sy * cz - sx * cy * sz, // y
        cx * cy * sz + sx * sy * cz, // z
    ]
}

#[inline]
pub(crate) fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
pub(crate) fn quat_rotate_vec(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [w, qx, qy, qz] = q;
    let [vx, vy, vz] = v;
    let ix = w * vx + qy * vz - qz * vy;
    let iy = w * vy + qz * vx - qx * vz;
    let iz = w * vz + qx * vy - qy * vx;
    let iw = -qx * vx - qy * vy - qz * vz;
    [
        ix * w + iw * -qx + iy * -qz - iz * -qy,
        iy * w + iw * -qy + iz * -qx - ix * -qz,
        iz * w + iw * -qz + ix * -qy - iy * -qx,
    ]
}

#[inline]
fn point_in_rect(step: &MarqueeStep, x: f32, y: f32, z: f32) -> bool {
    let (Some(e), Some(ndc_min), Some(ndc_max)) =
        (&step.clip_matrix, &step.ndc_min, &step.ndc_max)
    else {
        return false;
    };
    let cw = e[3] * x + e[7] * y + e[11] * z + e[15];
    if cw <= 1e-6 {
        return false;
    }
    let inv_w = 1.0 / cw;
    let nx = (e[0] * x + e[4] * y + e[8] * z + e[12]) * inv_w;
    let ny = (e[1] * x + e[5] * y + e[9] * z + e[13]) * inv_w;
    let nz = (e[2] * x + e[6] * y + e[10] * z + e[14]) * inv_w;
    nx >= ndc_min[0]
        && nx <= ndc_max[0]
        && ny >= ndc_min[1]
        && ny <= ndc_max[1]
        && nz >= -1.0
        && nz <= 1.0
}

#[inline]
fn point_deleted_by_action(action: &MarqueeDeleteAction, x: f32, y: f32, z: f32) -> bool {
    let mut selected = false;
    for step in &action.steps {
        if step.kind == "invert" {
            selected = !selected;
        } else {
            let inside = point_in_rect(step, x, y, z);
            match step.op.as_deref() {
                Some("add") => selected = selected || inside,
                Some("subtract") => selected = selected && !inside,
                _ => selected = inside,
            }
        }
    }
    if action.delete_unselected {
        !selected
    } else {
        selected
    }
}

pub fn process_ply_file(req: &ProcessPlyRequest, resolved_output_path: &str) -> Result<ProcessPlyResult, String> {
    let info = parse_ply_header(&req.input_path)?;

    // If statistical outlier sigma filtering is requested, compute centroid + radius threshold first
    let outlier_limit_sq = if let Some(sigma) = req.max_outlier_sigma {
        if sigma > 0.0 {
            let stats = analyze_ply_stats(&req.input_path)?;
            let limit = stats.avg_radius + sigma * stats.std_radius;
            Some((stats.centroid, limit * limit))
        } else {
            None
        }
    } else {
        None
    };

    let min_op_prob = req.min_opacity_prob.filter(|&v| v > 0.0);
    let min_log_scale = req.min_scale_exp.filter(|&v| v > 0.0).map(|v| v.ln());
    let max_log_scale = req.max_scale_exp.filter(|&v| v > 0.0).map(|v| v.ln());

    let transform = req.transform.as_ref().and_then(|t| {
        let has_t = t.translate.iter().any(|&v| v.abs() > 1e-6);
        let has_r = t.rotate_deg.iter().any(|&v| v.abs() > 1e-4);
        let has_s = (t.scale - 1.0).abs() > 1e-5 && t.scale > 0.0;
        if has_t || has_r || has_s {
            Some((
                t.translate,
                euler_xyz_deg_to_quat(t.rotate_deg),
                t.scale.max(1e-5),
                has_r,
                has_s,
            ))
        } else {
            None
        }
    });

    let mut in_file = File::open(&req.input_path).map_err(|e| format!("无法打开输入 PLY: {e}"))?;
    let mut discard = vec![0u8; info.header_byte_len];
    in_file
        .read_exact(&mut discard)
        .map_err(|e| format!("跳过 PLY 头失败: {e}"))?;

    let mut kept_binary = Vec::new();
    let mut kept_ascii = Vec::new();
    let mut kept_count = 0usize;
    let mut removed_by_bounds = 0usize;
    let mut removed_by_opacity = 0usize;
    let mut removed_by_scale = 0usize;
    let mut removed_by_outlier = 0usize;
    let mut removed_by_marquee = 0usize;
    let marquee_ops = req.marquee_ops.as_deref().unwrap_or(&[]);

    let check_filters = |x: f32,
                         y: f32,
                         z: f32,
                         op_raw: Option<f32>,
                         scales: Option<[f32; 3]>,
                         removed_by_bounds: &mut usize,
                         removed_by_opacity: &mut usize,
                         removed_by_scale: &mut usize,
                         removed_by_outlier: &mut usize,
                         removed_by_marquee: &mut usize|
     -> bool {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            *removed_by_bounds += 1;
            return false;
        }
        if let Some(ref b) = req.crop_box {
            if x < b.min_x
                || x > b.max_x
                || y < b.min_y
                || y > b.max_y
                || z < b.min_z
                || z > b.max_z
            {
                *removed_by_bounds += 1;
                return false;
            }
        }
        for action in marquee_ops {
            if point_deleted_by_action(action, x, y, z) {
                *removed_by_marquee += 1;
                return false;
            }
        }
        if let (Some(min_p), Some(raw)) = (min_op_prob, op_raw) {
            if !raw.is_finite() || sigmoid(raw) < min_p {
                *removed_by_opacity += 1;
                return false;
            }
        }
        if let Some([s0, s1, s2]) = scales {
            let max_s = s0.max(s1).max(s2);
            let min_s = s0.min(s1).min(s2);
            if !max_s.is_finite() || !min_s.is_finite() {
                *removed_by_scale += 1;
                return false;
            }
            if let Some(lo) = min_log_scale {
                if max_s < lo {
                    *removed_by_scale += 1;
                    return false;
                }
            }
            if let Some(hi) = max_log_scale {
                if max_s > hi {
                    *removed_by_scale += 1;
                    return false;
                }
            }
        }
        if let Some((c, limit_sq)) = outlier_limit_sq {
            let dx = x - c[0];
            let dy = y - c[1];
            let dz = z - c[2];
            if dx * dx + dy * dy + dz * dz > limit_sq {
                *removed_by_outlier += 1;
                return false;
            }
        }
        true
    };

    match info.format {
        PlyFormat::BinaryLittleEndian => {
            let stride: usize = info.prop_sizes.iter().sum();
            let mut reader = BufReader::with_capacity(1024 * 1024, in_file);
            let mut row = vec![0u8; stride];
            for _ in 0..info.vertex_count {
                if reader.read_exact(&mut row).is_err() {
                    break;
                }
                let x = read_f32_at(&row, info.prop_offsets[info.x_idx], &info.prop_types[info.x_idx]);
                let y = read_f32_at(&row, info.prop_offsets[info.y_idx], &info.prop_types[info.y_idx]);
                let z = read_f32_at(&row, info.prop_offsets[info.z_idx], &info.prop_types[info.z_idx]);
                let op_raw = info
                    .opacity_idx
                    .map(|oi| read_f32_at(&row, info.prop_offsets[oi], &info.prop_types[oi]));
                let scales = info.scale_idx.map(|[s0, s1, s2]| {
                    [
                        read_f32_at(&row, info.prop_offsets[s0], &info.prop_types[s0]),
                        read_f32_at(&row, info.prop_offsets[s1], &info.prop_types[s1]),
                        read_f32_at(&row, info.prop_offsets[s2], &info.prop_types[s2]),
                    ]
                });

                if !check_filters(
                    x,
                    y,
                    z,
                    op_raw,
                    scales,
                    &mut removed_by_bounds,
                    &mut removed_by_opacity,
                    &mut removed_by_scale,
                    &mut removed_by_outlier,
                    &mut removed_by_marquee,
                ) {
                    continue;
                }

                if let Some((t, q_rot, s, has_r, has_s)) = transform {
                    let scaled = [x * s, y * s, z * s];
                    let rot_p = if has_r {
                        quat_rotate_vec(q_rot, scaled)
                    } else {
                        scaled
                    };
                    write_f32_at(
                        &mut row,
                        info.prop_offsets[info.x_idx],
                        &info.prop_types[info.x_idx],
                        rot_p[0] + t[0],
                    );
                    write_f32_at(
                        &mut row,
                        info.prop_offsets[info.y_idx],
                        &info.prop_types[info.y_idx],
                        rot_p[1] + t[1],
                    );
                    write_f32_at(
                        &mut row,
                        info.prop_offsets[info.z_idx],
                        &info.prop_types[info.z_idx],
                        rot_p[2] + t[2],
                    );

                    if has_s {
                        if let (Some([s0, s1, s2]), Some(sc)) = (info.scale_idx, scales) {
                            let ln_s = s.ln();
                            write_f32_at(&mut row, info.prop_offsets[s0], &info.prop_types[s0], sc[0] + ln_s);
                            write_f32_at(&mut row, info.prop_offsets[s1], &info.prop_types[s1], sc[1] + ln_s);
                            write_f32_at(&mut row, info.prop_offsets[s2], &info.prop_types[s2], sc[2] + ln_s);
                        }
                    }

                    if has_r {
                        if let Some([r0, r1, r2, r3]) = info.rot_idx {
                            let q_orig = [
                                read_f32_at(&row, info.prop_offsets[r0], &info.prop_types[r0]),
                                read_f32_at(&row, info.prop_offsets[r1], &info.prop_types[r1]),
                                read_f32_at(&row, info.prop_offsets[r2], &info.prop_types[r2]),
                                read_f32_at(&row, info.prop_offsets[r3], &info.prop_types[r3]),
                            ];
                            let q_new = quat_mul(q_rot, q_orig);
                            let len = (q_new[0] * q_new[0]
                                + q_new[1] * q_new[1]
                                + q_new[2] * q_new[2]
                                + q_new[3] * q_new[3])
                                .sqrt()
                                .max(1e-8);
                            write_f32_at(&mut row, info.prop_offsets[r0], &info.prop_types[r0], q_new[0] / len);
                            write_f32_at(&mut row, info.prop_offsets[r1], &info.prop_types[r1], q_new[1] / len);
                            write_f32_at(&mut row, info.prop_offsets[r2], &info.prop_types[r2], q_new[2] / len);
                            write_f32_at(&mut row, info.prop_offsets[r3], &info.prop_types[r3], q_new[3] / len);
                        }
                    }
                }

                kept_binary.extend_from_slice(&row);
                kept_count += 1;
            }
        }
        PlyFormat::Ascii => {
            let reader = BufReader::new(in_file);
            for line in reader.lines().take(info.vertex_count).flatten() {
                let mut cols: Vec<String> = line.split_whitespace().map(|s| s.to_string()).collect();
                let (Ok(x), Ok(y), Ok(z)) = (
                    cols.get(info.x_idx).map(|s| s.parse::<f32>()).unwrap_or(Err(std::num::ParseFloatError::from("".parse::<f32>().unwrap_err()))),
                    cols.get(info.y_idx).map(|s| s.parse::<f32>()).unwrap_or(Err(std::num::ParseFloatError::from("".parse::<f32>().unwrap_err()))),
                    cols.get(info.z_idx).map(|s| s.parse::<f32>()).unwrap_or(Err(std::num::ParseFloatError::from("".parse::<f32>().unwrap_err()))),
                ) else {
                    continue;
                };
                let op_raw = info
                    .opacity_idx
                    .and_then(|oi| cols.get(oi).and_then(|s| s.parse::<f32>().ok()));
                let scales = info.scale_idx.and_then(|[s0, s1, s2]| {
                    Some([
                        cols.get(s0)?.parse::<f32>().ok()?,
                        cols.get(s1)?.parse::<f32>().ok()?,
                        cols.get(s2)?.parse::<f32>().ok()?,
                    ])
                });

                if !check_filters(
                    x,
                    y,
                    z,
                    op_raw,
                    scales,
                    &mut removed_by_bounds,
                    &mut removed_by_opacity,
                    &mut removed_by_scale,
                    &mut removed_by_outlier,
                    &mut removed_by_marquee,
                ) {
                    continue;
                }

                if let Some((t, q_rot, s, has_r, has_s)) = transform {
                    let scaled = [x * s, y * s, z * s];
                    let rot_p = if has_r {
                        quat_rotate_vec(q_rot, scaled)
                    } else {
                        scaled
                    };
                    cols[info.x_idx] = format!("{}", rot_p[0] + t[0]);
                    cols[info.y_idx] = format!("{}", rot_p[1] + t[1]);
                    cols[info.z_idx] = format!("{}", rot_p[2] + t[2]);

                    if has_s {
                        if let (Some([s0, s1, s2]), Some(sc)) = (info.scale_idx, scales) {
                            let ln_s = s.ln();
                            cols[s0] = format!("{}", sc[0] + ln_s);
                            cols[s1] = format!("{}", sc[1] + ln_s);
                            cols[s2] = format!("{}", sc[2] + ln_s);
                        }
                    }

                    if has_r {
                        if let Some([r0, r1, r2, r3]) = info.rot_idx {
                            if let (Ok(w), Ok(qx), Ok(qy), Ok(qz)) = (
                                cols[r0].parse::<f32>(),
                                cols[r1].parse::<f32>(),
                                cols[r2].parse::<f32>(),
                                cols[r3].parse::<f32>(),
                            ) {
                                let q_new = quat_mul(q_rot, [w, qx, qy, qz]);
                                let len = (q_new[0] * q_new[0]
                                    + q_new[1] * q_new[1]
                                    + q_new[2] * q_new[2]
                                    + q_new[3] * q_new[3])
                                    .sqrt()
                                    .max(1e-8);
                                cols[r0] = format!("{}", q_new[0] / len);
                                cols[r1] = format!("{}", q_new[1] / len);
                                cols[r2] = format!("{}", q_new[2] / len);
                                cols[r3] = format!("{}", q_new[3] / len);
                            }
                        }
                    }
                }

                kept_ascii.push(cols.join(" "));
                kept_count += 1;
            }
        }
    }

    let target_path = std::path::Path::new(resolved_output_path);
    if let Some(parent) = target_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建输出目录失败: {e}"))?;
    }

    // Write to a temporary sibling file first so in-place saves never corrupt the source file
    let tmp_name = format!(
        ".{}.tmp_{}",
        target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output.ply"),
        std::process::id()
    );
    let tmp_path = target_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(tmp_name);

    {
        let out_file =
            File::create(&tmp_path).map_err(|e| format!("无法创建临时输出 PLY: {e}"))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);

        for line in &info.header_lines {
            if line.starts_with("element vertex ") {
                writeln!(writer, "element vertex {kept_count}")
                    .map_err(|e| format!("写入头失败: {e}"))?;
            } else {
                writeln!(writer, "{line}").map_err(|e| format!("写入头失败: {e}"))?;
            }
        }

        match info.format {
            PlyFormat::BinaryLittleEndian => {
                writer
                    .write_all(&kept_binary)
                    .map_err(|e| format!("写入二进制数据失败: {e}"))?;
            }
            PlyFormat::Ascii => {
                for line in kept_ascii {
                    writeln!(writer, "{line}").map_err(|e| format!("写入文本数据失败: {e}"))?;
                }
            }
        }
        writer.flush().map_err(|e| format!("刷新输出失败: {e}"))?;
    }

    if let Err(rename_err) = std::fs::rename(&tmp_path, target_path) {
        if target_path.exists() {
            std::fs::remove_file(target_path)
                .map_err(|e| format!("替换原文件失败 ({rename_err}): {e}"))?;
            std::fs::rename(&tmp_path, target_path)
                .map_err(|e| format!("写入目标文件失败: {e}"))?;
        } else {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("写入目标文件失败: {rename_err}"));
        }
    }

    let file_size_bytes = std::fs::metadata(resolved_output_path)
        .map(|m| m.len())
        .unwrap_or(0);

    Ok(ProcessPlyResult {
        original_count: info.vertex_count,
        kept_count,
        removed_by_bounds,
        removed_by_opacity,
        removed_by_scale,
        removed_by_outlier,
        removed_by_marquee,
        output_path: resolved_output_path.to_string(),
        file_size_bytes,
    })
}

pub fn crop_ply_file(
    input_path: &str,
    output_path: &str,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
) -> Result<CropResult, String> {
    let req = ProcessPlyRequest {
        input_path: input_path.to_string(),
        output_path: Some(output_path.to_string()),
        project_dir: None,
        register_version: false,
        version_name: None,
        crop_box: Some(CropBox {
            min_x,
            max_x,
            min_y,
            max_y,
            min_z,
            max_z,
        }),
        min_opacity_prob: None,
        min_scale_exp: None,
        max_scale_exp: None,
        max_outlier_sigma: None,
        transform: None,
        marquee_ops: None,
    };
    let res = process_ply_file(&req, output_path)?;
    Ok(CropResult {
        original_count: res.original_count,
        kept_count: res.kept_count,
        output_path: res.output_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ply_path(name: &str) -> std::path::PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("ply_test_{name}_{ts}.ply"))
    }

    fn write_sample_binary_ply(path: &std::path::Path) {
        let header = concat!(
            "ply\n",
            "format binary_little_endian 1.0\n",
            "element vertex 4\n",
            "property float x\n",
            "property float y\n",
            "property float z\n",
            "property float opacity\n",
            "property float scale_0\n",
            "property float scale_1\n",
            "property float scale_2\n",
            "property float rot_0\n",
            "property float rot_1\n",
            "property float rot_2\n",
            "property float rot_3\n",
            "end_header\n",
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(header.as_bytes());
        // 4 points:
        // P0: inside, opaque (logit 2.0 -> ~0.88), normal scale (0.0 -> exp 1.0)
        // P1: inside, transparent (logit -4.0 -> ~0.018), normal scale
        // P2: inside, opaque, huge scale (logit 3.0 -> exp 20.08)
        // P3: outside crop box (x = 50.0)
        let rows: [[f32; 11]; 4] = [
            [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -4.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [50.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ];
        for row in rows {
            for val in row {
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn test_analyze_and_process_binary_ply() {
        let in_path = temp_ply_path("in");
        let out_path = temp_ply_path("out");
        write_sample_binary_ply(&in_path);

        let stats = analyze_ply_stats(in_path.to_str().unwrap()).unwrap();
        assert_eq!(stats.vertex_count, 4);
        assert!(stats.has_opacity);
        assert!(stats.has_scale);
        assert!(stats.has_rotation);
        assert_eq!(stats.opacity_hist.len(), 10);
        assert_eq!(stats.scale_hist.len(), 10);
        assert!((stats.max_x - 50.0).abs() < 1e-4);

        let req = ProcessPlyRequest {
            input_path: in_path.to_string_lossy().to_string(),
            output_path: Some(out_path.to_string_lossy().to_string()),
            project_dir: None,
            register_version: false,
            version_name: None,
            crop_box: Some(CropBox {
                min_x: -5.0,
                max_x: 5.0,
                min_y: -5.0,
                max_y: 5.0,
                min_z: -5.0,
                max_z: 5.0,
            }),
            min_opacity_prob: Some(0.5),
            min_scale_exp: None,
            max_scale_exp: Some(5.0),
            max_outlier_sigma: None,
            transform: Some(PlyTransform {
                translate: [10.0, 0.0, 0.0],
                rotate_deg: [0.0, 0.0, 90.0],
                scale: 2.0,
            }),
            marquee_ops: None,
        };

        let res = process_ply_file(&req, out_path.to_str().unwrap()).unwrap();
        assert_eq!(res.original_count, 4);
        assert_eq!(res.removed_by_bounds, 1); // P3
        assert_eq!(res.removed_by_opacity, 1); // P1
        assert_eq!(res.removed_by_scale, 1); // P2
        assert_eq!(res.removed_by_marquee, 0);
        assert_eq!(res.kept_count, 1); // Only P0 kept

        // Test marquee exclusion using identity-like clip matrix (maps x->ndcX, y->ndcY, z->ndcZ)
        let marquee_out = temp_ply_path("marquee");
        let marquee_req = ProcessPlyRequest {
            input_path: in_path.to_string_lossy().to_string(),
            output_path: Some(marquee_out.to_string_lossy().to_string()),
            project_dir: None,
            register_version: false,
            version_name: None,
            crop_box: None,
            min_opacity_prob: None,
            min_scale_exp: None,
            max_scale_exp: None,
            max_outlier_sigma: None,
            transform: None,
            marquee_ops: Some(vec![MarqueeDeleteAction {
                steps: vec![MarqueeStep {
                    kind: "rect".to_string(),
                    clip_matrix: Some([
                        1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0, 0.0, 0.0,
                        0.0, 0.0, 1.0, 0.0,
                        0.0, 0.0, 0.0, 1.0,
                    ]),
                    ndc_min: Some([0.5, -0.5]),
                    ndc_max: Some([1.5, 0.5]),
                    op: Some("replace".to_string()),
                }],
                delete_unselected: false,
            }]),
        };
        let m_res = process_ply_file(&marquee_req, marquee_out.to_str().unwrap()).unwrap();
        assert_eq!(m_res.removed_by_marquee, 1); // P0 at (1,0,0) excluded; P3 at (50,0,0) has ndcX=50 outside [0.5,1.5]
        assert_eq!(m_res.kept_count, 3);
        let _ = std::fs::remove_file(&marquee_out);

        // P0 was (1,0,0), scaled by 2 -> (2,0,0), rotated +90 deg Z -> (0,2,0), translated + (10,0,0) -> (10,2,0)
        let out_stats = analyze_ply_stats(out_path.to_str().unwrap()).unwrap();
        assert_eq!(out_stats.vertex_count, 1);
        assert!((out_stats.min_x - 10.0).abs() < 1e-3);
        assert!((out_stats.min_y - 2.0).abs() < 1e-3);
        assert!((out_stats.min_z - 0.0).abs() < 1e-3);
        assert!((out_stats.min_scale_exp - 2.0).abs() < 1e-3);

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }
}
