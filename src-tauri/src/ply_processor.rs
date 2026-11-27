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
pub struct CropResult {
    pub original_count: usize,
    pub kept_count: usize,
    pub output_path: String,
}

#[derive(Debug, Clone)]
enum PlyFormat {
    BinaryLittleEndian,
    Ascii,
}

#[derive(Debug, Clone)]
struct PlyHeaderInfo {
    format: PlyFormat,
    vertex_count: usize,
    x_idx: usize,
    y_idx: usize,
    z_idx: usize,
    prop_sizes: Vec<usize>,
    prop_types: Vec<String>,
    header_lines: Vec<String>,
    header_byte_len: usize,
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

fn parse_ply_header(path: &str) -> Result<PlyHeaderInfo, String> {
    let file = File::open(path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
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
        let n = reader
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
                            return Err("暂不支持包含多个 element 的 PLY 文件裁剪".to_string());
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
    let x_idx = prop_names
        .iter()
        .position(|n| n == "x")
        .ok_or_else(|| "PLY 缺少 x 属性".to_string())?;
    let y_idx = prop_names
        .iter()
        .position(|n| n == "y")
        .ok_or_else(|| "PLY 缺少 y 属性".to_string())?;
    let z_idx = prop_names
        .iter()
        .position(|n| n == "z")
        .ok_or_else(|| "PLY 缺少 z 属性".to_string())?;

    Ok(PlyHeaderInfo {
        format,
        vertex_count,
        x_idx,
        y_idx,
        z_idx,
        prop_sizes,
        prop_types,
        header_lines,
        header_byte_len,
    })
}

fn read_f32_at(buf: &[u8], offset: usize, ty: &str) -> f32 {
    match ty {
        "float" | "float32" => f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()),
        "double" | "float64" => {
            f64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap()) as f32
        }
        _ => 0.0,
    }
}

pub fn inspect_ply_bounds(path: &str) -> Result<PlyBounds, String> {
    let info = parse_ply_header(path)?;
    let mut file = File::open(path).map_err(|e| format!("无法打开 PLY 文件: {e}"))?;
    let mut discard = vec![0u8; info.header_byte_len];
    file.read_exact(&mut discard)
        .map_err(|e| format!("跳过 PLY 头失败: {e}"))?;

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    match info.format {
        PlyFormat::BinaryLittleEndian => {
            let stride: usize = info.prop_sizes.iter().sum();
            let off_x: usize = info.prop_sizes[..info.x_idx].iter().sum();
            let off_y: usize = info.prop_sizes[..info.y_idx].iter().sum();
            let off_z: usize = info.prop_sizes[..info.z_idx].iter().sum();

            let mut reader = BufReader::with_capacity(1024 * 1024, file);
            let mut row = vec![0u8; stride];
            for _ in 0..info.vertex_count {
                if reader.read_exact(&mut row).is_err() {
                    break;
                }
                let x = read_f32_at(&row, off_x, &info.prop_types[info.x_idx]);
                let y = read_f32_at(&row, off_y, &info.prop_types[info.y_idx]);
                let z = read_f32_at(&row, off_z, &info.prop_types[info.z_idx]);
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    min_z = min_z.min(z);
                    max_z = max_z.max(z);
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
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                        min_z = min_z.min(z);
                        max_z = max_z.max(z);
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

    Ok(PlyBounds {
        vertex_count: info.vertex_count,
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
    let info = parse_ply_header(input_path)?;
    let mut in_file = File::open(input_path).map_err(|e| format!("无法打开输入 PLY: {e}"))?;
    let mut discard = vec![0u8; info.header_byte_len];
    in_file
        .read_exact(&mut discard)
        .map_err(|e| format!("跳过 PLY 头失败: {e}"))?;

    let mut kept_binary = Vec::new();
    let mut kept_ascii = Vec::new();
    let mut kept_count = 0usize;

    match info.format {
        PlyFormat::BinaryLittleEndian => {
            let stride: usize = info.prop_sizes.iter().sum();
            let off_x: usize = info.prop_sizes[..info.x_idx].iter().sum();
            let off_y: usize = info.prop_sizes[..info.y_idx].iter().sum();
            let off_z: usize = info.prop_sizes[..info.z_idx].iter().sum();

            let mut reader = BufReader::with_capacity(1024 * 1024, in_file);
            let mut row = vec![0u8; stride];
            for _ in 0..info.vertex_count {
                if reader.read_exact(&mut row).is_err() {
                    break;
                }
                let x = read_f32_at(&row, off_x, &info.prop_types[info.x_idx]);
                let y = read_f32_at(&row, off_y, &info.prop_types[info.y_idx]);
                let z = read_f32_at(&row, off_z, &info.prop_types[info.z_idx]);
                if x >= min_x && x <= max_x && y >= min_y && y <= max_y && z >= min_z && z <= max_z {
                    kept_binary.extend_from_slice(&row);
                    kept_count += 1;
                }
            }
        }
        PlyFormat::Ascii => {
            let reader = BufReader::new(in_file);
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
                        if x >= min_x
                            && x <= max_x
                            && y >= min_y
                            && y <= max_y
                            && z >= min_z
                            && z <= max_z
                        {
                            kept_ascii.push(line);
                            kept_count += 1;
                        }
                    }
                }
            }
        }
    }

    let out_file = File::create(output_path).map_err(|e| format!("无法创建输出 PLY: {e}"))?;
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

    Ok(CropResult {
        original_count: info.vertex_count,
        kept_count,
        output_path: output_path.to_string(),
    })
}
