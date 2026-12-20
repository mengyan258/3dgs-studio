use crate::ply_processor::{parse_ply_header, quat_mul, quat_rotate_vec, read_f32_at, PlyFormat, PlyHeaderInfo};
use crate::scene_store::{file_error, parent_dir, unit_quaternion, LocalCrop, SceneNode, TempOutput};
use serde::Serialize;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const CORE: [&str; 14] = [
    "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
    "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
];
const NORMAL: [&str; 3] = ["nx", "ny", "nz"];
const COEFFS: [usize; 4] = [0, 3, 8, 15];
const COUNT_WIDTH: usize = 20;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub point_count: usize,
    pub bytes: u64,
    pub sh_degree: usize,
}

pub struct GaussianPly {
    path: PathBuf,
    header: PlyHeaderInfo,
    pub(crate) core: [usize; 14],
    normal: Option<[usize; 3]>,
    rest: Vec<usize>,
    stride: usize,
    pub info: ModelInfo,
}

impl GaussianPly {
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::parse(path).map_err(|e| format!("{}：{e}", path.display()))
    }

    fn parse(path: &Path) -> Result<Self, String> {
        let header = parse_ply_header(path.to_str().ok_or("模型路径无法用 UTF-8 表示")?)?;
        let names = &header.prop_names;
        if header.header_lines.first().map(String::as_str) != Some("ply")
            || header.header_lines.iter().filter(|line| line.split_whitespace().next() == Some("element")).count() != 1
            || names.iter().enumerate().any(|(i, name)| names[..i].contains(name))
        {
            return Err("需要只有一个顶点元素、属性不重复的标准高斯 PLY".into());
        }
        if header.prop_types.iter().any(|ty| !matches!(ty.as_str(), "float" | "float32" | "double" | "float64")) {
            return Err("高斯属性必须是浮点数".into());
        }
        let indices = |fields: &[&str]| -> Result<Vec<usize>, String> {
            fields.iter().map(|name| {
                names.iter().position(|n| n == name).ok_or_else(|| format!("缺少高斯属性 {name}"))
            }).collect()
        };
        let core = indices(&CORE)?.try_into().unwrap();
        let normal = if names.iter().any(|name| NORMAL.contains(&name.as_str())) {
            Some(indices(&NORMAL)?.try_into().unwrap())
        } else {
            None
        };
        let rest_count = names.iter().filter(|name| name.starts_with("f_rest_")).count();
        let sh_degree = COEFFS.iter().position(|count| count * 3 == rest_count)
            .ok_or("球谐属性组不完整或超过三阶")?;
        if names.len() != CORE.len() + rest_count + normal.map_or(0, |_| 3) {
            return Err("包含无法保真合并的未知顶点属性".into());
        }
        let rest_names: Vec<_> = (0..rest_count).map(|i| format!("f_rest_{i}")).collect();
        let rest = indices(&rest_names.iter().map(String::as_str).collect::<Vec<_>>())?;
        let stride: usize = header.prop_sizes.iter().sum();
        if matches!(header.format, PlyFormat::BinaryLittleEndian)
            && header.vertex_count.checked_mul(stride).and_then(|size| size.checked_add(header.header_byte_len)).map(|size| size as u64) != Some(header.file_size_bytes)
        {
            return Err("二进制顶点数据长度与 PLY 头不符".into());
        }
        let info = ModelInfo { point_count: header.vertex_count, bytes: header.file_size_bytes, sh_degree };
        Ok(Self { path: path.to_path_buf(), header, core, normal, rest, stride, info })
    }

    pub fn needs_conversion(&self) -> bool {
        matches!(self.header.format, PlyFormat::Ascii)
            || self.header.prop_types.iter().any(|ty| matches!(ty.as_str(), "double" | "float64"))
    }

    pub(crate) fn rows(&self, mut visit: impl FnMut(&[f32]) -> Result<(), String>) -> Result<(), String> {
        let mut reader = BufReader::with_capacity(128 * 1024, File::open(&self.path).map_err(file_error)?);
        reader.seek(SeekFrom::Start(self.header.header_byte_len as u64)).map_err(file_error)?;
        let mut row = vec![0.0; self.header.prop_names.len()];
        let mut binary = vec![0; self.stride];
        let mut line = String::new();
        for i in 0..self.info.point_count {
            match self.header.format {
                PlyFormat::BinaryLittleEndian => {
                    reader.read_exact(&mut binary).map_err(file_error)?;
                    for (index, value) in row.iter_mut().enumerate() {
                        *value = read_f32_at(&binary, self.header.prop_offsets[index], &self.header.prop_types[index]);
                    }
                }
                PlyFormat::Ascii => {
                    line.clear();
                    (&mut reader).take(16 * 1024).read_line(&mut line).map_err(file_error)?;
                    let mut cells = line.split_whitespace();
                    for value in &mut row {
                        *value = cells.next().and_then(|cell| cell.parse().ok())
                            .ok_or_else(|| format!("第 {} 个顶点的数据无效", i + 1))?;
                    }
                    if cells.next().is_some() {
                        return Err(format!("第 {} 个顶点有多余属性", i + 1));
                    }
                }
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!("第 {} 个顶点包含非有限数值", i + 1));
            }
            visit(&row).map_err(|e| format!("{}，顶点 {}：{e}", self.path.display(), i + 1))?;
        }
        if matches!(self.header.format, PlyFormat::Ascii) {
            loop {
                let bytes = reader.fill_buf().map_err(file_error)?;
                if bytes.is_empty() {
                    break;
                }
                if !bytes.iter().all(u8::is_ascii_whitespace) {
                    return Err("ASCII PLY 含有未声明的顶点数据".into());
                }
                let count = bytes.len();
                reader.consume(count);
            }
        }
        Ok(())
    }

    pub(crate) fn ordered_fields(&self) -> Vec<(String, usize)> {
        CORE.iter().zip(self.core).map(|(name, index)| ((*name).into(), index))
            .chain(self.rest.iter().enumerate().map(|(i, &index)| (format!("f_rest_{i}"), index)))
            .collect()
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportPlan {
    pub point_count_upper_bound: usize,
    pub byte_upper_bound: u64,
    pub sh_degree: usize,
    pub nodes: Vec<ExportNodeInfo>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportNodeInfo {
    pub node_id: String,
    pub model: ModelInfo,
    pub cropped: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub path: PathBuf,
    pub point_count: usize,
    pub bytes: u64,
    pub index_warning: Option<String>,
}

pub struct ExportInput {
    pub ply: GaussianPly,
    pub node: SceneNode,
}

pub fn plan(inputs: &[ExportInput]) -> Result<ExportPlan, String> {
    if inputs.is_empty() {
        return Err("请选择至少一个模型对象".into());
    }
    let nodes = inputs.iter().map(|input| ExportNodeInfo {
        node_id: input.node.id.clone(),
        model: input.ply.info,
        cropped: input.node.crop_local.is_some(),
    }).collect::<Vec<_>>();
    let point_count_upper_bound = inputs.iter().try_fold(0usize, |total, input| {
        total.checked_add(input.ply.info.point_count).ok_or("顶点总数超出支持范围")
    })?;
    let sh_degree = inputs.iter().map(|input| input.ply.info.sh_degree).max().unwrap_or(0);
    let stride = 4 * (CORE.len() + 3 + 3 * COEFFS[sh_degree]);
    let byte_upper_bound = (point_count_upper_bound as u64).saturating_mul(stride as u64).saturating_add(4096);
    Ok(ExportPlan { point_count_upper_bound, byte_upper_bound, sh_degree, nodes })
}

pub fn write(
    inputs: &[ExportInput],
    dest: &Path,
    allow_empty: bool,
    min_degree: usize,
    progress: impl FnMut(usize, usize) -> Result<(), String>,
) -> Result<ExportResult, String> {
    write_selection(inputs, dest, allow_empty, min_degree, progress, |_, _, _| true)
}

pub(crate) fn write_selection(
    inputs: &[ExportInput],
    dest: &Path,
    allow_empty: bool,
    min_degree: usize,
    mut progress: impl FnMut(usize, usize) -> Result<(), String>,
    mut keep: impl FnMut(&SceneNode, usize, [f32; 3]) -> bool,
) -> Result<ExportResult, String> {
    let plan = plan(inputs)?;
    if !dest.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("ply")) {
        return Err("目标文件的扩展名必须是 .ply".into());
    }
    if dest.exists() {
        return Err("目标文件已存在，请更换名称".into());
    }
    let mut temp = TempOutput::new(parent_dir(dest)?)?;
    let include_normals = inputs.iter().any(|input| input.ply.normal.is_some());
    let count_offset;
    let mut count = 0usize;
    let mut scanned = 0usize;
    let out_degree = plan.sh_degree.max(min_degree);
    let write_stride = (CORE.len() + usize::from(include_normals) * 3 + COEFFS[out_degree] * 3) * 4;
    let mut header = String::from("ply\nformat binary_little_endian 1.0\nelement vertex ");
    count_offset = header.len() as u64;
    header.push_str(&format!("{:0COUNT_WIDTH$}\n", 0));
    for name in CORE.iter().chain(if include_normals { NORMAL.as_slice() } else { &[] }) {
        header.push_str(&format!("property float {name}\n"));
    }
    for i in 0..COEFFS[out_degree] * 3 {
        header.push_str(&format!("property float f_rest_{i}\n"));
    }
    header.push_str("end_header\n");
    {
        let mut writer = BufWriter::with_capacity(128 * 1024, &mut temp.file);
        writer.write_all(header.as_bytes()).map_err(file_error)?;
        for input in inputs {
            let ply = &input.ply;
            let node = &input.node;
            progress(scanned, plan.point_count_upper_bound)?;
            let [x, y, z, w] = unit_quaternion(node.rotation_xyzw)?;
            let rotation = [w, x, y, z];
            let rotates = [x, y, z] != [0.0; 3];
            let sh = (rotates && ply.info.sh_degree > 0).then(|| sh_rotation(rotation, ply.info.sh_degree));
            let mut output = vec![0; write_stride];
            let mut row_index = 0;
            ply.rows(|row| {
                let index = row_index;
                row_index += 1;
                scanned += 1;
                if scanned % 4096 == 0 {
                    progress(scanned, plan.point_count_upper_bound)?;
                }
                let mut core = ply.core.map(|index| row[index]);
                let position = [core[0], core[1], core[2]];
                if node.crop_local.is_some_and(|crop| !crop.contains(position))
                    || !keep(node, index, position)
                {
                    return Ok(());
                }
                let center = quat_rotate_vec(rotation, position);
                for i in 0..3 {
                    core[i] = center[i].mul_add(node.scale, node.position[i]);
                    core[3 + i] += node.scale.ln();
                }
                let orientation = quat_mul(rotation, [core[6], core[7], core[8], core[9]]);
                core[6..10].copy_from_slice(&unit_quaternion(orientation)?);
                let normal = ply.normal.map(|indices| {
                    let rotated = quat_rotate_vec(rotation, indices.map(|index| row[index]));
                    let norm = rotated.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
                    if norm > 0.0 { rotated.map(|v| (f64::from(v) / norm) as f32) } else { [0.0; 3] }
                }).unwrap_or([0.0; 3]);
                let mut rest = [0.0; 45];
                let in_per_channel = COEFFS[ply.info.sh_degree];
                let out_per_channel = COEFFS[out_degree];
                for channel in 0..3 {
                    let start = channel * in_per_channel;
                    let end = start + in_per_channel;
                    let src = &ply.rest[start..end];
                    let start = channel * out_per_channel;
                    let dst = &mut rest[start..start + in_per_channel];
                    for (i, value) in dst.iter_mut().enumerate() {
                        *value = if let Some(sh) = &sh {
                            let (first, last) = band_range(i);
                            (first..last).map(|j| sh[i][j] * row[src[j]]).sum()
                        } else {
                            row[src[i]]
                        };
                    }
                }
                let values = core.iter().chain(if include_normals { normal.as_slice() } else { &[] })
                    .chain(&rest[..out_per_channel * 3]);
                for (bytes, &value) in output.chunks_exact_mut(4).zip(values) {
                    if !value.is_finite() {
                        return Err("变换后的高斯属性超出浮点范围".into());
                    }
                    bytes.copy_from_slice(&value.to_le_bytes());
                }
                writer.write_all(&output).map_err(file_error)?;
                count += 1;
                Ok(())
            })?;
        }
        writer.flush().map_err(file_error)?;
    }
    if count == 0 && !allow_empty {
        return Err("所选对象裁剪后没有可导出的高斯点".into());
    }
    temp.file.seek(SeekFrom::Start(count_offset)).map_err(file_error)?;
    write!(temp.file, "{count:0COUNT_WIDTH$}").map_err(file_error)?;
    temp.file.sync_all().map_err(file_error)?;
    let header = GaussianPly::open(temp.path())?;
    if header.info.point_count != count {
        return Err("导出文件校验失败，顶点数量不一致".into());
    }
    progress(scanned, plan.point_count_upper_bound)?;
    temp.publish_new(dest)?;
    Ok(ExportResult { path: dest.to_path_buf(), point_count: count, bytes: header.info.bytes, index_warning: None })
}

pub fn preview(ply: GaussianPly, crop: Option<LocalCrop>, dest: &Path) -> Result<(), String> {
    let node = SceneNode {
        id: String::new(), revision_id: String::new(), name: String::new(), position: [0.0; 3],
        rotation_xyzw: [0.0, 0.0, 0.0, 1.0], scale: 1.0, visible: true, locked: false, crop_local: crop,
    };
    write(&[ExportInput { ply, node }], dest, true, 2, |_, _| Ok(())).map(|_| ())
}

fn band_range(index: usize) -> (usize, usize) {
    match index {
        0..=2 => (0, 3),
        3..=7 => (3, 8),
        _ => (8, 15),
    }
}

// Real SH basis in the channel-major coefficient order used by Brush and 3DGS.
fn sh_basis([x, y, z]: [f64; 3]) -> [f64; 15] {
    let [xx, yy, zz] = [x * x, y * y, z * z];
    [
        -0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
        1.0925484305920792 * x * y, -1.0925484305920792 * y * z,
        0.31539156525252005 * (2.0 * zz - xx - yy), -1.0925484305920792 * x * z,
        0.5462742152960396 * (xx - yy),
        -0.5900435899266435 * y * (3.0 * xx - yy), 2.890611442640554 * x * y * z,
        -0.4570457994644658 * y * (4.0 * zz - xx - yy), 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457994644658 * x * (4.0 * zz - xx - yy), 1.445305721320277 * z * (xx - yy),
        -0.5900435899266435 * x * (xx - 3.0 * yy),
    ]
}

fn sh_rotation([w, x, y, z]: [f32; 4], degree: usize) -> [[f32; 15]; 15] {
    let mut matrix = [[0.0f64; 15]; 15];
    // Eight azimuth samples and four Gauss–Legendre latitudes integrate products
    // of these bands through degree six. Integrate Y_i(d) * Y_j(R^-1 d).
    let latitudes = [
        (-0.8611363115940526, 0.3478548451374539),
        (-0.3399810435848563, 0.6521451548625461),
        (0.3399810435848563, 0.6521451548625461),
        (0.8611363115940526, 0.3478548451374539),
    ];
    for (height, weight) in latitudes {
        let radius = (1.0f64 - height * height).sqrt();
        for step in 0..8 {
            let (sin, cos) = (step as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            let d = [radius * cos, radius * sin, height];
            let a = sh_basis(d);
            let b = sh_basis(quat_rotate_vec([w, -x, -y, -z], d.map(|v| v as f32)).map(f64::from));
            for i in 0..COEFFS[degree] {
                let (first, last) = band_range(i);
                for j in first..last {
                    matrix[i][j] += weight * std::f64::consts::FRAC_PI_4 * a[i] * b[j];
                }
            }
        }
    }
    matrix.map(|row| row.map(|value| value as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Self {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("studio-{label}-{}-{now}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn gaussian_file(path: &Path, degree: usize, ascii: bool, points: &[[f32; 3]]) {
        let format = if ascii { "ascii" } else { "binary_little_endian" };
        let mut file = File::create(path).unwrap();
        writeln!(file, "ply\nformat {format} 1.0\nelement vertex {}", points.len()).unwrap();
        for name in CORE {
            writeln!(file, "property float {name}").unwrap();
        }
        for index in 0..COEFFS[degree] * 3 {
            writeln!(file, "property float f_rest_{index}").unwrap();
        }
        writeln!(file, "end_header").unwrap();
        for &[x, y, z] in points {
            let core: [f32; 14] = [x, y, z, -2., -3., -4., 1., 0., 0., 0., 3., 0.1, 0.2, 0.3];
            let rest = (1..=COEFFS[degree] * 3).map(|i| i as f32 / 100.0);
            for value in core.into_iter().chain(rest) {
                if ascii { write!(file, "{value} ").unwrap(); }
                else { file.write_all(&value.to_le_bytes()).unwrap(); }
            }
            if ascii { writeln!(file).unwrap(); }
        }
    }

    fn node(id: &str, revision_id: &str) -> SceneNode {
        SceneNode {
            id: id.into(), revision_id: revision_id.into(), name: id.into(), position: [0.; 3],
            rotation_xyzw: [0., 0., 0., 1.], scale: 1., visible: true, locked: false, crop_local: None,
        }
    }

    #[test]
    fn merged_ply_transforms_crops_and_zero_pads_without_overwriting() {
        let scratch = Scratch::new("merge");
        let a = scratch.0.join("east.ply");
        let b = scratch.0.join("west.ply");
        let dest = scratch.0.join("merged.ply");
        gaussian_file(&a, 0, true, &[[1., 0., 0.], [2., 0., 0.]]);
        gaussian_file(&b, 1, false, &[[3., 0., 0.]]);
        let mut east = node("east", "a");
        east.crop_local = Some(LocalCrop { min: [1., 0., 0.], max: [1., 0., 0.] });
        east.rotation_xyzw = [0., 0., std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2];
        east.position = [3., 4., 5.];
        east.scale = 2.;
        let inputs = [ExportInput { ply: GaussianPly::open(&a).unwrap(), node: east },
            ExportInput { ply: GaussianPly::open(&b).unwrap(), node: node("west", "b") }];
        let cancelled = write(&inputs, &dest, false, 0, |scanned, _| {
            if scanned == 0 { Ok(()) } else { Err("cancelled".into()) }
        });
        assert!(cancelled.is_err());
        assert!(!dest.exists());
        assert_eq!(std::fs::read_dir(&scratch.0).unwrap().count(), 2);
        let result = write(&inputs, &dest, false, 0, |_, _| Ok(())).unwrap();
        assert_eq!(result.point_count, 2);
        let exported = GaussianPly::open(&dest).unwrap();
        assert_eq!(exported.info.sh_degree, 1);
        let mut rows = Vec::new();
        exported.rows(|row| { rows.push(row.to_vec()); Ok(()) }).unwrap();
        assert!((rows[0][0] - 3.).abs() < 1e-5);
        assert!((rows[0][1] - 6.).abs() < 1e-5);
        assert!((rows[0][2] - 5.).abs() < 1e-5);
        assert!((rows[0][3] - (-2. + 2.0f32.ln())).abs() < 1e-5);
        assert!((rows[0][6] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((rows[0][9] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!(rows[0][14..].iter().all(|&value| value == 0.0));
        assert_eq!(&rows[1][14..17], &[0.01, 0.02, 0.03]);
        let saved = std::fs::read(&dest).unwrap();
        assert!(write(&inputs, &dest, false, 0, |_, _| Ok(())).is_err());
        assert_eq!(std::fs::read(&dest).unwrap(), saved);
    }

    #[test]
    fn saved_scene_keeps_original_revision_after_source_is_replaced_or_removed() {
        use crate::scene_store::{SceneDocument, SceneSource, SceneStore};
        let scratch = Scratch::new("revision");
        let original = scratch.0.join("project.ply");
        gaussian_file(&original, 0, true, &[[1., 2., 3.]]);
        let original_bytes = std::fs::read(&original).unwrap();
        let store = SceneStore { root: scratch.0.join("workbench") };
        let asset = store.register_asset(&original, None).unwrap();
        let [source]: [SceneSource; 1] = store.pin_assets(&[asset.id.clone()]).unwrap().try_into().unwrap();
        let document = SceneDocument {
            schema_version: 1, scene_id: "scene-1".into(), name: "厂区".into(), reference_node_id: None,
            sources: vec![source.clone()], nodes: vec![node("east", &source.revision_id)], camera: None,
        };
        let path = scratch.0.join("factory.3dgscene");
        let first = store.save(document.clone(), &path, None).unwrap();
        assert_eq!(store.list().unwrap().len(), 1);
        gaussian_file(&original, 0, true, &[[9., 2., 3.]]);
        assert!(store.pin_file(&original, Some(&source.sha256)).is_err());
        let [updated]: [SceneSource; 1] = store.pin_assets(&[asset.id.clone()]).unwrap().try_into().unwrap();
        assert_ne!(updated.revision_id, source.revision_id);
        assert_eq!(updated.asset_id, source.asset_id);
        store.hide_asset(&asset.id).unwrap();
        assert!(store.list_assets().unwrap().iter().all(|entry| entry.id != asset.id));
        std::fs::remove_file(original).unwrap();
        let reopened = store.open(Some("scene-1"), None).unwrap();
        let pinned = store.resolve_source(&reopened.document.sources[0], Some(&reopened.path)).unwrap();
        assert_eq!(std::fs::read(pinned).unwrap(), original_bytes);
        let mut updated_document = document.clone();
        updated_document.name = "新区".into();
        store.save(updated_document, &path, Some(&first.fingerprint)).unwrap();
        assert!(store.save(document, &path, Some(&first.fingerprint)).is_err());
        assert_eq!(store.open(None, Some(path)).unwrap().document.name, "新区");
    }

    #[test]
    fn rotating_three_band_color_matches_inverse_view_direction() {
        let q = unit_quaternion([0.33, -0.21, 0.48, 0.7]).unwrap();
        let [x, y, z, w] = q;
        let matrix = sh_rotation([w, x, y, z], 3);
        let input: [f64; 15] = std::array::from_fn(|i| ((i + 1) as f64).sin());
        let output = matrix.map(|row| row.iter().zip(input).map(|(a, b)| f64::from(*a) * b).sum::<f64>());
        for d in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.48, 0.64, 0.6], [-0.6, 0.0, -0.8]] {
            let expected = sh_basis(quat_rotate_vec([w, -x, -y, -z], d).map(f64::from)).iter().zip(input).map(|(a, b)| a * b).sum::<f64>();
            let actual = sh_basis(d.map(f64::from)).iter().zip(output).map(|(a, b)| a * b).sum::<f64>();
            assert!((expected - actual).abs() < 2e-6, "{expected} {actual}");
        }
    }
}
