//! Full COLMAP sparse model parser with bidirectional observation validation.
//!
//! Unlike `crate::colmap_parser` (which provides lightweight preview snapshots and
//! intentionally skips 2D points and tracks), this module parses complete cameras,
//! registered images, ordered 2D feature observations, 3D points, and tracks for
//! large-scene geometric analysis.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// COLMAP model file serialization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColmapModelFormat {
    Binary,
    Text,
}

/// Format selection policy when a directory may contain `.bin` and/or `.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColmapFormatPreference {
    /// Prefer complete binary triplet if present, otherwise complete text triplet.
    Auto,
    /// Require all three `.bin` files (`cameras.bin`, `images.bin`, `points3D.bin`).
    Binary,
    /// Require all three `.txt` files (`cameras.txt`, `images.txt`, `points3D.txt`).
    Text,
}

/// Standard COLMAP camera model definitions (IDs 0..=11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColmapCameraModel {
    SimplePinhole,
    Pinhole,
    SimpleRadial,
    Radial,
    OpenCv,
    OpenCvFisheye,
    FullOpenCv,
    Fov,
    SimpleRadialFisheye,
    RadialFisheye,
    ThinPrismFisheye,
    RadTanThinPrismFisheye,
}

impl ColmapCameraModel {
    /// Parse a COLMAP numeric model ID (`cameras.bin`).
    pub fn from_id(id: i32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::SimplePinhole),
            1 => Ok(Self::Pinhole),
            2 => Ok(Self::SimpleRadial),
            3 => Ok(Self::Radial),
            4 => Ok(Self::OpenCv),
            5 => Ok(Self::OpenCvFisheye),
            6 => Ok(Self::FullOpenCv),
            7 => Ok(Self::Fov),
            8 => Ok(Self::SimpleRadialFisheye),
            9 => Ok(Self::RadialFisheye),
            10 => Ok(Self::ThinPrismFisheye),
            11 => Ok(Self::RadTanThinPrismFisheye),
            _ => Err(format!("未知的 COLMAP 相机模型 ID: {id}")),
        }
    }

    /// Parse a COLMAP text model name (`cameras.txt`).
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "SIMPLE_PINHOLE" => Ok(Self::SimplePinhole),
            "PINHOLE" => Ok(Self::Pinhole),
            "SIMPLE_RADIAL" => Ok(Self::SimpleRadial),
            "RADIAL" => Ok(Self::Radial),
            "OPENCV" => Ok(Self::OpenCv),
            "OPENCV_FISHEYE" => Ok(Self::OpenCvFisheye),
            "FULL_OPENCV" => Ok(Self::FullOpenCv),
            "FOV" => Ok(Self::Fov),
            "SIMPLE_RADIAL_FISHEYE" => Ok(Self::SimpleRadialFisheye),
            "RADIAL_FISHEYE" => Ok(Self::RadialFisheye),
            "THIN_PRISM_FISHEYE" => Ok(Self::ThinPrismFisheye),
            "RAD_TAN_THIN_PRISM_FISHEYE" => Ok(Self::RadTanThinPrismFisheye),
            _ => Err(format!("未知的 COLMAP 相机模型名: {name}")),
        }
    }

    /// Canonical COLMAP model name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SimplePinhole => "SIMPLE_PINHOLE",
            Self::Pinhole => "PINHOLE",
            Self::SimpleRadial => "SIMPLE_RADIAL",
            Self::Radial => "RADIAL",
            Self::OpenCv => "OPENCV",
            Self::OpenCvFisheye => "OPENCV_FISHEYE",
            Self::FullOpenCv => "FULL_OPENCV",
            Self::Fov => "FOV",
            Self::SimpleRadialFisheye => "SIMPLE_RADIAL_FISHEYE",
            Self::RadialFisheye => "RADIAL_FISHEYE",
            Self::ThinPrismFisheye => "THIN_PRISM_FISHEYE",
            Self::RadTanThinPrismFisheye => "RAD_TAN_THIN_PRISM_FISHEYE",
        }
    }

    /// Expected number of intrinsic/distortion parameters for this model.
    pub fn param_count(self) -> usize {
        match self {
            Self::SimplePinhole => 3,
            Self::Pinhole => 4,
            Self::SimpleRadial => 4,
            Self::Radial => 5,
            Self::OpenCv => 8,
            Self::OpenCvFisheye => 8,
            Self::FullOpenCv => 12,
            Self::Fov => 5,
            Self::SimpleRadialFisheye => 4,
            Self::RadialFisheye => 5,
            Self::ThinPrismFisheye => 12,
            Self::RadTanThinPrismFisheye => 16,
        }
    }

    /// Number of leading focal-length parameters that must be strictly positive.
    fn focal_param_count(self) -> usize {
        match self {
            Self::SimplePinhole
            | Self::SimpleRadial
            | Self::Radial
            | Self::SimpleRadialFisheye
            | Self::RadialFisheye => 1,
            Self::Pinhole
            | Self::OpenCv
            | Self::OpenCvFisheye
            | Self::FullOpenCv
            | Self::Fov
            | Self::ThinPrismFisheye
            | Self::RadTanThinPrismFisheye => 2,
        }
    }

    /// Support scope note for downstream LS projection.
    pub fn projection_support_scope(self) -> CameraProjectionSupport {
        match self {
            Self::Pinhole => CameraProjectionSupport::Supported,
            other => CameraProjectionSupport::Unsupported {
                reason: format!(
                    "当前 LS 投影自检首版仅支持 PINHOLE，暂不支持 {}（已保留原模型定义，不会按针孔猜测）",
                    other.as_str()
                ),
            },
        }
    }
}

/// Whether a camera model is supported by current LS projection routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CameraProjectionSupport {
    Supported,
    Unsupported { reason: String },
}

/// Parsed COLMAP camera entry.
#[derive(Debug, Clone, PartialEq)]
pub struct ColmapCamera {
    pub camera_id: u32,
    pub model: ColmapCameraModel,
    pub width: u32,
    pub height: u32,
    pub params: Vec<f64>,
}

/// Single 2D feature in an image, kept in its original 0-based file order.
#[derive(Debug, Clone, PartialEq)]
pub struct ColmapPoint2D {
    pub x: f64,
    pub y: f64,
    pub point3d_id: Option<u64>,
}

/// Parsed COLMAP registered image with world-to-camera pose and ordered 2D features.
#[derive(Debug, Clone, PartialEq)]
pub struct ColmapImage {
    pub image_id: u32,
    pub camera_id: u32,
    pub name: String,
    /// World-to-camera quaternion `[qw, qx, qy, qz]`.
    pub qvec: [f64; 4],
    /// World-to-camera translation `[tx, ty, tz]`.
    pub tvec: [f64; 3],
    pub points2d: Vec<ColmapPoint2D>,
}

/// Track element linking a 3D point back to an image's 2D feature index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColmapTrackEntry {
    pub image_id: u32,
    pub point2d_idx: u32,
}

/// Parsed COLMAP 3D point with canonicalized track entries.
#[derive(Debug, Clone, PartialEq)]
pub struct ColmapPoint3D {
    pub point3d_id: u64,
    pub xyz: [f64; 3],
    pub rgb: [u8; 3],
    pub error: f64,
    pub track: Vec<ColmapTrackEntry>,
}

/// Verified bidirectional `(image_id, point2d_idx) <-> point3d_id` observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ValidObservation {
    pub image_id: u32,
    pub point2d_idx: u32,
    pub point3d_id: u64,
}

/// Diagnostic: image references an unknown `camera_id`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissingCameraRef {
    pub image_id: u32,
    pub camera_id: u32,
}

/// Diagnostic: 2D point references an unknown `point3d_id`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissingPoint3DRef {
    pub image_id: u32,
    pub point2d_idx: u32,
    pub point3d_id: u64,
}

/// Diagnostic: 3D point track references an unknown `image_id`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissingImageRef {
    pub point3d_id: u64,
    pub image_id: u32,
    pub point2d_idx: u32,
}

/// Diagnostic: 3D point track references a `point2d_idx` outside `image.points2d`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct OutOfBoundsPoint2DRef {
    pub point3d_id: u64,
    pub image_id: u32,
    pub point2d_idx: u32,
    pub image_point2d_len: usize,
}

/// Kind of bidirectional inconsistency between 2D observations and 3D tracks.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum BidirectionalMismatchKind {
    /// Track points to `(image_id, point2d_idx)`, but that 2D feature is unmatched (`None`).
    TrackPointsToUnmatchedFeature,
    /// Track points to `(image_id, point2d_idx)`, but that 2D feature points to a different 3D point.
    TrackPointsToDifferentPoint3D { feature_point3d_id: u64 },
    /// Same `(image_id, point2d_idx)` appears more than once in a 3D point's track.
    DuplicateTrackEntry,
    /// Multiple 3D points claim the same `(image_id, point2d_idx)` in their tracks.
    ConflictingTrackClaim { existing_point3d_id: u64 },
    /// 2D feature references an existing `point3d_id`, but the 3D point's track omits `(image_id, point2d_idx)`.
    FeatureMissingFromPointTrack,
}

/// Diagnostic: bidirectional mismatch between 2D feature and 3D track.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct BidirectionalMismatch {
    pub point3d_id: u64,
    pub image_id: u32,
    pub point2d_idx: u32,
    pub kind: BidirectionalMismatchKind,
}

/// Summary and per-record diagnostics produced during observation validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColmapObservationDiagnostics {
    pub camera_count: usize,
    pub image_count: usize,
    pub point3d_count: usize,
    pub total_feature_count: usize,
    pub unmatched_feature_count: usize,
    pub matched_feature_count: usize,
    pub total_track_entries: usize,
    pub valid_bidirectional_count: usize,
    pub reliable_covisibility_available: bool,
    pub missing_camera_refs: Vec<MissingCameraRef>,
    pub missing_point3d_refs: Vec<MissingPoint3DRef>,
    pub missing_image_refs_in_tracks: Vec<MissingImageRef>,
    pub out_of_bounds_point2d_refs: Vec<OutOfBoundsPoint2DRef>,
    pub bidirectional_mismatches: Vec<BidirectionalMismatch>,
    pub unsupported_camera_models: Vec<(u32, String, String)>,
    pub warnings: Vec<String>,
}

impl ColmapObservationDiagnostics {
    /// Returns true if any structural reference or bidirectional consistency error was found.
    pub fn has_errors(&self) -> bool {
        !self.missing_camera_refs.is_empty()
            || !self.missing_point3d_refs.is_empty()
            || !self.missing_image_refs_in_tracks.is_empty()
            || !self.out_of_bounds_point2d_refs.is_empty()
            || !self.bidirectional_mismatches.is_empty()
    }
}

/// Complete canonicalized COLMAP sparse model with verified observations and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct ColmapObservationModel {
    pub format: ColmapModelFormat,
    /// Sorted by `camera_id`.
    pub cameras: Vec<ColmapCamera>,
    /// Sorted by `image_id`; each image's `points2d` remains in original 0-based order.
    pub images: Vec<ColmapImage>,
    /// Sorted by `point3d_id`; each point's `track` is sorted by `(image_id, point2d_idx)`.
    pub points3d: Vec<ColmapPoint3D>,
    /// Verified bidirectional observations sorted by `(image_id, point2d_idx, point3d_id)`.
    pub valid_observations: Vec<ValidObservation>,
    pub diagnostics: ColmapObservationDiagnostics,
}

/// Parse a COLMAP sparse model directory with full 2D/3D observations and diagnostics.
pub fn parse_colmap_model_dir(
    model_dir: &Path,
    preference: ColmapFormatPreference,
) -> Result<ColmapObservationModel, String> {
    let format = select_model_format(model_dir, preference)?;
    let (mut cameras, mut images, mut points3d, mut warnings) = match format {
        ColmapModelFormat::Binary => {
            if preference == ColmapFormatPreference::Auto && has_complete_triplet(model_dir, ColmapModelFormat::Text) {
                // Keep format selection explicit in diagnostics when both triplets coexist.
                let cams = parse_cameras_bin(&model_dir.join("cameras.bin"))?;
                let imgs = parse_images_bin(&model_dir.join("images.bin"))?;
                let pts = parse_points3d_bin(&model_dir.join("points3D.bin"))?;
                (
                    cams,
                    imgs,
                    pts,
                    vec!["目录同时存在二进制与文本模型，已按显式规则选用完整二进制 triplet (.bin)".to_string()],
                )
            } else {
                let cams = parse_cameras_bin(&model_dir.join("cameras.bin"))?;
                let imgs = parse_images_bin(&model_dir.join("images.bin"))?;
                let pts = parse_points3d_bin(&model_dir.join("points3D.bin"))?;
                (cams, imgs, pts, Vec::new())
            }
        }
        ColmapModelFormat::Text => {
            let cams = parse_cameras_txt(&model_dir.join("cameras.txt"))?;
            let imgs = parse_images_txt(&model_dir.join("images.txt"))?;
            let pts = parse_points3d_txt(&model_dir.join("points3D.txt"))?;
            (cams, imgs, pts, Vec::new())
        }
    };

    canonicalize_records(&mut cameras, &mut images, &mut points3d)?;
    let (valid_observations, diagnostics) = validate_associations(&cameras, &images, &points3d, &mut warnings);

    Ok(ColmapObservationModel {
        format,
        cameras,
        images,
        points3d,
        valid_observations,
        diagnostics,
    })
}

fn triplet_paths(model_dir: &Path, format: ColmapModelFormat) -> [std::path::PathBuf; 3] {
    match format {
        ColmapModelFormat::Binary => [
            model_dir.join("cameras.bin"),
            model_dir.join("images.bin"),
            model_dir.join("points3D.bin"),
        ],
        ColmapModelFormat::Text => [
            model_dir.join("cameras.txt"),
            model_dir.join("images.txt"),
            model_dir.join("points3D.txt"),
        ],
    }
}

fn has_complete_triplet(model_dir: &Path, format: ColmapModelFormat) -> bool {
    triplet_paths(model_dir, format).iter().all(|p| p.is_file())
}

fn select_model_format(model_dir: &Path, preference: ColmapFormatPreference) -> Result<ColmapModelFormat, String> {
    if !model_dir.is_dir() {
        return Err(format!("COLMAP 模型目录不存在: {}", model_dir.display()));
    }
    let has_bin = has_complete_triplet(model_dir, ColmapModelFormat::Binary);
    let has_txt = has_complete_triplet(model_dir, ColmapModelFormat::Text);

    match preference {
        ColmapFormatPreference::Binary => {
            if has_bin {
                Ok(ColmapModelFormat::Binary)
            } else {
                Err(format!(
                    "未找到完整的二进制 COLMAP 模型 (cameras.bin / images.bin / points3D.bin): {}",
                    model_dir.display()
                ))
            }
        }
        ColmapFormatPreference::Text => {
            if has_txt {
                Ok(ColmapModelFormat::Text)
            } else {
                Err(format!(
                    "未找到完整的文本 COLMAP 模型 (cameras.txt / images.txt / points3D.txt): {}",
                    model_dir.display()
                ))
            }
        }
        ColmapFormatPreference::Auto => {
            if has_bin {
                Ok(ColmapModelFormat::Binary)
            } else if has_txt {
                Ok(ColmapModelFormat::Text)
            } else {
                Err(format!(
                    "目录 {} 缺少同格式的完整 COLMAP 三件套（禁止跨 .bin 与 .txt 拼凑）",
                    model_dir.display()
                ))
            }
        }
    }
}

/// Bounded binary reader that tracks remaining file bytes so forged counts fail before allocation.
struct BoundedBinReader {
    inner: BufReader<File>,
    remaining: u64,
    context: &'static str,
}

impl BoundedBinReader {
    fn open(path: &Path, context: &'static str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("打开 {context} 失败: {e}"))?;
        let remaining = file
            .metadata()
            .map_err(|e| format!("读取 {context} 元信息失败: {e}"))?
            .len();
        Ok(Self {
            inner: BufReader::new(file),
            remaining,
            context,
        })
    }

    fn ensure_remaining(&self, needed: u64, what: &str) -> Result<(), String> {
        if needed > self.remaining {
            return Err(format!(
                "{} 数据截断或长度非法（{}需要 {} 字节，仅剩 {} 字节）",
                self.context, what, needed, self.remaining
            ));
        }
        Ok(())
    }

    fn ensure_count(&self, count: u64, min_bytes_per_item: u64, what: &str) -> Result<(), String> {
        let needed = count
            .checked_mul(min_bytes_per_item)
            .ok_or_else(|| format!("{} 中 {} 数量溢出", self.context, what))?;
        self.ensure_remaining(needed, what)
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8], what: &str) -> Result<(), String> {
        self.ensure_remaining(buf.len() as u64, what)?;
        self.inner
            .read_exact(buf)
            .map_err(|e| format!("读取 {} 的 {} 失败: {e}", self.context, what))?;
        self.remaining -= buf.len() as u64;
        Ok(())
    }

    fn read_u32(&mut self, what: &str) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b, what)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self, what: &str) -> Result<i32, String> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b, what)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self, what: &str) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b, what)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_f64(&mut self, what: &str) -> Result<f64, String> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b, what)?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_c_string(&mut self, max_len: usize, what: &str) -> Result<String, String> {
        let mut bytes = Vec::with_capacity(64);
        let mut b = [0u8; 1];
        loop {
            self.read_exact_bytes(&mut b, what)?;
            if b[0] == 0 {
                break;
            }
            if bytes.len() >= max_len {
                return Err(format!("{} 的 {} 超过最大长度限制 ({max_len})", self.context, what));
            }
            bytes.push(b[0]);
        }
        String::from_utf8(bytes).map_err(|e| format!("{} 的 {} 不是有效 UTF-8: {e}", self.context, what))
    }

    fn ensure_eof(&self) -> Result<(), String> {
        if self.remaining != 0 {
            return Err(format!(
                "{} 存在 {} 字节未解析尾部数据",
                self.context, self.remaining
            ));
        }
        Ok(())
    }
}

fn validate_camera_fields(
    camera_id: u32,
    model: ColmapCameraModel,
    width: u64,
    height: u64,
    params: Vec<f64>,
) -> Result<ColmapCamera, String> {
    if width == 0 || height == 0 {
        return Err(format!("相机 {camera_id} 尺寸必须为正整数: {width}x{height}"));
    }
    let width = u32::try_from(width).map_err(|_| format!("相机 {camera_id} 宽度超出 u32 范围: {width}"))?;
    let height = u32::try_from(height).map_err(|_| format!("相机 {camera_id} 高度超出 u32 范围: {height}"))?;
    let expected = model.param_count();
    if params.len() != expected {
        return Err(format!(
            "相机 {camera_id} ({}) 参数数量错配: 期望 {expected} 个，实际 {} 个",
            model.as_str(),
            params.len()
        ));
    }
    for (idx, p) in params.iter().enumerate() {
        if !p.is_finite() {
            return Err(format!("相机 {camera_id} 第 {idx} 个参数非有限值: {p}"));
        }
    }
    let focal_count = model.focal_param_count();
    for (idx, f) in params.iter().take(focal_count).enumerate() {
        if *f <= 0.0 {
            return Err(format!("相机 {camera_id} 焦距参数[{idx}]必须大于 0: {f}"));
        }
    }
    Ok(ColmapCamera {
        camera_id,
        model,
        width,
        height,
        params,
    })
}

fn validate_relative_image_name(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err("图像相对路径不能为空".to_string());
    }
    if raw.contains('\0') {
        return Err(format!("图像路径包含非法空字符: {raw:?}"));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(format!("图像路径必须为相对路径，不能以分隔符开头: {raw}"));
    }
    if raw.contains('\\') {
        return Err(format!("图像路径包含反斜杠，存在跨平台歧义: {raw}"));
    }
    // Reject Windows drive prefix such as C:foo.png.
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!("图像路径不能包含盘符前缀: {raw}"));
    }
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("图像相对路径存在越界或空段: {raw}"));
        }
    }
    Ok(raw.to_string())
}

fn validate_pose(image_id: u32, qvec: [f64; 4], tvec: [f64; 3]) -> Result<(), String> {
    if !qvec.iter().all(|v| v.is_finite()) {
        return Err(format!("图像 {image_id} 四元数包含非有限值"));
    }
    let norm_sq = qvec.iter().map(|v| v * v).sum::<f64>();
    if norm_sq <= 1e-24 {
        return Err(format!("图像 {image_id} 四元数模长为零"));
    }
    if !tvec.iter().all(|v| v.is_finite()) {
        return Err(format!("图像 {image_id} 平移向量包含非有限值"));
    }
    Ok(())
}

fn parse_cameras_bin(path: &Path) -> Result<Vec<ColmapCamera>, String> {
    const MIN_CAMERA_BYTES: u64 = 4 + 4 + 8 + 8 + 3 * 8;
    let mut r = BoundedBinReader::open(path, "cameras.bin")?;
    let count = r.read_u64("相机总数")?;
    r.ensure_count(count, MIN_CAMERA_BYTES, "相机记录")?;

    let mut cameras = Vec::with_capacity((count as usize).min(4096));
    for _ in 0..count {
        let camera_id = r.read_u32("camera_id")?;
        let model_id = r.read_i32("model_id")?;
        let model = ColmapCameraModel::from_id(model_id)?;
        let width = r.read_u64("width")?;
        let height = r.read_u64("height")?;
        let param_count = model.param_count();
        r.ensure_count(param_count as u64, 8, "相机参数")?;
        let mut params = Vec::with_capacity(param_count);
        for _ in 0..param_count {
            params.push(r.read_f64("相机参数")?);
        }
        cameras.push(validate_camera_fields(camera_id, model, width, height, params)?);
    }
    r.ensure_eof()?;
    Ok(cameras)
}

fn parse_images_bin(path: &Path) -> Result<Vec<ColmapImage>, String> {
    const MIN_IMAGE_BYTES: u64 = 4 + 4 * 8 + 3 * 8 + 4 + 1 + 8;
    const POINT2D_BYTES: u64 = 8 + 8 + 8;
    let mut r = BoundedBinReader::open(path, "images.bin")?;
    let count = r.read_u64("图像总数")?;
    r.ensure_count(count, MIN_IMAGE_BYTES, "图像记录")?;

    let mut images = Vec::with_capacity((count as usize).min(4096));
    for _ in 0..count {
        let image_id = r.read_u32("image_id")?;
        let qvec = [
            r.read_f64("qw")?,
            r.read_f64("qx")?,
            r.read_f64("qy")?,
            r.read_f64("qz")?,
        ];
        let tvec = [r.read_f64("tx")?, r.read_f64("ty")?, r.read_f64("tz")?];
        validate_pose(image_id, qvec, tvec)?;
        let camera_id = r.read_u32("camera_id")?;
        let raw_name = r.read_c_string(4096, "图像名")?;
        let name = validate_relative_image_name(&raw_name)?;
        let num_pts2d = r.read_u64("points2D 数量")?;
        r.ensure_count(num_pts2d, POINT2D_BYTES, "points2D 记录")?;

        let mut points2d = Vec::with_capacity((num_pts2d as usize).min(16384));
        for idx in 0..num_pts2d {
            let x = r.read_f64("point2D.x")?;
            let y = r.read_f64("point2D.y")?;
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("图像 {image_id} 第 {idx} 个二维点坐标非有限值"));
            }
            let raw_id = r.read_u64("point3D_id")?;
            // Only the exact COLMAP sentinel (u64::MAX / -1) represents unmatched.
            let point3d_id = if raw_id == u64::MAX { None } else { Some(raw_id) };
            points2d.push(ColmapPoint2D { x, y, point3d_id });
        }
        images.push(ColmapImage {
            image_id,
            camera_id,
            name,
            qvec,
            tvec,
            points2d,
        });
    }
    r.ensure_eof()?;
    Ok(images)
}

fn parse_points3d_bin(path: &Path) -> Result<Vec<ColmapPoint3D>, String> {
    const MIN_POINT3D_BYTES: u64 = 8 + 3 * 8 + 3 + 8 + 8;
    const TRACK_ENTRY_BYTES: u64 = 4 + 4;
    let mut r = BoundedBinReader::open(path, "points3D.bin")?;
    let count = r.read_u64("三维点总数")?;
    r.ensure_count(count, MIN_POINT3D_BYTES, "三维点记录")?;

    let mut points = Vec::with_capacity((count as usize).min(16384));
    for _ in 0..count {
        let point3d_id = r.read_u64("point3D_id")?;
        if point3d_id == u64::MAX {
            return Err("points3D.bin 包含保留的未匹配标记 ID (u64::MAX)".to_string());
        }
        let xyz = [r.read_f64("x")?, r.read_f64("y")?, r.read_f64("z")?];
        if !xyz.iter().all(|v| v.is_finite()) {
            return Err(format!("三维点 {point3d_id} 坐标包含非有限值"));
        }
        let mut rgb = [0u8; 3];
        r.read_exact_bytes(&mut rgb, "rgb")?;
        let error = r.read_f64("error")?;
        if !error.is_finite() {
            return Err(format!("三维点 {point3d_id} 重投影误差非有限值: {error}"));
        }
        let track_len = r.read_u64("track_length")?;
        r.ensure_count(track_len, TRACK_ENTRY_BYTES, "track 记录")?;

        let mut track = Vec::with_capacity((track_len as usize).min(4096));
        for _ in 0..track_len {
            let image_id = r.read_u32("track.image_id")?;
            let point2d_idx = r.read_u32("track.point2D_idx")?;
            track.push(ColmapTrackEntry { image_id, point2d_idx });
        }
        points.push(ColmapPoint3D {
            point3d_id,
            xyz,
            rgb,
            error,
            track,
        });
    }
    r.ensure_eof()?;
    Ok(points)
}

fn read_text_lines(path: &Path, context: &str) -> Result<Vec<(usize, String)>, String> {
    let file = File::open(path).map_err(|e| format!("打开 {context} 失败: {e}"))?;
    let mut lines = Vec::new();
    for (idx, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("读取 {context} 第 {} 行失败: {e}", idx + 1))?;
        lines.push((idx + 1, line));
    }
    Ok(lines)
}

fn parse_token<T: std::str::FromStr>(token: &str, context: &str, line_no: usize, field: &str) -> Result<T, String> {
    token
        .parse::<T>()
        .map_err(|_| format!("{context} 第 {line_no} 行字段 {field} 解析失败: {token:?}"))
}

fn parse_cameras_txt(path: &Path) -> Result<Vec<ColmapCamera>, String> {
    let lines = read_text_lines(path, "cameras.txt")?;
    let mut cameras = Vec::new();
    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 5 {
            return Err(format!("cameras.txt 第 {line_no} 行字段不足"));
        }
        let camera_id = parse_token::<u32>(parts[0], "cameras.txt", line_no, "CAMERA_ID")?;
        let model = ColmapCameraModel::from_name(parts[1])?;
        let width = parse_token::<u64>(parts[2], "cameras.txt", line_no, "WIDTH")?;
        let height = parse_token::<u64>(parts[3], "cameras.txt", line_no, "HEIGHT")?;
        let mut params = Vec::with_capacity(parts.len() - 4);
        for p in &parts[4..] {
            params.push(parse_token::<f64>(p, "cameras.txt", line_no, "PARAMS")?);
        }
        cameras.push(validate_camera_fields(camera_id, model, width, height, params)?);
    }
    Ok(cameras)
}

fn parse_images_txt(path: &Path) -> Result<Vec<ColmapImage>, String> {
    let lines = read_text_lines(path, "images.txt")?;
    let mut images = Vec::new();
    let mut pending_header: Option<(usize, Vec<String>)> = None;

    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        if let Some((hdr_line, hdr_parts)) = pending_header.take() {
            let image_id = parse_token::<u32>(&hdr_parts[0], "images.txt", hdr_line, "IMAGE_ID")?;
            let qvec = [
                parse_token::<f64>(&hdr_parts[1], "images.txt", hdr_line, "QW")?,
                parse_token::<f64>(&hdr_parts[2], "images.txt", hdr_line, "QX")?,
                parse_token::<f64>(&hdr_parts[3], "images.txt", hdr_line, "QY")?,
                parse_token::<f64>(&hdr_parts[4], "images.txt", hdr_line, "QZ")?,
            ];
            let tvec = [
                parse_token::<f64>(&hdr_parts[5], "images.txt", hdr_line, "TX")?,
                parse_token::<f64>(&hdr_parts[6], "images.txt", hdr_line, "TY")?,
                parse_token::<f64>(&hdr_parts[7], "images.txt", hdr_line, "TZ")?,
            ];
            validate_pose(image_id, qvec, tvec)?;
            let camera_id = parse_token::<u32>(&hdr_parts[8], "images.txt", hdr_line, "CAMERA_ID")?;
            let raw_name = hdr_parts[9..].join(" ");
            let name = validate_relative_image_name(&raw_name)?;

            let pt_tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if pt_tokens.len() % 3 != 0 {
                return Err(format!(
                    "images.txt 第 {line_no} 行 points2D 数量不是 3 的倍数（共 {} 项）",
                    pt_tokens.len()
                ));
            }
            let mut points2d = Vec::with_capacity(pt_tokens.len() / 3);
            for (feat_idx, chunk) in pt_tokens.chunks_exact(3).enumerate() {
                let x = parse_token::<f64>(chunk[0], "images.txt", line_no, "X")?;
                let y = parse_token::<f64>(chunk[1], "images.txt", line_no, "Y")?;
                if !x.is_finite() || !y.is_finite() {
                    return Err(format!("images.txt 第 {line_no} 行第 {feat_idx} 个二维点非有限值"));
                }
                let point3d_id = if chunk[2] == "-1" {
                    None
                } else {
                    let id = parse_token::<u64>(chunk[2], "images.txt", line_no, "POINT3D_ID")?;
                    if id == u64::MAX {
                        return Err(format!(
                            "images.txt 第 {line_no} 行使用了保留标记 ID u64::MAX，无匹配请使用 -1"
                        ));
                    }
                    Some(id)
                };
                points2d.push(ColmapPoint2D { x, y, point3d_id });
            }

            images.push(ColmapImage {
                image_id,
                camera_id,
                name,
                qvec,
                tvec,
                points2d,
            });
            continue;
        }

        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<String> = trimmed.split_whitespace().map(str::to_string).collect();
        if parts.len() < 10 {
            return Err(format!("images.txt 第 {line_no} 行字段不足"));
        }
        pending_header = Some((line_no, parts));
    }

    if let Some((hdr_line, _)) = pending_header {
        return Err(format!("images.txt 第 {hdr_line} 行图像缺少对应的 points2D 行（文件截断）"));
    }

    Ok(images)
}

fn parse_points3d_txt(path: &Path) -> Result<Vec<ColmapPoint3D>, String> {
    let lines = read_text_lines(path, "points3D.txt")?;
    let mut points = Vec::new();
    for (line_no, line) in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 8 {
            return Err(format!("points3D.txt 第 {line_no} 行字段不足"));
        }
        if (parts.len() - 8) % 2 != 0 {
            return Err(format!("points3D.txt 第 {line_no} 行 TRACK 元素不成对"));
        }
        let point3d_id = parse_token::<u64>(parts[0], "points3D.txt", line_no, "POINT3D_ID")?;
        if point3d_id == u64::MAX {
            return Err(format!("points3D.txt 第 {line_no} 行包含保留 ID u64::MAX"));
        }
        let xyz = [
            parse_token::<f64>(parts[1], "points3D.txt", line_no, "X")?,
            parse_token::<f64>(parts[2], "points3D.txt", line_no, "Y")?,
            parse_token::<f64>(parts[3], "points3D.txt", line_no, "Z")?,
        ];
        if !xyz.iter().all(|v| v.is_finite()) {
            return Err(format!("points3D.txt 第 {line_no} 行坐标包含非有限值"));
        }
        let rgb = [
            parse_token::<u8>(parts[4], "points3D.txt", line_no, "R")?,
            parse_token::<u8>(parts[5], "points3D.txt", line_no, "G")?,
            parse_token::<u8>(parts[6], "points3D.txt", line_no, "B")?,
        ];
        let error = parse_token::<f64>(parts[7], "points3D.txt", line_no, "ERROR")?;
        if !error.is_finite() {
            return Err(format!("points3D.txt 第 {line_no} 行误差非有限值"));
        }
        let mut track = Vec::with_capacity((parts.len() - 8) / 2);
        for pair in parts[8..].chunks_exact(2) {
            let image_id = parse_token::<u32>(pair[0], "points3D.txt", line_no, "TRACK.IMAGE_ID")?;
            let point2d_idx = parse_token::<u32>(pair[1], "points3D.txt", line_no, "TRACK.POINT2D_IDX")?;
            track.push(ColmapTrackEntry { image_id, point2d_idx });
        }
        points.push(ColmapPoint3D {
            point3d_id,
            xyz,
            rgb,
            error,
            track,
        });
    }
    Ok(points)
}

fn canonicalize_records(
    cameras: &mut [ColmapCamera],
    images: &mut [ColmapImage],
    points3d: &mut [ColmapPoint3D],
) -> Result<(), String> {
    cameras.sort_by_key(|c| c.camera_id);
    for pair in cameras.windows(2) {
        if pair[0].camera_id == pair[1].camera_id {
            return Err(format!("存在重复的 camera_id: {}", pair[0].camera_id));
        }
    }

    images.sort_by_key(|i| i.image_id);
    let mut seen_names = HashSet::with_capacity(images.len());
    for pair in images.windows(2) {
        if pair[0].image_id == pair[1].image_id {
            return Err(format!("存在重复的 image_id: {}", pair[0].image_id));
        }
    }
    for img in images.iter() {
        if !seen_names.insert(img.name.clone()) {
            return Err(format!("存在重复的图像相对路径: {}", img.name));
        }
    }

    points3d.sort_by_key(|p| p.point3d_id);
    for pair in points3d.windows(2) {
        if pair[0].point3d_id == pair[1].point3d_id {
            return Err(format!("存在重复的 point3D_id: {}", pair[0].point3d_id));
        }
    }
    for pt in points3d.iter_mut() {
        pt.track.sort();
    }
    Ok(())
}

fn validate_associations(
    cameras: &[ColmapCamera],
    images: &[ColmapImage],
    points3d: &[ColmapPoint3D],
    warnings: &mut Vec<String>,
) -> (Vec<ValidObservation>, ColmapObservationDiagnostics) {
    let camera_ids: HashSet<u32> = cameras.iter().map(|c| c.camera_id).collect();
    let image_by_id: HashMap<u32, &ColmapImage> = images.iter().map(|i| (i.image_id, i)).collect();
    let point_by_id: HashMap<u64, &ColmapPoint3D> = points3d.iter().map(|p| (p.point3d_id, p)).collect();

    let mut unsupported_camera_models = Vec::new();
    for cam in cameras {
        if let CameraProjectionSupport::Unsupported { reason } = cam.model.projection_support_scope() {
            unsupported_camera_models.push((cam.camera_id, cam.model.as_str().to_string(), reason));
        }
    }

    let mut missing_camera_refs = Vec::new();
    let mut missing_point3d_refs = Vec::new();
    let mut total_feature_count = 0usize;
    let mut unmatched_feature_count = 0usize;
    let mut matched_feature_count = 0usize;

    // Keyed by (image_id, point2d_idx) -> declared point3d_id on the 2D feature.
    let mut feature_claims: BTreeMap<(u32, u32), u64> = BTreeMap::new();

    for img in images {
        if !camera_ids.contains(&img.camera_id) {
            missing_camera_refs.push(MissingCameraRef {
                image_id: img.image_id,
                camera_id: img.camera_id,
            });
        }
        total_feature_count += img.points2d.len();
        for (idx, pt2d) in img.points2d.iter().enumerate() {
            let idx_u32 = idx as u32;
            match pt2d.point3d_id {
                None => unmatched_feature_count += 1,
                Some(p3d_id) => {
                    matched_feature_count += 1;
                    if !point_by_id.contains_key(&p3d_id) {
                        missing_point3d_refs.push(MissingPoint3DRef {
                            image_id: img.image_id,
                            point2d_idx: idx_u32,
                            point3d_id: p3d_id,
                        });
                    } else {
                        feature_claims.insert((img.image_id, idx_u32), p3d_id);
                    }
                }
            }
        }
    }

    let mut missing_image_refs_in_tracks = Vec::new();
    let mut out_of_bounds_point2d_refs = Vec::new();
    let mut bidirectional_mismatches = Vec::new();
    let mut total_track_entries = 0usize;
    let mut track_claims: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    let mut valid_observations = Vec::new();

    for pt3d in points3d {
        total_track_entries += pt3d.track.len();
        let mut seen_in_point: BTreeSet<(u32, u32)> = BTreeSet::new();
        for entry in &pt3d.track {
            let key = (entry.image_id, entry.point2d_idx);
            if !seen_in_point.insert(key) {
                bidirectional_mismatches.push(BidirectionalMismatch {
                    point3d_id: pt3d.point3d_id,
                    image_id: entry.image_id,
                    point2d_idx: entry.point2d_idx,
                    kind: BidirectionalMismatchKind::DuplicateTrackEntry,
                });
                continue;
            }
            let Some(img) = image_by_id.get(&entry.image_id) else {
                missing_image_refs_in_tracks.push(MissingImageRef {
                    point3d_id: pt3d.point3d_id,
                    image_id: entry.image_id,
                    point2d_idx: entry.point2d_idx,
                });
                continue;
            };
            let idx = entry.point2d_idx as usize;
            let Some(pt2d) = img.points2d.get(idx) else {
                out_of_bounds_point2d_refs.push(OutOfBoundsPoint2DRef {
                    point3d_id: pt3d.point3d_id,
                    image_id: entry.image_id,
                    point2d_idx: entry.point2d_idx,
                    image_point2d_len: img.points2d.len(),
                });
                continue;
            };
            if let Some(&existing_p3d) = track_claims.get(&key) {
                bidirectional_mismatches.push(BidirectionalMismatch {
                    point3d_id: pt3d.point3d_id,
                    image_id: entry.image_id,
                    point2d_idx: entry.point2d_idx,
                    kind: BidirectionalMismatchKind::ConflictingTrackClaim {
                        existing_point3d_id: existing_p3d,
                    },
                });
                continue;
            }
            track_claims.insert(key, pt3d.point3d_id);

            match pt2d.point3d_id {
                None => {
                    bidirectional_mismatches.push(BidirectionalMismatch {
                        point3d_id: pt3d.point3d_id,
                        image_id: entry.image_id,
                        point2d_idx: entry.point2d_idx,
                        kind: BidirectionalMismatchKind::TrackPointsToUnmatchedFeature,
                    });
                }
                Some(feature_p3d) if feature_p3d != pt3d.point3d_id => {
                    bidirectional_mismatches.push(BidirectionalMismatch {
                        point3d_id: pt3d.point3d_id,
                        image_id: entry.image_id,
                        point2d_idx: entry.point2d_idx,
                        kind: BidirectionalMismatchKind::TrackPointsToDifferentPoint3D {
                            feature_point3d_id: feature_p3d,
                        },
                    });
                }
                Some(_) => {
                    valid_observations.push(ValidObservation {
                        image_id: entry.image_id,
                        point2d_idx: entry.point2d_idx,
                        point3d_id: pt3d.point3d_id,
                    });
                }
            }
        }
    }

    for ((image_id, point2d_idx), point3d_id) in feature_claims {
        if track_claims.get(&(image_id, point2d_idx)) != Some(&point3d_id) {
            // Only emit FeatureMissingFromPointTrack when no track claim already matched/reported it.
            let point_has_entry = point_by_id
                .get(&point3d_id)
                .is_some_and(|p| p.track.binary_search(&ColmapTrackEntry { image_id, point2d_idx }).is_ok());
            if !point_has_entry {
                bidirectional_mismatches.push(BidirectionalMismatch {
                    point3d_id,
                    image_id,
                    point2d_idx,
                    kind: BidirectionalMismatchKind::FeatureMissingFromPointTrack,
                });
            }
        }
    }

    valid_observations.sort();
    missing_camera_refs.sort();
    missing_point3d_refs.sort();
    missing_image_refs_in_tracks.sort();
    out_of_bounds_point2d_refs.sort();
    bidirectional_mismatches.sort();

    let reliable_covisibility_available = !valid_observations.is_empty();
    if !reliable_covisibility_available {
        warnings.push("模型缺少有效的双向观测轨迹，无法推断可靠共视关系".to_string());
    }

    let diagnostics = ColmapObservationDiagnostics {
        camera_count: cameras.len(),
        image_count: images.len(),
        point3d_count: points3d.len(),
        total_feature_count,
        unmatched_feature_count,
        matched_feature_count,
        total_track_entries,
        valid_bidirectional_count: valid_observations.len(),
        reliable_covisibility_available,
        missing_camera_refs,
        missing_point3d_refs,
        missing_image_refs_in_tracks,
        out_of_bounds_point2d_refs,
        bidirectional_mismatches,
        unsupported_camera_models,
        warnings: std::mem::take(warnings),
    };

    (valid_observations, diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colmap_parser::parse_sparse_model_dir;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "3dgs_ls_p0_01_{}_{}_{}",
                label,
                std::process::id(),
                seq
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_f1_text(dir: &Path, reversed_order: bool) {
        std::fs::write(
            dir.join("cameras.txt"),
            "# Camera list\n7 PINHOLE 640 480 400 400 320 240\n",
        )
        .unwrap();

        let img_11 = "11 1 0 0 0 0.5 0 0 7 left.png\n270 240 101 10 10 -1 370 240 305 470 240 9001\n";
        let img_42 = "42 1 0 0 0 -0.5 0 0 7 right.png\n170 240 101 270 240 305 370 240 9001\n";
        let img_87 = "87 1 0 0 0 0 0 0 7 center.png\n220 240 101 320 240 305 420 240 9001\n";
        let images_body = if reversed_order {
            format!("{img_87}{img_42}{img_11}")
        } else {
            format!("{img_11}{img_42}{img_87}")
        };
        std::fs::write(dir.join("images.txt"), images_body).unwrap();

        let p_101 = "101 -1 0 4 255 0 0 0 11 0 42 0 87 0\n";
        let p_305 = if reversed_order {
            "305 0 0 4 0 255 0 0 87 1 42 1 11 2\n"
        } else {
            "305 0 0 4 0 255 0 0 11 2 42 1 87 1\n"
        };
        let p_9001 = "9001 1 0 4 0 0 255 0 11 3 42 2 87 2\n";
        let pts_body = if reversed_order {
            format!("{p_9001}{p_305}{p_101}")
        } else {
            format!("{p_101}{p_305}{p_9001}")
        };
        std::fs::write(dir.join("points3D.txt"), pts_body).unwrap();
    }

    fn write_f1_binary(dir: &Path, reversed_order: bool) {
        let mut cam = File::create(dir.join("cameras.bin")).unwrap();
        cam.write_all(&1u64.to_le_bytes()).unwrap();
        cam.write_all(&7u32.to_le_bytes()).unwrap();
        cam.write_all(&1i32.to_le_bytes()).unwrap();
        cam.write_all(&640u64.to_le_bytes()).unwrap();
        cam.write_all(&480u64.to_le_bytes()).unwrap();
        for v in [400.0f64, 400.0, 320.0, 240.0] {
            cam.write_all(&v.to_le_bytes()).unwrap();
        }

        let images_spec: Vec<(u32, [f64; 3], &str, Vec<(f64, f64, u64)>)> = vec![
            (
                11,
                [0.5, 0.0, 0.0],
                "left.png",
                vec![
                    (270.0, 240.0, 101),
                    (10.0, 10.0, u64::MAX),
                    (370.0, 240.0, 305),
                    (470.0, 240.0, 9001),
                ],
            ),
            (
                42,
                [-0.5, 0.0, 0.0],
                "right.png",
                vec![(170.0, 240.0, 101), (270.0, 240.0, 305), (370.0, 240.0, 9001)],
            ),
            (
                87,
                [0.0, 0.0, 0.0],
                "center.png",
                vec![(220.0, 240.0, 101), (320.0, 240.0, 305), (420.0, 240.0, 9001)],
            ),
        ];
        let ordered_imgs: Vec<_> = if reversed_order {
            images_spec.into_iter().rev().collect()
        } else {
            images_spec
        };
        let mut img_f = File::create(dir.join("images.bin")).unwrap();
        img_f.write_all(&(ordered_imgs.len() as u64).to_le_bytes()).unwrap();
        for (id, t, name, pts) in ordered_imgs {
            img_f.write_all(&id.to_le_bytes()).unwrap();
            for v in [1.0f64, 0.0, 0.0, 0.0, t[0], t[1], t[2]] {
                img_f.write_all(&v.to_le_bytes()).unwrap();
            }
            img_f.write_all(&7u32.to_le_bytes()).unwrap();
            img_f.write_all(name.as_bytes()).unwrap();
            img_f.write_all(&[0u8]).unwrap();
            img_f.write_all(&(pts.len() as u64).to_le_bytes()).unwrap();
            for (x, y, p3d) in pts {
                img_f.write_all(&x.to_le_bytes()).unwrap();
                img_f.write_all(&y.to_le_bytes()).unwrap();
                img_f.write_all(&p3d.to_le_bytes()).unwrap();
            }
        }

        let pts_spec: Vec<(u64, [f64; 3], [u8; 3], Vec<(u32, u32)>)> = vec![
            (101, [-1.0, 0.0, 4.0], [255, 0, 0], vec![(11, 0), (42, 0), (87, 0)]),
            (305, [0.0, 0.0, 4.0], [0, 255, 0], vec![(11, 2), (42, 1), (87, 1)]),
            (9001, [1.0, 0.0, 4.0], [0, 0, 255], vec![(11, 3), (42, 2), (87, 2)]),
        ];
        let ordered_pts: Vec<_> = if reversed_order {
            pts_spec.into_iter().rev().collect()
        } else {
            pts_spec
        };
        let mut pts_f = File::create(dir.join("points3D.bin")).unwrap();
        pts_f.write_all(&(ordered_pts.len() as u64).to_le_bytes()).unwrap();
        for (id, xyz, rgb, mut track) in ordered_pts {
            if reversed_order {
                track.reverse();
            }
            pts_f.write_all(&id.to_le_bytes()).unwrap();
            for v in xyz {
                pts_f.write_all(&v.to_le_bytes()).unwrap();
            }
            pts_f.write_all(&rgb).unwrap();
            pts_f.write_all(&0.0f64.to_le_bytes()).unwrap();
            pts_f.write_all(&(track.len() as u64).to_le_bytes()).unwrap();
            for (img_id, feat_idx) in track {
                pts_f.write_all(&img_id.to_le_bytes()).unwrap();
                pts_f.write_all(&feat_idx.to_le_bytes()).unwrap();
            }
        }
    }

    #[test]
    fn ls_p0_01_f1_text_and_binary_equivalence_and_reordering() {
        let tmp_txt = TempDir::new("f1_txt");
        let tmp_bin = TempDir::new("f1_bin");
        let tmp_rev = TempDir::new("f1_rev");

        write_f1_text(&tmp_txt.path, false);
        write_f1_binary(&tmp_bin.path, false);
        write_f1_binary(&tmp_rev.path, true);

        let m_txt = parse_colmap_model_dir(&tmp_txt.path, ColmapFormatPreference::Text).unwrap();
        let m_bin = parse_colmap_model_dir(&tmp_bin.path, ColmapFormatPreference::Binary).unwrap();
        let m_rev = parse_colmap_model_dir(&tmp_rev.path, ColmapFormatPreference::Auto).unwrap();

        assert_eq!(m_txt.format, ColmapModelFormat::Text);
        assert_eq!(m_bin.format, ColmapModelFormat::Binary);

        assert_eq!(m_txt.diagnostics.camera_count, 1);
        assert_eq!(m_txt.diagnostics.image_count, 3);
        assert_eq!(m_txt.diagnostics.point3d_count, 3);
        assert_eq!(m_txt.diagnostics.total_feature_count, 10);
        assert_eq!(m_txt.diagnostics.valid_bidirectional_count, 9);
        assert_eq!(m_txt.diagnostics.unmatched_feature_count, 1);
        assert!(m_txt.diagnostics.reliable_covisibility_available);
        assert!(!m_txt.diagnostics.has_errors());

        // Semantic equivalence across text, binary, and reversed file record order.
        assert_eq!(m_txt.cameras, m_bin.cameras);
        assert_eq!(m_txt.images, m_bin.images);
        assert_eq!(m_txt.points3d, m_bin.points3d);
        assert_eq!(m_txt.valid_observations, m_bin.valid_observations);
        assert_eq!(m_txt.diagnostics, m_bin.diagnostics);

        assert_eq!(m_bin.cameras, m_rev.cameras);
        assert_eq!(m_bin.images, m_rev.images);
        assert_eq!(m_bin.points3d, m_rev.points3d);
        assert_eq!(m_bin.valid_observations, m_rev.valid_observations);

        let p305 = m_bin.points3d.iter().find(|p| p.point3d_id == 305).unwrap();
        assert_eq!(
            p305.track,
            vec![
                ColmapTrackEntry { image_id: 11, point2d_idx: 2 },
                ColmapTrackEntry { image_id: 42, point2d_idx: 1 },
                ColmapTrackEntry { image_id: 87, point2d_idx: 1 },
            ]
        );
        // Unmatched feature keeps index 1 on image 11.
        let img11 = m_bin.images.iter().find(|i| i.image_id == 11).unwrap();
        assert_eq!(img11.points2d[1].point3d_id, None);
        assert_eq!(img11.points2d[2].point3d_id, Some(305));

        // Verify lightweight preview parser on the same F1 sample remains unchanged.
        let snap_bin = parse_sparse_model_dir(&tmp_bin.path, "final", "0", 3).unwrap();
        let snap_txt = parse_sparse_model_dir(&tmp_txt.path, "final", "0", 3).unwrap();
        assert_eq!((snap_bin.registered_images, snap_bin.point_count), (3, 3));
        assert_eq!((snap_txt.registered_images, snap_txt.point_count), (3, 3));
    }

    #[test]
    fn ls_p0_01_f1_negative_diagnostics_and_isolation() {
        // Case 1: Track (11,2) altered to (11,1) -> bidirectional mismatch (track points to unmatched + feature missing from track)
        let tmp_mismatch = TempDir::new("f1_mismatch");
        write_f1_text(&tmp_mismatch.path, false);
        let pts = std::fs::read_to_string(tmp_mismatch.path.join("points3D.txt")).unwrap();
        std::fs::write(
            tmp_mismatch.path.join("points3D.txt"),
            pts.replace("11 2 42 1 87 1", "11 1 42 1 87 1"),
        )
        .unwrap();
        let m1 = parse_colmap_model_dir(&tmp_mismatch.path, ColmapFormatPreference::Text).unwrap();
        assert_eq!(m1.diagnostics.valid_bidirectional_count, 8);
        assert!(m1.diagnostics.bidirectional_mismatches.iter().any(|d| {
            d.point3d_id == 305
                && d.image_id == 11
                && d.point2d_idx == 1
                && d.kind == BidirectionalMismatchKind::TrackPointsToUnmatchedFeature
        }));
        assert!(m1.diagnostics.bidirectional_mismatches.iter().any(|d| {
            d.point3d_id == 305
                && d.image_id == 11
                && d.point2d_idx == 2
                && d.kind == BidirectionalMismatchKind::FeatureMissingFromPointTrack
        }));

        // Case 2: Track (11,2) altered to (11,4) -> out of bounds point2D index
        let tmp_oob = TempDir::new("f1_oob");
        write_f1_text(&tmp_oob.path, false);
        std::fs::write(
            tmp_oob.path.join("points3D.txt"),
            pts.replace("11 2 42 1 87 1", "11 4 42 1 87 1"),
        )
        .unwrap();
        let m2 = parse_colmap_model_dir(&tmp_oob.path, ColmapFormatPreference::Text).unwrap();
        assert_eq!(
            m2.diagnostics.out_of_bounds_point2d_refs,
            vec![OutOfBoundsPoint2DRef {
                point3d_id: 305,
                image_id: 11,
                point2d_idx: 4,
                image_point2d_len: 4,
            }]
        );

        // Case 3: Track (11,2) altered to image 99 -> missing image reference
        let tmp_missing_img = TempDir::new("f1_missing_img");
        write_f1_text(&tmp_missing_img.path, false);
        std::fs::write(
            tmp_missing_img.path.join("points3D.txt"),
            pts.replace("11 2 42 1 87 1", "99 2 42 1 87 1"),
        )
        .unwrap();
        let m3 = parse_colmap_model_dir(&tmp_missing_img.path, ColmapFormatPreference::Text).unwrap();
        assert_eq!(
            m3.diagnostics.missing_image_refs_in_tracks,
            vec![MissingImageRef {
                point3d_id: 305,
                image_id: 99,
                point2d_idx: 2,
            }]
        );

        // Case 4: Large valid point3D ID (not u64::MAX) must be treated as a real missing reference, not unmatched.
        let tmp_large_id = TempDir::new("f1_large_id");
        write_f1_binary(&tmp_large_id.path, false);
        // Patch the unmatched point3D_id (u64::MAX) on image 11 feature 1 to u64::MAX - 1.
        let mut img_bytes = std::fs::read(tmp_large_id.path.join("images.bin")).unwrap();
        let max_bytes = u64::MAX.to_le_bytes();
        let pos = img_bytes.windows(8).position(|w| w == max_bytes).unwrap();
        img_bytes[pos..pos + 8].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
        std::fs::write(tmp_large_id.path.join("images.bin"), img_bytes).unwrap();
        let m4 = parse_colmap_model_dir(&tmp_large_id.path, ColmapFormatPreference::Binary).unwrap();
        assert_eq!(m4.diagnostics.unmatched_feature_count, 0);
        assert_eq!(
            m4.diagnostics.missing_point3d_refs,
            vec![MissingPoint3DRef {
                image_id: 11,
                point2d_idx: 1,
                point3d_id: u64::MAX - 1,
            }]
        );

        // Case 5: Empty tracks and all features unmatched -> warning & zero reliable covisibility.
        let tmp_no_track = TempDir::new("f1_no_track");
        std::fs::write(tmp_no_track.path.join("cameras.txt"), "7 PINHOLE 640 480 400 400 320 240\n").unwrap();
        std::fs::write(
            tmp_no_track.path.join("images.txt"),
            "11 1 0 0 0 0.5 0 0 7 left.png\n270 240 -1\n",
        )
        .unwrap();
        std::fs::write(
            tmp_no_track.path.join("points3D.txt"),
            "101 -1 0 4 255 0 0 0\n",
        )
        .unwrap();
        let m5 = parse_colmap_model_dir(&tmp_no_track.path, ColmapFormatPreference::Text).unwrap();
        assert_eq!(m5.diagnostics.valid_bidirectional_count, 0);
        assert!(!m5.diagnostics.reliable_covisibility_available);
        assert!(!m5.diagnostics.warnings.is_empty());
    }

    #[test]
    fn ls_p0_01_controlled_failures_and_format_isolation() {
        // Case 1: Truncated binary file
        let tmp_trunc = TempDir::new("f1_trunc");
        write_f1_binary(&tmp_trunc.path, false);
        let mut bytes = std::fs::read(tmp_trunc.path.join("points3D.bin")).unwrap();
        bytes.truncate(bytes.len() - 5);
        std::fs::write(tmp_trunc.path.join("points3D.bin"), bytes).unwrap();
        let err_trunc = parse_colmap_model_dir(&tmp_trunc.path, ColmapFormatPreference::Binary).unwrap_err();
        assert!(err_trunc.contains("截断") || err_trunc.contains("读取"), "{err_trunc}");

        // Case 2: Forged huge count in binary header must fail before allocating
        let tmp_forged = TempDir::new("f1_forged");
        write_f1_binary(&tmp_forged.path, false);
        let mut forged = std::fs::read(tmp_forged.path.join("images.bin")).unwrap();
        forged[0..8].copy_from_slice(&1_000_000_000u64.to_le_bytes());
        std::fs::write(tmp_forged.path.join("images.bin"), forged).unwrap();
        let err_forged = parse_colmap_model_dir(&tmp_forged.path, ColmapFormatPreference::Binary).unwrap_err();
        assert!(err_forged.contains("长度非法") || err_forged.contains("截断"), "{err_forged}");

        // Case 3: Mixed bin + txt must not be stitched together
        let tmp_mixed = TempDir::new("f1_mixed");
        write_f1_binary(&tmp_mixed.path, false);
        std::fs::remove_file(tmp_mixed.path.join("points3D.bin")).unwrap();
        std::fs::write(tmp_mixed.path.join("points3D.txt"), "101 -1 0 4 255 0 0 0\n").unwrap();
        let err_mixed = parse_colmap_model_dir(&tmp_mixed.path, ColmapFormatPreference::Auto).unwrap_err();
        assert!(err_mixed.contains("禁止跨"), "{err_mixed}");

        // Case 4: Non-PINHOLE camera model preserves exact type and states support scope instead of guessing
        let tmp_opencv = TempDir::new("f1_opencv");
        std::fs::write(
            tmp_opencv.path.join("cameras.txt"),
            "1 OPENCV 640 480 400 400 320 240 0.1 -0.05 0.0 0.0\n",
        )
        .unwrap();
        std::fs::write(tmp_opencv.path.join("images.txt"), "1 1 0 0 0 0 0 0 1 a.png\n\n").unwrap();
        std::fs::write(tmp_opencv.path.join("points3D.txt"), "").unwrap();
        let m_cv = parse_colmap_model_dir(&tmp_opencv.path, ColmapFormatPreference::Text).unwrap();
        assert_eq!(m_cv.cameras[0].model, ColmapCameraModel::OpenCv);
        assert_eq!(m_cv.diagnostics.unsupported_camera_models.len(), 1);
        assert_eq!(m_cv.diagnostics.unsupported_camera_models[0].1, "OPENCV");
    }
}
