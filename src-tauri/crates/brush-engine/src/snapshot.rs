use brush_render::gaussian_splats::{Splats, fold_min_scale};
use brush_render::sh::sh_coeffs_for_degree;
use burn::tensor::{Int, Tensor, TensorData, Transaction, s};
use serde::{Deserialize, Serialize};

pub const PREVIEW_MAGIC: [u8; 4] = *b"BRSP";
pub const PREVIEW_PROTOCOL_VERSION: u16 = 1;
pub const PREVIEW_HEADER_BYTES: usize = 160;

pub const DEFAULT_PREVIEW_MAX_POINTS: u32 = 100_000;
pub const DEFAULT_PREVIEW_MAX_HZ: f32 = 1.0;
pub const DEFAULT_PREVIEW_MAX_BYTES: usize = 8 * 1024 * 1024;

pub const FLAG_HAS_UP_AXIS: u16 = 1 << 0;
pub const FLAG_RENDER_MODE_MIP: u16 = 1 << 1;
pub const FLAG_MIN_SCALE_BAKED: u16 = 1 << 2;
pub const FLAG_SH_INTERLEAVED_RGB: u16 = 1 << 3;
pub const FLAG_SCALE_IS_LOG: u16 = 1 << 4;
pub const FLAG_OPACITY_IS_RAW: u16 = 1 << 5;
pub const FLAG_QUAT_IS_XYZW: u16 = 1 << 6;

pub const COORD_SYSTEM_Y_DOWN: u32 = 0;

/// Configuration governing preview sampling and memory/bandwidth budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewConfig {
    pub enabled: bool,
    pub max_points: u32,
    pub max_hz: f32,
    pub max_bytes: usize,
    pub sh_degree: u32,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_points: DEFAULT_PREVIEW_MAX_POINTS,
            max_hz: DEFAULT_PREVIEW_MAX_HZ,
            max_bytes: DEFAULT_PREVIEW_MAX_BYTES,
            sh_degree: 0,
        }
    }
}

impl PreviewConfig {
    /// Clamp caller-provided values into safe operational bounds.
    pub fn sanitized(mut self) -> Self {
        self.max_points = self.max_points.clamp(1_000, 500_000);
        self.max_hz = if self.max_hz.is_finite() {
            self.max_hz.clamp(0.1, 10.0)
        } else {
            DEFAULT_PREVIEW_MAX_HZ
        };
        self.max_bytes = self
            .max_bytes
            .clamp(64 * 1024, 32 * 1024 * 1024);
        self.sh_degree = self.sh_degree.min(3);
        self
    }
}

/// Decoded/encoded metadata of a binary preview frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewFrameHeader {
    pub version: u16,
    pub flags: u16,
    pub coord_system: u32,
    pub snapshot_seq: u64,
    pub iter: u32,
    pub point_count: u32,
    pub total_splats: u32,
    pub sh_degree: u32,
    pub scene_scale: f32,
    pub up_axis: Option<[f32; 3]>,
    pub session_id_hash: u64,
    pub session_id: String,
    pub sections: [(u32, u32); 5],
}

/// Binary preview frame ready for IPC/HTTP transfer.
#[derive(Debug, Clone)]
pub struct EncodedPreviewFrame {
    pub snapshot_seq: u64,
    pub iter: u32,
    pub point_count: u32,
    pub total_splats: u32,
    pub sh_degree: u32,
    pub bytes: Vec<u8>,
}

/// Decoded preview frame (used in tests and verification).
#[derive(Debug, Clone)]
pub struct DecodedPreviewFrame {
    pub header: PreviewFrameHeader,
    pub positions: Vec<f32>,
    pub rotations_xyzw: Vec<f32>,
    pub log_scales: Vec<f32>,
    pub raw_opacities: Vec<f32>,
    pub sh_coeffs: Vec<f32>,
}

/// Cached GPU index selection tensor so sampling stays stable while `total_splats` is unchanged.
#[derive(Default)]
pub struct PreviewSampleCache {
    last_total_splats: u32,
    last_target_count: u32,
    indices_tensor: Option<Tensor<1, Int>>,
}

impl PreviewSampleCache {
    pub fn clear(&mut self) {
        self.last_total_splats = 0;
        self.last_target_count = 0;
        self.indices_tensor = None;
    }

    fn get_or_build_indices(
        &mut self,
        total_splats: u32,
        target_count: u32,
        device: &burn::tensor::Device,
    ) -> Tensor<1, Int> {
        if let Some(ref cached) = self.indices_tensor
            && self.last_total_splats == total_splats
            && self.last_target_count == target_count
        {
            return cached.clone();
        }
        let indices: Vec<i32> = (0..target_count)
            .map(|i| ((u64::from(i) * u64::from(total_splats)) / u64::from(target_count)) as i32)
            .collect();
        let tensor = Tensor::from_data(TensorData::new(indices, [target_count as usize]), device);
        self.last_total_splats = total_splats;
        self.last_target_count = target_count;
        self.indices_tensor = Some(tensor.clone());
        tensor
    }
}

pub fn fnv1a_64(input: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in input.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub fn bytes_per_splat(sh_degree: u32) -> usize {
    let sh_floats = 3 * (sh_coeffs_for_degree(sh_degree) as usize);
    // positions(3) + rotations_xyzw(4) + log_scales(3) + raw_opacity(1) + sh(3*(deg+1)^2)
    4 * (3 + 4 + 3 + 1 + sh_floats)
}

pub fn max_points_for_budget(max_bytes: usize, sh_degree: u32) -> u32 {
    if max_bytes <= PREVIEW_HEADER_BYTES {
        return 0;
    }
    let per_pt = bytes_per_splat(sh_degree);
    ((max_bytes - PREVIEW_HEADER_BYTES) / per_pt) as u32
}

/// Sample up to `config.max_points` (and within `config.max_bytes`) on GPU before readback,
/// fold `min_scale` onto the sampled copy only, and encode a version 1 binary preview frame.
#[allow(clippy::too_many_arguments)]
pub async fn sample_splats_for_preview(
    splats: &Splats,
    cache: &mut PreviewSampleCache,
    config: &PreviewConfig,
    session_id: &str,
    snapshot_seq: u64,
    iter: u32,
    scene_scale: Option<f32>,
    up_axis: Option<[f32; 3]>,
) -> Result<Option<EncodedPreviewFrame>, String> {
    let total_splats = splats.num_splats();
    if total_splats == 0 {
        return Ok(None);
    }

    let cfg = config.clone().sanitized();
    if !cfg.enabled {
        return Ok(None);
    }

    let sh_degree = cfg.sh_degree.min(splats.sh_degree());
    let budget_points = max_points_for_budget(cfg.max_bytes, sh_degree);
    let target_count = total_splats.min(cfg.max_points).min(budget_points);
    if target_count == 0 {
        return Ok(None);
    }

    let sh_coeffs_per_ch = sh_coeffs_for_degree(sh_degree) as usize;
    let device = splats.device();

    let (sampled_transforms, sampled_raw_opacities, sampled_sh, sampled_min_scale) =
        if target_count < total_splats {
            let idx = cache.get_or_build_indices(total_splats, target_count, &device);
            let t = splats.transforms.val().select(0, idx.clone());
            let o = splats.raw_opacities.val().select(0, idx.clone());
            let sh = splats
                .sh_coeffs
                .val()
                .slice(s![.., 0..sh_coeffs_per_ch, ..])
                .select(0, idx.clone());
            let ms = splats.min_scale.as_ref().map(|f| f.clone().select(0, idx));
            (t, o, sh, ms)
        } else {
            (
                splats.transforms.val(),
                splats.raw_opacities.val(),
                splats.sh_coeffs.val().slice(s![.., 0..sh_coeffs_per_ch, ..]),
                splats.min_scale.clone(),
            )
        };

    let (folded_transforms, folded_raw_opacities, min_scale_baked) =
        if let Some(f) = sampled_min_scale {
            let (t, o) = fold_min_scale(sampled_transforms, sampled_raw_opacities, f);
            (t, o, true)
        } else {
            (sampled_transforms, sampled_raw_opacities, false)
        };

    let data = Transaction::default()
        .register(folded_transforms)
        .register(folded_raw_opacities)
        .register(sampled_sh)
        .execute_async()
        .await
        .map_err(|e| format!("Preview GPU readback failed: {e:?}"))?;

    let vecs: Vec<Vec<f32>> = data
        .into_iter()
        .map(|td| {
            td.try_into_vec::<f32>()
                .map_err(|e| format!("Preview tensor conversion failed: {e:?}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let [transforms_buf, opacities_buf, sh_buf]: [Vec<f32>; 3] = vecs
        .try_into()
        .map_err(|_| "Unexpected tensor count from preview transaction".to_string())?;

    let sh_floats_per_splat = sh_coeffs_per_ch * 3;
    let n = target_count as usize;
    if transforms_buf.len() < n * 10
        || opacities_buf.len() < n
        || sh_buf.len() < n * sh_floats_per_splat
    {
        return Err("Preview GPU readback returned truncated tensor data".to_string());
    }

    let mut positions = Vec::with_capacity(n * 3);
    let mut rotations_xyzw = Vec::with_capacity(n * 4);
    let mut log_scales = Vec::with_capacity(n * 3);
    let mut raw_opacities = Vec::with_capacity(n);
    let mut sh_coeffs = Vec::with_capacity(n * sh_floats_per_splat);

    for i in 0..n {
        let tb = i * 10;
        let sb = i * sh_floats_per_splat;
        let t_slice = &transforms_buf[tb..tb + 10];
        let op = opacities_buf[i];
        let sh_slice = &sh_buf[sb..sb + sh_floats_per_splat];

        if !t_slice.iter().all(|v| v.is_finite())
            || !op.is_finite()
            || !sh_slice.iter().all(|v| v.is_finite())
        {
            continue;
        }

        // Brush stores rotations as [w, x, y, z] at transforms[3..7].
        // Protocol v1 specifies normalized [x, y, z, w].
        let (rw, rx, ry, rz) = (t_slice[3], t_slice[4], t_slice[5], t_slice[6]);
        let norm = (rw * rw + rx * rx + ry * ry + rz * rz).sqrt();
        let (qx, qy, qz, qw) = if norm > 1e-12 && norm.is_finite() {
            (rx / norm, ry / norm, rz / norm, rw / norm)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };

        positions.extend_from_slice(&t_slice[0..3]);
        rotations_xyzw.extend_from_slice(&[qx, qy, qz, qw]);
        log_scales.extend_from_slice(&t_slice[7..10]);
        raw_opacities.push(op);
        sh_coeffs.extend_from_slice(sh_slice);
    }

    let valid_points = raw_opacities.len() as u32;
    if valid_points == 0 {
        return Ok(None);
    }

    let bytes = encode_preview_frame_parts(
        session_id,
        snapshot_seq,
        iter,
        valid_points,
        total_splats,
        sh_degree,
        splats.render_mip,
        min_scale_baked,
        scene_scale.filter(|v| v.is_finite()).unwrap_or(0.0),
        up_axis.filter(|a| a.iter().all(|v| v.is_finite())),
        &positions,
        &rotations_xyzw,
        &log_scales,
        &raw_opacities,
        &sh_coeffs,
    )?;

    if bytes.len() > cfg.max_bytes {
        return Err(format!(
            "Encoded preview frame ({} bytes) exceeded budget ({} bytes)",
            bytes.len(),
            cfg.max_bytes
        ));
    }

    Ok(Some(EncodedPreviewFrame {
        snapshot_seq,
        iter,
        point_count: valid_points,
        total_splats,
        sh_degree,
        bytes,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_preview_frame_parts(
    session_id: &str,
    snapshot_seq: u64,
    iter: u32,
    point_count: u32,
    total_splats: u32,
    sh_degree: u32,
    render_mip: bool,
    min_scale_baked: bool,
    scene_scale: f32,
    up_axis: Option<[f32; 3]>,
    positions: &[f32],
    rotations_xyzw: &[f32],
    log_scales: &[f32],
    raw_opacities: &[f32],
    sh_coeffs: &[f32],
) -> Result<Vec<u8>, String> {
    let n = point_count as usize;
    let sh_floats_per_pt = 3 * (sh_coeffs_for_degree(sh_degree) as usize);
    if positions.len() != n * 3
        || rotations_xyzw.len() != n * 4
        || log_scales.len() != n * 3
        || raw_opacities.len() != n
        || sh_coeffs.len() != n * sh_floats_per_pt
    {
        return Err("Preview section slice lengths do not match point_count".to_string());
    }

    let pos_bytes = n * 3 * 4;
    let rot_bytes = n * 4 * 4;
    let scale_bytes = n * 3 * 4;
    let opac_bytes = n * 4;
    let sh_bytes = n * sh_floats_per_pt * 4;

    let off_pos = PREVIEW_HEADER_BYTES;
    let off_rot = off_pos + pos_bytes;
    let off_scale = off_rot + rot_bytes;
    let off_opac = off_scale + scale_bytes;
    let off_sh = off_opac + opac_bytes;
    let total_bytes = off_sh + sh_bytes;

    let mut flags = FLAG_SH_INTERLEAVED_RGB
        | FLAG_SCALE_IS_LOG
        | FLAG_OPACITY_IS_RAW
        | FLAG_QUAT_IS_XYZW;
    if up_axis.is_some() {
        flags |= FLAG_HAS_UP_AXIS;
    }
    if render_mip {
        flags |= FLAG_RENDER_MODE_MIP;
    }
    if min_scale_baked {
        flags |= FLAG_MIN_SCALE_BAKED;
    }

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&PREVIEW_MAGIC);
    out.extend_from_slice(&PREVIEW_PROTOCOL_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(PREVIEW_HEADER_BYTES as u32).to_le_bytes());
    out.extend_from_slice(&COORD_SYSTEM_Y_DOWN.to_le_bytes());
    out.extend_from_slice(&snapshot_seq.to_le_bytes());
    out.extend_from_slice(&iter.to_le_bytes());
    out.extend_from_slice(&point_count.to_le_bytes());
    out.extend_from_slice(&total_splats.to_le_bytes());
    out.extend_from_slice(&sh_degree.to_le_bytes());
    out.extend_from_slice(&scene_scale.to_le_bytes());

    let up = up_axis.unwrap_or([0.0, 0.0, 0.0]);
    for v in up {
        out.extend_from_slice(&v.to_le_bytes());
    }

    out.extend_from_slice(&fnv1a_64(session_id).to_le_bytes());
    let mut sid_buf = [0u8; 48];
    let sid_bytes = session_id.as_bytes();
    let sid_len = sid_bytes.len().min(48);
    sid_buf[..sid_len].copy_from_slice(&sid_bytes[..sid_len]);
    out.extend_from_slice(&sid_buf);
    out.push(sid_len as u8);
    out.extend_from_slice(&[0u8; 7]); // reserved to offset 120

    let sections = [
        (off_pos as u32, pos_bytes as u32),
        (off_rot as u32, rot_bytes as u32),
        (off_scale as u32, scale_bytes as u32),
        (off_opac as u32, opac_bytes as u32),
        (off_sh as u32, sh_bytes as u32),
    ];
    for (off, len) in sections {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
    }
    debug_assert_eq!(out.len(), PREVIEW_HEADER_BYTES);

    write_f32_slice_le(&mut out, positions);
    write_f32_slice_le(&mut out, rotations_xyzw);
    write_f32_slice_le(&mut out, log_scales);
    write_f32_slice_le(&mut out, raw_opacities);
    write_f32_slice_le(&mut out, sh_coeffs);
    debug_assert_eq!(out.len(), total_bytes);

    Ok(out)
}

fn write_f32_slice_le(dst: &mut Vec<u8>, src: &[f32]) {
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Decode and validate a version 1 binary preview frame.
pub fn decode_preview_frame(bytes: &[u8]) -> Result<DecodedPreviewFrame, String> {
    if bytes.len() < PREVIEW_HEADER_BYTES {
        return Err(format!(
            "Preview frame too short: {} < {}",
            bytes.len(),
            PREVIEW_HEADER_BYTES
        ));
    }
    if bytes[0..4] != PREVIEW_MAGIC {
        return Err("Invalid preview frame magic".to_string());
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != PREVIEW_PROTOCOL_VERSION {
        return Err(format!("Unsupported preview protocol version: {version}"));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let header_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if header_size != PREVIEW_HEADER_BYTES {
        return Err(format!("Invalid preview header size: {header_size}"));
    }
    let coord_system = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let snapshot_seq = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let iter = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let point_count = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let total_splats = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let sh_degree = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
    if sh_degree > 3 {
        return Err(format!("Invalid SH degree in preview header: {sh_degree}"));
    }
    let scene_scale = f32::from_le_bytes(bytes[40..44].try_into().unwrap());
    if !scene_scale.is_finite() {
        return Err("Non-finite scene_scale in preview header".to_string());
    }
    let up_raw = [
        f32::from_le_bytes(bytes[44..48].try_into().unwrap()),
        f32::from_le_bytes(bytes[48..52].try_into().unwrap()),
        f32::from_le_bytes(bytes[52..56].try_into().unwrap()),
    ];
    let up_axis = if flags & FLAG_HAS_UP_AXIS != 0 {
        if !up_raw.iter().all(|v| v.is_finite()) {
            return Err("Non-finite up_axis in preview header".to_string());
        }
        Some(up_raw)
    } else {
        None
    };

    let session_id_hash = u64::from_le_bytes(bytes[56..64].try_into().unwrap());
    let sid_len = (bytes[112] as usize).min(48);
    let session_id = std::str::from_utf8(&bytes[64..64 + sid_len])
        .map_err(|_| "Invalid UTF-8 session_id in preview header".to_string())?
        .to_string();

    let mut sections = [(0u32, 0u32); 5];
    for (idx, item) in sections.iter_mut().enumerate() {
        let base = 120 + idx * 8;
        let off = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap());
        *item = (off, len);
    }

    let n = point_count as usize;
    let sh_floats_per_pt = 3 * (sh_coeffs_for_degree(sh_degree) as usize);
    let expected_lens = [
        n.checked_mul(12),
        n.checked_mul(16),
        n.checked_mul(12),
        n.checked_mul(4),
        n.checked_mul(sh_floats_per_pt * 4),
    ];

    for (idx, &(off, len)) in sections.iter().enumerate() {
        let exp = expected_lens[idx].ok_or_else(|| "Preview section length overflow".to_string())?;
        if len as usize != exp {
            return Err(format!(
                "Preview section {idx} length mismatch: got {len}, expected {exp}"
            ));
        }
        let end = (off as usize)
            .checked_add(len as usize)
            .ok_or_else(|| "Preview section offset overflow".to_string())?;
        if (off as usize) < header_size || end > bytes.len() {
            return Err(format!(
                "Preview section {idx} out of bounds ({off}..{end}, total {})",
                bytes.len()
            ));
        }
    }

    let positions = read_f32_section(bytes, sections[0])?;
    let rotations_xyzw = read_f32_section(bytes, sections[1])?;
    let log_scales = read_f32_section(bytes, sections[2])?;
    let raw_opacities = read_f32_section(bytes, sections[3])?;
    let sh_coeffs = read_f32_section(bytes, sections[4])?;

    Ok(DecodedPreviewFrame {
        header: PreviewFrameHeader {
            version,
            flags,
            coord_system,
            snapshot_seq,
            iter,
            point_count,
            total_splats,
            sh_degree,
            scene_scale,
            up_axis,
            session_id_hash,
            session_id,
            sections,
        },
        positions,
        rotations_xyzw,
        log_scales,
        raw_opacities,
        sh_coeffs,
    })
}

fn read_f32_section(bytes: &[u8], (off, len): (u32, u32)) -> Result<Vec<f32>, String> {
    let slice = &bytes[off as usize..(off as usize + len as usize)];
    let mut out = Vec::with_capacity(slice.len() / 4);
    for chunk in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err("Non-finite float in preview payload".to_string());
        }
        out.push(v);
    }
    Ok(out)
}
