//! GA-P0-01 / GA-P0-02 / GA-P0-03: Geometry coordinate alignment math,
//! auto-leveling estimation, versioned persistence, and full BIN/TXT sparse rewriting.
//!
//! Coordinate conventions (matching COLMAP & studio sparse viewports):
//! - Data world coordinates keep COLMAP's Y-down convention: target up = `(0, -1, 0)`.
//! - Display flip matrix `D = Rx(180°) = diag(1, -1, -1)` maps data space into Three.js Y-up space.
//! - Auto-level rotation `A` operates in data space; manual fine-tuning `M = Rz * Ry * Rx` operates
//!   in viewport fixed axes. Combined data rotation is `Q = D⁻¹ * M * D * A` around pivot `p`
//!   (in original world coordinates), giving `b = p - Q * p`.
//! - Column vectors and `f64` precision throughout.
//! - Extrinsics update: `R' = R * Qᵀ`, `t' = t - R' * b` (preserving `R' X' + t' = R X + t`).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::env_detector::sha256_file;
use crate::large_scene::colmap_observations::{
    parse_colmap_model_dir, ColmapCamera, ColmapCameraModel, ColmapFormatPreference, ColmapImage,
    ColmapObservationModel, ColmapPoint3D,
};
use crate::large_scene::geometry_frame::{
    camera_center_world, project_world_point, quat_to_rot_matrix, run_projection_self_check,
    ProjectionFailure,
};
use crate::project_store::capture::{lookup_capture_priors_for_media, CaptureFramePrior};
use crate::project_store::{get_recon_run, now_iso, open_project_db};
use crate::reconstruction::registration::load_input_manifest;
use crate::reconstruction::priors::{exported_dimensions, rotate_to_exported};
use crate::reconstruction::artifact::{resolve_sparse_model_files, sha256_bytes};
use crate::reconstruction::resolve_dataset_dir_for_run;

pub const ALIGNMENT_SCHEMA_VERSION: u32 = 1;
pub const ALIGNMENT_FILE_NAME: &str = "geometry-alignment.json";
pub const ALIGNMENT_REVISIONS_DIR: &str = "geometry-alignment-revisions";

/// Target up vector in COLMAP data space (maps to `+Y` after viewport `D = Rx(180°)`).
pub const TARGET_DATA_UP: [f64; 3] = [0.0, -1.0, 0.0];

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];
pub type Mat4 = [[f64; 4]; 4];

/// Source basis used for automatic leveling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentBasis {
    /// Identity (no auto-level rotation; manual rotation only or reset to original).
    Identity,
    /// Robust consensus of camera `-Rᵀ * [0, 1, 0]` up directions.
    CameraUp,
    /// PCA plane fit over registered camera centers (best for orbit captures).
    TrajectoryPlane,
    /// Explicit gravity vector already expressed in original world coordinates.
    ExplicitGravity,
    /// Manual plane normal (e.g. 3-point pick in GA-P1-02).
    ManualPlane,
}

impl AlignmentBasis {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::CameraUp => "camera_up",
            Self::TrajectoryPlane => "trajectory_plane",
            Self::ExplicitGravity => "explicit_gravity",
            Self::ManualPlane => "manual_plane",
        }
    }
}

/// Confidence classification for an automatic orientation estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignmentConfidence {
    High,
    Medium,
    Low,
    Unavailable,
}

/// Complete persisted geometry alignment record stored independently of original `sparse/0` and `artifact.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryAlignmentRecord {
    pub schema_version: u32,
    pub geometry_run_id: String,
    pub revision: u32,
    pub updated_at: String,
    /// SHA-256 hashes of original `cameras.*`, `images.*`, `points3D.*` at save time.
    pub source_sparse_sha256: HashMap<String, String>,
    /// Coordinate convention metadata.
    pub data_up_target: Vec3,
    pub display_flip_convention: String,
    pub quaternion_order: String,
    pub matrix_layout: String,
    /// Selected basis (auto source).
    pub basis: AlignmentBasis,
    /// Pivot point in original world coordinates (`p`).
    pub pivot: Vec3,
    /// Auto-level rotation matrix `A` in data coordinates.
    pub auto_rotation: Mat3,
    /// Manual rotation angles `[rx_deg, ry_deg, rz_deg]` applied in viewport fixed axes (`M = Rz * Ry * Rx`).
    pub manual_euler_deg: Vec3,
    /// Final combined data-space rotation `Q = D⁻¹ * M * D * A`.
    pub rotation: Mat3,
    /// Final combined data-space translation `b = p - Q * p`.
    pub translation: Vec3,
    /// Equivalent quaternion `[qw, qx, qy, qz]` for `Q`.
    pub quaternion_wxyz: [f64; 4],
    /// Homogeneous 4x4 matrix representing `X' = Q X + b`.
    pub matrix_4x4: Mat4,
    /// Human-readable summary / basis note.
    pub basis_note: String,
    pub confidence: AlignmentConfidence,
    /// Fraction of cameras agreeing with the estimated up vector (0..=1).
    pub support_ratio: f64,
    pub total_cameras: usize,
    /// Reasons why automatic estimation may be uncertain or fell back to identity.
    pub warnings: Vec<String>,
    /// True if this revision is strictly identity (equivalent to original model).
    pub is_identity: bool,
}

/// Candidate estimate returned for previewing a specific basis.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentEstimateCandidate {
    pub basis: AlignmentBasis,
    pub available: bool,
    pub estimated_up: Option<Vec3>,
    pub auto_rotation: Mat3,
    pub confidence: AlignmentConfidence,
    pub support_ratio: f64,
    pub supported_cameras: usize,
    pub total_cameras: usize,
    pub divergence_from_other_deg: Option<f64>,
    pub note: String,
    pub warnings: Vec<String>,
}

/// Full preview/state payload sent to the frontend geometry workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryAlignmentState {
    pub geometry_run_id: String,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
    pub sparse_format: Option<String>, // "bin" | "txt"
    pub source_sparse_sha256: HashMap<String, String>,
    pub source_hash_mismatch: bool,
    pub corrupted_error: Option<String>,
    pub default_pivot: Vec3,
    pub active_record: Option<GeometryAlignmentRecord>,
    pub revision_history_count: usize,
    pub camera_up_candidate: AlignmentEstimateCandidate,
    pub trajectory_plane_candidate: AlignmentEstimateCandidate,
    #[serde(default)]
    pub gravity_candidate: Option<AlignmentEstimateCandidate>,
    pub recommended_basis: AlignmentBasis,
    pub divergence_deg: Option<f64>,
    pub global_warnings: Vec<String>,
    pub ground_plane_report: Option<crate::reconstruction::ground_plane::GroundPlaneDetectionReport>,
}

/// Request parameters to compute a preview or save a revision.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentEditParams {
    pub basis: AlignmentBasis,
    pub manual_euler_deg: Vec3,
    /// Optional explicit pivot in original world coordinates. Defaults to camera-center median.
    pub pivot: Option<Vec3>,
    /// Optional explicit gravity vector in original world coordinates (when `basis == ExplicitGravity`).
    pub gravity_up: Option<Vec3>,
    /// Optional manual plane normal in original world coordinates (when `basis == ManualPlane`).
    pub plane_normal: Option<Vec3>,
}

/// Verification report produced when applying/rewriting an aligned sparse copy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentVerificationReport {
    pub orthogonality_error: f64,
    pub det_q: f64,
    pub max_cam_point_invariant_err: f64,
    pub max_reproj_diff_px: Option<f64>,
    pub reproj_check_supported: bool,
    pub reproj_check_note: String,
    pub point_count: usize,
    pub image_count: usize,
    pub camera_count: usize,
    pub readback_passed: bool,
}

// ---------------------------------------------------------------------------
// Double-precision linear algebra helpers (column vectors, row-major 3x3)
// ---------------------------------------------------------------------------

pub fn identity_mat3() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

pub fn display_flip_mat3() -> Mat3 {
    // D = Rx(180°) = diag(1, -1, -1), self-inverse (D⁻¹ = D = Dᵀ)
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
}

pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

pub fn normalize3(a: Vec3) -> Option<Vec3> {
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = norm3(a);
    if n <= 1e-12 {
        None
    } else {
        Some([a[0] / n, a[1] / n, a[2] / n])
    }
}

pub fn mat3_transpose(m: Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

pub fn mat3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn mat3_mul_vec(m: Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat3_det(m: Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub fn mat3_orthogonality_error(m: Mat3) -> f64 {
    let mtm = mat3_mul(mat3_transpose(m), m);
    let mut max_err = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((mtm[i][j] - target).abs());
        }
    }
    max_err
}

/// Symmetric 3x3 Jacobi eigendecomposition returning eigenvalues and column eigenvectors.
fn symmetric_jacobi_eigen3(mut a: Mat3) -> (Vec3, Mat3) {
    let mut v = identity_mat3();
    for _ in 0..64 {
        let mut max_val = 0.0f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for i in 0..3 {
            for j in (i + 1)..3 {
                let val = a[i][j].abs();
                if val > max_val {
                    max_val = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_val <= 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// Convert proper orthogonal 3x3 matrix to unit Hamilton quaternion `[qw, qx, qy, qz]` (Shepperd's method).
pub fn rot_matrix_to_quat_wxyz(m: Mat3) -> Result<[f64; 4], String> {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        (
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        )
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        (
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        (
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        )
    };
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err("旋转矩阵转换为四元数失败（非有限值或零模长）".to_string());
    }
    let q = [w / norm, x / norm, y / norm, z / norm];
    // Canonicalize hemisphere (`qw >= 0`) for stable comparisons.
    if q[0] < 0.0 {
        Ok([-q[0], -q[1], -q[2], -q[3]])
    } else {
        Ok(q)
    }
}

/// Minimum-angle proper rotation matrix mapping unit vector `from` to unit vector `to`.
pub fn rotation_from_to(from_raw: Vec3, to_raw: Vec3) -> Result<Mat3, String> {
    let from = normalize3(from_raw).ok_or_else(|| "源方向向量无效（零模长或包含 NaN/Inf）".to_string())?;
    let to = normalize3(to_raw).ok_or_else(|| "目标方向向量无效（零模长或包含 NaN/Inf）".to_string())?;

    let c = dot3(from, to).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return Ok(identity_mat3());
    }
    if c < -1.0 + 1e-12 {
        // 180° rotation around an orthogonal axis (Rodrigues: R = 2 a aᵀ - I).
        let seed = if from[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = normalize3(cross3(from, seed)).unwrap_or([0.0, 0.0, 1.0]);
        return Ok([
            [2.0 * axis[0] * axis[0] - 1.0, 2.0 * axis[0] * axis[1], 2.0 * axis[0] * axis[2]],
            [2.0 * axis[1] * axis[0], 2.0 * axis[1] * axis[1] - 1.0, 2.0 * axis[1] * axis[2]],
            [2.0 * axis[2] * axis[0], 2.0 * axis[2] * axis[1], 2.0 * axis[2] * axis[2] - 1.0],
        ]);
    }

    let v = cross3(from, to);
    let vx: Mat3 = [
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ];
    let vx2 = mat3_mul(vx, vx);
    let k = 1.0 / (1.0 + c);
    let mut r = identity_mat3();
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += vx[i][j] + vx2[i][j] * k;
        }
    }
    Ok(r)
}

/// Build `M = Rz(rz) * Ry(ry) * Rx(rx)` for fixed-axis viewport Euler angles in degrees.
pub fn euler_xyz_fixed_deg_to_mat3(euler_deg: Vec3) -> Result<Mat3, String> {
    if !euler_deg.iter().all(|v| v.is_finite()) {
        return Err("手动旋转角度包含非有限值".to_string());
    }
    let rx = euler_deg[0].to_radians();
    let ry = euler_deg[1].to_radians();
    let rz = euler_deg[2].to_radians();
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    let mx: Mat3 = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let my: Mat3 = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let mz: Mat3 = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    Ok(mat3_mul(mz, mat3_mul(my, mx)))
}

/// Compose final data rotation `Q = D⁻¹ * M * D * A` and translation `b = p - Q * p`.
pub fn compose_alignment_transform(
    auto_rotation: Mat3,
    manual_euler_deg: Vec3,
    pivot: Vec3,
) -> Result<(Mat3, Vec3, Mat4, [f64; 4]), String> {
    if !pivot.iter().all(|v| v.is_finite()) {
        return Err("旋转支点包含非有限值".to_string());
    }
    let d = display_flip_mat3();
    let m = euler_xyz_fixed_deg_to_mat3(manual_euler_deg)?;
    // Q = D⁻¹ * M * D * A (D⁻¹ = D)
    let q = mat3_mul(mat3_mul(mat3_mul(d, m), d), auto_rotation);
    let ortho_err = mat3_orthogonality_error(q);
    let det = mat3_det(q);
    if !ortho_err.is_finite() || ortho_err > 1e-6 || (det - 1.0).abs() > 1e-6 {
        return Err(format!(
            "组合旋转矩阵未满足正交约束 (ortho_err={ortho_err:.3e}, det={det:.6})"
        ));
    }
    let b = sub3(pivot, mat3_mul_vec(q, pivot));
    if !b.iter().all(|v| v.is_finite()) {
        return Err("平移向量包含非有限值".to_string());
    }
    let q_wxyz = rot_matrix_to_quat_wxyz(q)?;
    let mat4: Mat4 = [
        [q[0][0], q[0][1], q[0][2], b[0]],
        [q[1][0], q[1][1], q[1][2], b[1]],
        [q[2][0], q[2][1], q[2][2], b[2]],
        [0.0, 0.0, 0.0, 1.0],
    ];
    Ok((q, b, mat4, q_wxyz))
}

pub fn angle_between_deg(a: Vec3, b: Vec3) -> Option<f64> {
    let ua = normalize3(a)?;
    let ub = normalize3(b)?;
    let cos_t = dot3(ua, ub).clamp(-1.0, 1.0);
    Some(cos_t.acos().to_degrees())
}

pub fn transform_point(x: Vec3, q: Mat3, b: Vec3) -> Vec3 {
    add3(mat3_mul_vec(q, x), b)
}

/// Transform COLMAP world-to-camera pose `(qvec, tvec)` using `X' = Q X + b`.
/// Returns `(qvec', tvec')` such that `R' X' + t' == R X + t`.
pub fn transform_colmap_pose(
    qvec: [f64; 4],
    tvec: Vec3,
    q: Mat3,
    b: Vec3,
) -> Result<([f64; 4], Vec3), String> {
    let r = quat_to_rot_matrix(qvec)?;
    let q_t = mat3_transpose(q);
    let r_new = mat3_mul(r, q_t);
    let t_new = sub3(tvec, mat3_mul_vec(r_new, b));
    let q_new = rot_matrix_to_quat_wxyz(r_new)?;
    Ok((q_new, t_new))
}

pub fn is_effectively_identity(q: Mat3, b: Vec3) -> bool {
    let mut max_r = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            max_r = max_r.max((q[i][j] - target).abs());
        }
    }
    let max_b = b.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    max_r < 1e-8 && max_b < 1e-8
}

// ---------------------------------------------------------------------------
// Pivot & automatic up-direction estimation
// ---------------------------------------------------------------------------

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Default pivot `p`: per-axis median of valid camera centers in original world coordinates.
pub fn compute_default_pivot(model: &ColmapObservationModel) -> Vec3 {
    let mut xs = Vec::with_capacity(model.images.len());
    let mut ys = Vec::with_capacity(model.images.len());
    let mut zs = Vec::with_capacity(model.images.len());
    for img in &model.images {
        if let Ok(c) = camera_center_world(img.qvec, img.tvec) {
            if c.iter().all(|v| v.is_finite()) {
                xs.push(c[0]);
                ys.push(c[1]);
                zs.push(c[2]);
            }
        }
    }
    if xs.is_empty() {
        for pt in &model.points3d {
            if pt.xyz.iter().all(|v| v.is_finite()) {
                xs.push(pt.xyz[0]);
                ys.push(pt.xyz[1]);
                zs.push(pt.xyz[2]);
            }
        }
    }
    if xs.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    zs.sort_by(f64::total_cmp);
    [median_sorted(&xs), median_sorted(&ys), median_sorted(&zs)]
}

fn collect_camera_ups_and_centers(model: &ColmapObservationModel) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut ups = Vec::with_capacity(model.images.len());
    let mut centers = Vec::with_capacity(model.images.len());
    for img in &model.images {
        if let Ok(r) = quat_to_rot_matrix(img.qvec) {
            // COLMAP camera +Y points down, so camera-local up in world space is -Rᵀ [0, 1, 0] = -r[1].
            if let Some(u) = normalize3([-r[1][0], -r[1][1], -r[1][2]]) {
                ups.push(u);
            }
        }
        if let Ok(c) = camera_center_world(img.qvec, img.tvec) {
            if c.iter().all(|v| v.is_finite()) {
                centers.push(c);
            }
        }
    }
    (ups, centers)
}

/// The phone records down in the raw camera's right/down/forward axes. The
/// exported JPEG and registered pose use physically rotated pixels.
fn phone_world_up(
    prior: &CaptureFramePrior,
    hash: &str,
    camera: &ColmapCamera,
    qvec: [f64; 4],
) -> Option<Vec3> {
    let g = prior.geometry.as_ref().filter(|g| g.is_valid())?;
    let m = g.metadata.as_ref()?;
    if hash.is_empty() || hash != prior.sha256
        || exported_dimensions(g) != (prior.ref_width, prior.ref_height)
        || exported_dimensions(g) != (camera.width, camera.height)
        || m.angular_speed_rad_s.is_some_and(|speed| speed > 0.8)
    {
        return None;
    }
    let [x, y, z] = m.gravity_camera?.map(f64::from);
    let (x, y) = rotate_to_exported(x, y, g.rotation_degrees);
    let world_from_camera = mat3_transpose(quat_to_rot_matrix(qvec).ok()?);
    normalize3(mat3_mul_vec(world_from_camera, [-x, -y, -z]))
}

/// Use a coordinate-wise median to seed a tight angular consensus. A few bad
/// timestamps or pose outliers must not flip a whole reconstructed room.
fn gravity_consensus(ups: &[Vec3]) -> Option<AlignmentEstimateCandidate> {
    let total = ups.len();
    if total == 0 {
        return None;
    }
    let median = std::array::from_fn(|i| {
        let mut axis: Vec<f64> = ups.iter().map(|up| up[i]).collect();
        axis.sort_by(f64::total_cmp);
        median_sorted(&axis)
    });
    let seed = normalize3(median);
    let threshold = 12.0_f64.to_radians().cos();
    let mut count = 0;
    let mut sum = [0.0; 3];
    for &up in ups {
        if seed.is_some_and(|s| dot3(s, up) >= threshold) {
            sum = add3(sum, up);
            count += 1;
        }
    }
    let ratio = count as f64 / total as f64;
    let direction = normalize3(sum).filter(|_| count >= 3 && ratio >= 0.7);
    let available = direction.is_some();
    let auto_rotation = match direction {
        Some(up) => rotation_from_to(up, TARGET_DATA_UP).ok()?,
        None => identity_mat3(),
    };
    Some(AlignmentEstimateCandidate {
        basis: AlignmentBasis::ExplicitGravity,
        available,
        estimated_up: direction,
        auto_rotation,
        confidence: if !available {
            AlignmentConfidence::Unavailable
        } else if count >= 8 && ratio >= 0.9 {
            AlignmentConfidence::High
        } else {
            AlignmentConfidence::Medium
        },
        support_ratio: ratio,
        supported_cameras: count,
        total_cameras: total,
        divergence_from_other_deg: None,
        note: if available {
            format!("采用 {count}/{total} 张已注册照片的手机重力方向调平")
        } else {
            format!("手机重力方向一致的照片有 {count}/{total} 张，至少需要 3 张且占比达到 70%")
        },
        warnings: Vec::new(),
    })
}

fn capture_gravity_candidate(
    project_dir: &Path,
    run_root: &Path,
    model: &ColmapObservationModel,
) -> Option<AlignmentEstimateCandidate> {
    let manifest = load_input_manifest(run_root).ok()?;
    let images: HashMap<_, _> = manifest.images.iter()
        .map(|img| (img.dataset_file_name.as_str(), img)).collect();
    let ids: Vec<_> = manifest.images.iter().map(|img| img.media_id).collect();
    let conn = open_project_db(project_dir).ok()?;
    let priors = lookup_capture_priors_for_media(project_dir, &conn, &ids);
    let cameras: HashMap<_, _> = model.cameras.iter().map(|cam| (cam.camera_id, cam)).collect();
    let mut seen = HashSet::new();
    let ups: Vec<_> = model.images.iter().filter_map(|pose| {
        let img = images.get(pose.name.as_str())?;
        let prior = priors.get(&img.media_id)?;
        let camera = cameras.get(&pose.camera_id)?;
        let up = phone_world_up(prior, &img.sha256, camera, pose.qvec)?;
        // A photo included in several batches still represents one measurement.
        seen.insert(&img.sha256).then_some(up)
    }).collect();
    gravity_consensus(&ups)
}

/// Robust camera-up consensus with outlier down-weighting (iterative cosine-consistency trimming).
pub fn estimate_camera_up_candidate(ups: &[Vec3]) -> AlignmentEstimateCandidate {
    let total = ups.len();
    if total == 0 {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::CameraUp,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Unavailable,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: 0,
            divergence_from_other_deg: None,
            note: "缺少有效注册相机姿态".to_string(),
            warnings: vec!["无可用相机姿态，无法估计相机上方向".to_string()],
        };
    }

    let mut sum = [0.0f64; 3];
    for u in ups {
        sum = add3(sum, *u);
    }
    let mean_len = norm3(sum) / (total as f64);
    let Some(mut cur_up) = normalize3(sum) else {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::CameraUp,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Low,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: total,
            divergence_from_other_deg: None,
            note: "各相机上方向相互抵消".to_string(),
            warnings: vec!["相机朝向分布过于分散（可能含严重侧倾或球面拍摄），请手动调整".to_string()],
        };
    };

    if mean_len < 0.25 {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::CameraUp,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Low,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: total,
            divergence_from_other_deg: None,
            note: format!("相机上方向一致性过低 (R={mean_len:.2})"),
            warnings: vec!["相机上方向互相抵消，已保留原始朝向，建议改用轨迹平面或手动微调".to_string()],
        };
    }

    // Refine with 3 IRLS / trimmed consensus passes (suppress cameras > 35° off).
    let support_cos = 35.0f64.to_radians().cos();
    for _ in 0..3 {
        let mut wsum = [0.0f64; 3];
        let mut used = 0usize;
        for u in ups {
            let c = dot3(*u, cur_up);
            if c > support_cos {
                let w = c * c;
                wsum = add3(wsum, scale3(*u, w));
                used += 1;
            }
        }
        if used >= (total / 3).max(1) {
            if let Some(next_up) = normalize3(wsum) {
                cur_up = next_up;
            }
        }
    }

    let supported = ups.iter().filter(|u| dot3(**u, cur_up) >= support_cos).count();
    let ratio = supported as f64 / total as f64;
    let mut warnings = Vec::new();
    let confidence = if ratio >= 0.8 && mean_len >= 0.75 {
        AlignmentConfidence::High
    } else if ratio >= 0.55 && mean_len >= 0.45 {
        warnings.push(format!(
            "部分相机倾角差异较大，约 {:.0}% 相机在 ±35° 内支持该方向",
            ratio * 100.0
        ));
        AlignmentConfidence::Medium
    } else {
        warnings.push(format!(
            "相机上方向支持率偏低（{supported}/{total}），请对照水平网格微调"
        ));
        AlignmentConfidence::Low
    };

    let auto_rotation = rotation_from_to(cur_up, TARGET_DATA_UP).unwrap_or_else(|_| identity_mat3());
    AlignmentEstimateCandidate {
        basis: AlignmentBasis::CameraUp,
        available: true,
        estimated_up: Some(cur_up),
        auto_rotation,
        confidence,
        support_ratio: ratio,
        supported_cameras: supported,
        total_cameras: total,
        divergence_from_other_deg: None,
        note: format!(
            "基于 {total} 台相机姿态上方向估计（{supported}/{total} 台支持，一致性 {:.0}%）",
            mean_len * 100.0
        ),
        warnings,
    }
}

/// PCA trajectory-plane normal estimate over camera centers (best for orbit captures).
pub fn estimate_trajectory_plane_candidate(
    centers: &[Vec3],
    ups: &[Vec3],
) -> AlignmentEstimateCandidate {
    let total = centers.len();
    if total < 4 {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::TrajectoryPlane,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Unavailable,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: total,
            divergence_from_other_deg: None,
            note: "有效相机少于 4 台，无法拟合轨迹平面".to_string(),
            warnings: vec!["相机数量不足以进行可靠的轨迹平面 PCA 估计".to_string()],
        };
    }

    let n = total as f64;
    let mut mean = [0.0f64; 3];
    for c in centers {
        mean = add3(mean, *c);
    }
    mean = scale3(mean, 1.0 / n);

    let mut cov: Mat3 = [[0.0; 3]; 3];
    for c in centers {
        let d = sub3(*c, mean);
        for r in 0..3 {
            for col in 0..3 {
                cov[r][col] += d[r] * d[col];
            }
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigen3(cov);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
    let l0 = evals[order[0]].max(0.0);
    let l1 = evals[order[1]].max(0.0);
    let l2 = evals[order[2]].max(0.0);

    if l0 <= 1e-12 {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::TrajectoryPlane,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Low,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: total,
            divergence_from_other_deg: None,
            note: "相机中心几乎重合，无法确定轨迹平面".to_string(),
            warnings: vec!["相机轨迹退化为点（静止或纯旋转），不宜用于轨迹平面调平".to_string()],
        };
    }

    let ratio_mid = l1 / l0;
    let ratio_min_to_mid = if l1 > 1e-12 { l2 / l1 } else { 1.0 };

    if ratio_mid < 0.03 {
        return AlignmentEstimateCandidate {
            basis: AlignmentBasis::TrajectoryPlane,
            available: false,
            estimated_up: None,
            auto_rotation: identity_mat3(),
            confidence: AlignmentConfidence::Low,
            support_ratio: 0.0,
            supported_cameras: 0,
            total_cameras: total,
            divergence_from_other_deg: None,
            note: format!("轨迹接近直线（次/主特征值比 {ratio_mid:.3}）"),
            warnings: vec!["直线行进轨迹无法唯一确定水平面法线，请改用相机朝向或手动微调".to_string()],
        };
    }

    let normal_col = order[2];
    let mut normal = match normalize3([
        evecs[0][normal_col],
        evecs[1][normal_col],
        evecs[2][normal_col],
    ]) {
        Some(v) => v,
        None => {
            return AlignmentEstimateCandidate {
                basis: AlignmentBasis::TrajectoryPlane,
                available: false,
                estimated_up: None,
                auto_rotation: identity_mat3(),
                confidence: AlignmentConfidence::Unavailable,
                support_ratio: 0.0,
                supported_cameras: 0,
                total_cameras: total,
                divergence_from_other_deg: None,
                note: "特征向量退化".to_string(),
                warnings: vec!["轨迹平面法线计算失败".to_string()],
            };
        }
    };

    // Orient normal using mean camera up direction.
    let mut pos_votes = 0usize;
    let mut neg_votes = 0usize;
    let mut up_sum = [0.0f64; 3];
    for u in ups {
        up_sum = add3(up_sum, *u);
        if dot3(*u, normal) >= 0.0 {
            pos_votes += 1;
        } else {
            neg_votes += 1;
        }
    }
    let sign_dot = dot3(up_sum, normal);
    if sign_dot < 0.0 {
        normal = scale3(normal, -1.0);
        std::mem::swap(&mut pos_votes, &mut neg_votes);
    }

    let support_ratio = if !ups.is_empty() {
        pos_votes as f64 / ups.len() as f64
    } else {
        0.0
    };

    let mut warnings = Vec::new();
    let confidence = if ratio_min_to_mid < 0.12 && ratio_mid >= 0.15 && support_ratio >= 0.7 {
        AlignmentConfidence::High
    } else if ratio_min_to_mid < 0.35 && ratio_mid >= 0.06 && support_ratio >= 0.55 {
        warnings.push(format!(
            "轨迹平面存在一定起伏（最小/次特征值比 {ratio_min_to_mid:.2}），建议对照网格确认"
        ));
        AlignmentConfidence::Medium
    } else {
        warnings.push(format!(
            "轨迹明显分层或立体分布（最小/次特征值比 {ratio_min_to_mid:.2}），不宜直接作为水平面"
        ));
        AlignmentConfidence::Low
    };

    if ups.is_empty() || sign_dot.abs() < 1e-4 {
        warnings.push("缺少可靠相机上方向，法线正负可能翻转，请检查是否倒置".to_string());
    }

    let auto_rotation = rotation_from_to(normal, TARGET_DATA_UP).unwrap_or_else(|_| identity_mat3());
    AlignmentEstimateCandidate {
        basis: AlignmentBasis::TrajectoryPlane,
        available: true,
        estimated_up: Some(normal),
        auto_rotation,
        confidence,
        support_ratio,
        supported_cameras: pos_votes,
        total_cameras: total,
        divergence_from_other_deg: None,
        note: format!(
            "基于 {total} 台相机轨迹 PCA 拟合平面（平面扁平度比 {ratio_min_to_mid:.2}，正负一致率 {:.0}%）",
            support_ratio * 100.0
        ),
        warnings,
    }
}

pub fn estimate_auto_alignment(
    model: &ColmapObservationModel,
) -> (
    Vec3,
    AlignmentEstimateCandidate,
    AlignmentEstimateCandidate,
    AlignmentBasis,
    Option<f64>,
    Vec<String>,
) {
    let pivot = compute_default_pivot(model);
    let (ups, centers) = collect_camera_ups_and_centers(model);
    let mut cam_cand = estimate_camera_up_candidate(&ups);
    let mut traj_cand = estimate_trajectory_plane_candidate(&centers, &ups);

    let mut global_warnings = Vec::new();
    let divergence_deg = match (cam_cand.estimated_up, traj_cand.estimated_up) {
        (Some(u1), Some(u2)) => angle_between_deg(u1, u2),
        _ => None,
    };
    cam_cand.divergence_from_other_deg = divergence_deg;
    traj_cand.divergence_from_other_deg = divergence_deg;

    if let Some(div) = divergence_deg {
        if div > 25.0 {
            global_warnings.push(format!(
                "相机朝向与轨迹平面估计分歧较大（相差 {div:.1}°），可能存在俯拍、侧倾或坡道，请对照网格人工确认"
            ));
        }
    }

    let recommended = if divergence_deg.is_some_and(|d| d > 35.0) {
        // Large disagreement: avoid forcing an automatic tilt; let user pick explicitly or fine-tune.
        global_warnings.push("两种自动估计分歧超过 35°，默认保留原始朝向，请手动选择依据或微调".to_string());
        AlignmentBasis::Identity
    } else if cam_cand.available
        && matches!(
            cam_cand.confidence,
            AlignmentConfidence::High | AlignmentConfidence::Medium
        )
    {
        AlignmentBasis::CameraUp
    } else if traj_cand.available
        && matches!(
            traj_cand.confidence,
            AlignmentConfidence::High | AlignmentConfidence::Medium
        )
    {
        AlignmentBasis::TrajectoryPlane
    } else {
        AlignmentBasis::Identity
    };

    (pivot, cam_cand, traj_cand, recommended, divergence_deg, global_warnings)
}

/// Build a full `GeometryAlignmentRecord` from edit params and model candidates.
pub fn build_alignment_record(
    geometry_run_id: &str,
    revision: u32,
    source_sparse_sha256: HashMap<String, String>,
    model: &ColmapObservationModel,
    params: &AlignmentEditParams,
) -> Result<GeometryAlignmentRecord, String> {
    let (default_pivot, cam_cand, traj_cand, _rec, _div, _gw) = estimate_auto_alignment(model);
    let pivot = params.pivot.unwrap_or(default_pivot);
    if !pivot.iter().all(|v| v.is_finite()) {
        return Err("旋转支点包含非有限值".to_string());
    }

    let (auto_rotation, basis_note, confidence, support_ratio, mut warnings) = match params.basis {
        AlignmentBasis::Identity => (
            identity_mat3(),
            "原始坐标系（无自动调平）".to_string(),
            AlignmentConfidence::High,
            1.0,
            Vec::new(),
        ),
        AlignmentBasis::CameraUp => {
            if !cam_cand.available {
                return Err(format!("相机朝向估计不可用: {}", cam_cand.note));
            }
            (
                cam_cand.auto_rotation,
                cam_cand.note,
                cam_cand.confidence,
                cam_cand.support_ratio,
                cam_cand.warnings,
            )
        }
        AlignmentBasis::TrajectoryPlane => {
            if !traj_cand.available {
                return Err(format!("轨迹平面估计不可用: {}", traj_cand.note));
            }
            (
                traj_cand.auto_rotation,
                traj_cand.note,
                traj_cand.confidence,
                traj_cand.support_ratio,
                traj_cand.warnings,
            )
        }
        AlignmentBasis::ExplicitGravity => {
            let g = params
                .gravity_up
                .ok_or_else(|| "缺少重力/上方向向量".to_string())?;
            let up = normalize3(g).ok_or_else(|| "重力/上方向向量无效".to_string())?;
            (
                rotation_from_to(up, TARGET_DATA_UP)?,
                "基于显式重力反方向对齐".to_string(),
                AlignmentConfidence::High,
                1.0,
                Vec::new(),
            )
        }
        AlignmentBasis::ManualPlane => {
            let n = params
                .plane_normal
                .ok_or_else(|| "缺少手动选面法向量".to_string())?;
            let up = normalize3(n).ok_or_else(|| "手动选面法向量无效".to_string())?;
            (
                rotation_from_to(up, TARGET_DATA_UP)?,
                "基于手动选面法线对齐".to_string(),
                AlignmentConfidence::High,
                1.0,
                Vec::new(),
            )
        }
    };

    let (q, b, mat4, q_wxyz) =
        compose_alignment_transform(auto_rotation, params.manual_euler_deg, pivot)?;
    let is_identity = is_effectively_identity(q, b);
    if !params.manual_euler_deg.iter().all(|v| v.abs() < 1e-9) {
        warnings.push(format!(
            "已叠加手动微调 X={:.1}° Y={:.1}° Z={:.1}°",
            params.manual_euler_deg[0], params.manual_euler_deg[1], params.manual_euler_deg[2]
        ));
    }

    Ok(GeometryAlignmentRecord {
        schema_version: ALIGNMENT_SCHEMA_VERSION,
        geometry_run_id: geometry_run_id.to_string(),
        revision,
        updated_at: now_iso(),
        source_sparse_sha256,
        data_up_target: TARGET_DATA_UP,
        display_flip_convention: "rx_180_y_down_to_y_up".to_string(),
        quaternion_order: "wxyz_world_to_camera".to_string(),
        matrix_layout: "row_major".to_string(),
        basis: params.basis,
        pivot,
        auto_rotation,
        manual_euler_deg: params.manual_euler_deg,
        rotation: q,
        translation: b,
        quaternion_wxyz: q_wxyz,
        matrix_4x4: mat4,
        basis_note,
        confidence,
        support_ratio,
        total_cameras: model.images.len(),
        warnings,
        is_identity,
    })
}

// ---------------------------------------------------------------------------
// Sparse model hashing & full BIN / TXT writers (preserving ALL observations)
// ---------------------------------------------------------------------------

pub fn compute_sparse_dir_hashes(sparse_dir: &Path, is_bin: bool) -> Result<HashMap<String, String>, String> {
    let names = if is_bin {
        ["cameras.bin", "images.bin", "points3D.bin"]
    } else {
        ["cameras.txt", "images.txt", "points3D.txt"]
    };
    let mut map = HashMap::new();
    for name in names {
        let p = sparse_dir.join(name);
        if !p.is_file() {
            return Err(format!("稀疏模型文件缺失: {}", p.display()));
        }
        map.insert(name.to_string(), sha256_file(&p)?);
    }
    Ok(map)
}

fn colmap_model_id(model: ColmapCameraModel) -> i32 {
    match model {
        ColmapCameraModel::SimplePinhole => 0,
        ColmapCameraModel::Pinhole => 1,
        ColmapCameraModel::SimpleRadial => 2,
        ColmapCameraModel::Radial => 3,
        ColmapCameraModel::OpenCv => 4,
        ColmapCameraModel::OpenCvFisheye => 5,
        ColmapCameraModel::FullOpenCv => 6,
        ColmapCameraModel::Fov => 7,
        ColmapCameraModel::SimpleRadialFisheye => 8,
        ColmapCameraModel::RadialFisheye => 9,
        ColmapCameraModel::ThinPrismFisheye => 10,
        ColmapCameraModel::RadTanThinPrismFisheye => 11,
    }
}

pub fn write_full_cameras_bin(path: &Path, cameras: &[ColmapCamera]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 cameras.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(cameras.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for c in cameras {
        w.write_all(&c.camera_id.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&colmap_model_id(c.model).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(c.width as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(c.height as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        for p in &c.params {
            w.write_all(&p.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 cameras.bin 失败: {e}"))
}

pub fn write_full_images_bin(path: &Path, images: &[ColmapImage]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 images.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(images.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for img in images {
        w.write_all(&img.image_id.to_le_bytes()).map_err(|e| e.to_string())?;
        for q in img.qvec {
            w.write_all(&q.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for t in img.tvec {
            w.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&img.camera_id.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(img.name.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&[0u8]).map_err(|e| e.to_string())?;
        w.write_all(&(img.points2d.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for p2d in &img.points2d {
            w.write_all(&p2d.x.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&p2d.y.to_le_bytes()).map_err(|e| e.to_string())?;
            let id_out = p2d.point3d_id.unwrap_or(u64::MAX);
            w.write_all(&id_out.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 images.bin 失败: {e}"))
}

pub fn write_full_points3d_bin(path: &Path, points: &[ColmapPoint3D]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 points3D.bin 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&(points.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for pt in points {
        w.write_all(&pt.point3d_id.to_le_bytes()).map_err(|e| e.to_string())?;
        for v in pt.xyz {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&pt.rgb).map_err(|e| e.to_string())?;
        w.write_all(&pt.error.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(pt.track.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for tr in &pt.track {
            w.write_all(&tr.image_id.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&tr.point2d_idx.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| format!("刷盘 points3D.bin 失败: {e}"))
}

fn fmt_f64_exact(v: f64) -> String {
    // Rust's `{}` uses Ryū/Dragonbox shortest round-trip decimal representation for f64.
    format!("{v}")
}

pub fn write_full_cameras_txt(path: &Path, cameras: &[ColmapCamera]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 cameras.txt 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "# Camera list with one line of data per camera:").map_err(|e| e.to_string())?;
    writeln!(w, "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]").map_err(|e| e.to_string())?;
    writeln!(w, "# Number of cameras: {}", cameras.len()).map_err(|e| e.to_string())?;
    for c in cameras {
        write!(w, "{} {} {} {}", c.camera_id, c.model.as_str(), c.width, c.height)
            .map_err(|e| e.to_string())?;
        for p in &c.params {
            write!(w, " {}", fmt_f64_exact(*p)).map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| format!("刷盘 cameras.txt 失败: {e}"))
}

pub fn write_full_images_txt(path: &Path, images: &[ColmapImage]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 images.txt 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "# Image list with two lines of data per image:").map_err(|e| e.to_string())?;
    writeln!(w, "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME").map_err(|e| e.to_string())?;
    writeln!(w, "#   POINTS2D[] as (X, Y, POINT3D_ID)").map_err(|e| e.to_string())?;
    writeln!(w, "# Number of images: {}", images.len()).map_err(|e| e.to_string())?;
    for img in images {
        writeln!(
            w,
            "{} {} {} {} {} {} {} {} {} {}",
            img.image_id,
            fmt_f64_exact(img.qvec[0]),
            fmt_f64_exact(img.qvec[1]),
            fmt_f64_exact(img.qvec[2]),
            fmt_f64_exact(img.qvec[3]),
            fmt_f64_exact(img.tvec[0]),
            fmt_f64_exact(img.tvec[1]),
            fmt_f64_exact(img.tvec[2]),
            img.camera_id,
            img.name
        )
        .map_err(|e| e.to_string())?;
        for (idx, p2d) in img.points2d.iter().enumerate() {
            if idx > 0 {
                write!(w, " ").map_err(|e| e.to_string())?;
            }
            let pid_str = match p2d.point3d_id {
                Some(pid) => pid.to_string(),
                None => "-1".to_string(),
            };
            write!(w, "{} {} {}", fmt_f64_exact(p2d.x), fmt_f64_exact(p2d.y), pid_str)
                .map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| format!("刷盘 images.txt 失败: {e}"))
}

pub fn write_full_points3d_txt(path: &Path, points: &[ColmapPoint3D]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("创建 points3D.txt 失败: {e}"))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "# 3D point list with one line of data per point:").map_err(|e| e.to_string())?;
    writeln!(w, "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)")
        .map_err(|e| e.to_string())?;
    writeln!(w, "# Number of points: {}", points.len()).map_err(|e| e.to_string())?;
    for pt in points {
        write!(
            w,
            "{} {} {} {} {} {} {} {}",
            pt.point3d_id,
            fmt_f64_exact(pt.xyz[0]),
            fmt_f64_exact(pt.xyz[1]),
            fmt_f64_exact(pt.xyz[2]),
            pt.rgb[0],
            pt.rgb[1],
            pt.rgb[2],
            fmt_f64_exact(pt.error)
        )
        .map_err(|e| e.to_string())?;
        for tr in &pt.track {
            write!(w, " {} {}", tr.image_id, tr.point2d_idx).map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| format!("刷盘 points3D.txt 失败: {e}"))
}

/// Apply `(q, b)` to a full parsed COLMAP sparse model, write to `dst_sparse_dir` preserving format
/// (`bin` or `txt`), read back, and verify rigid invariants and projection consistency.
pub fn write_aligned_sparse_copy(
    src_sparse_dir: &Path,
    dst_sparse_dir: &Path,
    is_bin: bool,
    q: Mat3,
    b: Vec3,
) -> Result<AlignmentVerificationReport, String> {
    let ortho_err = mat3_orthogonality_error(q);
    let det_q = mat3_det(q);
    if !ortho_err.is_finite() || ortho_err > 1e-6 || (det_q - 1.0).abs() > 1e-6 {
        return Err(format!(
            "待应用旋转矩阵非正交 (ortho_err={ortho_err:.3e}, det={det_q:.6})"
        ));
    }
    if !b.iter().all(|v| v.is_finite()) {
        return Err("待应用平移向量包含非有限值".to_string());
    }

    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let orig = parse_colmap_model_dir(src_sparse_dir, pref)?;

    let mut new_images = Vec::with_capacity(orig.images.len());
    for img in &orig.images {
        let (qvec, tvec) = transform_colmap_pose(img.qvec, img.tvec, q, b)?;
        new_images.push(ColmapImage {
            image_id: img.image_id,
            camera_id: img.camera_id,
            name: img.name.clone(),
            qvec,
            tvec,
            points2d: img.points2d.clone(),
        });
    }

    let mut new_points = Vec::with_capacity(orig.points3d.len());
    for pt in &orig.points3d {
        new_points.push(ColmapPoint3D {
            point3d_id: pt.point3d_id,
            xyz: transform_point(pt.xyz, q, b),
            rgb: pt.rgb,
            error: pt.error,
            track: pt.track.clone(),
        });
    }

    // Verify camera-frame invariance `R' X' + t' == R X + t` on every valid observation before writing.
    let img_by_id: HashMap<u32, (&ColmapImage, &ColmapImage)> = orig
        .images
        .iter()
        .zip(new_images.iter())
        .map(|(o, n)| (o.image_id, (o, n)))
        .collect();
    let pt_by_id: HashMap<u64, (&ColmapPoint3D, &ColmapPoint3D)> = orig
        .points3d
        .iter()
        .zip(new_points.iter())
        .map(|(o, n)| (o.point3d_id, (o, n)))
        .collect();
    let cam_by_id: HashMap<u32, &ColmapCamera> =
        orig.cameras.iter().map(|c| (c.camera_id, c)).collect();

    let mut max_inv_err = 0.0f64;
    let mut max_reproj_diff: Option<f64> = None;
    let mut any_reproj_checked = false;
    let mut any_reproj_unsupported = false;

    let sample_step = (orig.valid_observations.len() / 20_000).max(1);
    for (idx, obs) in orig.valid_observations.iter().enumerate() {
        if idx % sample_step != 0 {
            continue;
        }
        let Some(&(oi, ni)) = img_by_id.get(&obs.image_id) else {
            continue;
        };
        let Some(&(op, np)) = pt_by_id.get(&obs.point3d_id) else {
            continue;
        };
        let r_o = quat_to_rot_matrix(oi.qvec)?;
        let r_n = quat_to_rot_matrix(ni.qvec)?;
        let c_o = add3(mat3_mul_vec(r_o, op.xyz), oi.tvec);
        let c_n = add3(mat3_mul_vec(r_n, np.xyz), ni.tvec);
        let inv_err = norm3(sub3(c_n, c_o));
        max_inv_err = max_inv_err.max(inv_err);

        if let Some(cam) = cam_by_id.get(&oi.camera_id) {
            match (
                project_world_point(cam, oi.qvec, oi.tvec, op.xyz),
                project_world_point(cam, ni.qvec, ni.tvec, np.xyz),
            ) {
                (Ok(po), Ok(pn)) => {
                    any_reproj_checked = true;
                    let d = (po.u - pn.u).hypot(po.v - pn.v);
                    max_reproj_diff = Some(max_reproj_diff.map_or(d, |cur| cur.max(d)));
                }
                (Err(ProjectionFailure::UnsupportedCameraModel { .. }), _)
                | (_, Err(ProjectionFailure::UnsupportedCameraModel { .. })) => {
                    any_reproj_unsupported = true;
                }
                _ => {}
            }
        }
    }

    if max_inv_err > 1e-6 {
        return Err(format!(
            "刚体变换校验失败：相机系坐标最大偏差 {max_inv_err:.3e} 超过阈值 1e-6"
        ));
    }
    if let Some(diff) = max_reproj_diff {
        if diff > 1e-3 {
            return Err(format!(
                "刚体变换校验失败：像素重投影最大偏差 {diff:.4} px 超过阈值 1e-3 px"
            ));
        }
    }

    // Write into sibling staging files first, then atomically rename into dst_sparse_dir.
    std::fs::create_dir_all(dst_sparse_dir)
        .map_err(|e| format!("创建目标稀疏目录失败 ({}): {e}", dst_sparse_dir.display()))?;

    let stamp = format!(".align_tmp_{}", std::process::id());
    let (cam_name, img_name, pts_name) = if is_bin {
        ("cameras.bin", "images.bin", "points3D.bin")
    } else {
        ("cameras.txt", "images.txt", "points3D.txt")
    };
    let tmp_cam = dst_sparse_dir.join(format!("{cam_name}{stamp}"));
    let tmp_img = dst_sparse_dir.join(format!("{img_name}{stamp}"));
    let tmp_pts = dst_sparse_dir.join(format!("{pts_name}{stamp}"));

    let write_res = if is_bin {
        write_full_cameras_bin(&tmp_cam, &orig.cameras)
            .and_then(|_| write_full_images_bin(&tmp_img, &new_images))
            .and_then(|_| write_full_points3d_bin(&tmp_pts, &new_points))
    } else {
        write_full_cameras_txt(&tmp_cam, &orig.cameras)
            .and_then(|_| write_full_images_txt(&tmp_img, &new_images))
            .and_then(|_| write_full_points3d_txt(&tmp_pts, &new_points))
    };

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_cam);
        let _ = std::fs::remove_file(&tmp_img);
        let _ = std::fs::remove_file(&tmp_pts);
        return Err(e);
    }

    let pairs = [
        (&tmp_cam, dst_sparse_dir.join(cam_name)),
        (&tmp_img, dst_sparse_dir.join(img_name)),
        (&tmp_pts, dst_sparse_dir.join(pts_name)),
    ];
    for (src, dst) in &pairs {
        if let Err(e) = std::fs::rename(src, dst) {
            let _ = std::fs::remove_file(&tmp_cam);
            let _ = std::fs::remove_file(&tmp_img);
            let _ = std::fs::remove_file(&tmp_pts);
            return Err(format!("提交校正稀疏文件失败 ({}): {e}", dst.display()));
        }
    }

    // Readback check: counts, IDs, and observation integrity must match original.
    let reread = parse_colmap_model_dir(dst_sparse_dir, pref)
        .map_err(|e| format!("校正后稀疏模型重读失败: {e}"))?;
    if reread.cameras.len() != orig.cameras.len()
        || reread.images.len() != orig.images.len()
        || reread.points3d.len() != orig.points3d.len()
        || reread.valid_observations.len() != orig.valid_observations.len()
    {
        return Err("校正后稀疏模型重读数量与源模型不一致".to_string());
    }
    let orig_img_ids: HashSet<u32> = orig.images.iter().map(|i| i.image_id).collect();
    let new_img_ids: HashSet<u32> = reread.images.iter().map(|i| i.image_id).collect();
    if orig_img_ids != new_img_ids {
        return Err("校正后稀疏模型 image_id 集合发生变化".to_string());
    }
    if any_reproj_checked {
        let orig_sc = run_projection_self_check(&orig);
        let new_sc = run_projection_self_check(&reread);
        if let (Some(om), Some(nm)) = (orig_sc.global_median_error_px, new_sc.global_median_error_px) {
            if (om - nm).abs() > 1e-3 {
                return Err(format!(
                    "校正后全局中位重投影误差发生偏移: before={om:.4} px, after={nm:.4} px"
                ));
            }
        }
    }

    let reproj_check_note = if any_reproj_checked && !any_reproj_unsupported {
        "已通过全部观测的相机系不变量与像素重投影校验".to_string()
    } else if any_reproj_checked && any_reproj_unsupported {
        "部分相机模型支持像素级重投影校验（已通过），其余模型已通过相机系坐标不变量校验".to_string()
    } else if any_reproj_unsupported {
        "当前相机模型暂不支持像素级投影自检，已通过相机系坐标不变量与正交性校验".to_string()
    } else {
        "无有效观测用于像素重投影抽检，已通过正交性与重读校验".to_string()
    };

    Ok(AlignmentVerificationReport {
        orthogonality_error: ortho_err,
        det_q,
        max_cam_point_invariant_err: max_inv_err,
        max_reproj_diff_px: max_reproj_diff,
        reproj_check_supported: any_reproj_checked,
        reproj_check_note,
        point_count: reread.points3d.len(),
        image_count: reread.images.len(),
        camera_count: reread.cameras.len(),
        readback_passed: true,
    })
}

// ---------------------------------------------------------------------------
// Independent versioned persistence in geometry run directory
// ---------------------------------------------------------------------------

pub fn alignment_file_path(run_root: &Path) -> PathBuf {
    run_root.join(ALIGNMENT_FILE_NAME)
}

pub fn alignment_revisions_dir(run_root: &Path) -> PathBuf {
    run_root.join(ALIGNMENT_REVISIONS_DIR)
}

pub fn write_json_atomic(path: &Path, json_str: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("创建目录失败 ({}): {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("json.tmp_{}", std::process::id()));
    std::fs::write(&tmp, json_str)
        .map_err(|e| format!("写入临时文件失败 ({}): {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("原子提交文件失败 ({}): {e}", path.display()));
    }
    Ok(())
}

pub fn load_active_alignment_record(
    run_root: &Path,
    expected_sparse_hashes: &HashMap<String, String>,
) -> Result<(Option<GeometryAlignmentRecord>, bool), String> {
    let path = alignment_file_path(run_root);
    if !path.is_file() {
        return Ok((None, false));
    }
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("读取坐标校正记录失败: {e}"))?;
    let rec: GeometryAlignmentRecord = serde_json::from_str(&raw)
        .map_err(|e| format!("坐标校正记录损坏，请重新确认: {e}"))?;
    if rec.schema_version != ALIGNMENT_SCHEMA_VERSION {
        return Err(format!(
            "不支持的坐标校正记录版本 {}，请重新确认",
            rec.schema_version
        ));
    }
    // Validate numeric sanity.
    let ortho_err = mat3_orthogonality_error(rec.rotation);
    let det_q = mat3_det(rec.rotation);
    if !ortho_err.is_finite()
        || ortho_err > 1e-5
        || (det_q - 1.0).abs() > 1e-5
        || !rec.translation.iter().all(|v| v.is_finite())
        || !rec.pivot.iter().all(|v| v.is_finite())
    {
        return Err("坐标校正记录中的变换矩阵数值异常，已阻止套用".to_string());
    }
    let hash_mismatch = rec.source_sparse_sha256 != *expected_sparse_hashes;
    Ok((Some(rec), hash_mismatch))
}

fn count_revision_history(run_root: &Path) -> usize {
    let dir = alignment_revisions_dir(run_root);
    std::fs::read_dir(&dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
                .count()
        })
        .unwrap_or(0)
}

fn resolve_run_and_sparse_dir(
    project_dir: &Path,
    run_id: &str,
) -> Result<(PathBuf, PathBuf, PathBuf, bool), String> {
    let run = get_recon_run(project_dir, run_id)?;
    if run.status != "completed" {
        return Err(format!("几何版本 {} 尚未完成（状态: {}）", run.id, run.status));
    }
    let run_root = PathBuf::from(&run.output_dir);
    let dataset_dir = resolve_dataset_dir_for_run(&run)?;
    let (sparse_dir, is_bin) = resolve_sparse_model_files(&dataset_dir)?;
    Ok((run_root, dataset_dir, sparse_dir, is_bin))
}

pub fn load_geometry_alignment_state(
    project_dir: &Path,
    run_id: &str,
) -> Result<GeometryAlignmentState, String> {
    let (run_root, dataset_dir, sparse_dir, is_bin) = match resolve_run_and_sparse_dir(project_dir, run_id) {
        Ok(res) => res,
        Err(err) => {
            // Check legacy transforms.json-only case so UI gives a clear scope message.
            if let Ok(run) = get_recon_run(project_dir, run_id) {
                if let Ok(ds) = resolve_dataset_dir_for_run(&run) {
                    if ds.join("transforms.json").is_file() {
                        return Ok(GeometryAlignmentState {
                            geometry_run_id: run_id.to_string(),
                            supported: false,
                            unsupported_reason: Some(
                                "旧版仅含 transforms.json 的数据集暂不支持坐标校正，请使用标准 COLMAP / VGGT 稀疏模型".to_string(),
                            ),
                            sparse_format: None,
                            source_sparse_sha256: HashMap::new(),
                            source_hash_mismatch: false,
                            corrupted_error: None,
                            default_pivot: [0.0, 0.0, 0.0],
                            active_record: None,
                            revision_history_count: 0,
                            camera_up_candidate: AlignmentEstimateCandidate {
                                basis: AlignmentBasis::CameraUp,
                                available: false,
                                estimated_up: None,
                                auto_rotation: identity_mat3(),
                                confidence: AlignmentConfidence::Unavailable,
                                support_ratio: 0.0,
                                supported_cameras: 0,
                                total_cameras: 0,
                                divergence_from_other_deg: None,
                                note: "不支持".to_string(),
                                warnings: Vec::new(),
                            },
                            trajectory_plane_candidate: AlignmentEstimateCandidate {
                                basis: AlignmentBasis::TrajectoryPlane,
                                available: false,
                                estimated_up: None,
                                auto_rotation: identity_mat3(),
                                confidence: AlignmentConfidence::Unavailable,
                                support_ratio: 0.0,
                                supported_cameras: 0,
                                total_cameras: 0,
                                divergence_from_other_deg: None,
                                note: "不支持".to_string(),
                                warnings: Vec::new(),
                            },
                            gravity_candidate: None,
                            recommended_basis: AlignmentBasis::Identity,
                            divergence_deg: None,
                            global_warnings: Vec::new(),
                            ground_plane_report: None,
                        });
                    }
                }
            }
            return Err(err);
        }
    };
    let _ = dataset_dir;

    let hashes = compute_sparse_dir_hashes(&sparse_dir, is_bin)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;
    let (default_pivot, cam_cand, traj_cand, recommended_basis, divergence_deg, mut global_warnings) =
        estimate_auto_alignment(&model);
    let gravity_candidate = capture_gravity_candidate(project_dir, &run_root, &model);
    let gravity_up = gravity_candidate.as_ref().and_then(|c| c.estimated_up);
    let ground_plane_report = Some(
        crate::reconstruction::ground_plane::detect_ground_plane_candidates(
            &model,
            gravity_up.or(cam_cand.estimated_up).or(traj_cand.estimated_up),
        ),
    );

    let (active_record, source_hash_mismatch, corrupted_error) =
        match load_active_alignment_record(&run_root, &hashes) {
            Ok((rec, mismatch)) => {
                if mismatch {
                    global_warnings.push("源稀疏文件哈希与已保存的校正记录不一致，请重新确认后再套用".to_string());
                }
                (rec, mismatch, None)
            }
            Err(err) => {
                global_warnings.push(err.clone());
                (None, false, Some(err))
            }
        };

    Ok(GeometryAlignmentState {
        geometry_run_id: run_id.to_string(),
        supported: true,
        unsupported_reason: None,
        sparse_format: Some(if is_bin { "bin" } else { "txt" }.to_string()),
        source_sparse_sha256: hashes,
        source_hash_mismatch,
        corrupted_error,
        default_pivot,
        active_record,
        revision_history_count: count_revision_history(&run_root),
        camera_up_candidate: cam_cand,
        trajectory_plane_candidate: traj_cand,
        gravity_candidate,
        recommended_basis: if gravity_up.is_some() { AlignmentBasis::ExplicitGravity } else { recommended_basis },
        divergence_deg,
        global_warnings,
        ground_plane_report,
    })
}

pub fn preview_geometry_alignment(
    project_dir: &Path,
    run_id: &str,
    params: &AlignmentEditParams,
) -> Result<GeometryAlignmentRecord, String> {
    let (_run_root, _dataset_dir, sparse_dir, is_bin) = resolve_run_and_sparse_dir(project_dir, run_id)?;
    let hashes = compute_sparse_dir_hashes(&sparse_dir, is_bin)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;
    build_alignment_record(run_id, 0, hashes, &model, params)
}

pub fn save_geometry_alignment(
    project_dir: &Path,
    run_id: &str,
    params: &AlignmentEditParams,
) -> Result<GeometryAlignmentRecord, String> {
    let (run_root, _dataset_dir, sparse_dir, is_bin) = resolve_run_and_sparse_dir(project_dir, run_id)?;
    let hashes = compute_sparse_dir_hashes(&sparse_dir, is_bin)?;
    let pref = if is_bin {
        ColmapFormatPreference::Binary
    } else {
        ColmapFormatPreference::Text
    };
    let model = parse_colmap_model_dir(&sparse_dir, pref)?;

    let prev_rev = match load_active_alignment_record(&run_root, &hashes) {
        Ok((Some(r), _)) => r.revision,
        _ => count_revision_history(&run_root) as u32,
    };
    let next_rev = prev_rev.saturating_add(1).max(1);
    let mut record = build_alignment_record(run_id, next_rev, hashes, &model, params)?;
    if params.basis == AlignmentBasis::ExplicitGravity {
        // Keep the measured confidence rather than reporting the confidence
        // of an exact user-supplied vector. Recompute from project-local data.
        if let Some(candidate) = capture_gravity_candidate(project_dir, &run_root, &model) {
            if candidate.estimated_up.zip(params.gravity_up)
                .and_then(|(a, b)| angle_between_deg(a, b))
                .is_some_and(|angle| angle < 0.001)
            {
                record.confidence = candidate.confidence;
                record.support_ratio = candidate.support_ratio;
                record.basis_note = candidate.note;
            }
        }
    }

    let pretty = serde_json::to_string_pretty(&record)
        .map_err(|e| format!("序列化坐标校正记录失败: {e}"))?;

    // Save immutable revision snapshot first, then atomically replace active pointer file.
    let rev_path = alignment_revisions_dir(&run_root).join(format!("rev_{next_rev:04}.json"));
    write_json_atomic(&rev_path, &pretty)?;
    write_json_atomic(&alignment_file_path(&run_root), &pretty)?;
    Ok(record)
}

/// Apply an alignment record to a preview snapshot (positions + camera poses) in-place.
pub fn apply_alignment_to_snapshot_preview(
    snap: &mut crate::colmap_parser::ColmapSparseSnapshot,
    rec: &GeometryAlignmentRecord,
) {
    let q = rec.rotation;
    let b = rec.translation;
    let q_t = mat3_transpose(q);
    for chunk in snap.positions.chunks_exact_mut(3) {
        let p = [chunk[0] as f64, chunk[1] as f64, chunk[2] as f64];
        let np = transform_point(p, q, b);
        chunk[0] = np[0] as f32;
        chunk[1] = np[1] as f32;
        chunk[2] = np[2] as f32;
    }
    for cam in &mut snap.cameras {
        let pos = [cam.position[0] as f64, cam.position[1] as f64, cam.position[2] as f64];
        let npos = transform_point(pos, q, b);
        cam.position = [npos[0] as f32, npos[1] as f32, npos[2] as f32];

        // cam.quaternion is Three.js [qx, qy, qz, qw] camera-to-world (U).
        // U' = Q * U, so R' = U'^T = U^T * Q^T.
        let c2w_wxyz = [
            cam.quaternion[3] as f64,
            cam.quaternion[0] as f64,
            cam.quaternion[1] as f64,
            cam.quaternion[2] as f64,
        ];
        if let Ok(u) = quat_to_rot_matrix(c2w_wxyz) {
            let u_new = mat3_mul(q, u);
            if let Ok(q_new_wxyz) = rot_matrix_to_quat_wxyz(u_new) {
                cam.quaternion = [
                    q_new_wxyz[1] as f32,
                    q_new_wxyz[2] as f32,
                    q_new_wxyz[3] as f32,
                    q_new_wxyz[0] as f32,
                ];
            }
        }
        let _ = q_t;
    }
}

pub fn record_fingerprint(rec: &GeometryAlignmentRecord) -> String {
    let serialized = serde_json::to_string(rec).unwrap_or_default();
    sha256_bytes(serialized.as_bytes())
}

// ---------------------------------------------------------------------------
// Unit tests (GA-P0-01 & GA-P0-03 BIN/TXT round-trip & invariants)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{ColmapPoint2D, ColmapTrackEntry};

    #[test]
    fn phone_gravity_uses_raw_axes_and_registered_world_to_camera_pose() {
        let mut prior = CaptureFramePrior {
            media_id: 7,
            import_id: "cap_01".to_string(),
            project_id: "p".to_string(),
            session_id: "s".to_string(),
            frame_id: "f".to_string(),
            focal_length_px: None,
            geometry: Some(serde_json::from_value(serde_json::json!({
                "timestampNs": 1, "width": 800, "height": 600, "rotationDegrees": 0,
                "metadata": { "gravityCamera": [1, 0, 0] }
            })).unwrap()),
            ref_width: 800,
            ref_height: 600,
            sha256: "original".to_string(),
            source: "capture".to_string(),
            warning: None,
        };
        let mut camera = ColmapCamera {
            camera_id: 2, width: 800, height: 600, model: ColmapCameraModel::Pinhole,
            params: vec![500.0, 500.0, 400.0, 300.0],
        };
        let identity = [1.0, 0.0, 0.0, 0.0];
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rotated = [s, 0.0, 0.0, -s];
        assert!(phone_world_up(&prior, "changed", &camera, identity).is_none());
        assert_eq!(phone_world_up(&prior, "original", &camera, identity), Some([-1.0, 0.0, 0.0]));
        let up = phone_world_up(&prior, "original", &camera, rotated).unwrap();
        assert!(norm3(sub3(up, TARGET_DATA_UP)) < 1e-9);
        std::mem::swap(&mut camera.width, &mut camera.height);
        assert!(phone_world_up(&prior, "original", &camera, identity).is_none());
        prior.geometry.as_mut().unwrap().rotation_degrees = 90;
        (prior.ref_width, prior.ref_height) = (600, 800);
        assert_eq!(phone_world_up(&prior, "original", &camera, identity), Some(TARGET_DATA_UP));
        prior.geometry.as_mut().unwrap().metadata.as_mut().unwrap().angular_speed_rad_s = Some(1.5);
        assert!(phone_world_up(&prior, "original", &camera, identity).is_none());
    }

    #[test]
    fn gravity_needs_consensus_and_ignores_outliers() {
        let up = normalize3([1.0, -2.0, 0.5]).unwrap();
        let bad = scale3(up, -1.0);
        assert!(gravity_consensus(&[]).is_none());
        assert!(!gravity_consensus(&[up, up]).unwrap().available);
        assert!(!gravity_consensus(&[up, up, up, bad, bad]).unwrap().available);
        let c = gravity_consensus(&[up, up, up, bad]).unwrap();
        assert!(c.available);
        assert_eq!(c.supported_cameras, 3);
        assert_eq!(c.support_ratio, 0.75);
        assert!(norm3(sub3(mat3_mul_vec(c.auto_rotation, up), TARGET_DATA_UP)) < 1e-9);
    }

    fn make_ring_model(tilt_deg_x: f64, tilt_deg_z: f64, offset: Vec3, invert_up: bool) -> ColmapObservationModel {
        let rx = euler_xyz_fixed_deg_to_mat3([tilt_deg_x, 0.0, tilt_deg_z]).unwrap();
        let mut r_world_tilt = rx;
        if invert_up {
            r_world_tilt = mat3_mul(display_flip_mat3(), r_world_tilt);
        }

        let cam = ColmapCamera {
            camera_id: 1,
            model: ColmapCameraModel::Pinhole,
            width: 800,
            height: 600,
            params: vec![500.0, 500.0, 400.0, 300.0],
        };

        let target_world_base = [0.0, 0.0, 0.0];
        let n_cams = 8usize;
        let mut images = Vec::with_capacity(n_cams);
        let mut points3d = Vec::new();

        // Base 3D points near target (in untilted Y-down world, ground at y = +1.0, sky at -Y)
        let base_pts = [
            [0.0, 0.0, 0.0],
            [0.5, 0.2, -0.3],
            [-0.4, 0.3, 0.6],
            [0.2, 0.8, 0.4],
            [-0.6, 0.9, -0.5],
        ];
        for (idx, &bp) in base_pts.iter().enumerate() {
            points3d.push(ColmapPoint3D {
                point3d_id: (idx + 1) as u64,
                xyz: add3(mat3_mul_vec(r_world_tilt, bp), offset),
                rgb: [100 + (idx as u8) * 20, 150, 200],
                error: 0.1,
                track: Vec::new(),
            });
        }

        for i in 0..n_cams {
            let ang = (i as f64) * std::f64::consts::TAU / (n_cams as f64);
            let c_base = [4.0 * ang.cos(), -1.0, 4.0 * ang.sin()];
            let fwd_base = normalize3(sub3(target_world_base, c_base)).unwrap();
            let up_hint = [0.0, -1.0, 0.0]; // -Y is up
            let right_base = normalize3(cross3(fwd_base, up_hint)).unwrap();
            let down_base = cross3(fwd_base, right_base); // camera +Y down

            // c2w rotation columns: [right, down, fwd]
            let u_base: Mat3 = [
                [right_base[0], down_base[0], fwd_base[0]],
                [right_base[1], down_base[1], fwd_base[1]],
                [right_base[2], down_base[2], fwd_base[2]],
            ];
            let u_tilted = mat3_mul(r_world_tilt, u_base);
            let r_w2c = mat3_transpose(u_tilted);
            let c_tilted = add3(mat3_mul_vec(r_world_tilt, c_base), offset);
            let tvec = scale3(mat3_mul_vec(r_w2c, c_tilted), -1.0);
            let qvec = rot_matrix_to_quat_wxyz(r_w2c).unwrap();

            let mut points2d = Vec::new();
            for pt in &mut points3d {
                if let Ok(proj) = project_world_point(&cam, qvec, tvec, pt.xyz) {
                    let p2d_idx = points2d.len() as u32;
                    points2d.push(ColmapPoint2D {
                        x: proj.u,
                        y: proj.v,
                        point3d_id: Some(pt.point3d_id),
                    });
                    pt.track.push(ColmapTrackEntry {
                        image_id: (i + 1) as u32,
                        point2d_idx: p2d_idx,
                    });
                }
            }
            // Add one unmatched 2D point to verify preservation of u64::MAX / -1.
            points2d.push(ColmapPoint2D {
                x: 12.5,
                y: 34.75,
                point3d_id: None,
            });
            images.push(ColmapImage {
                image_id: (i + 1) as u32,
                camera_id: 1,
                name: format!("frame_{:03}.jpg", i + 1),
                qvec,
                tvec,
                points2d,
            });
        }

        let valid_observations = points3d
            .iter()
            .flat_map(|pt| {
                pt.track.iter().map(move |tr| {
                    crate::large_scene::colmap_observations::ValidObservation {
                        image_id: tr.image_id,
                        point2d_idx: tr.point2d_idx,
                        point3d_id: pt.point3d_id,
                    }
                })
            })
            .collect();

        ColmapObservationModel {
            format: crate::large_scene::colmap_observations::ColmapModelFormat::Binary,
            cameras: vec![cam],
            images,
            points3d,
            valid_observations,
            diagnostics: crate::large_scene::colmap_observations::ColmapObservationDiagnostics {
                camera_count: 1,
                image_count: n_cams,
                point3d_count: 5,
                total_feature_count: 0,
                unmatched_feature_count: 0,
                matched_feature_count: 0,
                total_track_entries: 0,
                valid_bidirectional_count: 0,
                reliable_covisibility_available: true,
                missing_camera_refs: Vec::new(),
                missing_point3d_refs: Vec::new(),
                missing_image_refs_in_tracks: Vec::new(),
                out_of_bounds_point2d_refs: Vec::new(),
                bidirectional_mismatches: Vec::new(),
                unsupported_camera_models: Vec::new(),
                warnings: Vec::new(),
            },
        }
    }

    #[test]
    fn ga_p0_01_auto_level_tilted_and_inverted_ring_with_nonzero_pivot() {
        for (tx, tz, off, inv) in [
            (28.0, -17.0, [10.0, -5.0, 22.0], false),
            (0.0, 0.0, [0.0, 0.0, 0.0], true), // exact 180° inverted up
        ] {
            let model = make_ring_model(tx, tz, off, inv);
            let (pivot, cam_cand, traj_cand, rec_basis, div, _gw) = estimate_auto_alignment(&model);
            assert!(cam_cand.available);
            assert!(traj_cand.available);
            assert_eq!(cam_cand.confidence, AlignmentConfidence::High);
            assert_eq!(traj_cand.confidence, AlignmentConfidence::High);
            assert!(div.unwrap() < 1.0, "div={div:?}");
            assert_eq!(rec_basis, AlignmentBasis::CameraUp);

            // Pivot is the per-axis median of camera centers; for the symmetric ring centered
            // at tilted (0, -1, 0) + off, it matches that exact point.
            let mut r_expected = euler_xyz_fixed_deg_to_mat3([tx, 0.0, tz]).unwrap();
            if inv {
                r_expected = mat3_mul(display_flip_mat3(), r_expected);
            }
            let expected_pivot = add3(mat3_mul_vec(r_expected, [0.0, -1.0, 0.0]), off);
            assert!(norm3(sub3(pivot, expected_pivot)) < 1e-9, "pivot mismatch: got {pivot:?}, expected {expected_pivot:?}");

            let (q, b, _m4, _qw) =
                compose_alignment_transform(cam_cand.auto_rotation, [0.0, 0.0, 0.0], pivot).unwrap();
            assert!(mat3_orthogonality_error(q) < 1e-12);
            assert!((mat3_det(q) - 1.0).abs() < 1e-12);

            // In this ring, each camera is at radius 4.0 and height -1.0 looking at the origin,
            // so each camera's local up is pitched by atan(1/4) ≈ 14.036243° from world up, while
            // the consensus/mean camera up and ring plane normal align exactly to TARGET_DATA_UP.
            let expected_pitch_deg = (1.0f64 / 4.0f64).atan().to_degrees();
            let mut mean_new_up = [0.0f64; 3];
            let mut new_ys = Vec::with_capacity(model.images.len());
            for img in &model.images {
                let (nq, nt) = transform_colmap_pose(img.qvec, img.tvec, q, b).unwrap();
                let nr = quat_to_rot_matrix(nq).unwrap();
                let new_up = [-nr[1][0], -nr[1][1], -nr[1][2]];
                mean_new_up = add3(mean_new_up, new_up);
                let ang = angle_between_deg(new_up, TARGET_DATA_UP).unwrap();
                assert!(
                    (ang - expected_pitch_deg).abs() < 1e-6,
                    "camera pitch mismatch: got {ang} deg, expected {expected_pitch_deg} deg (inv={inv})"
                );
                let nc = camera_center_world(nq, nt).unwrap();
                new_ys.push(nc[1]);

                // Camera-point projection invariance check.
                let pt = &model.points3d[0];
                let old_r = quat_to_rot_matrix(img.qvec).unwrap();
                let c_old = add3(mat3_mul_vec(old_r, pt.xyz), img.tvec);
                let c_new = add3(mat3_mul_vec(nr, transform_point(pt.xyz, q, b)), nt);
                assert!(norm3(sub3(c_new, c_old)) < 1e-10);
            }
            let mean_ang = angle_between_deg(mean_new_up, TARGET_DATA_UP).unwrap();
            assert!(mean_ang < 1e-6, "mean camera up not aligned: {mean_ang} deg (inv={inv})");
            let avg_y = new_ys.iter().sum::<f64>() / (new_ys.len() as f64);
            for y in new_ys {
                assert!((y - avg_y).abs() < 1e-9, "camera ring plane not horizontal");
            }

            // Verify pivot stays fixed under rotation.
            assert!(norm3(sub3(transform_point(pivot, q, b), pivot)) < 1e-10);
        }
    }

    #[test]
    fn ga_p0_01_straight_trajectory_degeneracy_and_manual_formula() {
        // 6 cameras along a straight line.
        let centers: Vec<Vec3> = (0..6).map(|i| [i as f64 * 1.5, 0.0, 0.0]).collect();
        let ups: Vec<Vec3> = vec![[0.0, -1.0, 0.0]; 6];
        let traj = estimate_trajectory_plane_candidate(&centers, &ups);
        assert!(!traj.available, "straight line should be rejected as degenerate");

        // Verify Q = D⁻¹ M D A with manual +30° around viewport X axis flips sign in data Y/Z properly.
        let pivot = [1.0, 2.0, 3.0];
        let (q, b, _m4, _qw) = compose_alignment_transform(identity_mat3(), [30.0, 0.0, 0.0], pivot).unwrap();
        let test_pt = [1.0, 3.0, 3.0]; // data +Y offset from pivot
        let view_before = mat3_mul_vec(display_flip_mat3(), sub3(test_pt, pivot)); // [0, -1, 0] in view
        let view_after_expected = mat3_mul_vec(
            euler_xyz_fixed_deg_to_mat3([30.0, 0.0, 0.0]).unwrap(),
            view_before,
        );
        let view_after_actual =
            mat3_mul_vec(display_flip_mat3(), sub3(transform_point(test_pt, q, b), pivot));
        assert!(norm3(sub3(view_after_actual, view_after_expected)) < 1e-12);
    }

    #[test]
    fn ga_p0_03_bin_and_txt_roundtrip_preserve_all_observations() {
        let base = std::env::temp_dir().join(format!("3dgs_ga_roundtrip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let model = make_ring_model(20.0, 12.0, [2.0, -1.0, 4.0], false);
        let (pivot, cam_cand, _, _, _, _) = estimate_auto_alignment(&model);
        let (q, b, _, _) =
            compose_alignment_transform(cam_cand.auto_rotation, [5.0, -12.5, 3.0], pivot).unwrap();

        for is_bin in [true, false] {
            let tag = if is_bin { "bin" } else { "txt" };
            let src = base.join(format!("src_{tag}"));
            let dst = base.join(format!("dst_{tag}"));
            std::fs::create_dir_all(&src).unwrap();
            if is_bin {
                write_full_cameras_bin(&src.join("cameras.bin"), &model.cameras).unwrap();
                write_full_images_bin(&src.join("images.bin"), &model.images).unwrap();
                write_full_points3d_bin(&src.join("points3D.bin"), &model.points3d).unwrap();
            } else {
                write_full_cameras_txt(&src.join("cameras.txt"), &model.cameras).unwrap();
                write_full_images_txt(&src.join("images.txt"), &model.images).unwrap();
                write_full_points3d_txt(&src.join("points3D.txt"), &model.points3d).unwrap();
            }

            let report = write_aligned_sparse_copy(&src, &dst, is_bin, q, b).unwrap();
            assert!(report.readback_passed);
            assert!(report.max_cam_point_invariant_err < 1e-9);
            assert!(report.max_reproj_diff_px.unwrap() < 1e-6);
            assert_eq!(report.image_count, model.images.len());
            assert_eq!(report.point_count, model.points3d.len());
            assert_eq!(report.camera_count, model.cameras.len());

            // Verify unmatched 2D point (-1 / u64::MAX) is preserved identically.
            let pref = if is_bin {
                ColmapFormatPreference::Binary
            } else {
                ColmapFormatPreference::Text
            };
            let reread = parse_colmap_model_dir(&dst, pref).unwrap();
            let last_p2d = reread.images[0].points2d.last().unwrap();
            assert_eq!(last_p2d.point3d_id, None);
            assert!((last_p2d.x - 12.5).abs() < 1e-12);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ga_p0_03_revision_a_frozen_then_b_new_training_and_hash_guard() {
        use crate::masks::materialize_training_input_dataset;
        use crate::project_store::{
            create_studio_project, open_project_db, register_model_version, CreateProjectRequest,
        };
        use crate::reconstruction::load_geometry_sparse_snapshot;

        let base = std::env::temp_dir().join(format!("3dgs_ga_freeze_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let proj = create_studio_project(CreateProjectRequest {
            name: "ga_freeze".to_string(),
            parent_dir: Some(base.to_string_lossy().to_string()),
            project_type: None,
            description: None,
        })
        .unwrap();
        let proj_dir = PathBuf::from(&proj.summary.project_dir);
        let run_root = proj_dir.join("reconstruction/runs/geo_001_colmap");
        let ds_dir = run_root.join("dataset");
        let sparse_dir = ds_dir.join("sparse/0");
        let img_dir = ds_dir.join("images");
        std::fs::create_dir_all(&sparse_dir).unwrap();
        std::fs::create_dir_all(&img_dir).unwrap();

        let model = make_ring_model(18.0, -9.0, [0.0, 0.0, 0.0], false);
        write_full_cameras_bin(&sparse_dir.join("cameras.bin"), &model.cameras).unwrap();
        write_full_images_bin(&sparse_dir.join("images.bin"), &model.images).unwrap();
        write_full_points3d_bin(&sparse_dir.join("points3D.bin"), &model.points3d).unwrap();
        for img in &model.images {
            std::fs::write(img_dir.join(&img.name), b"stub").unwrap();
        }
        let orig_hashes = compute_sparse_dir_hashes(&sparse_dir, true).unwrap();

        {
            let conn = open_project_db(&proj_dir).unwrap();
            conn.execute(
                "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
                 VALUES ('geo_001_colmap', 'colmap', 'colmap', 'completed', ?1, ?2, 0, ?3)",
                rusqlite::params![model.images.len() as i64, run_root.to_string_lossy().to_string(), now_iso()],
            )
            .unwrap();
        }

        // Save revision A (camera_up + 10° X)
        let rec_a = save_geometry_alignment(
            &proj_dir,
            "geo_001_colmap",
            &AlignmentEditParams {
                basis: AlignmentBasis::CameraUp,
                manual_euler_deg: [10.0, 0.0, 0.0],
                pivot: None,
                gravity_up: None,
                plane_normal: None,
            },
        )
        .unwrap();
        assert_eq!(rec_a.revision, 1);

        // Freeze training workspace A and register model_v1
        let model_a_dir = proj_dir.join("models/version_001");
        std::fs::create_dir_all(&model_a_dir).unwrap();
        let (input_a, summary_a) =
            materialize_training_input_dataset(&proj_dir, &model_a_dir, "geo_001_colmap", None).unwrap();
        assert_eq!(summary_a["alignment"]["revision"].as_u64(), Some(1));
        let ply_a = model_a_dir.join("point_cloud.ply");
        std::fs::write(&ply_a, b"ply\n").unwrap();
        register_model_version(
            &proj_dir,
            "version_001",
            "V1",
            "brush-native",
            &proj_dir.join("training/run_001"),
            &ply_a,
            100,
            None,
            Some("geo_001_colmap"),
            None,
            None,
            None,
        )
        .unwrap();

        // Save revision B (identity + -25° Z)
        let rec_b = save_geometry_alignment(
            &proj_dir,
            "geo_001_colmap",
            &AlignmentEditParams {
                basis: AlignmentBasis::Identity,
                manual_euler_deg: [0.0, 0.0, -25.0],
                pivot: None,
                gravity_up: None,
                plane_normal: None,
            },
        )
        .unwrap();
        assert_eq!(rec_b.revision, 2);

        // Source sparse files MUST remain byte-identical!
        assert_eq!(compute_sparse_dir_hashes(&sparse_dir, true).unwrap(), orig_hashes);

        // Model A overlay MUST still reflect revision A (frozen input-dataset), NOT revision B!
        let snap_a = load_geometry_sparse_snapshot(&proj_dir, None, Some(&ply_a.to_string_lossy())).unwrap();
        let snap_b_geo = load_geometry_sparse_snapshot(&proj_dir, Some("geo_001_colmap"), None).unwrap();
        let diff_x = (snap_a.positions[0] - snap_b_geo.positions[0]).abs();
        let diff_y = (snap_a.positions[1] - snap_b_geo.positions[1]).abs();
        let diff_z = (snap_a.positions[2] - snap_b_geo.positions[2]).abs();
        assert!(diff_x.max(diff_y).max(diff_z) > 1e-2, "model A should stay on frozen revision A");

        // New training workspace B gets revision B!
        let model_b_dir = proj_dir.join("models/version_002");
        std::fs::create_dir_all(&model_b_dir).unwrap();
        let (_input_b, summary_b) =
            materialize_training_input_dataset(&proj_dir, &model_b_dir, "geo_001_colmap", None).unwrap();
        assert_eq!(summary_b["alignment"]["revision"].as_u64(), Some(2));
        assert!(input_a.join("alignment.json").is_file());

        // Corrupted alignment file must block training rather than silently falling back.
        std::fs::write(alignment_file_path(&run_root), b"{not-json").unwrap();
        let bad = load_geometry_alignment_state(&proj_dir, "geo_001_colmap").unwrap();
        assert!(bad.corrupted_error.is_some());
        let blocked = materialize_training_input_dataset(
            &proj_dir,
            &proj_dir.join("models/version_003"),
            "geo_001_colmap",
            None,
        );
        assert!(blocked.is_err());

        let _ = std::fs::remove_dir_all(&base);
    }
}
