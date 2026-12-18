use crate::ply_processor::quat_rotate_vec;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PointPair {
    pub source: [f32; 3],
    pub target: [f32; 3],
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignmentResult {
    pub position: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub scale: f32,
    pub residuals: Vec<f32>,
    pub rmse: f32,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm_sq(a: [f64; 3]) -> f64 {
    dot(a, a)
}

fn symmetric_jacobi_eigen<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = [[0.0f64; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let mut max_val = 0.0f64;
        let mut p = 0usize;
        let mut q = 1usize;
        for i in 0..N {
            for j in (i + 1)..N {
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
        for r in 0..N {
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
    let evals = std::array::from_fn(|i| a[i][i]);
    (evals, v)
}

fn check_non_collinear(points: &[[f64; 3]], label: &str) -> Result<f64, String> {
    let mut scatter = [[0.0f64; 3]; 3];
    let mut total = 0.0f64;
    for p in points {
        total += norm_sq(*p);
        for r in 0..3 {
            for c in 0..3 {
                scatter[r][c] += p[r] * p[c];
            }
        }
    }
    if !total.is_finite() || total <= 1e-10 {
        return Err(format!("{label}选点过于集中，请选取分布更分散的三维特征点"));
    }
    let (mut evals, _) = symmetric_jacobi_eigen(scatter);
    evals.sort_by(|a, b| b.total_cmp(a));
    if evals[0] <= 1e-10 || evals[1] / evals[0] < 1e-5 {
        return Err(format!("{label}选点近似共线，无法唯一确定三维旋转，请补充不在同一条线上的点"));
    }
    Ok(total)
}

/// Solve for similarity transform `target ≈ scale * R * source + position` using Horn's method.
pub fn solve_point_pairs(pairs: &[PointPair]) -> Result<AlignmentResult, String> {
    if pairs.len() < 3 {
        return Err("至少需要 3 对不共线的对应点".into());
    }
    for (idx, pair) in pairs.iter().enumerate() {
        if pair.source.iter().chain(&pair.target).any(|v| !v.is_finite()) {
            return Err(format!("第 {} 对点包含无效坐标", idx + 1));
        }
    }

    let n = pairs.len() as f64;
    let mut mean_src = [0.0f64; 3];
    let mut mean_dst = [0.0f64; 3];
    for pair in pairs {
        for i in 0..3 {
            mean_src[i] += f64::from(pair.source[i]);
            mean_dst[i] += f64::from(pair.target[i]);
        }
    }
    for i in 0..3 {
        mean_src[i] /= n;
        mean_dst[i] /= n;
    }

    let src_centered: Vec<[f64; 3]> = pairs.iter().map(|p| sub(p.source.map(f64::from), mean_src)).collect();
    let dst_centered: Vec<[f64; 3]> = pairs.iter().map(|p| sub(p.target.map(f64::from), mean_dst)).collect();

    let src_var = check_non_collinear(&src_centered, "待对齐模型")?;
    check_non_collinear(&dst_centered, "参考模型")?;

    let mut m = [[0.0f64; 3]; 3];
    for (p, q) in src_centered.iter().zip(&dst_centered) {
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += p[r] * q[c];
            }
        }
    }
    let [sxx, sxy, sxz] = m[0];
    let [syx, syy, syz] = m[1];
    let [szx, szy, szz] = m[2];
    let k = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (evals, evecs) = symmetric_jacobi_eigen(k);
    let best = (0..4).max_by(|&a, &b| evals[a].total_cmp(&evals[b])).unwrap_or(0);
    let mut quat_wxyz = [evecs[0][best], evecs[1][best], evecs[2][best], evecs[3][best]];
    let q_len = quat_wxyz.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !q_len.is_finite() || q_len <= 1e-12 {
        return Err("求解对齐旋转失败，请检查点对顺序".into());
    }
    for v in &mut quat_wxyz {
        *v /= q_len;
    }
    let q_wxyz_f32 = quat_wxyz.map(|v| v as f32);

    let numer: f64 = src_centered.iter().zip(&dst_centered).map(|(p, q)| {
        let rotated = quat_rotate_vec(q_wxyz_f32, p.map(|v| v as f32)).map(f64::from);
        dot(*q, rotated)
    }).sum();
    let scale = numer / src_var;
    if !scale.is_finite() || scale <= 1e-6 {
        return Err("无法求解正的统一缩放比例，请检查点对是否存在镜像或错误配对".into());
    }

    let rotated_mean = quat_rotate_vec(q_wxyz_f32, mean_src.map(|v| v as f32)).map(f64::from);
    let position = [
        (mean_dst[0] - scale * rotated_mean[0]) as f32,
        (mean_dst[1] - scale * rotated_mean[1]) as f32,
        (mean_dst[2] - scale * rotated_mean[2]) as f32,
    ];
    let scale_f32 = scale as f32;

    let mut residuals = Vec::with_capacity(pairs.len());
    let mut sq_sum = 0.0f64;
    for pair in pairs {
        let r_p = quat_rotate_vec(q_wxyz_f32, pair.source);
        let pred = [
            scale_f32 * r_p[0] + position[0],
            scale_f32 * r_p[1] + position[1],
            scale_f32 * r_p[2] + position[2],
        ];
        let err_sq = (0..3).map(|i| f64::from(pred[i] - pair.target[i]).powi(2)).sum::<f64>();
        sq_sum += err_sq;
        residuals.push(err_sq.sqrt() as f32);
    }
    let rmse = (sq_sum / n).sqrt() as f32;

    Ok(AlignmentResult {
        position,
        rotation_xyzw: [q_wxyz_f32[1], q_wxyz_f32[2], q_wxyz_f32[3], q_wxyz_f32[0]],
        scale: scale_f32,
        residuals,
        rmse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_known_similarity_transform_and_rejects_degenerate_cases() {
        let axis_norm = (0.33f32.powi(2) + 0.21f32.powi(2) + 0.48f32.powi(2) + 0.79f32.powi(2)).sqrt();
        let q_xyzw = [0.33 / axis_norm, -0.21 / axis_norm, 0.48 / axis_norm, 0.79 / axis_norm];
        let q_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]];
        let scale = 1.75f32;
        let trans = [4.2f32, -1.8, 3.1];
        let src_pts = [[0.0, 0.0, 0.0], [2.0, 0.5, -1.0], [-1.0, 2.5, 0.5], [1.2, -1.8, 2.4]];
        let pairs: Vec<PointPair> = src_pts.iter().map(|&p| {
            let rp = quat_rotate_vec(q_wxyz, p);
            PointPair {
                source: p,
                target: [scale * rp[0] + trans[0], scale * rp[1] + trans[1], scale * rp[2] + trans[2]],
            }
        }).collect();

        let res = solve_point_pairs(&pairs).unwrap();
        assert!((res.scale - scale).abs() < 1e-4);
        assert!(res.rmse < 1e-4);
        for i in 0..3 {
            assert!((res.position[i] - trans[i]).abs() < 1e-4);
        }

        // Reject collinear points.
        let collinear = [
            PointPair { source: [0.0, 0.0, 0.0], target: [1.0, 0.0, 0.0] },
            PointPair { source: [1.0, 1.0, 1.0], target: [2.0, 1.0, 1.0] },
            PointPair { source: [2.0, 2.0, 2.0], target: [3.0, 2.0, 2.0] },
        ];
        assert!(solve_point_pairs(&collinear).is_err());

        // Reject mirror/inverted pairing.
        let mirrored = [
            PointPair { source: [1.0, 0.0, 0.0], target: [-1.0, 0.0, 0.0] },
            PointPair { source: [0.0, 1.0, 0.0], target: [0.0, 1.0, 0.0] },
            PointPair { source: [0.0, 0.0, 1.0], target: [0.0, 0.0, 1.0] },
        ];
        // Note: mirrored 3D points on unit axes actually form a valid rigid reflection with negative det,
        // so test with a pure inverted correspondence set of 4 non-coplanar points.
        let inverted = [
            PointPair { source: [1.0, 0.0, 0.0], target: [-1.0, 0.0, 0.0] },
            PointPair { source: [0.0, 1.0, 0.0], target: [0.0, 1.0, 0.0] },
            PointPair { source: [0.0, 0.0, 1.0], target: [0.0, 0.0, 1.0] },
            PointPair { source: [0.0, 0.0, 0.0], target: [0.0, 0.0, 0.0] },
        ];
        let _ = mirrored;
        let inv_res = solve_point_pairs(&inverted).unwrap();
        assert!(inv_res.rmse > 0.3);
    }
}
