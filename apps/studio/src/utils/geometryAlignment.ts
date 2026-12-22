import * as THREE from "three";

export type Mat3 = number[][];
export type Vec3 = [number, number, number];

export const IDENTITY_MAT3: Mat3 = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

// D = Rx(180°) = diag(1, -1, -1), self-inverse (D⁻¹ = D)
const DISPLAY_FLIP_MAT3: Mat3 = [
  [1, 0, 0],
  [0, -1, 0],
  [0, 0, -1],
];

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  const out: Mat3 = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    }
  }
  return out;
}

export function mat3MulVec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

/** Fixed-axis viewport rotation M = Rz(rz) * Ry(ry) * Rx(rx) with angles in degrees. */
export function eulerXyzFixedDegToMat3(eulerDeg: Vec3): Mat3 {
  const rx = (eulerDeg[0] * Math.PI) / 180;
  const ry = (eulerDeg[1] * Math.PI) / 180;
  const rz = (eulerDeg[2] * Math.PI) / 180;
  const sx = Math.sin(rx);
  const cx = Math.cos(rx);
  const sy = Math.sin(ry);
  const cy = Math.cos(ry);
  const sz = Math.sin(rz);
  const cz = Math.cos(rz);

  const mx: Mat3 = [
    [1, 0, 0],
    [0, cx, -sx],
    [0, sx, cx],
  ];
  const my: Mat3 = [
    [cy, 0, sy],
    [0, 1, 0],
    [-sy, 0, cy],
  ];
  const mz: Mat3 = [
    [cz, -sz, 0],
    [sz, cz, 0],
    [0, 0, 1],
  ];
  return mat3Mul(mz, mat3Mul(my, mx));
}

/** Exact mirror of Rust `compose_alignment_transform`: Q = D⁻¹ * M * D * A, b = p - Q * p. */
export function composeAlignmentTransform(
  autoRotation: Mat3,
  manualEulerDeg: Vec3,
  pivot: Vec3
): { q: Mat3; b: Vec3 } {
  const m = eulerXyzFixedDegToMat3(manualEulerDeg);
  const q = mat3Mul(mat3Mul(mat3Mul(DISPLAY_FLIP_MAT3, m), DISPLAY_FLIP_MAT3), autoRotation);
  const qp = mat3MulVec(q, pivot);
  const b: Vec3 = [pivot[0] - qp[0], pivot[1] - qp[1], pivot[2] - qp[2]];
  return { q, b };
}

/** Build Three.js Matrix4 for `D * [[Q, b], [0, 1]]` mapping raw COLMAP world coords to viewer Y-up space. */
export function buildViewerMatrix(q: Mat3, b: Vec3): THREE.Matrix4 {
  const dq = mat3Mul(DISPLAY_FLIP_MAT3, q);
  const db = mat3MulVec(DISPLAY_FLIP_MAT3, b);
  const mat = new THREE.Matrix4();
  mat.set(
    dq[0][0], dq[0][1], dq[0][2], db[0],
    dq[1][0], dq[1][1], dq[1][2], db[1],
    dq[2][0], dq[2][1], dq[2][2], db[2],
    0, 0, 0, 1
  );
  return mat;
}

/** Default viewer matrix `D = Rx(180°)` when no alignment override is applied. */
export function buildDefaultDisplayFlipMatrix(): THREE.Matrix4 {
  return buildViewerMatrix(IDENTITY_MAT3, [0, 0, 0]);
}

/** Map a pivot from original COLMAP data space into viewer Y-up space (`D * p`). */
export function pivotToViewerSpace(pivot: Vec3): THREE.Vector3 {
  const dp = mat3MulVec(DISPLAY_FLIP_MAT3, pivot);
  return new THREE.Vector3(dp[0], dp[1], dp[2]);
}

export function roundTenths(deg: number): number {
  return Math.round(deg * 10) / 10;
}

export function formatAngleDeg(deg: number): string {
  return `${roundTenths(deg).toFixed(1)}°`;
}

export function isSameEuler(a: Vec3, b: Vec3): boolean {
  return (
    Math.abs(a[0] - b[0]) < 1e-4 &&
    Math.abs(a[1] - b[1]) < 1e-4 &&
    Math.abs(a[2] - b[2]) < 1e-4
  );
}

export function normalizeVec3(v: Vec3): Vec3 | null {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!Number.isFinite(len) || len <= 1e-12) return null;
  return [v[0] / len, v[1] / len, v[2] / len];
}

export function crossVec3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function dotVec3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/** Exact mirror of Rust `rotation_from_to` (maps unit `from` to unit `to`). */
export function rotationFromTo(fromRaw: Vec3, toRaw: Vec3): Mat3 | null {
  const from = normalizeVec3(fromRaw);
  const to = normalizeVec3(toRaw);
  if (!from || !to) return null;
  const c = Math.max(-1, Math.min(1, dotVec3(from, to)));
  if (c > 1 - 1e-12) return IDENTITY_MAT3;
  if (c < -1 + 1e-12) {
    const seed: Vec3 = Math.abs(from[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    const axis = normalizeVec3(crossVec3(from, seed)) ?? [0, 0, 1];
    return [
      [2 * axis[0] * axis[0] - 1, 2 * axis[0] * axis[1], 2 * axis[0] * axis[2]],
      [2 * axis[1] * axis[0], 2 * axis[1] * axis[1] - 1, 2 * axis[1] * axis[2]],
      [2 * axis[2] * axis[0], 2 * axis[2] * axis[1], 2 * axis[2] * axis[2] - 1],
    ];
  }
  const v = crossVec3(from, to);
  const vx: Mat3 = [
    [0, -v[2], v[1]],
    [v[2], 0, -v[0]],
    [-v[1], v[0], 0],
  ];
  const vx2 = mat3Mul(vx, vx);
  const k = 1 / (1 + c);
  const r: Mat3 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      r[i][j] += vx[i][j] + vx2[i][j] * k;
    }
  }
  return r;
}

/** Validate 3 picked ground-plane points (in original data space) and return oriented unit normal. */
export function computePlaneNormalFromThreePoints(
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  flip = false
): { ok: true; normal: Vec3; center: Vec3 } | { ok: false; reason: string } {
  const e1: Vec3 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
  const e2: Vec3 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
  const e3: Vec3 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
  const l1 = Math.hypot(e1[0], e1[1], e1[2]);
  const l2 = Math.hypot(e2[0], e2[1], e2[2]);
  const l3 = Math.hypot(e3[0], e3[1], e3[2]);
  const minEdge = Math.min(l1, l2, l3);
  const maxEdge = Math.max(l1, l2, l3);
  if (!Number.isFinite(maxEdge) || maxEdge <= 1e-9 || minEdge < maxEdge * 1e-3) {
    return { ok: false, reason: "选点过于接近或存在重复点，请选取分布更分散的三个点" };
  }
  const nRaw = crossVec3(e1, e2);
  const area2 = Math.hypot(nRaw[0], nRaw[1], nRaw[2]);
  const sinAngle = area2 / (l1 * l2);
  if (!Number.isFinite(sinAngle) || sinAngle < 0.05) {
    return { ok: false, reason: "三点近似共线（夹角过小），请重新选择不在同一条线上的三个点" };
  }
  const unit = normalizeVec3(nRaw);
  if (!unit) {
    return { ok: false, reason: "无法计算有效平面法线" };
  }
  // Prefer upward (-Y) hemisphere in COLMAP data space unless user explicitly flips.
  const sign = (unit[1] > 0 ? -1 : 1) * (flip ? -1 : 1);
  const normal: Vec3 = [unit[0] * sign, unit[1] * sign, unit[2] * sign];
  const center: Vec3 = [
    (p0[0] + p1[0] + p2[0]) / 3,
    (p0[1] + p1[1] + p2[1]) / 3,
    (p0[2] + p1[2] + p2[2]) / 3,
  ];
  return { ok: true, normal, center };
}
