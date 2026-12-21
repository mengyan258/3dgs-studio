import { Box3, Sphere, Vector3 } from "three";

export function getSampledPointSphere(
  pointCount: number,
  readPoint: (index: number, point: Vector3) => void,
): Sphere | null {
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  const point = new Vector3();
  // Bound sampling and percentile sorting for dense models and live updates.
  const stride = Math.max(1, Math.ceil(pointCount / 8192));
  for (let i = 0; i < pointCount; i += stride) {
    readPoint(i, point);
    const { x, y, z } = point;
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      xs.push(x);
      ys.push(y);
      zs.push(z);
    }
  }
  if (xs.length === 0) return null;

  // Trim the outer 2.5% on each axis without filtering rendered geometry.
  const lower = Math.floor(xs.length * 0.025);
  const upper = xs.length - 1 - lower;
  for (const axis of [xs, ys, zs]) axis.sort((a, b) => a - b);

  const bounds = new Box3(
    new Vector3(xs[lower], ys[lower], zs[lower]),
    new Vector3(xs[upper], ys[upper], zs[upper]),
  );
  const sphere = bounds.getBoundingSphere(new Sphere());
  if (sphere.radius === 0) sphere.radius = 0.5;
  return sphere;
}
