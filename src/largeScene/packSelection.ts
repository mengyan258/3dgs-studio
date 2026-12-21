import * as THREE from "three";

export interface RenderNode {
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  geometricError: number;
  children: number[];
  page: { sha256: string; length: string; pointCount: number };
}

export interface ScenePackView {
  revisionId: string;
  manifest: {
    root: number;
    finestPointCount: string;
    shDegree: number;
    nodes: RenderNode[];
  };
}

export const VISIBLE_POINTS = 96_000;
export const VISIBLE_BYTES = 24 * 1024 * 1024;
export const PAGE_CACHE_BYTES = 32 * 1024 * 1024;

export function selectPages(
  pack: ScenePackView["manifest"],
  camera: THREE.PerspectiveCamera,
  height: number,
  previous: readonly number[],
  unavailable: ReadonlySet<number>,
): number[] {
  const bounds = new THREE.Box3();
  const frustum = new THREE.Frustum().setFromProjectionMatrix(
    new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse),
  );
  const getBounds = (id: number) => {
    const node = pack.nodes[id];
    bounds.min.fromArray(node.boundsMin);
    bounds.max.fromArray(node.boundsMax);
    return bounds;
  };
  const focal = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.getEffectiveFOV()) / 2));
  const score = (id: number) =>
    (pack.nodes[id].geometricError * focal) / Math.max(camera.near, getBounds(id).distanceToPoint(camera.position));
  const frontier = new Set([pack.root]);
  const root = pack.nodes[pack.root].page;
  let points = root.pointCount;
  let bytes = Number(root.length);
  const pending = [pack.root];
  const previousPages = new Set(previous);
  while (pending.length) {
    pending.sort((a, b) => score(a) - score(b));
    const id = pending.pop()!;
    if (score(id) < (previousPages.has(id) ? 36 : 24)) continue;
    const parent = pack.nodes[id];
    const children = parent.children.filter((child) => frustum.intersectsBox(getBounds(child)));
    if (!children.length || children.some((child) => unavailable.has(child))) continue;
    const nextPoints = points - parent.page.pointCount +
      children.reduce((sum, child) => sum + pack.nodes[child].page.pointCount, 0);
    const nextBytes = bytes - Number(parent.page.length) +
      children.reduce((sum, child) => sum + Number(pack.nodes[child].page.length), 0);
    if (nextPoints > VISIBLE_POINTS || nextBytes > VISIBLE_BYTES) continue;
    frontier.delete(id);
    points = nextPoints;
    bytes = nextBytes;
    for (const child of children) {
      frontier.add(child);
      pending.push(child);
    }
  }
  return [...frontier].sort((a, b) => a - b);
}
