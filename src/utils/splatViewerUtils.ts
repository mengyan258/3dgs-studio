import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { ModelInitialView, PlyBounds } from "../types";
import { FirstPersonControls } from "./firstPersonControls";
import { getSampledPointSphere } from "./previewBounds";

export type CoordMode = "y-up" | "y-down" | "z-up";
export type ViewPreset = "iso" | "front" | "top" | "side";

export interface ViewerControlsLike {
  camera?: THREE.Camera;
  controls?: {
    target: THREE.Vector3;
    update: () => void;
    enableDamping?: boolean;
    enabled?: boolean;
    didDrag?: boolean;
    stop?: () => void;
  };
}

const viewerResources = new WeakMap<GaussianSplats3D.Viewer, {
  host: HTMLDivElement;
  renderer: THREE.WebGLRenderer;
  resizeObserver: ResizeObserver;
}>();

export function createSplatViewer(
  container: HTMLElement,
  options: GaussianSplats3D.ViewerOptions
): GaussianSplats3D.Viewer {
  // Own the renderer and an instance-specific host. The library's internal renderer
  // disposal assumes its root is a direct child of document.body, unlike React hosts.
  const host = document.createElement("div");
  host.style.width = "100%";
  host.style.height = "100%";
  container.replaceChildren(host);
  const renderer = new THREE.WebGLRenderer({ antialias: false, precision: "highp" });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setSize(host.clientWidth || 640, host.clientHeight || 400);
  renderer.setClearColor(0x000000, 0);
  host.appendChild(renderer.domElement);
  let viewer: GaussianSplats3D.Viewer;
  try {
    viewer = new GaussianSplats3D.Viewer({ ...options, rootElement: host, renderer });
  } catch (error) {
    renderer.dispose();
    host.remove();
    throw error;
  }
  const resizeObserver = new ResizeObserver(() => {
    if (!viewerResources.has(viewer) || host.clientWidth <= 0 || host.clientHeight <= 0) return;
    renderer.setSize(host.clientWidth, host.clientHeight);
    (viewer as unknown as { forceRenderNextFrame: () => void }).forceRenderNextFrame();
  });
  viewerResources.set(viewer, { host, renderer, resizeObserver });
  resizeObserver.observe(host);
  return viewer;
}

export async function disposeSplatViewer(viewer: GaussianSplats3D.Viewer) {
  const resources = viewerResources.get(viewer);
  viewerResources.delete(viewer);
  resources?.resizeObserver.disconnect();
  resources?.host.remove();
  try {
    viewer.stop();
    await viewer.dispose();
  } catch {
    // The renderer still owns resources if viewer disposal fails.
  } finally {
    resources?.renderer.dispose();
  }
}

export function captureModelInitialView(
  viewer: GaussianSplats3D.Viewer | null,
  coordMode: CoordMode,
  flipX180: boolean
): ModelInitialView | null {
  const v = viewer as unknown as ViewerControlsLike | null;
  if (!v?.camera || !v.controls || !(v.camera instanceof THREE.PerspectiveCamera)) return null;
  return {
    position: v.camera.position.toArray(),
    target: v.controls.target.toArray(),
    up: v.camera.up.toArray(),
    fov: v.camera.fov,
    zoom: v.camera.zoom,
    coordMode,
    flipX180,
  };
}

export function restoreModelInitialView(
  viewer: GaussianSplats3D.Viewer | null,
  view: ModelInitialView
): boolean {
  const v = viewer as unknown as ViewerControlsLike | null;
  if (!v?.camera || !v.controls) return false;
  v.controls.stop?.();
  // Drain pending orbit motion so it cannot displace the restored camera.
  const damping = v.controls.enableDamping;
  v.controls.enableDamping = false;
  v.controls.update();
  v.camera.up.fromArray(view.up);
  v.camera.position.fromArray(view.position);
  v.controls.target.fromArray(view.target);
  if (v.camera instanceof THREE.PerspectiveCamera) {
    v.camera.fov = view.fov;
    v.camera.zoom = view.zoom;
    v.camera.updateProjectionMatrix();
  }
  v.controls.update();
  v.controls.enableDamping = damping;
  return true;
}

export function initializeModelView(
  viewer: GaussianSplats3D.Viewer | null,
  bounds: PlyBounds | null,
  coordMode: CoordMode,
  flipX180: boolean,
  savedView: ModelInitialView | null
): boolean {
  if (savedView && savedView.coordMode === coordMode && savedView.flipX180 === flipX180) {
    return restoreModelInitialView(viewer, savedView);
  }
  if (!bounds) return false;
  frameViewerToBounds(viewer, bounds, coordMode, flipX180);
  return true;
}

export function setSplatNavigationScale(viewer: GaussianSplats3D.Viewer) {
  const { controls, getSplatMesh } = viewer as unknown as ViewerControlsLike & {
    getSplatMesh?: () => {
      getSplatCount: () => number;
      getSplatCenter: (index: number, point: THREE.Vector3) => void;
    };
  };
  if (!(controls instanceof FirstPersonControls) || !getSplatMesh) return;
  const mesh = getSplatMesh.call(viewer);
  const sphere = getSampledPointSphere(mesh.getSplatCount(), (index, point) => {
    mesh.getSplatCenter(index, point);
  });
  if (sphere) controls.setSceneRadius(sphere.radius);
}

export function inferSceneFormat(path: string): number {
  const lower = path.toLowerCase();
  if (lower.endsWith(".splat")) return GaussianSplats3D.SceneFormat.Splat;
  if (lower.endsWith(".ksplat")) return GaussianSplats3D.SceneFormat.KSplat;
  if (lower.endsWith(".spz")) return GaussianSplats3D.SceneFormat.Spz;
  return GaussianSplats3D.SceneFormat.Ply;
}

export function getCameraUpVec(coordMode: CoordMode): [number, number, number] {
  if (coordMode === "z-up") return [0, 0, 1];
  if (coordMode === "y-down") return [0, -1, 0];
  return [0, 1, 0];
}

export function getInitCameraPos(coordMode: CoordMode): [number, number, number] {
  if (coordMode === "z-up") return [0, -4, 1.5];
  if (coordMode === "y-down") return [0, -2, 4];
  return [0, 1.5, 4];
}

export function frameViewerToBounds(
  viewer: GaussianSplats3D.Viewer | null,
  b: Pick<PlyBounds, "minX" | "maxX" | "minY" | "maxY" | "minZ" | "maxZ"> | null,
  coordMode: CoordMode,
  flipX180: boolean,
  preset: ViewPreset = "iso"
) {
  const v = viewer as unknown as ViewerControlsLike | null;
  if (!v?.camera || !v?.controls) return;
  v.controls.stop?.();
  if (!b) {
    const [ix, iy, iz] = getInitCameraPos(coordMode);
    v.camera.position.set(ix, iy, iz);
    v.controls.target.set(0, 0, 0);
    v.controls.update();
    return;
  }

  const cx = (b.minX + b.maxX) * 0.5;
  const rawCy = (b.minY + b.maxY) * 0.5;
  const rawCz = (b.minZ + b.maxZ) * 0.5;
  const cy = flipX180 ? -rawCy : rawCy;
  const cz = flipX180 ? -rawCz : rawCz;

  const dx = b.maxX - b.minX;
  const dy = b.maxY - b.minY;
  const dz = b.maxZ - b.minZ;
  const radius = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.5, 0.8);
  const signY = coordMode === "y-down" ? -1 : 1;

  v.controls.target.set(cx, cy, cz);

  if (preset === "front") {
    if (coordMode === "z-up") {
      v.camera.position.set(cx, cy - radius * 1.6, cz);
    } else {
      v.camera.position.set(cx, cy, cz + radius * 1.6);
    }
  } else if (preset === "top") {
    if (coordMode === "z-up") {
      v.camera.position.set(cx, cy - 0.01, cz + radius * 1.7);
    } else {
      v.camera.position.set(cx, cy + signY * radius * 1.7, cz + 0.01);
    }
  } else if (preset === "side") {
    v.camera.position.set(cx + radius * 1.6, cy, cz);
  } else {
    if (coordMode === "z-up") {
      v.camera.position.set(cx + radius * 0.85, cy - radius * 1.25, cz + radius * 0.6);
    } else {
      v.camera.position.set(cx + radius * 0.6, cy + signY * radius * 0.45, cz + radius * 1.35);
    }
  }
  v.controls.update();
}

export function attachFirstPersonControls(viewer: GaussianSplats3D.Viewer): () => void {
  const v = viewer as unknown as ViewerControlsLike & { renderer?: THREE.WebGLRenderer };
  if (!v.camera || !v.renderer) return () => {};
  const direction = v.camera.getWorldDirection(new THREE.Vector3());
  const target = v.camera.position.clone().add(direction);
  const controls = new FirstPersonControls(v.camera, v.renderer.domElement, target);
  v.controls = controls;
  return () => {
    controls.dispose();
    if (v.controls === controls) v.controls = undefined;
  };
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
}
