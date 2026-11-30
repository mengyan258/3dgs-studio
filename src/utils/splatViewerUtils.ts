import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { PlyBounds } from "../types";

export type CoordMode = "y-up" | "y-down" | "z-up";
export type ViewPreset = "iso" | "front" | "top" | "side";

export interface ViewerControlsLike {
  camera?: THREE.Camera;
  controls?: { target: THREE.Vector3; update: () => void };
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

export function attachWalkthroughControls(
  viewer: GaussianSplats3D.Viewer,
  isDisposed: () => boolean
): () => void {
  const pressedKeys = new Set<string>();
  let rafId = 0;

  const onKeyDown = (e: KeyboardEvent) => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    pressedKeys.add(e.code);
  };
  const onKeyUp = (e: KeyboardEvent) => {
    pressedKeys.delete(e.code);
  };
  const onBlur = () => pressedKeys.clear();

  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);

  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const upVec = new THREE.Vector3();
  const moveDelta = new THREE.Vector3();
  let lastTime = performance.now();

  const step = (now: number) => {
    if (isDisposed()) return;
    const dt = Math.min((now - lastTime) / 1000, 0.1);
    lastTime = now;

    if (pressedKeys.size > 0) {
      const v = viewer as unknown as ViewerControlsLike;
      if (v.camera && v.controls) {
        const speed =
          pressedKeys.has("ShiftLeft") || pressedKeys.has("ShiftRight") ? 4.5 : 1.5;
        v.camera.getWorldDirection(forward).normalize();
        upVec.copy(v.camera.up).normalize();
        right.crossVectors(forward, upVec).normalize();

        moveDelta.set(0, 0, 0);
        if (pressedKeys.has("KeyW") || pressedKeys.has("ArrowUp")) moveDelta.add(forward);
        if (pressedKeys.has("KeyS") || pressedKeys.has("ArrowDown")) moveDelta.sub(forward);
        if (pressedKeys.has("KeyD") || pressedKeys.has("ArrowRight")) moveDelta.add(right);
        if (pressedKeys.has("KeyA") || pressedKeys.has("ArrowLeft")) moveDelta.sub(right);
        if (pressedKeys.has("KeyE") || pressedKeys.has("Space")) moveDelta.add(upVec);
        if (pressedKeys.has("KeyQ") || pressedKeys.has("KeyC")) moveDelta.sub(upVec);

        if (moveDelta.lengthSq() > 0) {
          moveDelta.normalize().multiplyScalar(speed * dt);
          v.camera.position.add(moveDelta);
          v.controls.target.add(moveDelta);
          v.controls.update();
        }
      }
    }
    rafId = requestAnimationFrame(step);
  };

  rafId = requestAnimationFrame(step);

  return () => {
    cancelAnimationFrame(rafId);
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("blur", onBlur);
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
