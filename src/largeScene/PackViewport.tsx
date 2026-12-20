import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { SceneFormat, Viewer } from "@mkkellogg/gaussian-splats-3d";
import * as THREE from "three";
import { createSplatViewer, disposeSplatViewer, ViewerControlsLike } from "../utils/splatViewerUtils";
import { PAGE_CACHE_BYTES, ScenePackView, selectPages } from "./packSelection";

interface Layer {
  host: HTMLDivElement;
  viewer: Viewer;
}

function removeLayer(layer: Layer) {
  layer.host.remove();
  return disposeSplatViewer(layer.viewer);
}

export function PackViewport({ projectDir, pack }: { projectDir: string; pack: ScenePackView }) {
  const root = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState("正在读取根层");
  const [error, setError] = useState("");
  const [cadence, setCadence] = useState("");

  useEffect(() => {
    const container = root.current;
    if (!container) return;
    const model = pack.manifest;
    const startNode = model.nodes[model.root];
    const target = new THREE.Vector3().fromArray(startNode.boundsMin)
      .lerp(new THREE.Vector3().fromArray(startNode.boundsMax), 0.5);
    const extent = Math.max(0.1, new THREE.Vector3().fromArray(startNode.boundsMin)
      .distanceTo(new THREE.Vector3().fromArray(startNode.boundsMax)));
    const cache = new Map<string, ArrayBuffer>();
    const blocked = new Set<number>();
    let cacheBytes = 0;
    let displayed: number[] = [];
    let active: Layer | undefined;
    let pending: Layer | undefined;
    let disposed = false;
    let inFlight = false;
    let longestBuild = 0;
    let transitions = 0;
    let frame = 0;
    let lastFrame = 0;
    let lastMeter = performance.now();
    const frameIntervals: number[] = [];
    let blankFrames = 0;

    const measure = (timestamp: number) => {
      if (!active) {
        blankFrames += 1;
      } else if (lastFrame && !document.hidden) {
        frameIntervals.push(timestamp - lastFrame);
      }
      lastFrame = timestamp;
      if (timestamp - lastMeter >= 1000) {
        const sorted = frameIntervals.splice(0).sort((a, b) => a - b);
        const p95 = sorted[Math.max(0, Math.ceil(sorted.length * 0.95) - 1)];
        setCadence(`画面刷新间隔 P95 ${p95 === undefined ? "—" : p95.toFixed(1) + " ms"} · 根页就绪前 ${blankFrames} 帧`);
        lastMeter = timestamp;
      }
      frame = requestAnimationFrame(measure);
    };

    const choose = () => {
      const camera = (active?.viewer as ViewerControlsLike | undefined)?.camera;
      if (!(camera instanceof THREE.PerspectiveCamera)) return [model.root];
      camera.updateMatrixWorld();
      return selectPages(model, camera, container.clientHeight, displayed, blocked);
    };
    const same = (a: number[], b: number[]) => a.length === b.length && a.every((id, i) => id === b[i]);
    const fetchPage = async (id: number) => {
      const page = model.nodes[id].page;
      const key = page.sha256;
      const existing = cache.get(key);
      if (existing) {
        cache.delete(key);
        cache.set(key, existing);
        return existing;
      }
      let bytes: ArrayBuffer;
      try {
        bytes = await invoke<ArrayBuffer>("ls_read_scene_page", {
          projectDir, revisionId: pack.revisionId, node: id,
        });
        if (!(bytes instanceof ArrayBuffer) || bytes.byteLength !== Number(page.length)) {
          throw new Error("场景页响应长度错误");
        }
      } catch (e) {
        blocked.add(id);
        throw e;
      }
      while (cacheBytes + bytes.byteLength > PAGE_CACHE_BYTES && cache.size > 0) {
        const oldest = cache.keys().next().value!;
        cacheBytes -= cache.get(oldest)!.byteLength;
        cache.delete(oldest);
      }
      cache.set(key, bytes);
      cacheBytes += bytes.byteLength;
      return bytes;
    };

    const update = async () => {
      if (disposed || inFlight) return;
      const selection = choose();
      if (same(selection, displayed) || selection.some((id) => blocked.has(id))) return;
      inFlight = true;
      const startTime = performance.now();
      const urls: string[] = [];
      let stagingHost: HTMLDivElement | undefined;
      try {
        for (const id of selection) {
          if (disposed || !same(selection, choose())) return;
          urls.push(URL.createObjectURL(new Blob([await fetchPage(id)], { type: "application/octet-stream" })));
        }
        if (disposed || !same(selection, choose())) return;
        const before = active?.viewer as ViewerControlsLike | undefined;
        const host = document.createElement("div");
        stagingHost = host;
        host.className = "ls-pack-layer";
        host.style.visibility = "hidden";
        container.appendChild(host);
        const viewer = createSplatViewer(host, {
          sharedMemoryForWorkers: false, integerBasedSort: false, gpuAcceleratedSort: false,
          sphericalHarmonicsDegree: Math.min(model.shDegree, 2),
          cameraUp: [0, -1, 0],
          initialCameraPosition: before?.camera?.position.toArray() ??
            target.clone().add(new THREE.Vector3(0.55, -0.55, -0.7).multiplyScalar(extent)).toArray(),
          initialCameraLookAt: before?.controls?.target.toArray() ?? target.toArray(),
        });
        pending = { host, viewer };
        await viewer.addSplatScenes(urls.map((path) => ({ path, format: SceneFormat.Ply, splatAlphaRemovalThreshold: 0 })), false);
        if (disposed || !same(selection, choose())) return;
        const now = active?.viewer as ViewerControlsLike | undefined;
        const next = viewer as ViewerControlsLike;
        if (now?.camera && now.controls && next.camera && next.controls) {
          next.camera.position.copy(now.camera.position);
          next.controls.target.copy(now.controls.target);
          next.controls.update();
        }
        viewer.start();
        host.style.visibility = "";
        const old = active;
        active = pending;
        pending = undefined;
        displayed = selection;
        if (old) await removeLayer(old);
        if (disposed) return;
        transitions += 1;
        longestBuild = Math.max(longestBuild, performance.now() - startTime);
        const count = selection.reduce((sum, id) => sum + model.nodes[id].page.pointCount, 0);
        setStatus(`当前 ${count.toLocaleString()} / ${model.finestPointCount} 点 · ${selection.length} 页 · CPU 页缓存 ${(cacheBytes / 1048576).toFixed(1)} MiB · ${transitions} 次切换 · 最慢加载 ${Math.round(longestBuild)} ms`);
        setError(blocked.size ? "部分页读取失败，已保留可用父层。" : "");
      } catch (e) {
        for (const id of selection) {
          if (!displayed.includes(id)) blocked.add(id);
        }
        if (!disposed) setError(`${active ? "保留当前层" : "无法打开根层"}。 ${String(e)}`);
      } finally {
        urls.forEach(URL.revokeObjectURL);
        if (pending) {
          const unused = pending;
          pending = undefined;
          await removeLayer(unused);
        } else if (stagingHost && active?.host !== stagingHost) {
          stagingHost.remove();
        }
        inFlight = false;
      }
    };
    setError("");
    setStatus("正在读取根层");
    setCadence("");
    frame = requestAnimationFrame(measure);
    void update();
    const timer = window.setInterval(() => void update(), 250);
    return () => {
      disposed = true;
      window.clearInterval(timer);
      cancelAnimationFrame(frame);
      cache.clear();
      if (active) void removeLayer(active);
      if (pending) {
        void removeLayer(pending);
        pending = undefined;
      }
    };
  }, [projectDir, pack]);

  return <div className="ls-pack">
    <div ref={root} className="ls-pack-canvas" />
    <p className="muted">{status}</p>
    {cadence && <p className="muted">{cadence}</p>}
    {error && <p className="error-text" role="alert">{error}</p>}
  </div>;
}
