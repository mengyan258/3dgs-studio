import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Camera,
  Crosshair,
  Eye,
  EyeOff,
  FolderOpen,
  Grid3x3,
  Info,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  Ruler,
  Trash2,
} from "lucide-react";
import { ColmapCameraPose, ColmapSparseSnapshot, ModelVersion, PlyStats } from "../types";
import {
  attachFirstPersonControls,
  setSplatNavigationScale,
  CoordMode,
  createSplatViewer,
  disposeSplatViewer,
  formatBytes,
  frameViewerToBounds,
  getCameraUpVec,
  getInitCameraPos,
  inferSceneFormat,
  initializeModelView,
  ViewerControlsLike,
  ViewPreset,
} from "../utils/splatViewerUtils";
import { useModelInitialView } from "../utils/useModelInitialView";
import { InitialViewControls } from "./InitialViewControls";

interface SceneViewportProps {
  projectDir: string;
  isTraining: boolean;
  exportDir: string;
  staticPort: number | null;
  activeModelPath: string;
  activeVersion: ModelVersion | null;
  colmapSnapshot: ColmapSparseSnapshot | null;
  onModelPathChange: (path: string) => void;
  onSystemLog: (msg: string) => void;
}

const BG_PRESETS = [
  { label: "深空黑", value: "#0b0f17" },
  { label: "石板灰", value: "#1e293b" },
  { label: "中性灰", value: "#64748b" },
  { label: "浅灰白", value: "#f1f5f9" },
];

interface PickedPoint {
  id: number;
  position: [number, number, number];
}

export const SceneViewport: React.FC<SceneViewportProps> = ({
  projectDir,
  isTraining,
  exportDir,
  staticPort,
  activeModelPath,
  activeVersion,
  colmapSnapshot,
  onModelPathChange,
  onSystemLog,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<GaussianSplats3D.Viewer | null>(null);
  const threeSceneRef = useRef<THREE.Scene | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const colmapGroupRef = useRef<THREE.Group | null>(null);
  const camHitMeshesRef = useRef<THREE.Mesh[]>([]);
  const measureGroupRef = useRef<THREE.Group | null>(null);

  const statsRef = useRef<PlyStats | null>(null);
  const hasFramedRef = useRef(false);
  const viewerReadyRef = useRef(false);

  const [stats, setStats] = useState<PlyStats | null>(null);
  const [loadingModel, setLoadingModel] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const initialViewController = useModelInitialView(projectDir, activeModelPath, onSystemLog);
  const {
    coordMode, setCoordMode, flipX180, setFlipX180, initialViewRef, ready: initialViewReady,
  } = initialViewController;
  const [bgColor, setBgColor] = useState("#0b0f17");
  const [showGrid, setShowGrid] = useState(true);
  const [showColmap, setShowColmap] = useState(true);
  const [selectedCamIdx, setSelectedCamIdx] = useState<number | null>(null);
  const [measureMode, setMeasureMode] = useState(false);
  const [pickedPoints, setPickedPoints] = useState<PickedPoint[]>([]);
  const [showInspector, setShowInspector] = useState(true);
  const [camFilter, setCamFilter] = useState("");
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);

  // Sync fullscreen state when Esc pressed
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  // Poll for latest exported .ply during training
  useEffect(() => {
    if (!isTraining || !exportDir) return;
    const timer = setInterval(async () => {
      try {
        const newest = await invoke<string | null>("get_latest_ply", { dir: exportDir });
        if (newest && newest !== activeModelPath) {
          onModelPathChange(newest);
          onSystemLog(`[Brush] 检测到新导出模型，自动刷新三维场景: ${newest}`);
        }
      } catch {
        // ignore
      }
    }, 4000);
    return () => clearInterval(timer);
  }, [isTraining, exportDir, activeModelPath, onModelPathChange, onSystemLog]);

  // Load PLY stats for inspection & framing
  useEffect(() => {
    let cancelled = false;
    hasFramedRef.current = false;
    setPickedPoints([]);
    setStats(null);
    statsRef.current = null;
    if (!activeModelPath || !activeModelPath.toLowerCase().endsWith(".ply")) {
      return;
    }
    invoke<PlyStats>("get_ply_stats", { path: activeModelPath })
      .then((s) => {
        if (cancelled) return;
        setStats(s);
        statsRef.current = s;
      })
      .catch((err) => {
        if (!cancelled) onSystemLog(`[Scene] 读取模型信息失败: ${String(err)}`);
      });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelPath, reloadNonce, onSystemLog]);

  // Mount GaussianSplats3D Viewer
  useEffect(() => {
    if (!activeModelPath || !staticPort || !containerRef.current || !initialViewReady) {
      return;
    }

    let disposed = false;
    let detachWalk: (() => void) | null = null;
    viewerReadyRef.current = false;
    hasFramedRef.current = false;
    setLoadingModel(true);
    setViewerError(null);

    const container = containerRef.current;

    const threeScene = new THREE.Scene();
    threeScene.background = new THREE.Color(bgColor);
    threeSceneRef.current = threeScene;

    const grid = new THREE.GridHelper(20, 20, 0x334155, 0x1e293b);
    grid.visible = showGrid;
    threeScene.add(grid);
    gridRef.current = grid;

    const colmapGroup = new THREE.Group();
    colmapGroup.rotation.x = flipX180 ? Math.PI : 0;
    threeScene.add(colmapGroup);
    colmapGroupRef.current = colmapGroup;

    const measureGroup = new THREE.Group();
    threeScene.add(measureGroup);
    measureGroupRef.current = measureGroup;

    const saved = initialViewRef.current;
    const initial = saved?.coordMode === coordMode && saved.flipX180 === flipX180 ? saved : null;
    const viewer = createSplatViewer(container, {
      threeScene,
      cameraUp: initial?.up ?? getCameraUpVec(coordMode),
      initialCameraPosition: initial?.position ?? getInitCameraPos(coordMode),
      initialCameraLookAt: initial?.target ?? [0, 0, 0],
      sharedMemoryForWorkers: false,
      selfDrivenMode: true,
      useBuiltInControls: false,
    });
    viewerRef.current = viewer;
    detachWalk = attachFirstPersonControls(viewer);

    const url = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
      activeModelPath
    )}&t=${reloadNonce}`;

    try {
      viewer
        .addSplatScene(url, {
          format: inferSceneFormat(activeModelPath),
          splatAlphaRemovalThreshold: 5,
          showLoadingUI: false,
          rotation: flipX180 ? [1, 0, 0, 0] : [0, 0, 0, 1],
        })
        .then(() => {
          if (!disposed) {
            viewer.start();
            const renderer = (viewer as unknown as { renderer?: THREE.WebGLRenderer }).renderer;
            if (renderer) {
              renderer.setClearColor(new THREE.Color(bgColor), 1.0);
            }
            setSplatNavigationScale(viewer);
            viewerReadyRef.current = true;
            hasFramedRef.current = initializeModelView(
              viewer, statsRef.current, coordMode, flipX180, initialViewRef.current
            );
            setLoadingModel(false);
          }
        })
        .catch((err: unknown) => {
          if (!disposed) {
            setLoadingModel(false);
            const msg = err instanceof Error ? err.message : String(err);
            setViewerError(`场景加载失败: ${msg}`);
            onSystemLog(`[Scene] 场景加载失败: ${msg}`);
          }
        });
    } catch (err: unknown) {
      if (!disposed) {
        setLoadingModel(false);
        const msg = err instanceof Error ? err.message : String(err);
        setViewerError(`场景加载异常: ${msg}`);
        onSystemLog(`[Scene] 场景加载异常: ${msg}`);
      }
    }

    return () => {
      disposed = true;
      viewerReadyRef.current = false;
      if (detachWalk) detachWalk();
      camHitMeshesRef.current = [];
      colmapGroupRef.current = null;
      measureGroupRef.current = null;
      gridRef.current = null;
      threeSceneRef.current = null;
      if (viewerRef.current) {
        const v = viewerRef.current;
        viewerRef.current = null;
        try {
          disposeSplatViewer(v);
        } catch {
          // ignore
        }
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModelPath, staticPort, coordMode, flipX180, reloadNonce, initialViewReady]);

  // Stats may arrive after the splats. Never let late auto-framing replace a saved view.
  useEffect(() => {
    if (viewerReadyRef.current && !hasFramedRef.current && stats) {
      hasFramedRef.current = initializeModelView(
        viewerRef.current, stats, coordMode, flipX180, initialViewRef.current
      );
    }
  }, [stats, loadingModel, coordMode, flipX180, initialViewRef]);

  // Live background & grid updates without reloading splats
  useEffect(() => {
    if (threeSceneRef.current) {
      threeSceneRef.current.background = new THREE.Color(bgColor);
    }
    const renderer = (viewerRef.current as unknown as { renderer?: THREE.WebGLRenderer } | null)
      ?.renderer;
    if (renderer) {
      renderer.setClearColor(new THREE.Color(bgColor), 1.0);
    }
  }, [bgColor]);

  useEffect(() => {
    if (gridRef.current) {
      gridRef.current.visible = showGrid;
    }
  }, [showGrid]);

  // Rebuild COLMAP camera frustum & trajectory overlay
  useEffect(() => {
    const group = colmapGroupRef.current;
    if (!group) return;

    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }
    camHitMeshesRef.current = [];

    group.rotation.x = flipX180 ? Math.PI : 0;
    group.visible = showColmap;

    if (!colmapSnapshot || colmapSnapshot.cameras.length === 0) return;

    const cams = colmapSnapshot.cameras;
    const box = new THREE.Box3();
    for (const c of cams) {
      box.expandByPoint(new THREE.Vector3(c.position[0], c.position[1], c.position[2]));
    }
    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    const radius = Math.max(sphere.radius, 1.0);
    const frustumDepth = THREE.MathUtils.clamp(radius * 0.055, 0.06, 0.65);

    const numCams = cams.length;
    const verts = new Float32Array(numCams * 16 * 3);
    const cols = new Float32Array(numCams * 16 * 3);
    const trajVerts = new Float32Array(numCams * 3);

    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    const v0 = new THREE.Vector3();
    const v1 = new THREE.Vector3();
    const v2 = new THREE.Vector3();
    const v3 = new THREE.Vector3();
    const v4 = new THREE.Vector3();
    let vOff = 0;

    const pushSeg = (a: THREE.Vector3, b: THREE.Vector3, r: number, g: number, bl: number) => {
      verts[vOff] = a.x;
      verts[vOff + 1] = a.y;
      verts[vOff + 2] = a.z;
      cols[vOff] = r;
      cols[vOff + 1] = g;
      cols[vOff + 2] = bl;

      verts[vOff + 3] = b.x;
      verts[vOff + 4] = b.y;
      verts[vOff + 5] = b.z;
      cols[vOff + 3] = r;
      cols[vOff + 4] = g;
      cols[vOff + 5] = bl;
      vOff += 6;
    };

    const hitGeo = new THREE.SphereGeometry(frustumDepth * 0.55, 8, 8);
    const hitMeshes: THREE.Mesh[] = [];

    cams.forEach((cam, idx) => {
      const isSelected = idx === selectedCamIdx;
      const r = isSelected ? 0.98 : 0.22;
      const g = isSelected ? 0.75 : 0.78;
      const b = isSelected ? 0.14 : 0.98;

      p.set(cam.position[0], cam.position[1], cam.position[2]);
      q.set(cam.quaternion[0], cam.quaternion[1], cam.quaternion[2], cam.quaternion[3]);

      trajVerts[idx * 3] = p.x;
      trajVerts[idx * 3 + 1] = p.y;
      trajVerts[idx * 3 + 2] = p.z;

      const halfH = Math.tan(cam.fovY * 0.5) * frustumDepth;
      const halfW = halfH * cam.aspect;

      v0.copy(p);
      v1.set(-halfW, -halfH, frustumDepth).applyQuaternion(q).add(p);
      v2.set(halfW, -halfH, frustumDepth).applyQuaternion(q).add(p);
      v3.set(halfW, halfH, frustumDepth).applyQuaternion(q).add(p);
      v4.set(-halfW, halfH, frustumDepth).applyQuaternion(q).add(p);

      pushSeg(v0, v1, r, g, b);
      pushSeg(v0, v2, r, g, b);
      pushSeg(v0, v3, r, g, b);
      pushSeg(v0, v4, r, g, b);
      pushSeg(v1, v2, r, g, b);
      pushSeg(v2, v3, r, g, b);
      pushSeg(v3, v4, r, g, b);
      pushSeg(v4, v1, r, g, b);

      const hitMat = new THREE.MeshBasicMaterial({
        color: isSelected ? 0xfbbf24 : 0x38bdf8,
        transparent: true,
        opacity: isSelected ? 0.85 : 0.25,
      });
      const hitMesh = new THREE.Mesh(hitGeo, hitMat);
      hitMesh.position.copy(p);
      hitMesh.userData = { camIdx: idx };
      group.add(hitMesh);
      hitMeshes.push(hitMesh);
    });

    camHitMeshesRef.current = hitMeshes;

    const frustumGeo = new THREE.BufferGeometry();
    frustumGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
    frustumGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    const frustumMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.85,
    });
    group.add(new THREE.LineSegments(frustumGeo, frustumMat));

    const trajGeo = new THREE.BufferGeometry();
    trajGeo.setAttribute("position", new THREE.BufferAttribute(trajVerts, 3));
    const trajMat = new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.6,
    });
    group.add(new THREE.Line(trajGeo, trajMat));
  }, [colmapSnapshot, showColmap, flipX180, selectedCamIdx, activeModelPath, reloadNonce]);

  // Rebuild 3D measurement markers & segments
  useEffect(() => {
    const group = measureGroupRef.current;
    if (!group) return;

    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }

    if (pickedPoints.length === 0) return;

    const dx = stats ? stats.maxX - stats.minX : 4;
    const dy = stats ? stats.maxY - stats.minY : 4;
    const dz = stats ? stats.maxZ - stats.minZ : 4;
    const markerRadius = THREE.MathUtils.clamp(
      Math.sqrt(dx * dx + dy * dy + dz * dz) * 0.008,
      0.015,
      0.15
    );

    const sphereGeo = new THREE.SphereGeometry(markerRadius, 14, 14);
    pickedPoints.forEach((pt, i) => {
      const mat = new THREE.MeshBasicMaterial({
        color: i === pickedPoints.length - 1 ? 0x22c55e : 0x38bdf8,
      });
      const mesh = new THREE.Mesh(sphereGeo, mat);
      mesh.position.set(pt.position[0], pt.position[1], pt.position[2]);
      group.add(mesh);
    });

    if (pickedPoints.length >= 2) {
      const lineVerts: number[] = [];
      for (let i = 0; i + 1 < pickedPoints.length; i += 2) {
        const a = pickedPoints[i].position;
        const b = pickedPoints[i + 1].position;
        lineVerts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      }
      if (lineVerts.length > 0) {
        const lineGeo = new THREE.BufferGeometry();
        lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(lineVerts, 3));
        const lineMat = new THREE.LineBasicMaterial({ color: 0xfacc15 });
        group.add(new THREE.LineSegments(lineGeo, lineMat));
      }
    }
  }, [pickedPoints, stats]);

  const jumpToColmapCamera = (cam: ColmapCameraPose, idx: number) => {
    const v = viewerRef.current as unknown as ViewerControlsLike | null;
    if (!v?.camera || !v?.controls) return;

    const p = new THREE.Vector3(cam.position[0], cam.position[1], cam.position[2]);
    const q = new THREE.Quaternion(
      cam.quaternion[0],
      cam.quaternion[1],
      cam.quaternion[2],
      cam.quaternion[3]
    );
    const lookDir = new THREE.Vector3(0, 0, 1).applyQuaternion(q).normalize();

    if (flipX180) {
      p.set(p.x, -p.y, -p.z);
      lookDir.set(lookDir.x, -lookDir.y, -lookDir.z);
    }

    const span = statsRef.current
      ? Math.max(
          statsRef.current.maxX - statsRef.current.minX,
          statsRef.current.maxY - statsRef.current.minY,
          statsRef.current.maxZ - statsRef.current.minZ,
          1.5
        )
      : 3.0;
    const targetDist = Math.max(span * 0.35, 1.0);

    v.camera.position.copy(p);
    v.controls.target.copy(p).addScaledVector(lookDir, targetDist);
    v.controls.update();
    setSelectedCamIdx(idx);
  };

  // Pointer click handler for (1) 3D measurement picking or (2) COLMAP frustum click
  const pointerDownPosRef = useRef<{ x: number; y: number } | null>(null);

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button === 0) {
      pointerDownPosRef.current = { x: e.clientX, y: e.clientY };
    }
  };

  const handleCanvasPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !pointerDownPosRef.current) return;
    const dx = e.clientX - pointerDownPosRef.current.x;
    const dy = e.clientY - pointerDownPosRef.current.y;
    pointerDownPosRef.current = null;
    if (Math.hypot(dx, dy) > 4) return;

    const viewer = viewerRef.current;
    const container = containerRef.current;
    const v = viewer as unknown as ViewerControlsLike | null;
    if (!viewer || !container || !v?.camera) return;
    if (v.controls?.didDrag) return;

    const rect = container.getBoundingClientRect();
    const screenX = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;

    // 1) Measurement / Coordinate Picking mode
    if (measureMode) {
      try {
        const viewerAny = viewer as unknown as {
          getSplatMesh?: () => unknown;
          raycaster?: {
            setFromCameraAndScreenPosition: (
              cam: THREE.Camera,
              pos: THREE.Vector2,
              dims: THREE.Vector2
            ) => void;
            intersectSplatMesh: (
              mesh: unknown,
              out?: Array<{ origin: THREE.Vector3; distance: number; splatIndex: number }>
            ) => Array<{ origin: THREE.Vector3; distance: number; splatIndex: number }>;
          };
        };
        const splatMesh = viewerAny.getSplatMesh?.();
        const raycaster = viewerAny.raycaster;
        if (!splatMesh || !raycaster) return;

        raycaster.setFromCameraAndScreenPosition(
          v.camera,
          new THREE.Vector2(screenX, screenY),
          new THREE.Vector2(rect.width, rect.height)
        );
        const hits = raycaster.intersectSplatMesh(splatMesh, []);
        if (hits && hits.length > 0) {
          // Prefer non-transparent splat hits if getSplatColor is available
          let chosen = hits[0];
          const meshWithColor = splatMesh as {
            getSplatColor?: (idx: number, out: THREE.Vector4) => void;
          };
          if (meshWithColor.getSplatColor) {
            const tmpC = new THREE.Vector4();
            for (const h of hits.slice(0, 30)) {
              meshWithColor.getSplatColor(h.splatIndex, tmpC);
              if (tmpC.w >= 25) {
                chosen = h;
                break;
              }
            }
          }
          const pt: [number, number, number] = [
            chosen.origin.x,
            chosen.origin.y,
            chosen.origin.z,
          ];
          setPickedPoints((prev) => [...prev, { id: Date.now() + prev.length, position: pt }]);
        }
      } catch (err) {
        onSystemLog(`[Measure] 拾取三维坐标失败: ${String(err)}`);
      }
      return;
    }

    // 2) Click COLMAP camera frustum sphere to jump to viewpoint
    if (showColmap && camHitMeshesRef.current.length > 0 && colmapSnapshot) {
      const ndc = new THREE.Vector2(
        (screenX / rect.width) * 2 - 1,
        -(screenY / rect.height) * 2 + 1
      );
      const rc = new THREE.Raycaster();
      rc.setFromCamera(ndc, v.camera);
      const hitList = rc.intersectObjects(camHitMeshesRef.current, false);
      if (hitList.length > 0) {
        const camIdx = hitList[0].object.userData?.camIdx as number | undefined;
        if (camIdx !== undefined && colmapSnapshot.cameras[camIdx]) {
          jumpToColmapCamera(colmapSnapshot.cameras[camIdx], camIdx);
        }
      }
    }
  };

  const handlePickModel = async () => {
    const selected = await open({
      multiple: false,
      filters: [{ name: "3D Gaussian Splatting", extensions: ["ply", "splat", "ksplat"] }],
    });
    if (typeof selected === "string") {
      onModelPathChange(selected);
    }
  };

  const handleToggleFullscreen = async () => {
    const el = panelRef.current;
    if (!el) return;
    try {
      if (!document.fullscreenElement) {
        await el.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // ignore if browser/webview blocks fullscreen
    }
  };

  const applyViewPreset = (preset: ViewPreset) => {
    setSelectedCamIdx(null);
    frameViewerToBounds(viewerRef.current, statsRef.current, coordMode, flipX180, preset);
  };

  const filteredCameras = useMemo(() => {
    if (!colmapSnapshot) return [];
    const q = camFilter.trim().toLowerCase();
    return colmapSnapshot.cameras
      .map((cam, idx) => ({ cam, idx }))
      .filter(({ cam }) => (!q ? true : cam.name.toLowerCase().includes(q)));
  }, [colmapSnapshot, camFilter]);

  const measurements = useMemo(() => {
    const pairs: {
      index: number;
      a: PickedPoint;
      b: PickedPoint;
      dist: number;
      dx: number;
      dy: number;
      dz: number;
    }[] = [];
    for (let i = 0; i + 1 < pickedPoints.length; i += 2) {
      const a = pickedPoints[i];
      const b = pickedPoints[i + 1];
      const dx = b.position[0] - a.position[0];
      const dy = b.position[1] - a.position[1];
      const dz = b.position[2] - a.position[2];
      pairs.push({
        index: pairs.length + 1,
        a,
        b,
        dist: Math.hypot(dx, dy, dz),
        dx,
        dy,
        dz,
      });
    }
    return pairs;
  }, [pickedPoints]);

  return (
    <div ref={panelRef} className="viewport-panel">
      <div className="viewport-toolbar">
        <div className="toolbar-actions" style={{ flexWrap: "wrap" }}>
          <button className="icon-btn" onClick={handlePickModel}>
            <FolderOpen size={14} /> 打开模型
          </button>
          <button
            className="icon-btn"
            onClick={() => setReloadNonce((n) => n + 1)}
            disabled={!activeModelPath}
            title="重新加载当前场景"
          >
            <RefreshCw size={14} /> 刷新
          </button>

          <div className="segmented" title="快捷视角预设">
            <button onClick={() => applyViewPreset("iso")} disabled={!activeModelPath}>
              等轴
            </button>
            <button onClick={() => applyViewPreset("front")} disabled={!activeModelPath}>
              正视
            </button>
            <button onClick={() => applyViewPreset("top")} disabled={!activeModelPath}>
              俯视
            </button>
            <button onClick={() => applyViewPreset("side")} disabled={!activeModelPath}>
              侧视
            </button>
          </div>

          <button
            className="icon-btn"
            onClick={() => applyViewPreset("iso")}
            disabled={!activeModelPath}
          >
            <RotateCcw size={14} /> 重置视角
          </button>
          <InitialViewControls
            controller={initialViewController}
            viewerRef={viewerRef}
            disabled={!activeModelPath || loadingModel || !!viewerError}
            onReturn={() => setSelectedCamIdx(null)}
          />
        </div>

        <div className="toolbar-actions" style={{ flexWrap: "wrap" }}>
          <select
            className="coord-select"
            value={coordMode}
            onChange={(e) => setCoordMode(e.target.value as CoordMode)}
            title="世界坐标系朝向"
          >
            <option value="y-down">COLMAP / Brush (Y↓)</option>
            <option value="y-up">Three.js (Y↑)</option>
            <option value="z-up">Z-Up (Z↑)</option>
          </select>

          <button
            className={`icon-btn ${flipX180 ? "active-btn" : ""}`}
            onClick={() => setFlipX180((f) => !f)}
            disabled={!activeModelPath}
            title="绕 X 轴旋转 180° 校正倒立"
          >
            翻转 180°
          </button>

          <div className="bg-swatch-group" title="切换场景背景色">
            {BG_PRESETS.map((bg) => (
              <button
                key={bg.value}
                type="button"
                className={`bg-swatch ${bgColor === bg.value ? "active" : ""}`}
                style={{ backgroundColor: bg.value }}
                title={bg.label}
                onClick={() => setBgColor(bg.value)}
              />
            ))}
          </div>

          <button
            className={`icon-btn ${showGrid ? "active-btn" : ""}`}
            onClick={() => setShowGrid((g) => !g)}
            title="显示/隐藏地面网格"
          >
            <Grid3x3 size={14} />
          </button>

          <button
            className={`icon-btn ${showColmap ? "active-btn" : ""}`}
            disabled={!colmapSnapshot}
            onClick={() => setShowColmap((s) => !s)}
            title={
              colmapSnapshot
                ? "叠加显示 COLMAP 相机视锥与轨迹（点击视锥可跳转视角）"
                : "暂无 COLMAP 稀疏位姿数据"
            }
          >
            {showColmap ? <Eye size={14} /> : <EyeOff size={14} />} 相机位姿
          </button>

          <button
            className={`icon-btn ${measureMode ? "active-btn" : ""}`}
            disabled={!activeModelPath}
            onClick={() => setMeasureMode((m) => !m)}
            title="开启后点击场景中的物体拾取三维坐标并两两测距"
          >
            <Ruler size={14} /> 空间测距
          </button>

          <button
            className={`icon-btn ${showInspector ? "active-btn" : ""}`}
            onClick={() => setShowInspector((s) => !s)}
            title="展开/收起模型质检与相机列表面板"
          >
            <Info size={14} /> 质检面板
          </button>

          <button
            className="icon-btn"
            onClick={handleToggleFullscreen}
            title={isFullscreen ? "退出全屏" : "沉浸全屏"}
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
        </div>
      </div>

      <div className="viewport-body split-workbench">
        <div
          className="preview-wrap"
          style={{ flex: 1, minWidth: 0, cursor: measureMode ? "crosshair" : "default" }}
          onPointerDown={handleCanvasPointerDown}
          onPointerUp={handleCanvasPointerUp}
        >
          <div ref={containerRef} className="three-canvas-host" tabIndex={0} />

          {activeModelPath && !loadingModel && !viewerError && (
            <div className="nav-hint">
              {measureMode ? (
                <>
                  <strong>测距拾取模式</strong>：左键点击三维场景拾取点（每两点计算距离） · 拖拽原地转头
                </>
              ) : (
                <>
                  <strong>第一人称</strong>：拖拽原地转头 · 滚轮前后移动 · 点击画布后 <strong>W/A/S/D</strong> 行走 ·{" "}
                  <strong>Q/E</strong> 升降 · <strong>Shift</strong> 加速
                  {colmapSnapshot && showColmap ? " · 点击蓝色相机视锥可跳转视角" : ""}
                </>
              )}
            </div>
          )}

          {/* Live Measurement HUD */}
          {(measureMode || pickedPoints.length > 0) && (
            <div className="measure-hud">
              <div className="measure-hud-header">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <Crosshair size={13} color="#38bdf8" />
                  <strong>空间测距 / 坐标拾取</strong>
                </span>
                {pickedPoints.length > 0 && (
                  <button
                    className="mini-btn"
                    onClick={() => setPickedPoints([])}
                    title="清空测距点"
                  >
                    <Trash2 size={11} /> 清空
                  </button>
                )}
              </div>
              {pickedPoints.length === 0 ? (
                <div className="measure-empty">请在三维场景中点击拾取第 1 个点…</div>
              ) : (
                <div className="measure-list">
                  {measurements.map((m) => (
                    <div key={m.index} className="measure-row">
                      <span>线段 #{m.index}</span>
                      <strong>{m.dist.toFixed(3)} 单位</strong>
                      <small>
                        Δ({m.dx.toFixed(2)}, {m.dy.toFixed(2)}, {m.dz.toFixed(2)})
                      </small>
                    </div>
                  ))}
                  {pickedPoints.length % 2 === 1 && (
                    <div className="measure-pending">
                      已选起点 (
                      {pickedPoints[pickedPoints.length - 1].position
                        .map((v) => v.toFixed(3))
                        .join(", ")}
                      )，请继续点击第 2 个点…
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {!activeModelPath && (
            <div className="empty-overlay">
              <p>
                {isTraining
                  ? "Brush 正在训练中，达到导出间隔后将自动加载最新场景..."
                  : "尚未加载 3DGS 三维场景"}
              </p>
              <button className="primary-btn" onClick={handlePickModel}>
                <FolderOpen size={15} /> 选择 .ply / .splat 模型文件
              </button>
            </div>
          )}
          {activeModelPath && (loadingModel || !initialViewReady) && (
            <div className="empty-overlay">
              <p>正在加载三维高斯场景...</p>
            </div>
          )}
          {viewerError && (
            <div className="empty-overlay error-text">
              <p>{viewerError}</p>
            </div>
          )}
        </div>

        {/* Right Side Scene Inspector & COLMAP Camera Navigator */}
        {showInspector && (
          <aside className="workbench-aside">
            <section className="aside-section">
              <div className="aside-title">
                <Info size={14} /> 模型版本与质检信息
              </div>
              <div className="kv-grid">
                <span>当前版本</span>
                <strong>{activeVersion ? activeVersion.name : "外部文件"}</strong>
                <span>训练引擎</span>
                <strong>{activeVersion ? activeVersion.engine : "-"}</strong>
                <span>训练步数</span>
                <strong>
                  {activeVersion && activeVersion.totalSteps > 0
                    ? activeVersion.totalSteps.toLocaleString()
                    : "-"}
                </strong>
                <span>最终 Loss</span>
                <strong>
                  {activeVersion?.finalLoss !== null && activeVersion?.finalLoss !== undefined
                    ? activeVersion.finalLoss.toFixed(4)
                    : "-"}
                </strong>
                <span>高斯点数</span>
                <strong>{stats ? stats.vertexCount.toLocaleString() : "-"}</strong>
                <span>文件大小</span>
                <strong>{stats ? formatBytes(stats.fileSizeBytes) : "-"}</strong>
                <span>PLY 格式</span>
                <strong>{stats ? stats.format : "-"}</strong>
                <span>包围盒尺寸</span>
                <strong>
                  {stats
                    ? `${(stats.maxX - stats.minX).toFixed(2)} × ${(
                        stats.maxY - stats.minY
                      ).toFixed(2)} × ${(stats.maxZ - stats.minZ).toFixed(2)}`
                    : "-"}
                </strong>
                <span>场景质心</span>
                <strong>
                  {stats ? stats.centroid.map((v) => v.toFixed(2)).join(", ") : "-"}
                </strong>
              </div>
              {activeModelPath && (
                <div className="path-caption" title={activeModelPath}>
                  {activeModelPath}
                </div>
              )}
            </section>

            <section className="aside-section" style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
              <div className="aside-title" style={{ justifyContent: "space-between" }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <Camera size={14} /> COLMAP 相机视角 ({colmapSnapshot?.cameras.length ?? 0})
                </span>
                {selectedCamIdx !== null && (
                  <button className="mini-btn" onClick={() => applyViewPreset("iso")}>
                    退出机位
                  </button>
                )}
              </div>

              {!colmapSnapshot || colmapSnapshot.cameras.length === 0 ? (
                <div className="empty-hint" style={{ padding: "12px 0" }}>
                  当前项目尚未包含 COLMAP 相机位姿数据，可在「03 重建工作流」运行稀疏重建后叠加查看。
                </div>
              ) : (
                <>
                  <input
                    className="cam-search-input"
                    value={camFilter}
                    onChange={(e) => setCamFilter(e.target.value)}
                    placeholder="筛选图像文件名..."
                  />
                  <div className="cam-pose-list">
                    {filteredCameras.map(({ cam, idx }) => (
                      <button
                        key={cam.imageId}
                        className={`cam-pose-item ${selectedCamIdx === idx ? "active" : ""}`}
                        onClick={() => jumpToColmapCamera(cam, idx)}
                        title="点击将三维视角跳转到该相机拍摄位置"
                      >
                        <span className="cam-pose-idx">#{idx + 1}</span>
                        <span className="cam-pose-name">{cam.name}</span>
                      </button>
                    ))}
                  </div>
                </>
              )}
            </section>
          </aside>
        )}
      </div>
    </div>
  );
};
