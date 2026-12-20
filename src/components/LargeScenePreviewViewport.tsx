import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { FirstPersonControls } from "../utils/firstPersonControls";
import { DeliveryPanel } from "../largeScene/DeliveryPanel";
import { MaskOverlayCanvas } from "../largeScene/MaskOverlayCanvas";
import { QueuePanel } from "../largeScene/QueuePanel";
import { CalibrationPanel } from "../largeScene/CalibrationPanel";
import {
  AlertTriangle,
  Box,
  Compass,
  Cpu,
  Eye,
  EyeOff,
  GitCompare,
  Layers,
  ListChecks,
  Maximize2,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import {
  Bounds3DDto,
  LargeSceneAnalysisResult,
  LargeSceneTrialReport,
  LsCrossBoundarySideDto,
  LsImageDecisionDto,
  LsParentRunSummary,
  LsQueueSnapshot,
  LsResumeBlockOverride,
} from "../types";

interface LargeScenePreviewViewportProps {
  projectDir: string;
  staticPort: number | null;
  analysis: LargeSceneAnalysisResult | null;
  trialReport: LargeSceneTrialReport | null;
  queueSnapshot: LsQueueSnapshot | null;
  parentRuns: LsParentRunSummary[];
  queueBusy: boolean;
  isAnalyzing: boolean;
  isRunningTrial: boolean;
  isAnalysisStale: boolean;
  onReanalyze: () => void;
  onCancelPreview: () => void;
  onSelectParentRun: (runId: string) => void;
  onPauseQueue: () => void;
  onResumePausedQueue: () => void;
  onStopAndSaveQueue: () => void;
  onResumeUnfinishedQueue: (overrides?: LsResumeBlockOverride[]) => void;
  onRetrainPrepared: (runId: string) => void;
}

type LsSubTab = "viewport" | "cross-boundary" | "calibration" | "queue" | "delivery";
type ImageFilterMode = "cross" | "all" | "block0" | "block1" | "warnings";

const BLOCK_COLORS = [0x38bdf8, 0xf59e0b, 0xa78bfa, 0x34d399];

function buildBoxEdgesSegments(bounds: Bounds3DDto): Float32Array {
  const [x0, y0, z0] = bounds.min;
  const [x1, y1, z1] = bounds.max;
  const p = [
    [x0, y0, z0],
    [x1, y0, z0],
    [x1, y1, z0],
    [x0, y1, z0],
    [x0, y0, z1],
    [x1, y0, z1],
    [x1, y1, z1],
    [x0, y1, z1],
  ];
  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];
  const out = new Float32Array(edges.length * 6);
  edges.forEach(([a, b], idx) => {
    out[idx * 6 + 0] = p[a][0];
    out[idx * 6 + 1] = p[a][1];
    out[idx * 6 + 2] = p[a][2];
    out[idx * 6 + 3] = p[b][0];
    out[idx * 6 + 4] = p[b][1];
    out[idx * 6 + 5] = p[b][2];
  });
  return out;
}

export const LargeScenePreviewViewport: React.FC<LargeScenePreviewViewportProps> = ({
  projectDir,
  staticPort,
  analysis,
  trialReport,
  queueSnapshot,
  parentRuns,
  queueBusy,
  isAnalyzing,
  isRunningTrial,
  isAnalysisStale,
  onReanalyze,
  onCancelPreview,
  onSelectParentRun,
  onPauseQueue,
  onResumePausedQueue,
  onStopAndSaveQueue,
  onResumeUnfinishedQueue,
  onRetrainPrepared,
}) => {
  const [subTab, setSubTab] = useState<LsSubTab>("viewport");
  const [selectedBlockFilter, setSelectedBlockFilter] = useState<string>("all");
  const [selectedImageId, setSelectedImageId] = useState<number | null>(null);
  const [imageFilterMode, setImageFilterMode] = useState<ImageFilterMode>("cross");
  const [showMaskOverlay, setShowMaskOverlay] = useState<boolean>(true);
  const [maskOpacity, setMaskOpacity] = useState<number>(0.65);

  const [showFrustums, setShowFrustums] = useState<boolean>(true);
  const [showTrajectory, setShowTrajectory] = useState<boolean>(true);
  const [showOverlapBoxes, setShowOverlapBoxes] = useState<boolean>(true);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<FirstPersonControls | null>(null);
  const worldGroupRef = useRef<THREE.Group | null>(null);
  const dynamicGroupRef = useRef<THREE.Group | null>(null);
  const centerRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 0));
  const radiusRef = useRef<number>(4);

  // Switch automatically to calibration report when a new trial finishes.
  useEffect(() => {
    if (trialReport) {
      setSubTab("calibration");
    }
  }, [trialReport?.trialId]);

  // Switch automatically to queue tab when a formal LS run starts or becomes active.
  useEffect(() => {
    if (queueSnapshot && (queueSnapshot.status === "preparing" || queueSnapshot.status === "running")) {
      setSubTab("queue");
    }
  }, [queueSnapshot?.runId, queueSnapshot?.status]);

  // Auto-select first cross-boundary image when analysis updates.
  useEffect(() => {
    if (!analysis) {
      setSelectedImageId(null);
      return;
    }
    if (analysis.crossBoundaryImages.length > 0) {
      const stillValid = analysis.crossBoundaryImages.some((c) => c.imageId === selectedImageId);
      if (!stillValid) {
        setSelectedImageId(analysis.crossBoundaryImages[0].imageId);
      }
    } else if (analysis.cameras.length > 0) {
      setSelectedImageId(analysis.cameras[0].imageId);
    }
  }, [analysis]);

  // Initialize Three.js scene once for the 3D viewport tab.
  useEffect(() => {
    if (subTab !== "viewport") return;
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0b0f17");

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 400;
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.01, 5000);
    camera.position.set(4, 3, 5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const controls = new FirstPersonControls(camera, renderer.domElement);
    const grid = new THREE.GridHelper(24, 24, 0x1e293b, 0x141c2b);
    scene.add(grid);

    const worldGroup = new THREE.Group();
    worldGroup.rotation.x = Math.PI;
    scene.add(worldGroup);

    const dynamicGroup = new THREE.Group();
    worldGroup.add(dynamicGroup);

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    worldGroupRef.current = worldGroup;
    dynamicGroupRef.current = dynamicGroup;

    const ro = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    ro.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      controlsRef.current = null;
      cameraRef.current = null;
      dynamicGroupRef.current = null;
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [subTab]);

  // Populate sparse points, block bounds (solid core + dashed overlap), and camera frustums.
  useEffect(() => {
    const dyn = dynamicGroupRef.current;
    if (!dyn || subTab !== "viewport") return;

    while (dyn.children.length > 0) {
      const child = dyn.children[0];
      dyn.remove(child);
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    }

    if (!analysis) return;

    const box = new THREE.Box3();
    if (analysis.sparsePreview.positions.length >= 3) {
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(analysis.sparsePreview.positions), 3)
      );
      ptGeo.setAttribute(
        "color",
        new THREE.BufferAttribute(new Uint8Array(analysis.sparsePreview.colors), 3, true)
      );
      ptGeo.computeBoundingBox();
      if (ptGeo.boundingBox) box.union(ptGeo.boundingBox);
      const ptMat = new THREE.PointsMaterial({
        size: 0.035,
        vertexColors: true,
        sizeAttenuation: true,
      });
      dyn.add(new THREE.Points(ptGeo, ptMat));
    }

    for (const cam of analysis.cameras) {
      box.expandByPoint(new THREE.Vector3(cam.position[0], cam.position[1], cam.position[2]));
    }
    const sphere = new THREE.Sphere();
    if (!box.isEmpty()) box.getBoundingSphere(sphere);
    else sphere.set(new THREE.Vector3(0, 0, 0), 3);

    // Three.js scene applies rotation.x = PI to worldGroup
    centerRef.current.set(sphere.center.x, -sphere.center.y, -sphere.center.z);
    radiusRef.current = Math.max(sphere.radius, 0.5);

    // Block Core (solid) & Expanded Overlap (dashed) wireframe bounds
    analysis.blocks.forEach((b, bIdx) => {
      const color = BLOCK_COLORS[bIdx % BLOCK_COLORS.length];
      const dim = selectedBlockFilter !== "all" && selectedBlockFilter !== b.blockId;

      const coreGeo = new THREE.BufferGeometry();
      coreGeo.setAttribute("position", new THREE.BufferAttribute(buildBoxEdgesSegments(b.coreBounds), 3));
      const coreMat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: dim ? 0.25 : 0.95,
      });
      dyn.add(new THREE.LineSegments(coreGeo, coreMat));

      if (showOverlapBoxes) {
        const expGeo = new THREE.BufferGeometry();
        expGeo.setAttribute(
          "position",
          new THREE.BufferAttribute(buildBoxEdgesSegments(b.expandedBounds), 3)
        );
        const expSegs = new THREE.LineSegments(
          expGeo,
          new THREE.LineDashedMaterial({
            color,
            dashSize: Math.max(0.08, radiusRef.current * 0.04),
            gapSize: Math.max(0.05, radiusRef.current * 0.025),
            transparent: true,
            opacity: dim ? 0.15 : 0.75,
          })
        );
        expSegs.computeLineDistances();
        dyn.add(expSegs);
      }
    });

    // Camera frustums & trajectory
    if (analysis.cameras.length > 0 && (showFrustums || showTrajectory)) {
      const frustumDepth = THREE.MathUtils.clamp(radiusRef.current * 0.06, 0.06, 0.85);
      const numCams = analysis.cameras.length;
      const verts = new Float32Array(numCams * 16 * 3);
      const cols = new Float32Array(numCams * 16 * 3);
      const trajVerts = new Float32Array(numCams * 3);
      const q = new THREE.Quaternion();
      const p = new THREE.Vector3();
      const v0 = new THREE.Vector3();
      const v1 = new THREE.Vector3();
      const v2 = new THREE.Vector3();
      const v3 = new THREE.Vector3();
      const v4 = new THREE.Vector3();
      let off = 0;

      const pushSeg = (a: THREE.Vector3, b: THREE.Vector3, r: number, g: number, bl: number) => {
        verts[off] = a.x; verts[off + 1] = a.y; verts[off + 2] = a.z;
        cols[off] = r; cols[off + 1] = g; cols[off + 2] = bl;
        verts[off + 3] = b.x; verts[off + 4] = b.y; verts[off + 5] = b.z;
        cols[off + 3] = r; cols[off + 4] = g; cols[off + 5] = bl;
        off += 6;
      };

      analysis.cameras.forEach((cam, idx) => {
        p.set(cam.position[0], cam.position[1], cam.position[2]);
        q.set(cam.quaternion[0], cam.quaternion[1], cam.quaternion[2], cam.quaternion[3]);
        trajVerts[idx * 3] = p.x;
        trajVerts[idx * 3 + 1] = p.y;
        trajVerts[idx * 3 + 2] = p.z;

        const isSelectedCam = cam.imageId === selectedImageId;
        const inFilterBlock =
          selectedBlockFilter === "all" || cam.selectedBlockIds.includes(selectedBlockFilter);

        let r = 0.22; let g = 0.74; let bl = 0.98;
        if (isSelectedCam) {
          r = 1.0; g = 1.0; bl = 1.0;
        } else if (cam.role === "eval") {
          r = 0.29; g = 0.87; bl = 0.5;
        } else if (cam.isCrossBoundary) {
          r = 0.91; g = 0.47; bl = 0.98;
        } else if (!inFilterBlock) {
          r = 0.28; g = 0.33; bl = 0.42;
        }

        const scale = isSelectedCam ? 1.8 : 1.0;
        const d = frustumDepth * scale;
        const halfH = Math.tan((cam.fovY || 0.85) * 0.5) * d;
        const halfW = halfH * (cam.aspect || 1.33);

        v0.copy(p);
        v1.set(-halfW, -halfH, d).applyQuaternion(q).add(p);
        v2.set(halfW, -halfH, d).applyQuaternion(q).add(p);
        v3.set(halfW, halfH, d).applyQuaternion(q).add(p);
        v4.set(-halfW, halfH, d).applyQuaternion(q).add(p);

        pushSeg(v0, v1, r, g, bl);
        pushSeg(v0, v2, r, g, bl);
        pushSeg(v0, v3, r, g, bl);
        pushSeg(v0, v4, r, g, bl);
        pushSeg(v1, v2, r, g, bl);
        pushSeg(v2, v3, r, g, bl);
        pushSeg(v3, v4, r, g, bl);
        pushSeg(v4, v1, r, g, bl);
      });

      if (showFrustums) {
        const fGeo = new THREE.BufferGeometry();
        fGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
        fGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
        dyn.add(
          new THREE.LineSegments(
            fGeo,
            new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.92 })
          )
        );
      }

      if (showTrajectory && numCams > 1) {
        const tGeo = new THREE.BufferGeometry();
        tGeo.setAttribute("position", new THREE.BufferAttribute(trajVerts, 3));
        dyn.add(
          new THREE.Line(
            tGeo,
            new THREE.LineBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.72 })
          )
        );
      }
    }
  }, [
    analysis,
    subTab,
    selectedBlockFilter,
    selectedImageId,
    showFrustums,
    showTrajectory,
    showOverlapBoxes,
  ]);

  const setTopDownView = () => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    const c = centerRef.current;
    const dist = Math.max(radiusRef.current * 2.4, 2.5);
    cam.position.set(c.x, c.y + dist, c.z + 0.001);
    ctrl.target.copy(c);
    ctrl.stop();
    cam.lookAt(c);
    ctrl.update();
  };

  const setOrbitView = () => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    const c = centerRef.current;
    const dist = Math.max(radiusRef.current * 2.1, 2.2);
    cam.position.set(c.x + dist * 0.7, c.y + dist * 0.55, c.z + dist * 0.7);
    ctrl.target.copy(c);
    ctrl.stop();
    cam.lookAt(c);
    ctrl.update();
  };

  useEffect(() => {
    if (analysis && subTab === "viewport") {
      setOrbitView();
    }
  }, [analysis?.planHash, subTab]);

  // Unified list of candidate images for the cross-boundary / reason inspector.
  const inspectableImages = useMemo(() => {
    if (!analysis) return [];
    const byId = new Map<
      number,
      {
        imageId: number;
        name: string;
        imagePath: string;
        role: string;
        isCrossBoundary: boolean;
        sides: LsCrossBoundarySideDto[];
      }
    >();

    for (const cam of analysis.cameras) {
      byId.set(cam.imageId, {
        imageId: cam.imageId,
        name: cam.name,
        imagePath: cam.imagePath,
        role: cam.role,
        isCrossBoundary: cam.isCrossBoundary,
        sides: [],
      });
    }

    for (const b of analysis.blocks) {
      for (const d of b.candidateDecisions) {
        const entry = byId.get(d.imageId);
        if (!entry) continue;
        entry.sides.push({
          blockId: b.blockId,
          selected: d.selected,
          supervisionRetained: d.supervisionRetained,
          coreObsCount: d.coreObsCount,
          expandedObsCount: d.expandedObsCount,
          effectiveWeightRatio: d.effectiveWeightRatio,
          corePixelRatio: d.corePixelRatio,
          occludedPixelRatio: d.occludedPixelRatio,
          lowConfidenceFlagged: d.lowConfidenceFlagged,
          maskOverlayPath: d.maskOverlayPath,
          reason: d.reason,
          supervisionReason: d.supervisionReason,
        });
      }
    }

    const list = Array.from(byId.values());
    return list.filter((item) => {
      if (imageFilterMode === "cross") {
        return item.isCrossBoundary || analysis.crossBoundaryImages.some((c) => c.imageId === item.imageId);
      }
      if (imageFilterMode === "block0") {
        return item.sides.some((s) => s.blockId === "0" && s.selected);
      }
      if (imageFilterMode === "block1") {
        return item.sides.some((s) => s.blockId === "1" && s.selected);
      }
      if (imageFilterMode === "warnings") {
        return item.sides.some(
          (s) =>
            s.lowConfidenceFlagged ||
            (s.selected && s.supervisionRetained === false) ||
            (s.occludedPixelRatio !== null && s.occludedPixelRatio > 0.25)
        );
      }
      return true;
    });
  }, [analysis, imageFilterMode]);

  const activeInspected = useMemo(() => {
    if (!analysis) return null;
    const hit = inspectableImages.find((i) => i.imageId === selectedImageId);
    if (hit) return hit;
    if (analysis.crossBoundaryImages.length > 0 && selectedImageId !== null) {
      const cb = analysis.crossBoundaryImages.find((c) => c.imageId === selectedImageId);
      if (cb) {
        return {
          imageId: cb.imageId,
          name: cb.name,
          imagePath: cb.imagePath,
          role: "train",
          isCrossBoundary: true,
          sides: cb.sides,
        };
      }
    }
    return inspectableImages[0] ?? null;
  }, [analysis, inspectableImages, selectedImageId]);

  const allDecisionsForReasonTable = useMemo((): LsImageDecisionDto[] => {
    if (!analysis) return [];
    if (selectedBlockFilter === "all") {
      return analysis.blocks.flatMap((b) => b.candidateDecisions);
    }
    return (
      analysis.blocks.find((b) => b.blockId === selectedBlockFilter)?.candidateDecisions ?? []
    );
  }, [analysis, selectedBlockFilter]);

  return (
    <div className="ls-viewport-root">
      {/* Top Status & Tab Header */}
      <div className="ls-topbar">
        <div className="ls-tabs">
          <button
            className={`ls-tab-btn ${subTab === "viewport" ? "active" : ""}`}
            onClick={() => setSubTab("viewport")}
          >
            <Box size={13} /> 3D 分块与相机视口
          </button>
          <button
            className={`ls-tab-btn ${subTab === "cross-boundary" ? "active" : ""}`}
            onClick={() => setSubTab("cross-boundary")}
          >
            <Layers size={13} /> 跨界图双侧与原因
            {analysis && (
              <span className="ls-pill">{analysis.crossBoundaryImages.length}</span>
            )}
          </button>
          <button
            className={`ls-tab-btn ${subTab === "calibration" ? "active" : ""}`}
            onClick={() => setSubTab("calibration")}
          >
            <Cpu size={13} /> 试训与显存校准
            {trialReport && <span className="ls-pill ok">{trialReport.runs.length}</span>}
          </button>
          <button
            className={`ls-tab-btn ${subTab === "queue" ? "active" : ""}`}
            onClick={() => setSubTab("queue")}
          >
            <ListChecks size={13} /> 队列与恢复
            {queueSnapshot && (
              <span
                className={`ls-pill ${
                  queueSnapshot.status === "completed"
                    ? "ok"
                    : queueSnapshot.status === "failed" || queueSnapshot.status === "interrupted"
                      ? "warn"
                      : ""
                }`}
              >
                {queueSnapshot.completedBlocks}/{queueSnapshot.totalBlocks}
              </span>
            )}
          </button>
          <button
            className={`ls-tab-btn ${subTab === "delivery" ? "active" : ""}`}
            onClick={() => setSubTab("delivery")}
          >
            <GitCompare size={13} /> 接缝与交付
          </button>
        </div>

        <div className="ls-topbar-actions">
          {analysis && (
            <>
              <span className="ls-hash-badge" title={`Plan Hash: ${analysis.planHash}`}>
                计划: {analysis.planHash.slice(0, 8)} ·{" "}
                {analysis.isCalibrated ? "已校准" : "未校准候选"}
              </span>
              <button
                className="mini-btn"
                disabled={isAnalyzing || isRunningTrial}
                onClick={onCancelPreview}
                title="清空预览缓存，不分配正式模型版本"
              >
                <Trash2 size={12} /> 取消/清空预览
              </button>
            </>
          )}
        </div>
      </div>

      {/* Stale Input Warning Banner */}
      {analysis && isAnalysisStale && (
        <div className="ls-stale-banner">
          <AlertTriangle size={15} />
          <span>
            输入参数、几何版本或 Mask 集合已发生变化，当前分块预览与选图已过期，请重新分析。
          </span>
          <button
            className="mini-btn ls-reanalyze-btn"
            disabled={isAnalyzing || isRunningTrial}
            onClick={onReanalyze}
          >
            <RefreshCw size={12} className={isAnalyzing ? "spin-icon" : ""} /> 立即重新分析
          </button>
        </div>
      )}

      {/* Main Content */}
      {subTab === "delivery" ? (
        <DeliveryPanel queue={queueSnapshot} staticPort={staticPort} projectDir={projectDir}
          onRetrainPrepared={(runId) => {
            onRetrainPrepared(runId);
            setSubTab("queue");
          }} />
      ) : subTab !== "queue" && !analysis && !trialReport ? (
        <div className="ls-empty-state">
          <Compass size={32} className="ls-empty-icon" />
          <h3>{isAnalyzing ? "正在生成分块预览" : "大场景只读分块分析与试训校准 (LS-P0)"}</h3>
          {!isAnalyzing && (
            <p>在左侧选择几何版本、Mask 与分块配置后，点击「分析分块计划（只读）」。</p>
          )}
        </div>
      ) : subTab === "viewport" && analysis ? (
        <div className="ls-three-wrap">
          <div ref={containerRef} className="ls-three-canvas" />

          {/* Top-left overlay stats & warnings */}
          <div className="ls-overlay-tl">
            <div className="ls-stat-chip">
              <span>块数: {analysis.blocks.length}</span>
              <span>·</span>
              <span>训练图: {analysis.trainImageIds.length}</span>
              <span>·</span>
              <span>全局验证: {analysis.evalImageIds.length}</span>
              <span>·</span>
              <span>稀疏点: {analysis.sparsePreview.totalPointCount.toLocaleString()}</span>
            </div>

            {analysis.warnings.length > 0 && (
              <div className="ls-warn-overlay">
                <div className="ls-warn-title">
                  <ShieldAlert size={13} /> 诊断与共视告警 ({analysis.warnings.length})
                </div>
                <ul>
                  {analysis.warnings.slice(0, 4).map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Bottom-left block legend & filter */}
          <div className="ls-overlay-bl">
            <div className="ls-legend-row">
              <button
                className={`mini-btn ${selectedBlockFilter === "all" ? "active" : ""}`}
                onClick={() => setSelectedBlockFilter("all")}
              >
                全部块
              </button>
              {analysis.blocks.map((b, idx) => (
                <button
                  key={b.blockId}
                  className={`mini-btn ${selectedBlockFilter === b.blockId ? "active" : ""}`}
                  onClick={() => setSelectedBlockFilter(b.blockId)}
                >
                  <span
                    className="ls-color-dot"
                    style={{ background: `#${BLOCK_COLORS[idx % BLOCK_COLORS.length].toString(16).padStart(6, "0")}` }}
                  />
                  块 {b.blockId} ({b.retainedImageCount}/{b.trainImageCount} 图)
                </button>
              ))}
            </div>
            <div className="ls-legend-hint">
              实线框=核心区 · 虚线框=重叠带 · 紫红视锥=跨界图 · 绿色视锥=全局验证图（不参与训练）
            </div>
          </div>

          {/* Top-right viewport controls */}
          <div className="ls-overlay-tr">
            <button className="mini-btn" onClick={setTopDownView} title="俯视平面图">
              <Compass size={12} /> 俯视图
            </button>
            <button className="mini-btn" onClick={setOrbitView} title="重置立体视角">
              <Maximize2 size={12} /> 重置视角
            </button>
            <button
              className={`mini-btn ${showFrustums ? "active" : ""}`}
              onClick={() => setShowFrustums((v) => !v)}
            >
              {showFrustums ? <Eye size={12} /> : <EyeOff size={12} />} 视锥
            </button>
            <button
              className={`mini-btn ${showTrajectory ? "active" : ""}`}
              onClick={() => setShowTrajectory((v) => !v)}
            >
              轨迹
            </button>
            <button
              className={`mini-btn ${showOverlapBoxes ? "active" : ""}`}
              onClick={() => setShowOverlapBoxes((v) => !v)}
            >
              重叠带
            </button>
          </div>
        </div>
      ) : subTab === "cross-boundary" && analysis ? (
        <div className="ls-cb-container">
          <div className="ls-cb-toolbar">
            <div className="ls-cb-filters">
              <button
                className={`mini-btn ${imageFilterMode === "cross" ? "active" : ""}`}
                onClick={() => setImageFilterMode("cross")}
              >
                跨界图 ({analysis.crossBoundaryImages.length})
              </button>
              <button
                className={`mini-btn ${imageFilterMode === "block0" ? "active" : ""}`}
                onClick={() => setImageFilterMode("block0")}
              >
                块 0 候选
              </button>
              <button
                className={`mini-btn ${imageFilterMode === "block1" ? "active" : ""}`}
                onClick={() => setImageFilterMode("block1")}
              >
                块 1 候选
              </button>
              <button
                className={`mini-btn ${imageFilterMode === "warnings" ? "active" : ""}`}
                onClick={() => setImageFilterMode("warnings")}
              >
                遮挡/低置信度
              </button>
              <button
                className={`mini-btn ${imageFilterMode === "all" ? "active" : ""}`}
                onClick={() => setImageFilterMode("all")}
              >
                全部 ({analysis.cameras.length})
              </button>
            </div>

            <div className="ls-cb-controls">
              <span className="ls-mask-src-tag">
                遮罩来源:{" "}
                {analysis.maskSource === "coarse-model"
                  ? "全局粗模真实遮罩 (LS-P0-06)"
                  : analysis.maskSource === "sparse-proxy"
                    ? "稀疏点预估遮罩 (待试训粗模)"
                    : "未生成"}
              </span>
              <label className="ls-inline-check">
                <input
                  type="checkbox"
                  checked={showMaskOverlay}
                  onChange={(e) => setShowMaskOverlay(e.target.checked)}
                />
                叠加遮罩
              </label>
              <input
                type="range"
                min={0.1}
                max={1}
                step={0.05}
                value={maskOpacity}
                onChange={(e) => setMaskOpacity(Number(e.target.value))}
                style={{ width: 80 }}
                title="遮罩透明度"
              />
            </div>
          </div>

          <div className="ls-cb-body">
            {/* Left list of images */}
            <div className="ls-cb-list">
              {inspectableImages.length === 0 ? (
                <div className="ls-list-empty">当前筛选条件下无图像</div>
              ) : (
                inspectableImages.map((img) => (
                  <button
                    key={img.imageId}
                    className={`ls-cb-item ${activeInspected?.imageId === img.imageId ? "active" : ""}`}
                    onClick={() => setSelectedImageId(img.imageId)}
                  >
                    <div className="ls-cb-item-top">
                      <span className="ls-cb-name">
                        #{img.imageId} {img.name}
                      </span>
                      {img.role === "eval" ? (
                        <span className="tag-ok">Eval</span>
                      ) : img.isCrossBoundary ? (
                        <span className="ls-tag-cross">跨界</span>
                      ) : null}
                    </div>
                    <div className="ls-cb-item-sub">
                      {img.sides.map((s) => (
                        <span key={s.blockId}>
                          块{s.blockId}:{s.selected ? (s.supervisionRetained === false ? "剔除" : "保留") : "未选"}
                        </span>
                      ))}
                    </div>
                  </button>
                ))
              )}
            </div>

            {/* Right: Side-by-side Two-Block Inspector + Reason Table */}
            <div className="ls-cb-inspector">
              {activeInspected ? (
                <>
                  <div className="ls-sides-grid">
                    {activeInspected.sides.map((side, idx) => (
                      <div key={side.blockId} className="ls-side-card">
                        <div className="ls-side-header">
                          <strong>块 {side.blockId} 视角与监督遮罩</strong>
                          <span
                            className={
                              !side.selected
                                ? "tag-dim"
                                : side.supervisionRetained === false
                                  ? "ls-tag-warn"
                                  : "tag-ok"
                            }
                          >
                            {!side.selected
                              ? "未入选"
                              : side.supervisionRetained === false
                                ? "监督已剔除"
                                : "监督保留"}
                          </span>
                        </div>
                        <MaskOverlayCanvas
                          staticPort={staticPort}
                          imagePath={activeInspected.imagePath}
                          maskPath={side.maskOverlayPath}
                          showMask={showMaskOverlay}
                          overlayOpacity={maskOpacity}
                          tintRgb={idx % 2 === 0 ? [56, 189, 248] : [245, 158, 11]}
                        />
                        <div className="ls-side-metrics">
                          <div>核心观测: {side.coreObsCount} · 扩展观测: {side.expandedObsCount}</div>
                          {side.effectiveWeightRatio !== null && (
                            <div>
                              有效监督: {(side.effectiveWeightRatio * 100).toFixed(1)}% · 核心占比:{" "}
                              {((side.corePixelRatio ?? 0) * 100).toFixed(1)}% · 遮挡:{" "}
                              {((side.occludedPixelRatio ?? 0) * 100).toFixed(1)}%
                            </div>
                          )}
                          <div className="ls-side-reason">初筛: {side.reason}</div>
                          {side.supervisionReason && (
                            <div className="ls-side-reason">精筛: {side.supervisionReason}</div>
                          )}
                          {side.lowConfidenceFlagged && (
                            <div className="ls-side-flag">
                              <AlertTriangle size={12} /> 含高比例低置信度像素（透明/混叠或粗模稀疏）
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Per-block candidate decision reason table */}
                  <div className="ls-reason-table-wrap">
                    <div className="ls-section-title">
                      选图与剔除原因明细 ({allDecisionsForReasonTable.length} 条)
                    </div>
                    <table className="ls-table">
                      <thead>
                        <tr>
                          <th>块</th>
                          <th>图像</th>
                          <th>初筛</th>
                          <th>精筛</th>
                          <th>核心/扩展观测</th>
                          <th>有效监督</th>
                          <th>原因</th>
                        </tr>
                      </thead>
                      <tbody>
                        {allDecisionsForReasonTable.slice(0, 120).map((d) => (
                          <tr
                            key={`${d.blockId}_${d.imageId}`}
                            className={d.imageId === selectedImageId ? "ls-row-active" : ""}
                            onClick={() => setSelectedImageId(d.imageId)}
                          >
                            <td>{d.blockId}</td>
                            <td>
                              #{d.imageId} {d.name}
                            </td>
                            <td>{d.selected ? "入选" : "排除"}</td>
                            <td>
                              {d.supervisionRetained === null
                                ? "-"
                                : d.supervisionRetained
                                  ? "保留"
                                  : "剔除"}
                            </td>
                            <td>
                              {d.coreObsCount} / {d.expandedObsCount}
                            </td>
                            <td>
                              {d.effectiveWeightRatio === null
                                ? "-"
                                : `${(d.effectiveWeightRatio * 100).toFixed(1)}%`}
                            </td>
                            <td>{d.supervisionReason || d.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="ls-list-empty">请选择一张图像检查两侧遮罩与选图原因</div>
              )}
            </div>
          </div>
        </div>
      ) : subTab === "calibration" ? (
        <CalibrationPanel trialReport={trialReport} />
      ) : (
        <QueuePanel {...{
          queueSnapshot, parentRuns, queueBusy, onSelectParentRun, onPauseQueue,
          onResumePausedQueue, onStopAndSaveQueue, onResumeUnfinishedQueue,
        }} />

      )}
    </div>
  );
};
