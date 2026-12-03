import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { FirstPersonControls } from "../utils/firstPersonControls";
import {
  Camera,
  CheckCircle2,
  Eye,
  EyeOff,
  GitCommitHorizontal,
  Maximize2,
  Sparkles,
} from "lucide-react";
import { ColmapProgressPayload, ColmapSparseSnapshot, GeometryProgressPayload } from "../types";

interface Props {
  snapshot: ColmapSparseSnapshot | null;
  progress: ColmapProgressPayload | null;
  geometryProgress?: GeometryProgressPayload | null;
  isRunning: boolean;
  runningEngine?: "colmap" | "vggt" | string | null;
  hasColmap: boolean;
  keepImageCount: number;
  colmapStatus?: "running" | "completed" | "failed" | "cancelled" | null;
}

export const ColmapViewport: React.FC<Props> = ({
  snapshot,
  progress,
  geometryProgress,
  isRunning,
  runningEngine,
  hasColmap,
  keepImageCount,
  colmapStatus,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<FirstPersonControls | null>(null);
  const worldGroupRef = useRef<THREE.Group | null>(null);
  const pointsObjRef = useRef<THREE.Points | null>(null);
  const frustumsObjRef = useRef<THREE.LineSegments | null>(null);
  const trajObjRef = useRef<THREE.Line | null>(null);

  const prevCameraIdsRef = useRef<Set<number>>(new Set());
  const hasAutoFittedRef = useRef(false);
  const lastCentroidRef = useRef<THREE.Vector3>(new THREE.Vector3());
  const lastRadiusRef = useRef<number>(5);

  const [showFrustums, setShowFrustums] = useState(true);
  const [showTrajectory, setShowTrajectory] = useState(true);
  const [pointSize, setPointSize] = useState(0.035);
  const [dismissedDoneBanner, setDismissedDoneBanner] = useState(false);

  useEffect(() => {
    if (isRunning) {
      setDismissedDoneBanner(false);
    }
  }, [isRunning]);

  // Initialize Three.js scene once
  useEffect(() => {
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

    const grid = new THREE.GridHelper(20, 20, 0x1e293b, 0x141c2b);
    scene.add(grid);

    // COLMAP is Y-down; rotate X by PI so scene appears Y-up
    const worldGroup = new THREE.Group();
    worldGroup.rotation.x = Math.PI;
    scene.add(worldGroup);

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    worldGroupRef.current = worldGroup;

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
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Reset auto-fit flag when a new run starts
  useEffect(() => {
    if (isRunning && !snapshot) {
      hasAutoFittedRef.current = false;
      prevCameraIdsRef.current = new Set();
    }
  }, [isRunning, snapshot]);

  // Update point cloud & camera frustums whenever snapshot updates
  useEffect(() => {
    const worldGroup = worldGroupRef.current;
    if (!worldGroup) return;

    // Clear previous geometry objects
    if (pointsObjRef.current) {
      worldGroup.remove(pointsObjRef.current);
      pointsObjRef.current.geometry.dispose();
      (pointsObjRef.current.material as THREE.Material).dispose();
      pointsObjRef.current = null;
    }
    if (frustumsObjRef.current) {
      worldGroup.remove(frustumsObjRef.current);
      frustumsObjRef.current.geometry.dispose();
      (frustumsObjRef.current.material as THREE.Material).dispose();
      frustumsObjRef.current = null;
    }
    if (trajObjRef.current) {
      worldGroup.remove(trajObjRef.current);
      trajObjRef.current.geometry.dispose();
      (trajObjRef.current.material as THREE.Material).dispose();
      trajObjRef.current = null;
    }

    if (!snapshot) return;

    // 1. Sparse Point Cloud (THREE.Points)
    const box = new THREE.Box3();
    if (snapshot.positions.length >= 3) {
      const ptGeo = new THREE.BufferGeometry();
      const posArr = new Float32Array(snapshot.positions);
      const colArr = new Uint8Array(snapshot.colors);
      ptGeo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
      ptGeo.setAttribute("color", new THREE.BufferAttribute(colArr, 3, true));
      ptGeo.computeBoundingBox();
      if (ptGeo.boundingBox) {
        box.union(ptGeo.boundingBox);
      }
      const ptMat = new THREE.PointsMaterial({
        size: pointSize,
        vertexColors: true,
        sizeAttenuation: true,
      });
      const points = new THREE.Points(ptGeo, ptMat);
      worldGroup.add(points);
      pointsObjRef.current = points;
    }

    // Expand bounding box with camera positions
    const tmpVec = new THREE.Vector3();
    for (const cam of snapshot.cameras) {
      tmpVec.set(cam.position[0], cam.position[1], cam.position[2]);
      box.expandByPoint(tmpVec);
    }

    const sphere = new THREE.Sphere();
    if (!box.isEmpty()) {
      box.getBoundingSphere(sphere);
    } else {
      sphere.set(new THREE.Vector3(0, 0, 0), 3);
    }
    const radius = Math.max(sphere.radius, 0.5);
    const frustumDepth = THREE.MathUtils.clamp(radius * 0.055, 0.06, 0.75);

    // 2. All Camera Frustums merged into ONE THREE.LineSegments (8 segments = 16 vertices per camera)
    if (snapshot.cameras.length > 0) {
      const numCams = snapshot.cameras.length;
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

      const nextIds = new Set<number>();
      let vOffset = 0;

      const pushSeg = (a: THREE.Vector3, b: THREE.Vector3, r: number, g: number, bl: number) => {
        verts[vOffset] = a.x;
        verts[vOffset + 1] = a.y;
        verts[vOffset + 2] = a.z;
        cols[vOffset] = r;
        cols[vOffset + 1] = g;
        cols[vOffset + 2] = bl;

        verts[vOffset + 3] = b.x;
        verts[vOffset + 4] = b.y;
        verts[vOffset + 5] = b.z;
        cols[vOffset + 3] = r;
        cols[vOffset + 4] = g;
        cols[vOffset + 5] = bl;
        vOffset += 6;
      };

      snapshot.cameras.forEach((cam, idx) => {
        nextIds.add(cam.imageId);
        const isNew =
          snapshot.stage === "snapshot" &&
          prevCameraIdsRef.current.size > 0 &&
          !prevCameraIdsRef.current.has(cam.imageId);

        // Highlight newly registered cameras in bright emerald, existing in sky cyan
        const r = isNew ? 0.2 : 0.22;
        const g = isNew ? 0.95 : 0.74;
        const b = isNew ? 0.6 : 0.98;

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
      });

      prevCameraIdsRef.current = nextIds;

      const frustumGeo = new THREE.BufferGeometry();
      frustumGeo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
      frustumGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
      const frustumMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.88,
      });
      const frustumLines = new THREE.LineSegments(frustumGeo, frustumMat);
      frustumLines.visible = showFrustums;
      worldGroup.add(frustumLines);
      frustumsObjRef.current = frustumLines;

      // 3. Camera Trajectory Line
      const trajGeo = new THREE.BufferGeometry();
      trajGeo.setAttribute("position", new THREE.BufferAttribute(trajVerts, 3));
      const trajMat = new THREE.LineBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.7,
      });
      const trajLine = new THREE.Line(trajGeo, trajMat);
      trajLine.visible = showTrajectory;
      worldGroup.add(trajLine);
      trajObjRef.current = trajLine;
    }

    // Transform center into Three.js world coordinates (rotated PI around X: y -> -y, z -> -z)
    const worldCenter = new THREE.Vector3(sphere.center.x, -sphere.center.y, -sphere.center.z);
    lastCentroidRef.current.copy(worldCenter);
    lastRadiusRef.current = radius;

    if (!hasAutoFittedRef.current && cameraRef.current && controlsRef.current) {
      hasAutoFittedRef.current = true;
      controlsRef.current.target.copy(worldCenter);
      cameraRef.current.position.set(
        worldCenter.x + radius * 1.15,
        worldCenter.y + radius * 0.75,
        worldCenter.z + radius * 1.35
      );
      controlsRef.current.update();
    }
  }, [snapshot, pointSize, showFrustums, showTrajectory]);

  // Toggle visibility without rebuilding geometry
  useEffect(() => {
    if (frustumsObjRef.current) frustumsObjRef.current.visible = showFrustums;
  }, [showFrustums]);

  useEffect(() => {
    if (trajObjRef.current) trajObjRef.current.visible = showTrajectory;
  }, [showTrajectory]);

  useEffect(() => {
    if (pointsObjRef.current) {
      (pointsObjRef.current.material as THREE.PointsMaterial).size = pointSize;
    }
  }, [pointSize]);

  const handleResetView = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    controlsRef.current.stop();
    const c = lastCentroidRef.current;
    const r = lastRadiusRef.current;
    controlsRef.current.target.copy(c);
    cameraRef.current.position.set(c.x + r * 1.15, c.y + r * 0.75, c.z + r * 1.35);
    controlsRef.current.update();
  };

  const regRate =
    snapshot && snapshot.totalImages > 0
      ? (snapshot.registeredImages / snapshot.totalImages) * 100
      : 0;
  const regLevel = regRate >= 80 ? "ok" : regRate >= 50 ? "warn" : "bad";
  const errAvail = snapshot ? snapshot.reprojErrorAvailable : false;
  const errLevel =
    !snapshot || !errAvail
      ? "dim"
      : snapshot.meanReprojError <= 1.0
      ? "ok"
      : snapshot.meanReprojError <= 2.0
      ? "warn"
      : "bad";
  const activeEngine = runningEngine || geometryProgress?.engine || snapshot?.engine || "colmap";
  const isVggt = activeEngine === "vggt";
  const activeGeoProg = geometryProgress;

  return (
    <div className="colmap-viewport-root">
      <div ref={containerRef} className="colmap-canvas-host" />
      {snapshot && !isRunning && (
        <div className="nav-hint">
          <strong>第一人称</strong>：拖拽原地转头 · 滚轮前后移动 · 点击画布后 <strong>W/A/S/D</strong> 行走 ·{" "}
          <strong>Q/E</strong> 升降 · <strong>Shift</strong> 加速
        </div>
      )}

      {/* Top-Left Quality Check Card */}
      {snapshot && (
        <div className="colmap-quality-card">
          <div className="quality-card-header">
            {snapshot.stage === "final" ? (
              <>
                <CheckCircle2 size={14} className="q-icon-ok" />
                <span>
                  {snapshot.engine === "vggt" ? "VGGT AI 几何" : "COLMAP 稀疏重建"} · 质量检查 (相对尺度)
                </span>
              </>
            ) : (
              <>
                <Sparkles size={14} className="q-icon-live" />
                <span>实时生长中 · 快照 #{snapshot.snapshotId}</span>
              </>
            )}
          </div>
          <div className="quality-metrics-grid">
            <div className="q-metric">
              <span className="q-label">
                {snapshot.engine === "vggt" ? "预测覆盖帧数" : "SfM 匹配注册率"}
              </span>
              <strong className={`q-val q-${regLevel}`}>
                {snapshot.registeredImages}/{snapshot.totalImages} ({regRate.toFixed(0)}%)
              </strong>
            </div>
            <div className="q-metric">
              <span className="q-label">初始点云数</span>
              <strong className="q-val">{snapshot.pointCount.toLocaleString()}</strong>
            </div>
            <div className="q-metric">
              <span className="q-label">重投影误差</span>
              <strong className={`q-val q-${errLevel}`}>
                {errAvail ? `${snapshot.meanReprojError.toFixed(2)} px` : "不可用"}
              </strong>
            </div>
          </div>
        </div>
      )}

      {/* Top-Right Viewport Controls */}
      <div className="colmap-toolbar">
        <button
          className={`mini-btn ${showFrustums ? "active-pill" : ""}`}
          onClick={() => setShowFrustums((v) => !v)}
          title="显示/隐藏相机视锥体"
        >
          {showFrustums ? <Eye size={13} /> : <EyeOff size={13} />} 相机
        </button>
        <button
          className={`mini-btn ${showTrajectory ? "active-pill" : ""}`}
          onClick={() => setShowTrajectory((v) => !v)}
          title="显示/隐藏相机轨迹连线"
        >
          <GitCommitHorizontal size={13} /> 轨迹
        </button>
        <div className="pt-size-ctrl" title="调整稀疏点云大小">
          <span>点径</span>
          <input
            type="range"
            min={0.01}
            max={0.12}
            step={0.005}
            value={pointSize}
            onChange={(e) => setPointSize(Number(e.target.value))}
          />
        </div>
        <button className="mini-btn" onClick={handleResetView} title="重置视角">
          <Maximize2 size={13} /> 重置视角
        </button>
      </div>

      {/* Bottom Floating Phase Progress / Completion Bar */}
      {(isRunning ||
        (colmapStatus === "completed" &&
          (progress?.phase === "done" || activeGeoProg?.phase === "done") &&
          !dismissedDoneBanner)) && (
        <div className={`colmap-phase-overlay ${!isRunning ? "phase-done-banner" : ""}`}>
          <div className="phase-steps" style={{ justifyContent: "space-between" }}>
            {isVggt ? (
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                {["load_model", "infer", "ba", "export", "validate"].map((st, i) => {
                  const labels = ["1. 加载模型", "2. 几何推理", "3. BA(可选)", "4. 导出", "5. 校验"];
                  const done = !isRunning || activeGeoProg?.phase === "done";
                  const active = isRunning && activeGeoProg?.phase === st;
                  return (
                    <span
                      key={st}
                      className={`phase-pill ${done ? "done" : active ? "active" : ""}`}
                    >
                      {labels[i]}
                    </span>
                  );
                })}
              </div>
            ) : (
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span
                  className={`phase-pill ${
                    !isRunning || (progress && progress.overallPercent >= 25)
                      ? "done"
                      : progress?.phase === "feature_extraction"
                      ? "active"
                      : ""
                  }`}
                >
                  1. 特征提取
                </span>
                <span
                  className={`phase-pill ${
                    !isRunning || (progress && progress.overallPercent >= 50)
                      ? "done"
                      : progress?.phase === "feature_matching"
                      ? "active"
                      : ""
                  }`}
                >
                  2. 特征匹配
                </span>
                <span
                  className={`phase-pill ${
                    !isRunning || progress?.phase === "done"
                      ? "done"
                      : progress?.phase === "mapper"
                      ? "active"
                      : ""
                  }`}
                >
                  3. 稀疏三维生长
                </span>
              </div>
            )}
            {!isRunning && (
              <button
                className="mini-btn"
                onClick={() => setDismissedDoneBanner(true)}
                title="关闭完成提示"
              >
                知道了
              </button>
            )}
          </div>
          <div className="phase-meta">
            <span>
              {!isRunning && snapshot
                ? `几何重建已完成：${snapshot.registeredImages}/${snapshot.totalImages} 帧 · ${snapshot.pointCount.toLocaleString()} 点，可检查报告后进入训练或 Mask`
                : activeGeoProg?.phaseLabel ?? progress?.phaseLabel ?? "准备中..."}
            </span>
            {isRunning && !isVggt && progress && progress.total > 0 && (
              <span>
                {progress.processed} / {progress.total} ({progress.phasePercent.toFixed(0)}%)
              </span>
            )}
            {isRunning && isVggt && activeGeoProg?.peakVramMb && (
              <span>显存峰值 {activeGeoProg.peakVramMb.toFixed(0)} MB</span>
            )}
            {(activeGeoProg || progress) && (
              <span>耗时 {(activeGeoProg?.elapsedSecs ?? progress?.elapsedSecs ?? 0).toFixed(0)}s</span>
            )}
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${
                isRunning && (activeGeoProg?.indeterminate || (!activeGeoProg && !progress))
                  ? "indeterminate"
                  : ""
              }`}
              style={
                !isRunning
                  ? { width: "100%" }
                  : activeGeoProg && !activeGeoProg.indeterminate
                  ? { width: `${activeGeoProg.overallPercent}%` }
                  : progress
                  ? { width: `${progress.overallPercent}%` }
                  : undefined
              }
            />
          </div>
        </div>
      )}

      {/* Empty State when no snapshot yet and not running */}
      {!snapshot && !isRunning && (
        <div className="colmap-empty-overlay">
          <Camera size={32} style={{ opacity: 0.45 }} />
          <div>
            {hasColmap
              ? "正在加载已有几何重建点云与相机轨迹..."
              : `选择 COLMAP 或 VGGT 并点击左侧运行重建后，将在此预览 ${keepImageCount} 帧相机轨迹与稀疏点云`}
          </div>
        </div>
      )}
    </div>
  );
};
