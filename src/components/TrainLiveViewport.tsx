import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { invoke } from "@tauri-apps/api/core";
import { CheckCircle2, Cpu, RefreshCw, RotateCcw, Sparkles } from "lucide-react";
import {
  ColmapSparseSnapshot,
  PlyBounds,
  TrainProgressPayload,
  TrainSnapshotPayload,
} from "../types";
import {
  attachWalkthroughControls,
  CoordMode,
  formatBytes,
  frameViewerToBounds,
  getCameraUpVec,
  getInitCameraPos,
  inferSceneFormat,
  ViewerControlsLike,
} from "../utils/splatViewerUtils";

interface TrainLiveViewportProps {
  staticPort: number | null;
  isTraining: boolean;
  hasColmap: boolean;
  exportEvery: number;
  progress: TrainProgressPayload | null;
  trainSnapshot: TrainSnapshotPayload | null;
  colmapSnapshot: ColmapSparseSnapshot | null;
  latestModelPly: string | null;
  trainStatus?: "running" | "completed" | "failed" | "cancelled" | null;
  onSystemLog: (msg: string) => void;
}

export const TrainLiveViewport: React.FC<TrainLiveViewportProps> = ({
  staticPort,
  isTraining,
  hasColmap,
  exportEvery,
  progress,
  trainSnapshot,
  colmapSnapshot,
  latestModelPly,
  trainStatus,
  onSystemLog,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<GaussianSplats3D.Viewer | null>(null);
  const boundsRef = useRef<PlyBounds | null>(null);
  const hasAutoFramedRef = useRef(false);
  const savedCameraRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  const [coordMode, setCoordMode] = useState<CoordMode>("y-down");
  const [flipX180, setFlipX180] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [loadingSnap, setLoadingSnap] = useState(false);
  const [dismissedDoneBanner, setDismissedDoneBanner] = useState(false);

  // During training, show live trainSnapshot; otherwise show latestModelPly if any
  const activePlyPath = isTraining
    ? trainSnapshot?.plyPath || ""
    : trainSnapshot?.plyPath || latestModelPly || "";

  useEffect(() => {
    if (isTraining) {
      setDismissedDoneBanner(false);
      if (!trainSnapshot) {
        hasAutoFramedRef.current = false;
        savedCameraRef.current = null;
      }
    }
  }, [isTraining, trainSnapshot]);

  // Reset camera memory when coordMode / flipX180 changes
  useEffect(() => {
    hasAutoFramedRef.current = false;
    savedCameraRef.current = null;
  }, [coordMode, flipX180]);

  // Fetch bounds for framing when activePlyPath updates
  useEffect(() => {
    if (!activePlyPath || !activePlyPath.toLowerCase().endsWith(".ply")) {
      boundsRef.current = null;
      return;
    }
    invoke<PlyBounds>("get_ply_bounds", { path: activePlyPath })
      .then((b) => {
        boundsRef.current = b;
        if (!hasAutoFramedRef.current && !savedCameraRef.current && viewerRef.current) {
          hasAutoFramedRef.current = true;
          frameViewerToBounds(viewerRef.current, b, coordMode, flipX180, "iso");
        }
      })
      .catch(() => {});
  }, [activePlyPath, coordMode, flipX180]);

  // Mount / hot-swap GaussianSplats3D Viewer while preserving user's camera angle across snapshots
  useEffect(() => {
    if (!staticPort || !containerRef.current) return;

    // Save current camera view before replacing viewer on snapshot update
    const prevV = viewerRef.current as unknown as ViewerControlsLike | null;
    if (prevV?.camera && prevV?.controls && hasAutoFramedRef.current) {
      savedCameraRef.current = {
        pos: prevV.camera.position.clone(),
        target: prevV.controls.target.clone(),
      };
    }

    let disposed = false;
    let detachWalk: (() => void) | null = null;
    const container = containerRef.current;
    container.innerHTML = "";

    const threeScene = new THREE.Scene();
    threeScene.background = new THREE.Color("#0b0f17");

    const grid = new THREE.GridHelper(20, 20, 0x1e293b, 0x141c2b);
    threeScene.add(grid);

    // If no 3DGS snapshot loaded yet, render COLMAP sparse reference cloud so screen is never blank
    if (!activePlyPath && colmapSnapshot && colmapSnapshot.positions.length >= 3) {
      const refGroup = new THREE.Group();
      if (flipX180 || coordMode === "y-up") {
        refGroup.rotation.x = Math.PI;
      }
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute(
        "position",
        new THREE.BufferAttribute(new Float32Array(colmapSnapshot.positions), 3)
      );
      ptGeo.setAttribute(
        "color",
        new THREE.BufferAttribute(new Uint8Array(colmapSnapshot.colors), 3, true)
      );
      const ptMat = new THREE.PointsMaterial({
        size: 0.035,
        vertexColors: true,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.65,
      });
      refGroup.add(new THREE.Points(ptGeo, ptMat));
      threeScene.add(refGroup);
    }

    const viewer = new GaussianSplats3D.Viewer({
      rootElement: container,
      threeScene,
      cameraUp: getCameraUpVec(coordMode),
      initialCameraPosition: getInitCameraPos(coordMode),
      initialCameraLookAt: [0, 0, 0],
      sharedMemoryForWorkers: false,
      selfDrivenMode: true,
      useBuiltInControls: true,
    });
    viewerRef.current = viewer;

    if (!activePlyPath) {
      viewer.start();
      // Frame COLMAP sparse reference if available
      if (colmapSnapshot && colmapSnapshot.positions.length >= 3) {
        const box = new THREE.Box3();
        const pos = colmapSnapshot.positions;
        const flipY = flipX180 || coordMode === "y-up";
        for (let i = 0; i + 2 < pos.length; i += 3) {
          box.expandByPoint(
            new THREE.Vector3(pos[i], flipY ? -pos[i + 1] : pos[i + 1], flipY ? -pos[i + 2] : pos[i + 2])
          );
        }
        const sphere = new THREE.Sphere();
        box.getBoundingSphere(sphere);
        const v = viewer as unknown as ViewerControlsLike;
        if (v.camera && v.controls && !box.isEmpty()) {
          const r = Math.max(sphere.radius, 1);
          const signY = coordMode === "y-down" ? -1 : 1;
          v.controls.target.copy(sphere.center);
          v.camera.position.set(
            sphere.center.x + r * 0.6,
            sphere.center.y + signY * r * 0.45,
            sphere.center.z + r * 1.35
          );
          v.controls.update();
        }
      }
      detachWalk = attachWalkthroughControls(viewer, () => disposed);
      return () => {
        disposed = true;
        if (detachWalk) detachWalk();
        try {
          viewer.dispose();
        } catch {
          // ignore
        }
        viewerRef.current = null;
        container.innerHTML = "";
      };
    }

    setLoadingSnap(true);
    const url = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
      activePlyPath
    )}&t=${reloadNonce}_${trainSnapshot?.fileSizeBytes ?? 0}`;

    try {
      viewer
        .addSplatScene(url, {
          format: inferSceneFormat(activePlyPath),
          splatAlphaRemovalThreshold: 5,
          showLoadingUI: false,
          rotation: flipX180 ? [1, 0, 0, 0] : [0, 0, 0, 1],
        })
        .then(() => {
          if (!disposed) {
            viewer.start();
            const v = viewer as unknown as ViewerControlsLike;
            if (savedCameraRef.current && v.camera && v.controls) {
              v.camera.position.copy(savedCameraRef.current.pos);
              v.controls.target.copy(savedCameraRef.current.target);
              v.controls.update();
            } else if (boundsRef.current) {
              hasAutoFramedRef.current = true;
              frameViewerToBounds(viewer, boundsRef.current, coordMode, flipX180, "iso");
            }
            setLoadingSnap(false);
            detachWalk = attachWalkthroughControls(viewer, () => disposed);
          }
        })
        .catch((err: unknown) => {
          if (!disposed) {
            setLoadingSnap(false);
            onSystemLog(`[Train Preview] 加载中间快照失败: ${String(err)}`);
          }
        });
    } catch (err: unknown) {
      if (!disposed) {
        setLoadingSnap(false);
        onSystemLog(`[Train Preview] 预览异常: ${String(err)}`);
      }
    }

    return () => {
      disposed = true;
      if (detachWalk) detachWalk();
      if (viewerRef.current) {
        try {
          viewerRef.current.dispose();
        } catch {
          // ignore
        }
        viewerRef.current = null;
      }
      container.innerHTML = "";
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activePlyPath, staticPort, coordMode, flipX180, reloadNonce, colmapSnapshot]);

  const activeName = activePlyPath
    ? activePlyPath.split(/[/\\]/).pop() || activePlyPath
    : null;

  return (
    <div className="colmap-viewport-root">
      <div ref={containerRef} className="colmap-canvas-host" tabIndex={0} />

      {/* Top-Left Live Training Quality Card */}
      <div className="colmap-quality-card">
        <div className="quality-card-header">
          {isTraining ? (
            <Sparkles size={14} className="q-icon-live" />
          ) : (
            <Cpu size={14} className="q-icon-ok" />
          )}
          <span>
            {isTraining
              ? "Brush 3DGS 实时训练画面"
              : activePlyPath
              ? "3DGS 训练结果预览"
              : "等待启动 Brush 训练"}
          </span>
        </div>
        <div className="quality-metrics-grid">
          <div className="q-metric">
            <span className="q-label">迭代步数</span>
            <strong className="q-val">
              {progress ? `${progress.step.toLocaleString()} / ${progress.totalSteps.toLocaleString()}` : "—"}
            </strong>
          </div>
          <div className="q-metric">
            <span className="q-label">Loss / PSNR</span>
            <strong className="q-val q-ok">
              {progress?.loss !== null && progress?.loss !== undefined
                ? progress.loss.toFixed(4)
                : "—"}
              {progress?.psnr !== null && progress?.psnr !== undefined
                ? ` / ${progress.psnr.toFixed(1)}`
                : ""}
            </strong>
          </div>
          <div className="q-metric">
            <span className="q-label">当前视口快照</span>
            <strong className="q-val" style={{ fontSize: 12 }}>
              {loadingSnap
                ? "刷新中..."
                : activeName
                ? `${activeName}${
                    trainSnapshot?.plyPath === activePlyPath
                      ? ` (${formatBytes(trainSnapshot.fileSizeBytes)})`
                      : ""
                  }`
                : "稀疏参考"}
            </strong>
          </div>
        </div>
      </div>

      {/* Top-Right Compact Controls */}
      <div className="colmap-toolbar">
        <select
          className="coord-select"
          value={coordMode}
          onChange={(e) => setCoordMode(e.target.value as CoordMode)}
          title="切换世界坐标系朝向"
        >
          <option value="y-down">COLMAP / Brush (Y↓)</option>
          <option value="y-up">Three.js (Y↑)</option>
          <option value="z-up">Z-Up (Z↑)</option>
        </select>
        <button
          className={`mini-btn ${flipX180 ? "active-pill" : ""}`}
          onClick={() => setFlipX180((f) => !f)}
          disabled={!activePlyPath}
        >
          翻转 180°
        </button>
        <button
          className="mini-btn"
          onClick={() => {
            savedCameraRef.current = null;
            frameViewerToBounds(viewerRef.current, boundsRef.current, coordMode, flipX180, "iso");
          }}
          disabled={!activePlyPath}
          title="重置观察视角"
        >
          <RotateCcw size={13} /> 重置视角
        </button>
        <button
          className="mini-btn"
          onClick={() => setReloadNonce((n) => n + 1)}
          disabled={!activePlyPath}
          title="手动刷新画面"
        >
          <RefreshCw size={13} />
        </button>
      </div>

      {/* Empty / Warming-up Overlay */}
      {isTraining && !activePlyPath && (
        <div
          className="colmap-empty-overlay"
          style={{ justifyContent: "flex-end", paddingBottom: 92 }}
        >
          <div
            style={{
              background: "rgba(15, 23, 42, 0.85)",
              border: "1px solid rgba(56, 189, 248, 0.35)",
              borderRadius: 8,
              padding: "8px 14px",
              color: "#cbd5e1",
              fontSize: 12,
            }}
          >
            上方为 COLMAP 稀疏参考点云；Brush 达到首个导出间隔（第{" "}
            <strong style={{ color: "#38bdf8" }}>{exportEvery}</strong> 步）后将自动切换为 3DGS 高斯实时画面…
          </div>
        </div>
      )}

      {!isTraining && !activePlyPath && (
        <div className="colmap-empty-overlay">
          {!hasColmap ? (
            <p>请先在「03 相机位姿重建」完成 COLMAP 稀疏重建，再启动 3DGS 训练。</p>
          ) : (
            <p>
              点击左侧 <strong>「启动 Brush 训练」</strong>，训练期间将每隔{" "}
              <strong>{exportEvery}</strong> 步自动刷新实时 3DGS 高斯成长画面（或勾选{" "}
              <code>--with-viewer</code> 启动原生窗口）。
            </p>
          )}
        </div>
      )}

      {/* Bottom Live Progress Bar */}
      {isTraining && (
        <div className="colmap-phase-overlay">
          <div className="phase-meta">
            <span>
              {progress
                ? `正在训练：Step ${progress.step.toLocaleString()} / ${progress.totalSteps.toLocaleString()} (${progress.percent.toFixed(
                    1
                  )}%)`
                : "正在初始化 Brush 训练环境与加载图像..."}
            </span>
            <span>
              {progress?.speed ? `${progress.speed} · ` : ""}
              {progress?.eta ? `预计剩余 ${progress.eta}` : ""}
            </span>
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${!progress ? "indeterminate" : ""}`}
              style={progress ? { width: `${progress.percent}%` } : undefined}
            />
          </div>
        </div>
      )}

      {!isTraining && trainStatus === "completed" && !dismissedDoneBanner && (
        <div className="colmap-phase-overlay phase-done-banner">
          <div className="phase-meta">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "#6ee7b7" }}>
              <CheckCircle2 size={14} /> Brush 训练完成！当前展示最终模型，可前往「05 三维场景」或「06 模型处理」继续质检与编辑。
            </span>
            <button className="mini-btn" onClick={() => setDismissedDoneBanner(true)}>
              收起
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
