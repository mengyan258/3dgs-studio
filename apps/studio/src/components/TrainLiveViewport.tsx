import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { invoke } from "@tauri-apps/api/core";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Zap,
} from "lucide-react";
import {
  ColmapSparseSnapshot,
  PlyBounds,
  TrainProgressPayload,
  TrainSnapshotPayload,
} from "../types";
import {
  attachFirstPersonControls,
  CoordMode,
  createSplatViewer,
  disposeSplatViewer,
  frameViewerToBounds,
  getCameraUpVec,
  getInitCameraPos,
  inferSceneFormat,
  setSplatNavigationScale,
  ViewerControlsLike,
} from "../utils/splatViewerUtils";
import { FirstPersonControls } from "../utils/firstPersonControls";
import { getSampledPointSphere } from "../utils/previewBounds";
import { getSparsePreviewSphere } from "../utils/sparsePreviewBounds";
import {
  createRenderOnlyWebGpuDevice,
  LiveBrushState,
  nativeTrainer,
  WebGpuSupportInfo,
} from "../brush/nativeTrainer";
import { WebGpuSplatRenderer } from "../brush/webgpuSplatRenderer";

function frameLivePreview(renderer: WebGpuSplatRenderer, controls: FirstPersonControls, sphere: THREE.Sphere) {
  renderer.camera.near = sphere.radius * 0.002;
  renderer.camera.far = Math.max(300, sphere.radius * 1000);
  renderer.camera.updateProjectionMatrix();
  controls.frameSphere(renderer.toWorldSphere(sphere), new THREE.Vector3(0.55, 0.35, 0.76));
}

function frameSparseReference(controls: FirstPersonControls, sphere: THREE.Sphere, coordMode: CoordMode, flip: boolean) {
  const worldSphere = sphere.clone();
  if (flip || coordMode === "y-up") worldSphere.center.multiply(new THREE.Vector3(1, -1, -1));
  const signY = coordMode === "y-down" ? -1 : 1;
  controls.frameSphere(worldSphere, new THREE.Vector3(0.6, signY * 0.45, 1.35));
}

interface TrainLiveViewportProps {
  staticPort: number | null;
  isTraining: boolean;
  hasColmap: boolean;
  progress: TrainProgressPayload | null;
  trainSnapshot: TrainSnapshotPayload | null;
  colmapSnapshot: ColmapSparseSnapshot | null;
  latestModelPly: string | null;
  trainStatus?: "running" | "completed" | "failed" | "cancelled" | null;
  liveBrushState: LiveBrushState;
  webGpuSupport: WebGpuSupportInfo | null;
  onSystemLog: (msg: string) => void;
}

export const TrainLiveViewport: React.FC<TrainLiveViewportProps> = ({
  staticPort,
  isTraining,
  hasColmap,
  progress,
  trainSnapshot,
  colmapSnapshot,
  latestModelPly,
  trainStatus,
  liveBrushState,
  webGpuSupport,
  onSystemLog,
}) => {
  const webgpuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WebGpuSplatRenderer | null>(null);
  const liveControlsRef = useRef<FirstPersonControls | null>(null);
  const liveSphereRef = useRef<THREE.Sphere | null>(null);
  const redrawLive = useRef(true);

  const sparseSphere = useMemo(() => {
    if (!colmapSnapshot || (!colmapSnapshot.positions.length && !colmapSnapshot.cameras.length)) return null;
    return getSparsePreviewSphere(colmapSnapshot);
  }, [colmapSnapshot]);

  const plyContainerRef = useRef<HTMLDivElement | null>(null);
  const plyViewerRef = useRef<GaussianSplats3D.Viewer | null>(null);
  const boundsRef = useRef<PlyBounds | null>(null);
  const hasAutoFramedPlyRef = useRef(false);
  const savedCameraRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  const [coordMode, setCoordMode] = useState<CoordMode>("y-down");
  const [flipX180, setFlipX180] = useState(false);
  const [adaptiveSplat, setAdaptiveSplat] = useState(true);
  const [pointSizePx, setPointSizePx] = useState(3.5);
  const [nativePreviewEnabled, setNativePreviewEnabled] = useState(true);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [loadingPly, setLoadingPly] = useState(false);
  const [dismissedDoneBanner, setDismissedDoneBanner] = useState(false);

  const showLiveWebGpu = isTraining || liveBrushState.isTraining;
  const livePreviewEnabled = nativePreviewEnabled && webGpuSupport?.supported !== false;
  const activePlyPath = !showLiveWebGpu
    ? trainSnapshot?.plyPath || latestModelPly || ""
    : "";
  const liveSettings = useRef({ coordMode, flipX180, adaptiveSplat, pointSizePx, colmapSnapshot, sparseSphere });
  liveSettings.current = { coordMode, flipX180, adaptiveSplat, pointSizePx, colmapSnapshot, sparseSphere };

  useEffect(() => {
    if (showLiveWebGpu) {
      void nativeTrainer.recoverState();
      void nativeTrainer.setPreviewEnabled(livePreviewEnabled);
      return () => {
        // Leaving or unmounting viewport only pauses preview snapshot production,
        // never stops background native training.
        void nativeTrainer.setPreviewEnabled(false);
      };
    }
  }, [showLiveWebGpu, livePreviewEnabled]);

  useEffect(() => {
    if (showLiveWebGpu) {
      setDismissedDoneBanner(false);
    }
  }, [showLiveWebGpu]);

  useEffect(() => {
    hasAutoFramedPlyRef.current = false;
    savedCameraRef.current = null;
    if (rendererRef.current) {
      rendererRef.current.setOrientation(coordMode, flipX180);
      redrawLive.current = true;
    }
  }, [coordMode, flipX180]);

  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.adaptiveSplatSize = adaptiveSplat;
      rendererRef.current.pointRadiusPx = pointSizePx;
      redrawLive.current = true;
    }
  }, [adaptiveSplat, pointSizePx]);

  // Live WebGPU Preview Renderer (active during brush-native training)
  useEffect(() => {
    if (!showLiveWebGpu || !livePreviewEnabled || !webgpuCanvasRef.current) return;

    const canvas = webgpuCanvasRef.current;
    const resize = new ResizeObserver(() => { redrawLive.current = true; });
    resize.observe(canvas);
    redrawLive.current = true;
    liveSphereRef.current = null;
    let device: GPUDevice | null = null;
    let disposed = false;
    let rafId = 0;
    let renderer: WebGpuSplatRenderer | null = null;

    const initDevice = createRenderOnlyWebGpuDevice();

    let previewTimerId: number | null = null;

    initDevice
      .then((gpuDevice) => {
        if (disposed) {
          gpuDevice.destroy();
          return;
        }
        device = gpuDevice;
        renderer = new WebGpuSplatRenderer(gpuDevice, canvas);
        const settings = liveSettings.current;
        renderer.setOrientation(settings.coordMode, settings.flipX180);
        renderer.adaptiveSplatSize = settings.adaptiveSplat;
        renderer.pointRadiusPx = settings.pointSizePx;
        renderer.setSparseSnapshot(settings.colmapSnapshot);
        renderer.camera.position.set(0.55, 0.35, 0.76).setLength(4.5);
        const controls = new FirstPersonControls(renderer.camera, canvas, undefined, {
          orbit: true,
          onChange: () => { redrawLive.current = true; },
        });
        liveControlsRef.current = controls;
        if (settings.sparseSphere) {
          liveSphereRef.current = settings.sparseSphere;
          frameLivePreview(renderer, controls, settings.sparseSphere);
        }
        rendererRef.current = renderer;

        const pullNativePreview = async () => {
          if (disposed || !renderer) return;
          const frame = await nativeTrainer.fetchNextPreviewFrame();
          if (!disposed && renderer && frame) {
            renderer.bindCpuPreviewFrame(frame);
            if (!liveSphereRef.current) {
              const sphere = getSampledPointSphere(frame.header.pointCount, (index, point) => {
                point.fromArray(frame.positions, index * 3);
              });
              if (sphere) {
                liveSphereRef.current = sphere;
                frameLivePreview(renderer, controls, sphere);
              }
            }
            redrawLive.current = true;
          }
          if (!disposed) {
            previewTimerId = window.setTimeout(() => {
              void pullNativePreview();
            }, 350);
          }
        };
        void pullNativePreview();

        const loop = (now: number) => {
          if (disposed || !renderer) return;
          controls.update(now);
          if (redrawLive.current) {
            renderer.render();
            redrawLive.current = false;
          }
          rafId = requestAnimationFrame(loop);
        };

        rafId = requestAnimationFrame(loop);
      })
      .catch((err) => {
        if (!disposed) {
          onSystemLog(`[WebGPU Viewport Error] ${String(err)}`);
        }
      });

    return () => {
      disposed = true;
      resize.disconnect();
      cancelAnimationFrame(rafId);
      if (previewTimerId !== null) {
        window.clearTimeout(previewTimerId);
      }
      liveControlsRef.current?.dispose();
      liveControlsRef.current = null;
      if (rendererRef.current) {
        rendererRef.current.dispose();
        rendererRef.current = null;
      }
      device?.destroy();
    };
  }, [showLiveWebGpu, livePreviewEnabled]);

  // Update sparse reference in live WebGPU renderer if it arrives late
  useEffect(() => {
    const renderer = rendererRef.current;
    const controls = liveControlsRef.current;
    if (showLiveWebGpu && renderer && controls) {
      renderer.setSparseSnapshot(colmapSnapshot);
      redrawLive.current = true;
      if (!liveSphereRef.current && sparseSphere) {
        liveSphereRef.current = sparseSphere;
        frameLivePreview(renderer, controls, sparseSphere);
      }
    }
  }, [showLiveWebGpu, colmapSnapshot, sparseSphere]);

  // Fetch bounds for idle PLY preview
  useEffect(() => {
    boundsRef.current = null;
    hasAutoFramedPlyRef.current = false;
    if (showLiveWebGpu || !activePlyPath || !activePlyPath.toLowerCase().endsWith(".ply")) {
      return;
    }
    let cancelled = false;
    invoke<PlyBounds>("get_ply_bounds", { path: activePlyPath })
      .then((b) => {
        if (cancelled) return;
        boundsRef.current = b;
        if (!hasAutoFramedPlyRef.current && !savedCameraRef.current && plyViewerRef.current) {
          hasAutoFramedPlyRef.current = true;
          frameViewerToBounds(plyViewerRef.current, b, coordMode, flipX180, "iso");
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [showLiveWebGpu, activePlyPath, coordMode, flipX180]);

  // Idle / Completed PLY Preview (or COLMAP sparse reference when idle)
  useEffect(() => {
    if (showLiveWebGpu || !staticPort || !plyContainerRef.current) return;

    const prevV = plyViewerRef.current as unknown as ViewerControlsLike | null;
    if (prevV?.camera && prevV?.controls && hasAutoFramedPlyRef.current) {
      savedCameraRef.current = {
        pos: prevV.camera.position.clone(),
        target: prevV.controls.target.clone(),
      };
    }

    let disposed = false;
    let detachWalk: (() => void) | null = null;
    const container = plyContainerRef.current;

    const threeScene = new THREE.Scene();
    threeScene.background = new THREE.Color("#0b0f17");
    threeScene.add(new THREE.GridHelper(20, 20, 0x1e293b, 0x141c2b));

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

    const viewer = createSplatViewer(container, {
      threeScene,
      cameraUp: getCameraUpVec(coordMode),
      initialCameraPosition: getInitCameraPos(coordMode),
      initialCameraLookAt: [0, 0, 0],
      sharedMemoryForWorkers: false,
      selfDrivenMode: true,
      useBuiltInControls: false,
    });
    plyViewerRef.current = viewer;
    detachWalk = attachFirstPersonControls(viewer);

    if (!activePlyPath) {
      viewer.start();
      const { controls } = viewer as unknown as ViewerControlsLike;
      if (sparseSphere && controls instanceof FirstPersonControls) {
        frameSparseReference(controls, sparseSphere, coordMode, flipX180);
      }
      return () => {
        disposed = true;
        if (detachWalk) detachWalk();
        try {
          disposeSplatViewer(viewer);
        } catch {
          // ignore
        }
        plyViewerRef.current = null;
      };
    }

    setLoadingPly(true);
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
            setSplatNavigationScale(viewer);
            const v = viewer as unknown as ViewerControlsLike;
            if (savedCameraRef.current && v.camera && v.controls) {
              v.camera.position.copy(savedCameraRef.current.pos);
              v.controls.target.copy(savedCameraRef.current.target);
              v.controls.update();
            } else if (boundsRef.current) {
              hasAutoFramedPlyRef.current = true;
              frameViewerToBounds(viewer, boundsRef.current, coordMode, flipX180, "iso");
            }
            setLoadingPly(false);
          }
        })
        .catch((err: unknown) => {
          if (!disposed) {
            setLoadingPly(false);
            onSystemLog(`[Train Preview] 加载模型预览失败: ${String(err)}`);
          }
        });
    } catch (err: unknown) {
      if (!disposed) {
        setLoadingPly(false);
        onSystemLog(`[Train Preview] 预览异常: ${String(err)}`);
      }
    }

    return () => {
      disposed = true;
      if (detachWalk) detachWalk();
      if (plyViewerRef.current) {
        try {
          disposeSplatViewer(plyViewerRef.current);
        } catch {
          // ignore
        }
        plyViewerRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showLiveWebGpu, activePlyPath, staticPort, coordMode, flipX180, reloadNonce, colmapSnapshot, sparseSphere]);

  const activeName = activePlyPath
    ? activePlyPath.split(/[/\\]/).pop() || activePlyPath
    : null;

  const handleResetView = () => {
    if (showLiveWebGpu) {
      if (rendererRef.current && liveControlsRef.current) {
        const sphere = sparseSphere ?? liveSphereRef.current ?? new THREE.Sphere(new THREE.Vector3(), 1.8);
        frameLivePreview(rendererRef.current, liveControlsRef.current, sphere);
      }
      return;
    }
    const v = plyViewerRef.current as unknown as ViewerControlsLike | null;
    if (!activePlyPath && sparseSphere && v?.controls instanceof FirstPersonControls) {
      frameSparseReference(v.controls, sparseSphere, coordMode, flipX180);
      return;
    }
    savedCameraRef.current = null;
    frameViewerToBounds(plyViewerRef.current, boundsRef.current, coordMode, flipX180, "iso");
  };

  return (
    <div className="colmap-viewport-root">
      {showLiveWebGpu ? (
        <canvas
          ref={webgpuCanvasRef}
          className="colmap-canvas-host"
          style={{ width: "100%", height: "100%", display: livePreviewEnabled ? "block" : "none", outline: "none" }}
          tabIndex={0}
        />
      ) : (
        <div ref={plyContainerRef} className="colmap-canvas-host" tabIndex={0} />
      )}

      {/* Top-Left Live Training Quality Card */}
      <div className="colmap-quality-card">
        <div className="quality-card-header">
          {showLiveWebGpu ? (
            <Sparkles size={14} className="q-icon-live" />
          ) : (
            <Cpu size={14} className="q-icon-ok" />
          )}
          <span>
            {showLiveWebGpu
              ? "Brush 原生 GPU 训练"
              : activePlyPath
              ? "3DGS 训练结果预览"
              : "等待启动原生 Rust 训练"}
          </span>
          {webGpuSupport && (
            <span
              className="q-pill"
              style={{
                marginLeft: "auto",
                fontSize: 10,
                padding: "1px 6px",
                borderRadius: 4,
                background: webGpuSupport.supported
                  ? "rgba(16, 185, 129, 0.16)"
                  : "rgba(239, 68, 68, 0.18)",
                color: webGpuSupport.supported ? "#6ee7b7" : "#fca5a5",
              }}
              title={webGpuSupport.adapterName || webGpuSupport.reason}
            >
              <Zap size={10} style={{ verticalAlign: "middle", marginRight: 2 }} />
              {webGpuSupport.supported ? "支持实时预览" : "实时预览不可用"}
            </span>
          )}
        </div>
        <div className="quality-metrics-grid">
          <div className="q-metric">
            <span className="q-label">迭代步数</span>
            <strong className="q-val">
              {progress
                ? `${progress.step.toLocaleString()} / ${progress.totalSteps.toLocaleString()}`
                : "—"}
            </strong>
          </div>
          <div className="q-metric">
            <span className="q-label">实时高斯数 / Eval</span>
            <strong className="q-val q-ok">
              {liveBrushState.splatCount > 0
                ? liveBrushState.splatCount.toLocaleString()
                : "—"}
              {liveBrushState.lastPsnr !== null
                ? ` · ${liveBrushState.lastPsnr.toFixed(1)} dB`
                : ""}
            </strong>
          </div>
          <div className="q-metric">
            <span className="q-label">
              {showLiveWebGpu ? "原生后端状态" : "当前模型"}
            </span>
            <strong className="q-val" style={{ fontSize: 12 }}>
              {showLiveWebGpu
                ? liveBrushState.phaseLabel
                : loadingPly
                ? "加载中..."
                : activeName || "稀疏参考"}
            </strong>
          </div>
        </div>
        {showLiveWebGpu && liveBrushState.gpuInUseBytes != null && (
          <div
            className="q-label"
            style={{ marginTop: 8, fontVariantNumeric: "tabular-nums" }}
            title="CubeCL 分配器采样，仅统计训练后端。预留包含已用，采样峰值可能低于瞬时峰值。"
          >
            训练显存 {(liveBrushState.gpuInUseBytes / 2 ** 30).toFixed(2)} GiB
            {liveBrushState.gpuReservedBytes != null &&
              ` · 预留 ${(liveBrushState.gpuReservedBytes / 2 ** 30).toFixed(2)} GiB`}
            {liveBrushState.gpuPeakInUseBytes != null &&
              ` · 已用峰值 ${(liveBrushState.gpuPeakInUseBytes / 2 ** 30).toFixed(2)} GiB`}
          </div>
        )}
      </div>

      {/* Top-Right Compact Controls */}
      <div className="colmap-toolbar">
        {showLiveWebGpu && (
          <>
            <button
              className={`mini-btn ${liveBrushState.isPaused ? "active-pill" : ""}`}
              onClick={() => void nativeTrainer.setPaused(!liveBrushState.isPaused)}
              title={liveBrushState.isPaused ? "恢复训练" : "暂停训练"}
            >
              {liveBrushState.isPaused ? <Play size={13} /> : <Pause size={13} />}
              {liveBrushState.isPaused ? "继续" : "暂停"}
            </button>
            <button
              className={`mini-btn ${livePreviewEnabled ? "active-pill" : ""}`}
              onClick={() => setNativePreviewEnabled((v) => !v)}
              disabled={webGpuSupport?.supported === false}
              title="关闭预览可停止读取模型并释放预览渲染资源，训练继续运行"
            >
              {webGpuSupport?.supported === false ? "预览不可用" : nativePreviewEnabled ? "预览开启" : "预览已关"}
            </button>
            <button
              className={`mini-btn ${adaptiveSplat ? "active-pill" : ""}`}
              onClick={() => setAdaptiveSplat((v) => !v)}
              title="切换按尺度自适应高斯基元尺寸 / 固定点尺寸"
            >
              {adaptiveSplat ? "自适应高斯" : "固定点云"}
            </button>
            <button
              className="mini-btn"
              onClick={() => setPointSizePx((s) => Math.max(1.5, s - 0.5))}
              title="减小渲染点径"
            >
              -
            </button>
            <button
              className="mini-btn"
              onClick={() => setPointSizePx((s) => Math.min(10, s + 0.5))}
              title="增大渲染点径"
            >
              +
            </button>
          </>
        )}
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
        >
          翻转 180°
        </button>
        <button className="mini-btn" onClick={handleResetView} title="重置观察视角">
          <RotateCcw size={13} /> 重置视角
        </button>
        {!showLiveWebGpu && (
          <button
            className="mini-btn"
            onClick={() => setReloadNonce((n) => n + 1)}
            disabled={!activePlyPath}
            title="手动刷新画面"
          >
            <RefreshCw size={13} />
          </button>
        )}
      </div>

      {showLiveWebGpu && !nativePreviewEnabled && (
        <div className="colmap-empty-overlay" style={{ pointerEvents: "none" }}>
          <p>实时预览已关闭，训练进度仍会更新。</p>
        </div>
      )}
      {showLiveWebGpu && nativePreviewEnabled && webGpuSupport && !webGpuSupport.supported && (
        <div className="colmap-empty-overlay" style={{ pointerEvents: "none" }}>
          <div className="warning-box" style={{ maxWidth: 520, pointerEvents: "auto" }}>
            <AlertTriangle size={16} />
            <div>
              当前 WebView 无法显示实时预览，原生训练进度仍会更新。
            </div>
          </div>
        </div>
      )}

      {!showLiveWebGpu && !activePlyPath && (
        <div className="colmap-empty-overlay">
          {!hasColmap ? (
            <p>请先在「03 相机位姿重建」完成几何重建，再启动 3DGS 训练。</p>
          ) : (
            <p>
              点击左侧 <strong>「启动原生训练」</strong>，<code>brush-native</code>{" "}
              将在专用 Rust GPU 线程中执行训练并通过限频二进制快照提供实时预览（支持鼠标拖拽旋转/右键平移/WASD 漫游）。
            </p>
          )}
        </div>
      )}

      {/* Bottom Live Progress Bar */}
      {showLiveWebGpu && (
        <div className="colmap-phase-overlay">
          <div className="phase-meta">
            <span>
              {progress
                ? `${liveBrushState.phaseLabel}：Step ${progress.step.toLocaleString()} / ${progress.totalSteps.toLocaleString()} (${progress.percent.toFixed(
                    1
                  )}%)`
                : liveBrushState.phaseLabel}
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

      {!showLiveWebGpu && trainStatus === "completed" && !dismissedDoneBanner && (
        <div className="colmap-phase-overlay phase-done-banner">
          <div className="phase-meta">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "#6ee7b7" }}>
              <CheckCircle2 size={14} /> brush-native 原生训练完成！模型已保存，可前往「06 三维场景」或「07 模型处理」继续质检与编辑。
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
