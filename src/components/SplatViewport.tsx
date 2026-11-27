import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  Box,
  ExternalLink,
  FolderOpen,
  RefreshCw,
  RotateCcw,
  Scissors,
} from "lucide-react";
import { CropResult, PlyBounds } from "../types";

interface SplatViewportProps {
  mode: "viser" | "preview";
  onModeChange: (mode: "viser" | "preview") => void;
  viewerPort: number;
  isTraining: boolean;
  staticPort: number | null;
  activeModelPath: string;
  onModelPathChange: (path: string) => void;
  onSystemLog: (msg: string) => void;
}

export const SplatViewport: React.FC<SplatViewportProps> = ({
  mode,
  onModeChange,
  viewerPort,
  isTraining,
  staticPort,
  activeModelPath,
  onModelPathChange,
  onSystemLog,
}) => {
  const [viserNonce, setViserNonce] = useState(0);
  const [viserReady, setViserReady] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<GaussianSplats3D.Viewer | null>(null);
  const boxHelperRef = useRef<THREE.Box3Helper | null>(null);

  const [bounds, setBounds] = useState<PlyBounds | null>(null);
  const [cropBox, setCropBox] = useState({
    minX: -5,
    maxX: 5,
    minY: -5,
    maxY: 5,
    minZ: -5,
    maxZ: 5,
  });
  const [showCropPanel, setShowCropPanel] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [cropping, setCropping] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);

  const viserUrl = `http://localhost:${viewerPort}`;

  const probeViser = async () => {
    try {
      const ok = await invoke<boolean>("check_viser_ready", { port: viewerPort });
      setViserReady(ok);
      if (ok) {
        setViserNonce((n) => n + 1);
      }
    } catch {
      setViserReady(false);
    }
  };

  useEffect(() => {
    if (mode !== "viser") return;
    let cancelled = false;

    const check = async () => {
      try {
        const ok = await invoke<boolean>("check_viser_ready", { port: viewerPort });
        if (!cancelled) {
          setViserReady(ok);
        }
      } catch {
        if (!cancelled) setViserReady(false);
      }
    };

    check();
    const timer = isTraining ? setInterval(check, 2000) : null;
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [mode, viewerPort, isTraining]);

  // Inspect PLY bounds whenever activeModelPath changes
  useEffect(() => {
    if (!activeModelPath || !activeModelPath.toLowerCase().endsWith(".ply")) {
      setBounds(null);
      return;
    }
    invoke<PlyBounds>("get_ply_bounds", { path: activeModelPath })
      .then((b) => {
        setBounds(b);
        setCropBox({
          minX: Number(b.minX.toFixed(2)),
          maxX: Number(b.maxX.toFixed(2)),
          minY: Number(b.minY.toFixed(2)),
          maxY: Number(b.maxY.toFixed(2)),
          minZ: Number(b.minZ.toFixed(2)),
          maxZ: Number(b.maxZ.toFixed(2)),
        });
      })
      .catch((err) => {
        onSystemLog(`[Preview] 读取 PLY 包围盒失败: ${String(err)}`);
      });
  }, [activeModelPath, onSystemLog]);

  // Mount / reload GaussianSplats3D Viewer
  useEffect(() => {
    if (mode !== "preview" || !activeModelPath || !staticPort || !containerRef.current) {
      return;
    }

    let disposed = false;
    let rafId = 0;
    const pressedKeys = new Set<string>();
    setLoadingModel(true);
    setViewerError(null);

    const container = containerRef.current;
    container.innerHTML = "";

    const threeScene = new THREE.Scene();
    const box3 = new THREE.Box3(
      new THREE.Vector3(cropBox.minX, cropBox.minY, cropBox.minZ),
      new THREE.Vector3(cropBox.maxX, cropBox.maxY, cropBox.maxZ)
    );
    const helper = new THREE.Box3Helper(box3, 0x38bdf8);
    helper.visible = showCropPanel;
    threeScene.add(helper);
    boxHelperRef.current = helper;

    const viewer = new GaussianSplats3D.Viewer({
      rootElement: container,
      threeScene,
      cameraUp: [0, -1, 0],
      initialCameraPosition: [0, -2, 4],
      initialCameraLookAt: [0, 0, 0],
      sharedMemoryForWorkers: false,
      selfDrivenMode: true,
      useBuiltInControls: true,
    });
    viewerRef.current = viewer;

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

    const stepWalkthrough = (now: number) => {
      if (disposed) return;
      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      if (pressedKeys.size > 0) {
        const v = viewer as unknown as {
          camera?: THREE.Camera;
          controls?: { target: THREE.Vector3; update: () => void };
        };
        if (v.camera && v.controls) {
          const speed =
            pressedKeys.has("ShiftLeft") || pressedKeys.has("ShiftRight")
              ? 4.5
              : 1.5;
          v.camera.getWorldDirection(forward).normalize();
          upVec.copy(v.camera.up).normalize();
          right.crossVectors(forward, upVec).normalize();

          moveDelta.set(0, 0, 0);
          if (pressedKeys.has("KeyW") || pressedKeys.has("ArrowUp")) {
            moveDelta.add(forward);
          }
          if (pressedKeys.has("KeyS") || pressedKeys.has("ArrowDown")) {
            moveDelta.sub(forward);
          }
          if (pressedKeys.has("KeyD") || pressedKeys.has("ArrowRight")) {
            moveDelta.add(right);
          }
          if (pressedKeys.has("KeyA") || pressedKeys.has("ArrowLeft")) {
            moveDelta.sub(right);
          }
          if (pressedKeys.has("KeyE") || pressedKeys.has("Space")) {
            moveDelta.add(upVec);
          }
          if (pressedKeys.has("KeyQ") || pressedKeys.has("KeyC")) {
            moveDelta.sub(upVec);
          }

          if (moveDelta.lengthSq() > 0) {
            moveDelta.normalize().multiplyScalar(speed * dt);
            v.camera.position.add(moveDelta);
            v.controls.target.add(moveDelta);
            v.controls.update();
          }
        }
      }
      rafId = requestAnimationFrame(stepWalkthrough);
    };

    const url = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
      activeModelPath
    )}`;

    viewer
      .addSplatScene(url, {
        splatAlphaRemovalThreshold: 5,
        showLoadingUI: false,
      })
      .then(() => {
        if (!disposed) {
          viewer.start();
          setLoadingModel(false);
          rafId = requestAnimationFrame(stepWalkthrough);
          onSystemLog(`[Preview] 已加载模型: ${activeModelPath}`);
        }
      })
      .catch((err: unknown) => {
        if (!disposed) {
          setLoadingModel(false);
          const msg = err instanceof Error ? err.message : String(err);
          setViewerError(`模型加载失败: ${msg}`);
          onSystemLog(`[Preview] 模型加载失败: ${msg}`);
        }
      });

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      boxHelperRef.current = null;
      if (viewerRef.current) {
        try {
          viewerRef.current.dispose();
        } catch {
          // ignore dispose error
        }
        viewerRef.current = null;
      }
      container.innerHTML = "";
    };
    // Intentionally only reload when model path, staticPort, or mode changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, activeModelPath, staticPort]);

  // Update bounding box wireframe live without reloading splats
  useEffect(() => {
    if (boxHelperRef.current) {
      boxHelperRef.current.visible = showCropPanel;
      boxHelperRef.current.box.set(
        new THREE.Vector3(cropBox.minX, cropBox.minY, cropBox.minZ),
        new THREE.Vector3(cropBox.maxX, cropBox.maxY, cropBox.maxZ)
      );
    }
  }, [cropBox, showCropPanel]);

  const handlePickModel = async () => {
    const selected = await open({
      multiple: false,
      filters: [
        {
          name: "3D Gaussian Splatting",
          extensions: ["ply", "splat", "ksplat"],
        },
      ],
    });
    if (typeof selected === "string") {
      onModelPathChange(selected);
      onModeChange("preview");
    }
  };

  const handleResetCamera = () => {
    const v = viewerRef.current as unknown as {
      camera?: THREE.Camera;
      controls?: { target: THREE.Vector3; update: () => void };
    } | null;
    if (v?.camera && v?.controls) {
      v.camera.position.set(0, -2, 4);
      v.controls.target.set(0, 0, 0);
      v.controls.update();
    }
  };

  const handleCropAndSave = async () => {
    if (!activeModelPath || !activeModelPath.toLowerCase().endsWith(".ply")) {
      onSystemLog("[Crop] 目前仅支持对 .ply 文件执行包围盒裁剪");
      return;
    }

    const defaultOut = activeModelPath.replace(/\.ply$/i, "_cropped.ply");
    const target = await save({
      defaultPath: defaultOut,
      filters: [{ name: "PLY Point Cloud", extensions: ["ply"] }],
    });
    if (!target) return;

    setCropping(true);
    try {
      const res = await invoke<CropResult>("crop_ply", {
        inputPath: activeModelPath,
        outputPath: target,
        minX: cropBox.minX,
        maxX: cropBox.maxX,
        minY: cropBox.minY,
        maxY: cropBox.maxY,
        minZ: cropBox.minZ,
        maxZ: cropBox.maxZ,
      });
      onSystemLog(
        `[Crop] 裁剪完成: 保留 ${res.keptCount.toLocaleString()} / ${res.originalCount.toLocaleString()} 个高斯点 -> ${res.outputPath}`
      );
      onModelPathChange(res.outputPath);
    } catch (err) {
      onSystemLog(`[Crop] 裁剪失败: ${String(err)}`);
    } finally {
      setCropping(false);
    }
  };

  return (
    <div className="viewport-panel">
      <div className="viewport-toolbar">
        <div className="tab-group">
          <button
            className={`tab-btn ${mode === "viser" ? "active" : ""}`}
            onClick={() => onModeChange("viser")}
          >
            Viser 实时训练视图
            {isTraining && <span className="live-dot" />}
          </button>
          <button
            className={`tab-btn ${mode === "preview" ? "active" : ""}`}
            onClick={() => onModeChange("preview")}
          >
            Three.js 成品预览与裁剪
          </button>
        </div>

        <div className="toolbar-actions">
          {mode === "viser" ? (
            <>
              <span className="port-badge">{viserUrl}</span>
              <button
                className="icon-btn"
                title="探测并刷新 Viser 视图"
                onClick={probeViser}
              >
                <RefreshCw size={14} /> 刷新
              </button>
              <button
                className="icon-btn"
                title="在系统浏览器打开"
                onClick={() => openUrl(viserUrl)}
              >
                <ExternalLink size={14} /> 浏览器打开
              </button>
            </>
          ) : (
            <>
              <button className="icon-btn" onClick={handlePickModel}>
                <FolderOpen size={14} /> 打开模型 (.ply/.splat)
              </button>
              <button
                className="icon-btn"
                onClick={handleResetCamera}
                disabled={!activeModelPath}
              >
                <RotateCcw size={14} /> 重置视角
              </button>
              <button
                className={`icon-btn ${showCropPanel ? "active-btn" : ""}`}
                onClick={() => setShowCropPanel((s) => !s)}
                disabled={!bounds}
              >
                <Box size={14} /> 包围盒裁剪
              </button>
            </>
          )}
        </div>
      </div>

      <div className="viewport-body">
        {mode === "viser" ? (
          <div className="viser-wrap">
            {viserReady ? (
              <iframe
                key={`${viserUrl}-${viserNonce}`}
                src={viserUrl}
                title="Viser Live Viewer"
                className="viser-iframe"
              />
            ) : (
              <div className="empty-overlay">
                <p>
                  {isTraining
                    ? `正在等待 Viser 服务启动（端口 ${viewerPort}）...`
                    : `Viser 实时视图未启动（端口 ${viewerPort}）`}
                </p>
                <span style={{ fontSize: 12, color: "#64748b" }}>
                  请先在右上角配置 Nerfstudio 环境，并点击左侧「2. 开始训练」；训练启动后将自动连接。
                </span>
                <button className="icon-btn" onClick={probeViser}>
                  <RefreshCw size={14} /> 手动检测连接
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="preview-wrap">
            <div ref={containerRef} className="three-canvas-host" tabIndex={0} />
            {activeModelPath && !loadingModel && !viewerError && (
              <div className="nav-hint">
                左键旋转 · 右键平移 · 滚轮缩放 · <strong>W/A/S/D</strong> 漫游 ·{" "}
                <strong>Q/E</strong> 升降 · <strong>Shift</strong> 加速
              </div>
            )}
            {!activeModelPath && (
              <div className="empty-overlay">
                <p>尚未加载 3DGS 模型</p>
                <button className="primary-btn" onClick={handlePickModel}>
                  <FolderOpen size={15} /> 选择导出的 .ply / .splat 文件
                </button>
              </div>
            )}
            {loadingModel && (
              <div className="empty-overlay">
                <p>正在通过本地静态服务零拷贝加载模型...</p>
              </div>
            )}
            {viewerError && (
              <div className="empty-overlay error-text">
                <p>{viewerError}</p>
              </div>
            )}

            {showCropPanel && bounds && (
              <div className="crop-drawer">
                <div className="crop-header">
                  <span>包围盒裁剪 ({bounds.vertexCount.toLocaleString()} 点)</span>
                  <button
                    className="mini-btn"
                    onClick={() =>
                      setCropBox({
                        minX: Number(bounds.minX.toFixed(2)),
                        maxX: Number(bounds.maxX.toFixed(2)),
                        minY: Number(bounds.minY.toFixed(2)),
                        maxY: Number(bounds.maxY.toFixed(2)),
                        minZ: Number(bounds.minZ.toFixed(2)),
                        maxZ: Number(bounds.maxZ.toFixed(2)),
                      })
                    }
                  >
                    重置范围
                  </button>
                </div>

                {(["X", "Y", "Z"] as const).map((axis) => {
                  const minKey = `min${axis}` as keyof typeof cropBox;
                  const maxKey = `max${axis}` as keyof typeof cropBox;
                  const bMin = bounds[minKey];
                  const bMax = bounds[maxKey];
                  return (
                    <div key={axis} className="crop-axis">
                      <div className="crop-axis-label">
                        <span>{axis} 轴</span>
                        <span>
                          {cropBox[minKey].toFixed(2)} ~ {cropBox[maxKey].toFixed(2)}
                        </span>
                      </div>
                      <div className="crop-sliders">
                        <input
                          type="range"
                          min={bMin}
                          max={bMax}
                          step={0.05}
                          value={cropBox[minKey]}
                          onChange={(e) =>
                            setCropBox((prev) => ({
                              ...prev,
                              [minKey]: Math.min(Number(e.target.value), prev[maxKey]),
                            }))
                          }
                        />
                        <input
                          type="range"
                          min={bMin}
                          max={bMax}
                          step={0.05}
                          value={cropBox[maxKey]}
                          onChange={(e) =>
                            setCropBox((prev) => ({
                              ...prev,
                              [maxKey]: Math.max(Number(e.target.value), prev[minKey]),
                            }))
                          }
                        />
                      </div>
                    </div>
                  );
                })}

                <button
                  className="primary-btn full-width"
                  onClick={handleCropAndSave}
                  disabled={cropping}
                >
                  <Scissors size={14} />{" "}
                  {cropping ? "正在裁剪保存..." : "执行裁剪并保存为新 .ply"}
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
