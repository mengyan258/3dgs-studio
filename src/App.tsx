import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { openPath } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Play,
  RefreshCw,
  Settings,
  Square,
  Terminal,
  Trash2,
  Video,
} from "lucide-react";
import {
  EnvInfo,
  MetricPoint,
  ProcessLogPayload,
  ProcessStatusPayload,
  TrainProgressPayload,
  WorkspacePaths,
} from "./types";
import { validateColmapPath } from "./utils/pathCheck";
import { LossChart } from "./components/LossChart";

const SplatViewport = lazy(() =>
  import("./components/SplatViewport").then((m) => ({ default: m.SplatViewport }))
);

const STORAGE_ENV_KEY = "3dgs_studio_env_path";

export function App() {
  // Environment state
  const [envPath, setEnvPath] = useState<string>(
    () => localStorage.getItem(STORAGE_ENV_KEY) || ""
  );
  const [envInfo, setEnvInfo] = useState<EnvInfo | null>(null);
  const [detectedEnvs, setDetectedEnvs] = useState<EnvInfo[]>([]);
  const [showEnvModal, setShowEnvModal] = useState(false);
  const [setupPreset, setSetupPreset] = useState("ns-py310-cu121");
  const [setupEnvName, setSetupEnvName] = useState("ns-py310-cu121");
  const [setupUseMirror, setSetupUseMirror] = useState(true);

  // Pipeline configuration
  const [workspacePaths, setWorkspacePaths] = useState<WorkspacePaths | null>(null);
  const [dataType, setDataType] = useState<"video" | "images">("video");
  const [inputPath, setInputPath] = useState("workspace\\datasets\\scene.mp4");
  const [processedDir, setProcessedDir] = useState("workspace\\datasets\\scene_colmap");
  const [numFramesTarget, setNumFramesTarget] = useState(200);
  const [cameraType, setCameraType] = useState("perspective");
  const [skipColmap, setSkipColmap] = useState(false);

  const [method, setMethod] = useState("splatfacto");
  const [outputDir, setOutputDir] = useState("workspace\\outputs");
  const [experimentName, setExperimentName] = useState("scene");
  const [timestamp, setTimestamp] = useState("fixed_run");
  const [maxIterations, setMaxIterations] = useState(30000);
  const [viewerPort, setViewerPort] = useState(7007);
  const [extraArgs, setExtraArgs] = useState("");

  const [exportDir, setExportDir] = useState("workspace\\exports\\scene");

  // Runtime state
  const [runningStage, setRunningStage] = useState<string | null>(null);
  const [statusText, setStatusText] = useState("就绪");
  const [logs, setLogs] = useState<ProcessLogPayload[]>([]);
  const [progress, setProgress] = useState<TrainProgressPayload | null>(null);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);

  // 3D Viewport state
  const [viewportMode, setViewportMode] = useState<"viser" | "preview">("viser");
  const [staticPort, setStaticPort] = useState<number | null>(null);
  const [activeModelPath, setActiveModelPath] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const logEndRef = useRef<HTMLDivElement | null>(null);

  const expectedConfigYml = useMemo(() => {
    const cleanOut = outputDir.replace(/[\\/]+$/, "");
    return `${cleanOut}\\${experimentName || "scene"}\\${method}\\${
      timestamp || "fixed_run"
    }\\config.yml`;
  }, [outputDir, experimentName, method, timestamp]);

  const appendLog = useCallback((entry: ProcessLogPayload) => {
    setLogs((prev) => {
      const next = [...prev, entry];
      return next.length > 1200 ? next.slice(next.length - 1200) : next;
    });
  }, []);

  const appendSystemLog = useCallback(
    (line: string) => {
      appendLog({ stage: "studio", stream: "system", line });
    },
    [appendLog]
  );

  // Path validations (COLMAP ASCII + no spaces)
  const pathWarnings = useMemo(() => {
    const errs: string[] = [];
    for (const [label, val] of [
      ["输入数据", inputPath],
      ["建图目录", processedDir],
      ["训练输出", outputDir],
      ["导出目录", exportDir],
    ] as const) {
      const err = validateColmapPath(val);
      if (err) errs.push(`${label}: ${err}`);
    }
    return errs;
  }, [inputPath, processedDir, outputDir, exportDir]);

  // Initial workspace paths, environment detection & static server port
  useEffect(() => {
    invoke<WorkspacePaths>("get_workspace_paths")
      .then((ws) => {
        setWorkspacePaths(ws);
        setInputPath(`${ws.datasetsDir}\\scene.mp4`);
        setProcessedDir(`${ws.datasetsDir}\\scene_colmap`);
        setOutputDir(ws.outputsDir);
        setExportDir(`${ws.exportsDir}\\scene`);
      })
      .catch((e) => appendSystemLog(`[Workspace] 初始化工作目录失败: ${String(e)}`));

    invoke<number>("get_static_server_port")
      .then(setStaticPort)
      .catch((e) => appendSystemLog(`[StaticServer] 初始化失败: ${String(e)}`));

    invoke<EnvInfo[]>("detect_python_envs")
      .then((envs) => {
        setDetectedEnvs(envs);
        if (!envPath && envs.length > 0) {
          const best = envs[0];
          setEnvPath(best.path);
          setEnvInfo(best);
          localStorage.setItem(STORAGE_ENV_KEY, best.path);
        }
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!envPath.trim()) {
      setEnvInfo(null);
      return;
    }
    localStorage.setItem(STORAGE_ENV_KEY, envPath);
    invoke<EnvInfo>("validate_python_env", { envPath })
      .then(setEnvInfo)
      .catch(() => setEnvInfo(null));
  }, [envPath]);

  // Subscribe to Rust events
  useEffect(() => {
    const unlistenLog = listen<ProcessLogPayload>("process-log", (ev) => {
      appendLog(ev.payload);
    });

    const unlistenProgress = listen<TrainProgressPayload>("train-progress", (ev) => {
      const p = ev.payload;
      setProgress(p);
      if (p.loss !== null || p.psnr !== null || p.iterMs !== null) {
        setMetrics((prev) => {
          const next = [
            ...prev,
            { step: p.step, loss: p.loss, psnr: p.psnr, iterMs: p.iterMs },
          ];
          return next.length > 500 ? next.slice(next.length - 500) : next;
        });
      }
    });

    const unlistenStatus = listen<ProcessStatusPayload>("process-status", (ev) => {
      const s = ev.payload;
      setStatusText(s.message);
      if (s.status === "running") {
        setRunningStage(s.stage);
      } else {
        setRunningStage(null);
        if (s.status === "completed" && s.stage === "export" && s.outputArtifact) {
          setActiveModelPath(s.outputArtifact);
          setViewportMode("preview");
        } else if (s.status === "completed" && s.stage === "env-setup" && s.outputArtifact) {
          setEnvPath(s.outputArtifact);
          invoke<EnvInfo[]>("detect_python_envs")
            .then(setDetectedEnvs)
            .catch(() => {});
        }
      }
    });

    return () => {
      unlistenLog.then((f) => f());
      unlistenProgress.then((f) => f());
      unlistenStatus.then((f) => f());
    };
  }, [appendLog]);

  // Tauri native file drag & drop
  useEffect(() => {
    const webview = getCurrentWebview();
    const unlisten = webview.onDragDropEvent((event) => {
      if (event.payload.type === "over") {
        setIsDragging(true);
      } else if (event.payload.type === "drop") {
        setIsDragging(false);
        const paths = event.payload.paths;
        if (paths && paths.length > 0) {
          const first = paths[0];
          const lower = first.toLowerCase();
          if (lower.endsWith(".ply") || lower.endsWith(".splat") || lower.endsWith(".ksplat")) {
            setActiveModelPath(first);
            setViewportMode("preview");
            appendSystemLog(`[Drop] 已载入 3D 模型: ${first}`);
          } else if (
            lower.endsWith(".mp4") ||
            lower.endsWith(".mov") ||
            lower.endsWith(".avi") ||
            lower.endsWith(".mkv")
          ) {
            setDataType("video");
            setInputPath(first);
            appendSystemLog(`[Drop] 已设置输入视频: ${first}`);
          } else {
            setDataType("images");
            setInputPath(first);
            appendSystemLog(`[Drop] 已设置输入图片目录: ${first}`);
          }
        }
      } else {
        setIsDragging(false);
      }
    });

    return () => {
      unlisten.then((f) => f());
    };
  }, [appendSystemLog]);

  // Auto-scroll logs
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  const pickDirectory = async (setter: (val: string) => void) => {
    const selected = await open({ directory: true, multiple: false });
    if (typeof selected === "string") setter(selected);
  };

  const pickInput = async () => {
    if (dataType === "video") {
      const selected = await open({
        multiple: false,
        filters: [{ name: "Video", extensions: ["mp4", "mov", "avi", "mkv"] }],
      });
      if (typeof selected === "string") setInputPath(selected);
    } else {
      await pickDirectory(setInputPath);
    }
  };

  const handleRunProcessData = async () => {
    try {
      await invoke("start_process_data", {
        req: {
          envPath,
          dataType,
          inputPath,
          outputDir: processedDir,
          numFramesTarget: dataType === "video" ? numFramesTarget : null,
          cameraType,
          skipColmap,
        },
      });
    } catch (err) {
      appendSystemLog(`[Error] ${String(err)}`);
    }
  };

  const handleRunTrain = async () => {
    setMetrics([]);
    setProgress(null);
    setViewportMode("viser");
    try {
      await invoke("start_train", {
        req: {
          envPath,
          method,
          dataDir: processedDir,
          outputDir,
          experimentName,
          timestamp,
          maxIterations,
          viewerPort,
          extraArgs: extraArgs.trim() ? extraArgs : null,
        },
      });
    } catch (err) {
      appendSystemLog(`[Error] ${String(err)}`);
    }
  };

  const handleRunExport = async () => {
    try {
      await invoke("start_export", {
        req: {
          envPath,
          configYml: expectedConfigYml,
          outputDir: exportDir,
        },
      });
    } catch (err) {
      appendSystemLog(`[Error] ${String(err)}`);
    }
  };

  const handleStop = async () => {
    try {
      await invoke("stop_active_process");
    } catch (err) {
      appendSystemLog(`[Stop Error] ${String(err)}`);
    }
  };

  const handlePresetChange = (preset: string) => {
    setSetupPreset(preset);
    setSetupEnvName(preset);
  };

  const handleStartEnvSetup = async () => {
    const isPy311 = setupPreset.includes("py311");
    const cudaTag = setupPreset.includes("cu124")
      ? "cu124"
      : setupPreset.includes("cu118")
      ? "cu118"
      : "cu121";
    setShowEnvModal(false);
    try {
      await invoke("start_env_setup", {
        req: {
          envName: setupEnvName.trim() || setupPreset,
          pythonVersion: isPy311 ? "3.11" : "3.10",
          cudaTag,
          useMirror: setupUseMirror,
        },
      });
    } catch (err) {
      appendSystemLog(`[EnvSetup Error] ${String(err)}`);
    }
  };

  return (
    <div className={`studio-root ${isDragging ? "dragging" : ""}`}>
      {/* Header */}
      <header className="studio-header">
        <div className="brand">
          <Cpu size={20} className="brand-icon" />
          <div>
            <h1>3DGS Studio</h1>
            <span className="subtitle">Nerfstudio + gsplat 桌面工作台</span>
          </div>
        </div>

        <div className="header-right">
          <div
            className={`env-pill ${envInfo?.valid ? "ok" : "warn"}`}
            onClick={() => setShowEnvModal(true)}
            title="点击配置 Python 虚拟环境路径"
          >
            {envInfo?.valid ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
            <span>
              {envInfo?.valid
                ? `环境就绪: ${envInfo.path}`
                : "未配置有效 Nerfstudio 环境 (点击设置)"}
            </span>
          </div>

          {workspacePaths && (
            <button
              className="icon-btn"
              onClick={() => openPath(workspacePaths.workspaceDir)}
              title={workspacePaths.workspaceDir}
            >
              <FolderOpen size={15} /> 工作目录
            </button>
          )}

          <button className="icon-btn" onClick={() => setShowEnvModal(true)}>
            <Settings size={15} /> 环境设置
          </button>

          {runningStage && (
            <button className="danger-btn" onClick={handleStop}>
              <Square size={14} /> 停止任务并释放显存
            </button>
          )}
        </div>
      </header>

      {/* Main Split Body */}
      <div className="studio-body">
        {/* Left Sidebar: Task Configurator */}
        <aside className="sidebar">
          <div className="drop-zone">
            <Video size={18} />
            <span>支持直接拖拽 视频 / 图片目录 / .ply 模型 到窗口</span>
          </div>

          {pathWarnings.length > 0 && (
            <div className="warning-box">
              <AlertTriangle size={14} />
              <div>
                <strong>COLMAP 路径校验警告：</strong>
                {pathWarnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </div>
            </div>
          )}

          <section className="config-card">
            <h2>1. 抽帧建图 (ns-process-data)</h2>
            <div className="field-row">
              <label>输入类型</label>
              <div className="segmented">
                <button
                  className={dataType === "video" ? "active" : ""}
                  onClick={() => setDataType("video")}
                >
                  视频
                </button>
                <button
                  className={dataType === "images" ? "active" : ""}
                  onClick={() => setDataType("images")}
                >
                  图片目录
                </button>
              </div>
            </div>

            <div className="field">
              <label>输入路径</label>
              <div className="input-with-btn">
                <input
                  value={inputPath}
                  onChange={(e) => setInputPath(e.target.value)}
                  placeholder="D:\cxkf\datasets\scene.mp4"
                />
                <button onClick={pickInput} title="浏览">
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>

            <div className="field">
              <label>建图输出目录 (--output-dir)</label>
              <div className="input-with-btn">
                <input
                  value={processedDir}
                  onChange={(e) => setProcessedDir(e.target.value)}
                />
                <button onClick={() => pickDirectory(setProcessedDir)} title="浏览">
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>

            <div className="two-col">
              {dataType === "video" && (
                <div className="field">
                  <label>目标抽帧数</label>
                  <input
                    type="number"
                    value={numFramesTarget}
                    onChange={(e) => setNumFramesTarget(Number(e.target.value))}
                  />
                </div>
              )}
              <div className="field">
                <label>相机模型</label>
                <select
                  value={cameraType}
                  onChange={(e) => setCameraType(e.target.value)}
                >
                  <option value="perspective">perspective</option>
                  <option value="fisheye">fisheye</option>
                  <option value="equirectangular">equirectangular</option>
                </select>
              </div>
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={skipColmap}
                onChange={(e) => setSkipColmap(e.target.checked)}
              />
              跳过 COLMAP (--skip-colmap)
            </label>

            <button
              className="primary-btn full-width"
              disabled={!!runningStage || !envInfo?.hasProcessData || pathWarnings.length > 0}
              onClick={handleRunProcessData}
            >
              <Play size={14} /> 1. 抽帧建图
            </button>
          </section>

          <section className="config-card">
            <h2>2. 模型训练 (ns-train)</h2>
            <div className="two-col">
              <div className="field">
                <label>算法模型</label>
                <select value={method} onChange={(e) => setMethod(e.target.value)}>
                  <option value="splatfacto">splatfacto</option>
                  <option value="splatfacto-big">splatfacto-big</option>
                  <option value="splatfacto-mcmc">splatfacto-mcmc</option>
                  <option value="2dgs">2dgs</option>
                </select>
              </div>
              <div className="field">
                <label>最大步数</label>
                <input
                  type="number"
                  value={maxIterations}
                  onChange={(e) => setMaxIterations(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="field">
              <label>训练输出根目录 (--output-dir)</label>
              <div className="input-with-btn">
                <input value={outputDir} onChange={(e) => setOutputDir(e.target.value)} />
                <button onClick={() => pickDirectory(setOutputDir)} title="浏览">
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>

            <div className="two-col">
              <div className="field">
                <label>项目名</label>
                <input
                  value={experimentName}
                  onChange={(e) => setExperimentName(e.target.value)}
                />
              </div>
              <div className="field">
                <label>固定目录 (--timestamp)</label>
                <input value={timestamp} onChange={(e) => setTimestamp(e.target.value)} />
              </div>
            </div>

            <div className="two-col">
              <div className="field">
                <label>Viser 端口</label>
                <input
                  type="number"
                  value={viewerPort}
                  onChange={(e) => setViewerPort(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <label>附加 CLI 参数</label>
                <input
                  value={extraArgs}
                  onChange={(e) => setExtraArgs(e.target.value)}
                  placeholder="可选"
                />
              </div>
            </div>

            <button
              className="primary-btn full-width"
              disabled={!!runningStage || !envInfo?.hasTrain || pathWarnings.length > 0}
              onClick={handleRunTrain}
            >
              <Play size={14} /> 2. 开始训练
            </button>
          </section>

          <section className="config-card">
            <h2>3. 导出模型 (ns-export)</h2>
            <div className="field">
              <label>自动定位 config.yml</label>
              <input value={expectedConfigYml} readOnly className="readonly-input" />
            </div>
            <div className="field">
              <label>导出目录 (--output-dir)</label>
              <div className="input-with-btn">
                <input value={exportDir} onChange={(e) => setExportDir(e.target.value)} />
                <button onClick={() => pickDirectory(setExportDir)} title="浏览">
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>
            <button
              className="primary-btn full-width"
              disabled={!!runningStage || !envInfo?.hasExport || pathWarnings.length > 0}
              onClick={handleRunExport}
            >
              <Download size={14} /> 3. 导出模型 (.ply)
            </button>
          </section>
        </aside>

        {/* Right Workspace: 3D Viewport + Live Console */}
        <main className="workspace">
          <div className="viewport-area">
            <Suspense
              fallback={
                <div className="empty-overlay">
                  <span>正在加载 3D 视口组件...</span>
                </div>
              }
            >
              <SplatViewport
                mode={viewportMode}
                onModeChange={setViewportMode}
                viewerPort={viewerPort}
                isTraining={runningStage === "train"}
                staticPort={staticPort}
                activeModelPath={activeModelPath}
                onModelPathChange={setActiveModelPath}
                onSystemLog={appendSystemLog}
              />
            </Suspense>
          </div>

          <div className="console-area">
            <div className="console-status-bar">
              <div className="status-left">
                <Terminal size={14} />
                <span className="status-label">{statusText}</span>
              </div>

              {progress && (
                <div className="metrics-strip">
                  <span>
                    Step: <strong>{progress.step}</strong> / {progress.totalSteps} (
                    {progress.percent.toFixed(1)}%)
                  </span>
                  {progress.loss !== null && (
                    <span>
                      Loss: <strong>{progress.loss.toFixed(4)}</strong>
                    </span>
                  )}
                  {progress.psnr !== null && (
                    <span>
                      PSNR: <strong>{progress.psnr.toFixed(2)}</strong>
                    </span>
                  )}
                  {progress.speed && <span>{progress.speed}</span>}
                  {progress.eta && <span>ETA: {progress.eta}</span>}
                </div>
              )}

              <button
                className="mini-btn"
                onClick={() => setLogs([])}
                title="清空日志"
              >
                <Trash2 size={13} /> 清空
              </button>
            </div>

            {progress ? (
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
            ) : runningStage ? (
              <div className="progress-track">
                <div className="progress-fill indeterminate" />
              </div>
            ) : null}

            <div className="console-split">
              <div className="log-stream">
                {logs.length === 0 ? (
                  <div className="log-empty">
                    等待任务启动...（已强制启用 PYTHONUNBUFFERED=1 无缓冲流式输出）
                  </div>
                ) : (
                  logs.map((l, idx) => (
                    <div key={idx} className={`log-line stream-${l.stream}`}>
                      <span className="log-tag">[{l.stage}]</span>
                      <span>{l.line}</span>
                    </div>
                  ))
                )}
                <div ref={logEndRef} />
              </div>

              <div className="chart-panel">
                <LossChart points={metrics} />
              </div>
            </div>
          </div>
        </main>
      </div>

      {/* Environment Settings Modal */}
      {showEnvModal && (
        <div className="modal-backdrop" onClick={() => setShowEnvModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Python 虚拟环境配置 (Nerfstudio + gsplat)</h3>
              <button className="mini-btn" onClick={() => setShowEnvModal(false)}>
                关闭
              </button>
            </div>
            <p className="modal-desc">
              请指定包含 <code>ns-process-data.exe</code>、<code>ns-train.exe</code>、
              <code>ns-export.exe</code> 的虚拟环境根目录或 <code>Scripts</code> 目录
              （例如 <code>D:\cxkf\envs\nerfstudio\Scripts</code>）。
            </p>

            <div className="input-with-btn">
              <input
                value={envPath}
                onChange={(e) => setEnvPath(e.target.value)}
                placeholder="D:\cxkf\envs\nerfstudio\Scripts"
              />
              <button onClick={() => pickDirectory(setEnvPath)}>浏览目录</button>
            </div>

            {envInfo && (
              <div className="env-check-grid">
                <span className={envInfo.hasProcessData ? "ok" : "miss"}>
                  ns-process-data: {envInfo.hasProcessData ? "已找到" : "缺失"}
                </span>
                <span className={envInfo.hasTrain ? "ok" : "miss"}>
                  ns-train: {envInfo.hasTrain ? "已找到" : "缺失"}
                </span>
                <span className={envInfo.hasExport ? "ok" : "miss"}>
                  ns-export: {envInfo.hasExport ? "已找到" : "缺失"}
                </span>
              </div>
            )}

            <div className="detected-section">
              <div className="detected-header">
                <span>自动探测到的本机环境（按版本/目录区分）</span>
                <button
                  className="mini-btn"
                  onClick={() =>
                    invoke<EnvInfo[]>("detect_python_envs").then(setDetectedEnvs)
                  }
                >
                  <RefreshCw size={12} /> 重新扫描
                </button>
              </div>
              {detectedEnvs.length === 0 ? (
                <div className="detected-empty">未自动扫描到 Nerfstudio 环境，可使用下方「一键初始化环境」</div>
              ) : (
                <div className="detected-list">
                  {detectedEnvs.map((env) => (
                    <button
                      key={env.path}
                      className={`detected-item ${envPath === env.path ? "selected" : ""}`}
                      onClick={() => setEnvPath(env.path)}
                    >
                      <span>
                        <strong>[{env.name}]</strong> {env.path}
                      </span>
                      <span className="badge">{env.valid ? "完整可用" : "部分缺失"}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="setup-section">
              <div className="detected-header">
                <span>一键初始化环境到 workspace/envs/</span>
              </div>
              <div className="two-col">
                <div className="field">
                  <label>版本预设</label>
                  <select
                    value={setupPreset}
                    onChange={(e) => handlePresetChange(e.target.value)}
                  >
                    <option value="ns-py310-cu121">Python 3.10 + CUDA 12.1 (推荐)</option>
                    <option value="ns-py311-cu124">Python 3.11 + CUDA 12.4</option>
                    <option value="ns-py310-cu118">Python 3.10 + CUDA 11.8</option>
                  </select>
                </div>
                <div className="field">
                  <label>环境目录名（按版本隔离）</label>
                  <input
                    value={setupEnvName}
                    onChange={(e) => setSetupEnvName(e.target.value)}
                    placeholder="ns-py310-cu121"
                  />
                </div>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={setupUseMirror}
                  onChange={(e) => setSetupUseMirror(e.target.checked)}
                />
                使用 PyPI 阿里云镜像加速安装 nerfstudio
              </label>
              <button
                className="primary-btn full-width"
                disabled={!!runningStage}
                onClick={handleStartEnvSetup}
              >
                <Download size={14} /> 一键下载并初始化到 workspace/envs/{setupEnvName || setupPreset}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
