import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { openPath } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Cpu,
  FolderOpen,
  Settings,
  Square,
} from "lucide-react";
import {
  AiEnvReport,
  AppPaths,
  ColmapProgressPayload,
  ColmapSparseSnapshot,
  GeometryProgressPayload,
  MetricPoint,
  NativeEngineInfo,
  ProcessLogPayload,
  ProcessStatusPayload,
  ProjectDetail,
  StudioProjectSummary,
  ToolchainInfo,
  ToolsProgressPayload,
  TrainingEngineKind,
  TrainProgressPayload,
  TrainSnapshotPayload,
  WorkspaceModule,
} from "./types";
import { ProjectHub } from "./components/ProjectHub";
import { ProjectWorkspace } from "./components/ProjectWorkspace";
import { ToolsModal } from "./components/ToolsModal";
import { navigateHash, parseHashRoute, ProcessTab } from "./utils/hashRouter";
import {
  brushTrainer,
  LiveBrushState,
  probeWebGpuSupport,
  WebGpuSupportInfo,
} from "./brush/brushTrainer";
import { getNativeEngineInfo, nativeTrainer } from "./brush/nativeTrainer";

export function App() {
  const initialRouteRef = useRef(parseHashRoute());
  const initialRoute = initialRouteRef.current;

  const [toolchain, setToolchain] = useState<ToolchainInfo | null>(null);
  const [appPaths, setAppPaths] = useState<AppPaths | null>(null);
  const [projects, setProjects] = useState<StudioProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [restoringProject, setRestoringProject] = useState(initialRoute.page === "workspace");
  const [showToolsModal, setShowToolsModal] = useState(false);

  const [staticPort, setStaticPort] = useState<number | null>(null);
  const [activeModelPath, setActiveModelPath] = useState(
    initialRoute.page === "workspace" ? initialRoute.model ?? "" : ""
  );
  const [activeModule, setActiveModule] = useState<WorkspaceModule>(
    initialRoute.page === "workspace" ? initialRoute.module : "overview"
  );
  const [selectedBatchId, setSelectedBatchId] = useState<string>(
    initialRoute.page === "workspace" ? initialRoute.batch ?? "" : ""
  );
  const [processTab, setProcessTab] = useState<ProcessTab>(
    initialRoute.page === "workspace" ? initialRoute.sub ?? "crop" : "crop"
  );

  const activeProjectRef = useRef<ProjectDetail | null>(null);
  activeProjectRef.current = activeProject;

  // Runtime state
  const [aiEnv, setAiEnv] = useState<AiEnvReport | null>(null);
  const [probingAi, setProbingAi] = useState(false);
  const [runningStage, setRunningStage] = useState<string | null>(null);
  const [runningEngine, setRunningEngine] = useState<string | null>(null);
  const [statusText, setStatusText] = useState("就绪");
  const [logs, setLogs] = useState<ProcessLogPayload[]>([]);
  const [progress, setProgress] = useState<TrainProgressPayload | null>(null);
  const [colmapProgress, setColmapProgress] = useState<ColmapProgressPayload | null>(null);
  const [geometryProgress, setGeometryProgress] = useState<GeometryProgressPayload | null>(null);
  const [colmapSnapshot, setColmapSnapshot] = useState<ColmapSparseSnapshot | null>(null);
  const [lastProcessStatus, setLastProcessStatus] = useState<ProcessStatusPayload | null>(null);
  const [toolsProgress, setToolsProgress] = useState<ToolsProgressPayload | null>(null);
  const [trainSnapshot, setTrainSnapshot] = useState<TrainSnapshotPayload | null>(null);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [liveBrushState, setLiveBrushState] = useState<LiveBrushState>(() =>
    brushTrainer.getState()
  );
  const [liveNativeState, setLiveNativeState] = useState<LiveBrushState>(() =>
    nativeTrainer.getState()
  );
  const [trainEngine, setTrainEngine] = useState<TrainingEngineKind>("brush-webgpu");
  const [nativeEngineInfo, setNativeEngineInfo] = useState<NativeEngineInfo | null>(null);
  const [webGpuSupport, setWebGpuSupport] = useState<WebGpuSupportInfo | null>(null);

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

  const refreshToolchain = useCallback(() => {
    invoke<ToolchainInfo>("get_toolchain_info")
      .then(setToolchain)
      .catch((e) => appendSystemLog(`[Toolchain] 检测失败: ${String(e)}`));
  }, [appendSystemLog]);

  const probeAiEnv = useCallback(() => {
    setProbingAi(true);
    invoke<AiEnvReport>("probe_ai_environment_cmd")
      .then(setAiEnv)
      .catch((e) => appendSystemLog(`[AI Probe] 探测失败: ${String(e)}`))
      .finally(() => setProbingAi(false));
  }, [appendSystemLog]);

  const refreshProjects = useCallback(() => {
    invoke<StudioProjectSummary[]>("list_projects_cmd")
      .then(setProjects)
      .catch((e) => appendSystemLog(`[Project] 加载项目列表失败: ${String(e)}`));
  }, [appendSystemLog]);

  const refreshActiveProject = useCallback(() => {
    if (!activeProject) return;
    invoke<ProjectDetail>("get_project_detail_cmd", {
      projectDir: activeProject.summary.projectDir,
    })
      .then((detail) => {
        setActiveProject(detail);
        if (!activeModelPath && detail.summary.latestPly) {
          setActiveModelPath(detail.summary.latestPly);
        }
      })
      .catch((e) => appendSystemLog(`[Project] 刷新项目详情失败: ${String(e)}`));
  }, [activeProject, activeModelPath, appendSystemLog]);

  useEffect(() => {
    invoke<AppPaths>("get_app_paths")
      .then(setAppPaths)
      .catch((e) => appendSystemLog(`[AppPaths] 初始化失败: ${String(e)}`));
    invoke<number>("get_static_server_port")
      .then(setStaticPort)
      .catch((e) => appendSystemLog(`[StaticServer] 初始化失败: ${String(e)}`));
    refreshToolchain();
    probeAiEnv();
    refreshProjects();
    probeWebGpuSupport().then(setWebGpuSupport).catch(() => {});
    getNativeEngineInfo().then(setNativeEngineInfo).catch(() => {});
    void nativeTrainer.recoverState();

    if (initialRoute.page === "workspace") {
      invoke<ProjectDetail>("open_project_cmd", { projectDir: initialRoute.dir })
        .then((detail) => {
          applyOpenedProject(
            detail,
            initialRoute.module,
            initialRoute.model || detail.summary.latestPly || "",
            initialRoute.batch || "",
            initialRoute.sub || "crop",
            false
          );
        })
        .catch((e) => {
          appendSystemLog(`[Route] 恢复项目工作台失败: ${String(e)}`);
          navigateHash({ page: "hub" }, true);
        })
        .finally(() => setRestoringProject(false));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Listen to browser/WebView hashchange for Back/Forward navigation
  useEffect(() => {
    const onHashChange = () => {
      const route = parseHashRoute();
      if (route.page === "hub") {
        setActiveProject(null);
        return;
      }
      setActiveModule(route.module);
      setProcessTab(route.sub ?? "crop");
      setSelectedBatchId(route.batch ?? "");
      if (route.model !== undefined) {
        setActiveModelPath(route.model);
      }
      if (activeProjectRef.current?.summary.projectDir !== route.dir) {
        setRestoringProject(true);
        invoke<ProjectDetail>("open_project_cmd", { projectDir: route.dir })
          .then((detail) => {
            applyOpenedProject(
              detail,
              route.module,
              route.model || detail.summary.latestPly || "",
              route.batch || "",
              route.sub || "crop",
              false
            );
          })
          .catch(() => {
            navigateHash({ page: "hub" }, true);
          })
          .finally(() => setRestoringProject(false));
      }
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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

    const unlistenToolsProgress = listen<ToolsProgressPayload>("tools-progress", (ev) => {
      setToolsProgress(ev.payload);
    });

    const unlistenColmapProgress = listen<ColmapProgressPayload>("colmap-progress", (ev) => {
      setColmapProgress(ev.payload);
    });

    const unlistenGeoProgress = listen<GeometryProgressPayload>("geometry-progress", (ev) => {
      const gp = ev.payload;
      const curProjName = activeProjectRef.current?.summary.name;
      if (curProjName && gp.projectId && gp.projectId !== curProjName) {
        return;
      }
      setGeometryProgress(gp);
    });

    const unlistenGeoSnapshot = listen<ColmapSparseSnapshot>("geometry-snapshot", (ev) => {
      const snap = ev.payload;
      const curDir = activeProjectRef.current?.summary.projectDir;
      if (curDir && snap.projectDir && snap.projectDir !== curDir) {
        return;
      }
      setColmapSnapshot(snap);
    });

    const unlistenColmapSnapshot = listen<ColmapSparseSnapshot>("colmap-snapshot", (ev) => {
      const snap = ev.payload;
      const curDir = activeProjectRef.current?.summary.projectDir;
      if (curDir && snap.projectDir && snap.projectDir !== curDir) {
        return;
      }
      setColmapSnapshot(snap);
    });

    const unlistenTrainSnapshot = listen<TrainSnapshotPayload>("train-snapshot", (ev) => {
      setTrainSnapshot(ev.payload);
      setActiveModelPath(ev.payload.plyPath);
    });

    const unlistenWebTrainCancel = listen("web-train-cancel", () => {
      void brushTrainer.cancelTraining("任务已由用户手动停止");
    });

    const unsubBrush = brushTrainer.subscribe({
      onStateChange: (nextState) => {
        setLiveBrushState(nextState);
      },
      onProgress: (p, metric) => {
        setProgress(p);
        if (metric) {
          setMetrics((prev) => {
            const next = [...prev, metric];
            return next.length > 500 ? next.slice(next.length - 500) : next;
          });
        }
      },
      onLog: (entry) => {
        appendLog(entry);
      },
      onFinished: (plyPath) => {
        setActiveModelPath(plyPath);
      },
    });

    const unsubNative = nativeTrainer.subscribe({
      onStateChange: (nextState) => {
        setLiveNativeState(nextState);
      },
      onProgress: (p, metric) => {
        setProgress(p);
        if (metric) {
          setMetrics((prev) => {
            const next = [...prev, metric];
            return next.length > 500 ? next.slice(next.length - 500) : next;
          });
        }
      },
      onLog: (entry) => {
        appendLog(entry);
      },
      onFinished: (plyPath) => {
        setActiveModelPath(plyPath);
      },
    });

    const unlistenStatus = listen<ProcessStatusPayload>("process-status", (ev) => {
      const s = ev.payload;
      const curDir = activeProjectRef.current?.summary.projectDir;
      if (s.projectDir && curDir && s.projectDir !== curDir) {
        if (s.status !== "running") {
          refreshProjects();
        }
        return;
      }
      setLastProcessStatus(s);
      setStatusText(s.message);
      if (s.status === "running") {
        setRunningStage(s.stage);
        setRunningEngine(s.engine ?? null);
      } else {
        setRunningStage(null);
        setRunningEngine(null);
        if (s.stage === "env-setup") {
          setToolsProgress(null);
        }
        refreshProjects();
        if (s.status === "completed" && s.stage === "env-setup") {
          refreshToolchain();
          probeAiEnv();
        }
        if (s.status === "completed" && s.stage === "train" && s.outputArtifact) {
          setActiveModelPath(s.outputArtifact);
        }
        if (curDir) {
          invoke<ProjectDetail>("get_project_detail_cmd", {
            projectDir: curDir,
          })
            .then(setActiveProject)
            .catch(() => {});
        }
      }
    });

    return () => {
      unlistenLog.then((f) => f());
      unlistenProgress.then((f) => f());
      unlistenToolsProgress.then((f) => f());
      unlistenColmapProgress.then((f) => f());
      unlistenGeoProgress.then((f) => f());
      unlistenGeoSnapshot.then((f) => f());
      unlistenColmapSnapshot.then((f) => f());
      unlistenTrainSnapshot.then((f) => f());
      unlistenWebTrainCancel.then((f) => f());
      unlistenStatus.then((f) => f());
      unsubBrush();
      unsubNative();
    };
  }, [appendLog, probeAiEnv, refreshProjects, refreshToolchain]);

  const applyOpenedProject = (
    detail: ProjectDetail,
    mod: WorkspaceModule = "overview",
    modelPath: string = detail.summary.latestPly || "",
    batchId: string = "",
    subTab: ProcessTab = "crop",
    pushHash = true
  ) => {
    setActiveProject(detail);
    setActiveModule(mod);
    setActiveModelPath(modelPath);
    setSelectedBatchId(batchId);
    setProcessTab(subTab);
    setLogs([]);
    setMetrics([]);
    setProgress(null);
    setColmapProgress(null);
    setGeometryProgress(null);
    setColmapSnapshot(null);
    setTrainSnapshot(null);
    setLastProcessStatus(null);
    if (pushHash) {
      navigateHash(
        {
          page: "workspace",
          dir: detail.summary.projectDir,
          module: mod,
          model: modelPath || undefined,
          batch: batchId || undefined,
          sub: mod === "process" ? subTab : undefined,
        },
        false
      );
    }
    if (detail.summary.hasColmap || detail.summary.hasGeometry) {
      invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
        projectDir: detail.summary.projectDir,
        runId: detail.activeGeometryRunId || null,
        modelPlyPath: null,
      })
        .then(setColmapSnapshot)
        .catch(() => {});
    }
  };

  const handleOpenProject = (detail: ProjectDetail) => {
    applyOpenedProject(detail, "overview", detail.summary.latestPly || "", "", "crop", true);
  };

  const handleBackToHub = () => {
    setActiveProject(null);
    navigateHash({ page: "hub" }, false);
  };

  const handleModuleChange = (mod: WorkspaceModule) => {
    setActiveModule(mod);
    if (activeProject) {
      navigateHash(
        {
          page: "workspace",
          dir: activeProject.summary.projectDir,
          module: mod,
          model: activeModelPath || undefined,
          batch: selectedBatchId || undefined,
          sub: mod === "process" ? processTab : undefined,
        },
        false
      );
    }
  };

  const handleModelPathChange = (path: string) => {
    setActiveModelPath(path);
    if (activeProject) {
      navigateHash(
        {
          page: "workspace",
          dir: activeProject.summary.projectDir,
          module: activeModule,
          model: path || undefined,
          batch: selectedBatchId || undefined,
          sub: activeModule === "process" ? processTab : undefined,
        },
        true
      );
    }
  };

  const handleBatchChange = (batchId: string) => {
    setSelectedBatchId(batchId);
    if (activeProject) {
      navigateHash(
        {
          page: "workspace",
          dir: activeProject.summary.projectDir,
          module: activeModule,
          model: activeModelPath || undefined,
          batch: batchId || undefined,
          sub: activeModule === "process" ? processTab : undefined,
        },
        true
      );
    }
  };

  const handleProcessTabChange = (tab: ProcessTab) => {
    setProcessTab(tab);
    if (activeProject) {
      navigateHash(
        {
          page: "workspace",
          dir: activeProject.summary.projectDir,
          module: activeModule,
          model: activeModelPath || undefined,
          batch: selectedBatchId || undefined,
          sub: tab,
        },
        true
      );
    }
  };

  const handleStop = async () => {
    try {
      if (runningEngine === "brush-native" || liveNativeState.isTraining) {
        await nativeTrainer.cancelTraining("任务已由用户手动停止");
        return;
      }
      if (runningStage === "train" || liveBrushState.isTraining) {
        await brushTrainer.cancelTraining("任务已由用户手动停止");
        return;
      }
      await invoke("stop_active_process");
    } catch (err) {
      appendSystemLog(`[Stop Error] ${String(err)}`);
    }
  };

  const activeTrainEngine: TrainingEngineKind = liveBrushState.isTraining
    ? "brush-webgpu"
    : liveNativeState.isTraining || runningEngine === "brush-native"
    ? "brush-native"
    : trainEngine;
  const activeLiveBrushState =
    activeTrainEngine === "brush-native" ? liveNativeState : liveBrushState;

  const allToolsReady = Boolean(toolchain?.valid && toolchain?.canProcessData);

  return (
    <div className="studio-root">
      {/* Header */}
      <header className="studio-header">
        <div className="brand">
          {activeProject && (
            <button
              className="icon-btn"
              onClick={handleBackToHub}
              title="返回项目管理首页"
            >
              <ArrowLeft size={15} /> 项目首页
            </button>
          )}
          <Cpu size={20} className="brand-icon" />
          <div>
            <h1>3DGS Studio</h1>
            <span className="subtitle">
              {activeProject
                ? `当前项目: ${activeProject.summary.name}`
                : "Brush (Rust + WebGPU) 三维重建生产工作台"}
            </span>
          </div>
        </div>

        <div className="header-right">
          <div
            className={`env-pill ${allToolsReady ? "ok" : "warn"}`}
            onClick={() => setShowToolsModal(true)}
            title="点击查看或自动下载 Brush / FFmpeg / COLMAP 工具链"
          >
            {allToolsReady ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
            <span>
              {runningStage === "env-setup" && toolsProgress
                ? `正在${toolsProgress.phase === "extracting" ? "解压" : "下载"} ${toolsProgress.tool} (${toolsProgress.percent.toFixed(0)}%)`
                : allToolsReady
                ? "工具链就绪 (WebGPU + FFmpeg + COLMAP)"
                : toolchain?.valid
                ? "WebGPU 引擎已内置 (缺少 FFmpeg/COLMAP)"
                : "工具链未就绪 (点击配置)"}
            </span>
          </div>

          {appPaths && (
            <button
              className="icon-btn"
              onClick={() => openPath(appPaths.installDir)}
              title={appPaths.installDir}
            >
              <FolderOpen size={15} /> 安装目录
            </button>
          )}

          <button className="icon-btn" onClick={() => setShowToolsModal(true)}>
            <Settings size={15} /> 工具链设置
          </button>

          {runningStage && (
            <button className="danger-btn" onClick={handleStop}>
              <Square size={14} /> 停止任务并释放显存
            </button>
          )}
        </div>
      </header>

      {/* Body: Restoring / Project Hub / 7-Module Project Workspace */}
      {restoringProject ? (
        <div className="hub-container" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
          <div style={{ color: "#94a3b8", fontSize: 13 }}>正在恢复项目工作台与当前模块...</div>
        </div>
      ) : !activeProject ? (
        <ProjectHub
          projects={projects}
          appPaths={appPaths}
          toolchain={toolchain}
          onRefreshProjects={refreshProjects}
          onOpenProject={handleOpenProject}
          onOpenToolsModal={() => setShowToolsModal(true)}
          onLog={appendSystemLog}
        />
      ) : (
        <ProjectWorkspace
          project={activeProject}
          toolchain={toolchain}
          aiEnv={aiEnv}
          staticPort={staticPort}
          runningStage={runningStage}
          runningEngine={runningEngine}
          trainEngine={activeTrainEngine}
          onTrainEngineChange={setTrainEngine}
          nativeEngineInfo={nativeEngineInfo}
          liveBrushState={activeLiveBrushState}
          webGpuSupport={webGpuSupport}
          statusText={statusText}
          logs={logs}
          progress={progress}
          colmapProgress={colmapProgress}
          geometryProgress={geometryProgress}
          colmapSnapshot={colmapSnapshot}
          trainSnapshot={trainSnapshot}
          lastProcessStatus={lastProcessStatus}
          metrics={metrics}
          activeModule={activeModule}
          onModuleChange={handleModuleChange}
          selectedBatchId={selectedBatchId}
          onSelectedBatchChange={handleBatchChange}
          processTab={processTab}
          onProcessTabChange={handleProcessTabChange}
          activeModelPath={activeModelPath}
          onModelPathChange={handleModelPathChange}
          onSelectGeometrySnapshot={setColmapSnapshot}
          onRefreshProject={refreshActiveProject}
          onOpenToolsModal={() => setShowToolsModal(true)}
          onStopProcess={handleStop}
          onClearLogs={() => setLogs([])}
          onSystemLog={appendSystemLog}
          onResetMetrics={() => {
            setMetrics([]);
            setProgress(null);
            setTrainSnapshot(null);
          }}
          onResetColmap={() => {
            setColmapSnapshot(null);
            setColmapProgress(null);
            setGeometryProgress(null);
          }}
        />
      )}

      {showToolsModal && (
        <ToolsModal
          toolchain={toolchain}
          aiEnv={aiEnv}
          probingAi={probingAi}
          runningStage={runningStage}
          toolsProgress={toolsProgress}
          statusText={statusText}
          setupLogs={logs.filter((l) => l.stage === "env-setup")}
          onRefresh={refreshToolchain}
          onProbeAi={probeAiEnv}
          onStop={handleStop}
          onClose={() => setShowToolsModal(false)}
          onLog={appendSystemLog}
        />
      )}
    </div>
  );
}

export default App;
