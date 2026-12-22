import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { confirm } from "@tauri-apps/plugin-dialog";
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
  TrainProgressPayload,
  TrainSnapshotPayload,
  WorkspaceModule,
} from "./types";
import { ProjectHub } from "./components/ProjectHub";
import { ProjectWorkspace } from "./components/ProjectWorkspace";
import { TitleBar } from "./components/TitleBar";
import { ToolsModal } from "./components/ToolsModal";
import { AppRoute, navigateHash, parseHashRoute, ProcessTab } from "./utils/hashRouter";
import { Workbench } from "./scene/Workbench";
import {
  getNativeEngineInfo,
  IDLE_BRUSH_STATE,
  LiveBrushState,
  nativeTrainer,
  probeWebGpuSupport,
  WebGpuSupportInfo,
} from "./brush/nativeTrainer";

export function App() {
  const initialRouteRef = useRef(parseHashRoute());
  const initialRoute = initialRouteRef.current;
  const [route, setRoute] = useState<AppRoute>(initialRoute);
  const [activeSceneId, setActiveSceneId] = useState<string | null>(null);
  const [requestedModel, setRequestedModel] = useState<{ paths: string[]; mode: "library" | "add" | "new" } | null>(null);
  const [projectRevision, setProjectRevision] = useState(0);
  const [creatingProject, setCreatingProject] = useState(false);
  const go = useCallback((next: AppRoute) => {
    setRoute(next);
    navigateHash(next);
  }, []);
  const clearRequestedModel = useCallback(() => setRequestedModel(null), []);

  const [toolchain, setToolchain] = useState<ToolchainInfo | null>(null);
  const [appPaths, setAppPaths] = useState<AppPaths | null>(null);
  const [projects, setProjects] = useState<StudioProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [restoringProject, setRestoringProject] = useState(initialRoute.page === "workspace");
  const [showToolsModal, setShowToolsModal] = useState(false);
  const checkedColmapOnStartup = useRef(false);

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
  const [runningProject, setRunningProject] = useState<string | null>(null);
  const taskRef = useRef<ProcessStatusPayload | null>(null);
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
  const [liveNativeState, setLiveNativeState] = useState<LiveBrushState>(() =>
    nativeTrainer.getState()
  );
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
      void invoke("append_app_log", { stage: "studio", stream: "frontend", line }).catch(() => {});
    },
    [appendLog]
  );

  const refreshToolchain = useCallback(() => {
    invoke<ToolchainInfo>("get_toolchain_info")
      .then(setToolchain)
      .catch((e) => appendSystemLog(`[Toolchain] 检测失败: ${String(e)}`));
  }, [appendSystemLog]);

  useEffect(() => {
    if (!toolchain || runningStage || showToolsModal || checkedColmapOnStartup.current) return;
    checkedColmapOnStartup.current = true;
    const gpu = toolchain?.colmapGpu;
    const download = gpu?.recommendedDownload;
    if (!gpu || !download) return;
    const target = download.cudaVersion ? `CUDA ${download.cudaVersion} 版` : "CPU 版";
    void confirm(
      `${gpu.message}\n\n建议下载 COLMAP ${download.version} ${target}。`,
      { title: "COLMAP 安装建议", kind: "info", okLabel: "前往下载", cancelLabel: "稍后" }
    )
      .then((accepted) => { if (accepted) setShowToolsModal(true); })
      .catch((err) => appendSystemLog(`[COLMAP] 无法显示安装提示: ${String(err)}`));
  }, [toolchain, runningStage, showToolsModal, appendSystemLog]);

  const openToolsModal = useCallback(() => {
    setShowToolsModal(true);
    refreshToolchain();
  }, [refreshToolchain]);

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
    return invoke<ProjectDetail>("get_project_detail_cmd", {
      projectDir: activeProject.summary.projectDir,
    })
      .then((detail) => {
        if (activeProjectRef.current?.summary.projectDir !== detail.summary.projectDir) return;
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
          const current = parseHashRoute();
          if (current.page !== "workspace" || current.dir !== initialRoute.dir) return;
          applyOpenedProject(
            detail,
            current.module,
            current.model || detail.summary.latestPly || "",
            current.batch || "",
            current.sub || "crop",
            false
          );
        })
        .catch((e) => {
          appendSystemLog(`[Route] 恢复项目工作台失败: ${String(e)}`);
          if (parseHashRoute().page === "workspace") go({ page: "training" });
        })
        .finally(() => setRestoringProject(false));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Listen to browser/WebView hashchange for Back/Forward navigation
  useEffect(() => {
    const onHashChange = () => {
      const route = parseHashRoute();
      setRoute(route);
      if (route.page !== "workspace") {
        setRestoringProject(false);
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
            const current = parseHashRoute();
            if (current.page !== "workspace" || current.dir !== route.dir) return;
            applyOpenedProject(
              detail,
              current.module,
              current.model || detail.summary.latestPly || "",
              current.batch || "",
              current.sub || "crop",
              false
            );
          })
          .catch(() => {
            const current = parseHashRoute();
            if (current.page === "workspace" && current.dir === route.dir) go({ page: "training" });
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
      if (!taskRef.current?.projectDir || taskRef.current.projectDir !== activeProjectRef.current?.summary.projectDir) return;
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
      if (!taskRef.current?.projectDir || taskRef.current.projectDir !== activeProjectRef.current?.summary.projectDir) return;
      setColmapProgress(ev.payload);
    });

    const unlistenGeoProgress = listen<GeometryProgressPayload>("geometry-progress", (ev) => {
      const gp = ev.payload;
      const current = activeProjectRef.current?.summary.projectDir;
      if (!current || taskRef.current?.projectDir !== current) {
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
      const curDir = activeProjectRef.current?.summary.projectDir;
      if (!curDir || (ev.payload.projectDir ?? taskRef.current?.projectDir) !== curDir) return;
      setTrainSnapshot(ev.payload);
      setActiveModelPath(ev.payload.plyPath);
    });

    const unsubNative = nativeTrainer.subscribe({
      onStateChange: (nextState) => {
        setLiveNativeState(nextState);
      },
      onProgress: (p, metric, projectDir) => {
        if (projectDir && activeProjectRef.current?.summary.projectDir !== projectDir) return;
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
      onFinished: (plyPath, projectDir) => {
        if (activeProjectRef.current?.summary.projectDir === projectDir) setActiveModelPath(plyPath);
      },
    });

    const unlistenStatus = listen<ProcessStatusPayload>("process-status", (ev) => {
      const s = ev.payload;
      const curDir = activeProjectRef.current?.summary.projectDir;
      const active = taskRef.current;
      if (s.status !== "running" && active && (active.stage !== s.stage ||
          (active.projectDir ?? null) !== (s.projectDir ?? null) ||
          (active.runId && s.runId && active.runId !== s.runId))) return;
      setStatusText(s.message);
      if (s.projectDir ? s.projectDir === curDir : !curDir) setLastProcessStatus(s);
      if (s.status === "running") {
        taskRef.current = s;
        setRunningStage(s.stage);
        setRunningEngine(s.engine ?? null);
        setRunningProject(s.projectDir ?? null);
      } else {
        taskRef.current = null;
        setRunningStage(null);
        setRunningEngine(null);
        setRunningProject(null);
        if (s.stage === "env-setup") {
          setToolsProgress(null);
        }
        refreshProjects();
        if (s.stage === "train") setProjectRevision((value) => value + 1);
        if (s.status === "completed" && s.stage === "env-setup") {
          refreshToolchain();
          probeAiEnv();
        }
        if ((s.status === "completed" || s.status === "cancelled") && s.stage === "train" && s.outputArtifact && s.projectDir === curDir) {
          setActiveModelPath(s.outputArtifact);
        }
        if (curDir && (!s.projectDir || s.projectDir === curDir)) {
          invoke<ProjectDetail>("get_project_detail_cmd", {
            projectDir: curDir,
          })
            .then((detail) => {
              if (activeProjectRef.current?.summary.projectDir === curDir) setActiveProject(detail);
            })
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
      unlistenStatus.then((f) => f());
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
      go(
        {
          page: "workspace",
          dir: detail.summary.projectDir,
          module: mod,
          model: modelPath || undefined,
          batch: batchId || undefined,
          sub: mod === "process" ? subTab : undefined,
        }
      );
    }
    if (detail.summary.hasColmap || detail.summary.hasGeometry) {
      invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
        projectDir: detail.summary.projectDir,
        runId: detail.activeGeometryRunId || null,
        modelPlyPath: null,
      })
        .then((snapshot) => {
          if (activeProjectRef.current?.summary.projectDir === detail.summary.projectDir) setColmapSnapshot(snapshot);
        })
        .catch(() => {});
    }
  };

  const handleOpenProject = (detail: ProjectDetail, mode: WorkspaceModule = "overview", plyPath = detail.summary.latestPly || "") => {
    setCreatingProject(false);
    applyOpenedProject(detail, mode, plyPath, "", "crop", true);
  };

  const openTraining = () => {
    if (!activeProject) return go({ page: "training" });
    go({
      page: "workspace", dir: activeProject.summary.projectDir, module: activeModule,
      model: activeModelPath || undefined, batch: selectedBatchId || undefined,
      sub: activeModule === "process" ? processTab : undefined,
    });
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
      await invoke("stop_active_process");
    } catch (err) {
      appendSystemLog(`[Stop Error] ${String(err)}`);
    }
  };

  return (
    <div className="studio-root">
      <TitleBar
        section={route.page === "workspace" || route.page === "training" ? "training" : route.page === "scene" ? "scenes" : route.page}
        taskLabel={runningProject ? projects.find((project) => project.projectDir === runningProject)?.name ?? runningProject.split(/[\\/]/).pop() : undefined}
        appPaths={appPaths}
        toolchain={toolchain}
        runningStage={runningStage}
        runningEngine={runningEngine}
        isNativeTraining={liveNativeState.isTraining}
        toolsProgress={toolsProgress}
        showToolsModal={showToolsModal}
        onNavigate={(section) => {
          if (section === "training") openTraining();
          else if (section === "scenes" && activeSceneId) go({ page: "scene", id: activeSceneId });
          else go({ page: section });
        }}
        onToggleToolsModal={() => setShowToolsModal((prev) => !prev)}
        onStop={handleStop}
      />

      <Workbench route={route} navigate={go} port={staticPort} projects={projects} running={Boolean(runningStage) || liveNativeState.isTraining}
        runningStage={runningStage} statusText={statusText} logs={logs}
        projectRevision={projectRevision} requestedModel={requestedModel} onModelRequestHandled={clearRequestedModel}
        onOpenProject={handleOpenProject} onActiveScene={setActiveSceneId}
        onCreateProject={() => { setCreatingProject(true); go({ page: "training" }); }} />
      {route.page === "workspace" && restoringProject && (
        <div className="hub-container" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
          <div style={{ color: "#94a3b8", fontSize: 13 }}>正在恢复项目工作台与当前模块...</div>
        </div>
      )}
      {route.page === "training" && (
        <ProjectHub
          key={creatingProject ? "create" : "browse"}
          initiallyCreating={creatingProject}
          projects={projects}
          appPaths={appPaths}
          toolchain={toolchain}
          onRefreshProjects={refreshProjects}
          onOpenProject={handleOpenProject}
          onOpenToolsModal={openToolsModal}
          onLog={appendSystemLog}
        />
      )}
      {route.page === "workspace" && !restoringProject && activeProject && (
        <ProjectWorkspace
          project={activeProject}
          onProjectList={() => { setCreatingProject(false); go({ page: "training" }); }}
          hasActiveScene={Boolean(activeSceneId)}
          onAddModelToScene={(paths, mode = "library") => {
            setRequestedModel({ paths, mode });
            if (mode === "library" || mode === "new") go({ page: "library" });
          }}
          toolchain={toolchain}
          aiEnv={aiEnv}
          staticPort={staticPort}
          runningStage={runningStage}
          taskOwnedByProject={runningProject === activeProject.summary.projectDir}
          runningEngine={runningEngine}
          nativeEngineInfo={nativeEngineInfo}
          liveBrushState={liveNativeState.projectDir === activeProject.summary.projectDir ? liveNativeState : IDLE_BRUSH_STATE}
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
          onOpenToolsModal={openToolsModal}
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
          appPaths={appPaths}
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
