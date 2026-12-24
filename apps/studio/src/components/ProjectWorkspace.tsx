import { TrainingSettings } from "../largeScene/TrainingSettings";
import { useLargeSceneTraining } from "../largeScene/useLargeSceneTraining";
import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Channel, invoke } from "@tauri-apps/api/core";
import { confirm, open, save } from "@tauri-apps/plugin-dialog";
import { openPath } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  Box,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Cpu,
  Download,
  Film,
  FolderOpen,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  LoaderCircle,
  Play,
  Plus,
  RefreshCw,
  Scissors,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Terminal,
  Trash2,
  Wifi,
} from "lucide-react";
import {
  AiEnvReport,
  AssetBatch,
  AssetImportProgress,
  CaptureImportResult,
  CaptureSessionInfo,
  ColmapProgressPayload,
  ColmapSparseSnapshot,
  ExportFormat,
  ExportModelResult,
  GeometryProgressPayload,
  GeometryQualityReport,
  KeyframeCandidate,
  MediaItem,
  MediaQualitySummary,
  MetricPoint,
  NativeEngineInfo,
  ProcessLogPayload,
  ProcessStatusPayload,
  ProjectDetail,
  RegistrationStatus,
  ToolchainInfo,
  TrainProgressPayload,
  TrainSnapshotPayload,
  TrainingCheckpoint,
  WorkspaceModule,
} from "../types";
import { AssetReferenceImpact } from "../scene/types";
import { HelpTip } from "./HelpTip";
import { CaptureImportModal } from "./CaptureImportModal";
import { LanReceiveModal } from "./LanReceiveModal";
import { ReshootGuidancePanel } from "./ReshootGuidancePanel";
import { LossChart } from "./LossChart";
import { MaskWorkspace } from "./MaskWorkspace";
import { VirtualizedMediaGrid } from "./VirtualizedMediaGrid";
import { registrationLabels, useGeometryRegistration } from "../hooks/useGeometryRegistration";
import { ProcessTab } from "../utils/hashRouter";
import { formatBytes } from "../utils/splatViewerUtils";
import { LiveBrushState, nativeTrainer, WebGpuSupportInfo } from "../brush/nativeTrainer";

const SceneViewport = lazy(() =>
  import("./SceneViewport").then((m) => ({ default: m.SceneViewport }))
);
const ModelProcessViewport = lazy(() =>
  import("./ModelProcessViewport").then((m) => ({ default: m.ModelProcessViewport }))
);
const ColmapViewport = lazy(() =>
  import("./ColmapViewport").then((m) => ({ default: m.ColmapViewport }))
);
const TrainLiveViewport = lazy(() =>
  import("./TrainLiveViewport").then((m) => ({ default: m.TrainLiveViewport }))
);
const LargeScenePreviewViewport = lazy(() =>
  import("./LargeScenePreviewViewport").then((m) => ({ default: m.LargeScenePreviewViewport }))
);

interface ProjectWorkspaceProps {
  onProjectList: () => void;
  hasActiveScene?: boolean;
  onAddModelToScene: (plyPaths: string[], mode?: "library" | "add" | "new") => void;
  project: ProjectDetail;
  toolchain: ToolchainInfo | null;
  aiEnv: AiEnvReport | null;
  staticPort: number | null;
  runningStage: string | null;
  taskOwnedByProject: boolean;
  runningEngine: string | null;
  nativeEngineInfo: NativeEngineInfo | null;
  liveBrushState: LiveBrushState;
  webGpuSupport: WebGpuSupportInfo | null;
  statusText: string;
  logs: ProcessLogPayload[];
  progress: TrainProgressPayload | null;
  colmapProgress: ColmapProgressPayload | null;
  geometryProgress: GeometryProgressPayload | null;
  colmapSnapshot: ColmapSparseSnapshot | null;
  trainSnapshot: TrainSnapshotPayload | null;
  lastProcessStatus: ProcessStatusPayload | null;
  metrics: MetricPoint[];
  activeModule: WorkspaceModule;
  onModuleChange: (mod: WorkspaceModule) => void;
  selectedBatchId: string;
  onSelectedBatchChange: (batchId: string) => void;
  processTab: ProcessTab;
  onProcessTabChange: (tab: ProcessTab) => void;
  activeModelPath: string;
  onModelPathChange: (path: string) => void;
  onSelectGeometrySnapshot: (snap: ColmapSparseSnapshot | null) => void;
  onRefreshProject: () => void | Promise<void>;
  onOpenToolsModal: () => void;
  onStopProcess: () => void;
  onClearLogs: () => void;
  onSystemLog: (msg: string) => void;
  onResetMetrics: () => void;
  onResetColmap: () => void;
}

const MODULES: { id: WorkspaceModule; label: string; icon: React.ReactNode }[] = [
  { id: "overview", label: "概览", icon: <LayoutDashboard size={16} /> },
  { id: "assets", label: "素材", icon: <ImageIcon size={16} /> },
  { id: "colmap", label: "几何", icon: <Camera size={16} /> },
  { id: "masks", label: "遮罩", icon: <ShieldCheck size={16} /> },
  { id: "train", label: "训练", icon: <Cpu size={16} /> },
  { id: "scene", label: "成果", icon: <Box size={16} /> },
  { id: "process", label: "单模型处理", icon: <Scissors size={16} /> },
  { id: "export", label: "单模型导出", icon: <Download size={16} /> },
];

export const ProjectWorkspace: React.FC<ProjectWorkspaceProps> = ({
  project,
  toolchain,
  aiEnv,
  staticPort,
  runningStage,
  taskOwnedByProject,
  runningEngine,
  nativeEngineInfo,
  liveBrushState,
  webGpuSupport,
  statusText,
  logs,
  progress,
  colmapProgress,
  geometryProgress,
  colmapSnapshot,
  trainSnapshot,
  lastProcessStatus,
  metrics,
  activeModule,
  onModuleChange: setActiveModule,
  selectedBatchId,
  onSelectedBatchChange: setSelectedBatchId,
  processTab,
  onProcessTabChange,
  activeModelPath,
  onModelPathChange,
  onSelectGeometrySnapshot,
  onRefreshProject,
  onProjectList,
  hasActiveScene,
  onAddModelToScene,
  onOpenToolsModal,
  onStopProcess,
  onClearLogs,
  onSystemLog,
  onResetMetrics,
  onResetColmap,
}) => {
  // Asset import state
  const [importType, setImportType] = useState<"video" | "images">("video");
  const [importMode, setImportMode] = useState<"copy" | "move" | "reference">("copy");
  const [importSourcePath, setImportSourcePath] = useState("");
  const [importBatchName, setImportBatchName] = useState("");
  const [importingAssets, setImportingAssets] = useState(false);
  const [importProgress, setImportProgress] = useState<AssetImportProgress | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [importResult, setImportResult] = useState<string | null>(null);
  const [pendingImportedBatchId, setPendingImportedBatchId] = useState<string | null>(null);
  const activeImportRef = useRef<object | null>(null);
  const [captureImportOpen, setCaptureImportOpen] = useState(false);
  const [captureInitialPath, setCaptureInitialPath] = useState<string | null>(null);
  const [lanReceiveOpen, setLanReceiveOpen] = useState(false);
  const [captureSessions, setCaptureSessions] = useState<CaptureSessionInfo[]>([]);
  const [batchMedia, setBatchMedia] = useState<MediaItem[]>([]);
  const [loadingBatchMedia, setLoadingBatchMedia] = useState(false);
  const [batchMediaError, setBatchMediaError] = useState<string | null>(null);
  const mediaRequestRef = useRef(0);
  const mediaBatchRef = useRef("");
  const [numFramesTarget, setNumFramesTarget] = useState(150);
  const [mediaFilter, setMediaFilter] = useState<"all" | "keep" | "excluded">("all");
  const [thumbSize, setThumbSize] = useState<"sm" | "md" | "lg">("md");
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const [allAssetBatches, setAllAssetBatches] = useState(false);
  const [registrationRunId, setRegistrationRunId] = useState("");
  const [registrationFilter, setRegistrationFilter] = useState<RegistrationStatus | "all" | "outside_main">("all");

  // Asset quality diagnostics
  const [qualitySummary, setQualitySummary] = useState<MediaQualitySummary | null>(null);
  const [analyzingQuality, setAnalyzingQuality] = useState(false);

  // Geometry reconstruction config
  const [geoEngine, setGeoEngine] = useState<"colmap" | "vggt" | "mast3r">("colmap");
  const [mapperType, setMapperType] = useState("auto");
  const aiReady = geoEngine === "mast3r" ? aiEnv?.mast3rReady : aiEnv?.vggtReady;
  const aiName = geoEngine === "mast3r" ? "MASt3R" : "VGGT";
  const [cameraType, setCameraType] = useState("perspective");
  const [matcherType, setMatcherType] = useState("sequential");
  const [useGpuColmap, setUseGpuColmap] = useState(true);
  const [useCapturePriors, setUseCapturePriors] = useState(true);
  const [useCapturePairs, setUseCapturePairs] = useState(false);
  const [colmapMode, setColmapMode] = useState<"new" | "continue">("new");
  const [baseRunId, setBaseRunId] = useState("");
  const [startingGeometry, setStartingGeometry] = useState(false);
  const [geometryStartError, setGeometryStartError] = useState<string | null>(null);

  const [vggtMaxFrames, setVggtMaxFrames] = useState<number>(
    aiEnv?.recommendedMaxFrames ?? 24
  );
  const [vggtUseBa, setVggtUseBa] = useState(false);
  const [vggtSaveDepth, setVggtSaveDepth] = useState(false);
  const [showVggtAdvanced, setShowVggtAdvanced] = useState(false);
  const [vggtSeed, setVggtSeed] = useState(42);
  const [vggtConfThres, setVggtConfThres] = useState(5.0);
  const [vggtMaxPoints, setVggtMaxPoints] = useState(100000);
  const [vggtMaxReprojErr, setVggtMaxReprojErr] = useState(8.0);
  const [vggtVisThresh, setVggtVisThresh] = useState(0.2);
  const [vggtSharedCam, setVggtSharedCam] = useState(false);
  const [keyframePreview, setKeyframePreview] = useState<KeyframeCandidate[] | null>(null);
  const [keyframeEnabledIds, setKeyframeEnabledIds] = useState<Set<number>>(new Set());
  const [inspectedRunId, setInspectedRunId] = useState<string>(
    project.activeGeometryRunId || ""
  );
  const completedColmapRuns = useMemo(() => project.reconRuns.filter(
    (run) => run.engine === "colmap" && run.status === "completed"
  ), [project.reconRuns]);
  const defaultColmapRunId = completedColmapRuns.find((run) => run.id === project.activeGeometryRunId)?.id
    ?? completedColmapRuns[0]?.id ?? "";
  const selectedRegistrationRun = completedColmapRuns.some((run) => run.id === registrationRunId)
    ? registrationRunId : defaultColmapRunId;
  const selectedBaseRun = completedColmapRuns.some((run) => run.id === baseRunId)
    ? baseRunId : defaultColmapRunId;
  const registration = useGeometryRegistration(project.summary.projectDir, selectedRegistrationRun);
  const baseRegistration = useGeometryRegistration(project.summary.projectDir,
    colmapMode === "continue" ? selectedBaseRun : "");

  // Brush training config + decoupled inputs
  const [trainGeoRunId, setTrainGeoRunId] = useState<string>(
    project.activeGeometryRunId || ""
  );
  const [trainUseMasks, setTrainUseMasks] = useState<boolean>(
    Boolean(project.activeMaskSetId)
  );
  const [trainMaskSetId, setTrainMaskSetId] = useState<string>(
    project.activeMaskSetId || ""
  );
  const [trainErrorHint, setTrainErrorHint] = useState<string | null>(null);
  const [maxIterations, setMaxIterations] = useState(30000);
  const [shDegree, setShDegree] = useState(3);
  const [evalEvery, setEvalEvery] = useState(1000);
  const [evalSplitEvery, setEvalSplitEvery] = useState(10);
  const [newResolution, setNewResolution] = useState(1920);
  const [newSplatLimit, setNewSplatLimit] = useState<number | null>(null);
  const [resumeResolution, setResumeResolution] = useState(1920);
  const [resumeSplatLimit, setResumeSplatLimit] = useState(0);
  const vramMb = aiEnv?.gpu.vramTotalMb;
  const suggestedLimit = vramMb && vramMb <= 8192 ? 1_500_000 : 0;
  const [extraArgs, setExtraArgs] = useState("");
  const [trainMode, setTrainMode] = useState<"normal" | "large-scene">("normal");

  const lsTraining = useLargeSceneTraining({ project, trainGeoRunId, trainUseMasks, trainMaskSetId, vramMb, onSystemLog });
  const {
    lsAnalysis, lsTrialReport, lsQueueSnapshot, lsParentRuns,
    lsQueueBusy, lsAnalyzing, lsRunningTrial, isLsAnalysisStale,
    handleLsAnalyze, handleLsCancelPreview, handleLsSelectParentRun, handleLsPauseQueue,
    handleLsResumePausedQueue, handleLsStopAndSaveQueue, handleLsResumeUnfinishedQueue, refreshLsParentRuns,
  } = lsTraining;
  const [trainingCheckpoints, setTrainingCheckpoints] = useState<TrainingCheckpoint[]>([]);
  const [continueTraining, setContinueTraining] = useState(false);
  const [selectedOutcomePaths, setSelectedOutcomePaths] = useState<string[]>([]);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [resumeRunId, setResumeRunId] = useState("");
  const [checkpointLoadError, setCheckpointLoadError] = useState<string | null>(null);
  const trainingVersions = useMemo(() => trainingCheckpoints.filter(
    (checkpoint, index, items) => items.findIndex((item) => item.runId === checkpoint.runId) === index
  ), [trainingCheckpoints]);
  const resumeCheckpoint = continueTraining
    ? trainingVersions.find((checkpoint) => checkpoint.runId === resumeRunId)
    : undefined;
  const maxResolution = resumeCheckpoint ? resumeResolution : newResolution;
  const maxSplats = resumeCheckpoint ? resumeSplatLimit : newSplatLimit ?? suggestedLimit;
  const failedCheckpoint = lastProcessStatus?.stage === "train" &&
    lastProcessStatus.status === "failed" && lastProcessStatus.projectDir === project.summary.projectDir
    ? trainingVersions.find((checkpoint) => checkpoint.versionId === lastProcessStatus.runId)
    : undefined;

  const selectResumeVersion = (checkpoint: TrainingCheckpoint) => {
    setContinueTraining(true);
    setResumeRunId(checkpoint.runId);
    setMaxIterations(checkpoint.totalIterations > checkpoint.iteration
      ? checkpoint.totalIterations : checkpoint.iteration + 5000);
    setResumeResolution(checkpoint.gpuMemoryError
      ? Math.min(1280, checkpoint.maxResolution) : checkpoint.maxResolution);
    setResumeSplatLimit(checkpoint.gpuMemoryError ? checkpoint.splatCount
      : checkpoint.maxSplats || (suggestedLimit ? Math.max(suggestedLimit, checkpoint.splatCount) : 0));
  };

  useEffect(() => {
    let cancelled = false;
    if (liveBrushState.isTraining) return;
    setTrainingCheckpoints([]);
    setContinueTraining(false);
    setResumeRunId("");
    setCheckpointLoadError(null);
    if (activeModule !== "train") return;
    invoke<TrainingCheckpoint[]>("list_training_checkpoints", {
      projectDir: project.summary.projectDir,
    }).then((checkpoints) => {
      if (!cancelled) setTrainingCheckpoints(checkpoints);
    }).catch((error) => {
      if (!cancelled) setCheckpointLoadError(String(error));
    });
    return () => { cancelled = true; };
  }, [project.summary.projectDir, project.modelVersions, activeModule, liveBrushState.isTraining]);

  // Historical model manual geometry binding
  const [bindGeoChoices, setBindGeoChoices] = useState<Record<string, string>>({});
  const [sceneBoundSnapshot, setSceneBoundSnapshot] = useState<ColmapSparseSnapshot | null>(
    colmapSnapshot
  );
  const [sceneGeoNote, setSceneGeoNote] = useState<string | null>(null);

  // Export state
  const [exportVersionPath, setExportVersionPath] = useState("");
  const [exportFormat, setExportFormat] = useState<ExportFormat>("spz");
  const [exportShMode, setExportShMode] = useState<"keep" | "0" | "1" | "2">("keep");
  const [exportKsplatLevel, setExportKsplatLevel] = useState<1 | 2>(1);
  const [exportFilterLowOpacity, setExportFilterLowOpacity] = useState(true);
  const [exportMinOpacity, setExportMinOpacity] = useState(0.02);
  const [exporting, setExporting] = useState(false);
  const [lastExportResult, setLastExportResult] = useState<ExportModelResult | null>(null);

  const logEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setImportingAssets(false);
    setImportProgress(null);
    setImportError(null);
    setImportResult(null);
    setPendingImportedBatchId(null);
    setAllAssetBatches(false);
    setRegistrationRunId("");
    setRegistrationFilter("all");
    setColmapMode("new");
    setBaseRunId("");
    setGeometryStartError(null);
    setBatchMedia([]);
    setLightboxIndex(null);
    setCaptureImportOpen(false);
    setCaptureInitialPath(null);
    setLanReceiveOpen(false);
    setCaptureSessions([]);
    mediaBatchRef.current = "";
    return () => {
      activeImportRef.current = null;
      mediaRequestRef.current += 1;
    };
  }, [project.summary.projectDir]);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [logs]);

  // Select first batch automatically if none selected
  useEffect(() => {
    // Wait for project refresh before selecting a newly imported batch, otherwise
    // the old batch list would immediately reset the selection to an older batch.
    if (pendingImportedBatchId) {
      if (project.batches.some((b) => b.id === pendingImportedBatchId)) {
        setSelectedBatchId(pendingImportedBatchId);
        setPendingImportedBatchId(null);
        setMediaFilter("all");
        setAllAssetBatches(false);
        setRegistrationFilter("all");
        setLightboxIndex(null);
      }
      return;
    }
    if (project.batches.length > 0 && !project.batches.some((b) => b.id === selectedBatchId)) {
      setSelectedBatchId(project.batches[0].id);
    }
  }, [project.batches, selectedBatchId, pendingImportedBatchId]);

  // Sync export default path
  useEffect(() => {
    if (!exportVersionPath && project.modelVersions.length > 0) {
      setExportVersionPath(project.modelVersions[0].plyPath);
    }
  }, [project.modelVersions, exportVersionPath]);

  const captureSessionByBatchId = useMemo(() => {
    const map = new Map<string, CaptureSessionInfo>();
    for (const info of captureSessions) {
      map.set(info.batchId, info);
    }
    return map;
  }, [captureSessions]);

  const loadCaptureSessions = useCallback(async () => {
    try {
      const list = await invoke<CaptureSessionInfo[]>("list_capture_sessions_cmd", {
        projectDir: project.summary.projectDir,
      });
      setCaptureSessions(list);
    } catch {
      setCaptureSessions([]);
    }
  }, [project.summary.projectDir]);

  useEffect(() => {
    void loadCaptureSessions();
  }, [loadCaptureSessions, project.batches.length]);

  const handleCaptureImported = useCallback(
    async (result: CaptureImportResult) => {
      if (result.batches.length > 0) {
        setPendingImportedBatchId(result.batches[0].id);
        setImportResult(
          `已从手机采集包导入 ${result.batches.length} 个会话、共 ${result.frameCount.toLocaleString()} 张照片${
            result.skipped.length > 0 ? `（跳过 ${result.skipped.length} 个已存在会话）` : ""
          }。`
        );
        onSystemLog(
          `[Capture] 已导入采集包 ${result.importId}: ${result.batches
            .map((b) => b.id)
            .join(", ")}`
        );
      } else {
        setImportResult(
          `所选采集包的 ${result.skipped.length} 个会话均已存在，未新增批次。`
        );
      }
      await onRefreshProject();
      await loadCaptureSessions();
    },
    [loadCaptureSessions, onRefreshProject, onSystemLog]
  );

  const selectedBatch = useMemo(
    () => project.batches.find((b) => b.id === selectedBatchId) ?? null,
    [project.batches, selectedBatchId]
  );
  const selectedBatchSyncKey = allAssetBatches ? project.batches.map((batch) => `${batch.id}:${batch.itemCount}:${batch.extractedDir}`).join("|") : selectedBatch
    ? `${selectedBatch.id}:${selectedBatch.itemCount}:${selectedBatch.extractedDir ?? ""}`
    : "";

  const loadBatchMedia = useCallback(
    async (batchId: string) => {
      const requestId = ++mediaRequestRef.current;
      setBatchMediaError(null);
      if (mediaBatchRef.current !== batchId) {
        mediaBatchRef.current = batchId;
        setBatchMedia([]);
      }
      if (!batchId && !allAssetBatches) {
        setBatchMedia([]);
        setLoadingBatchMedia(false);
        return;
      }
      setLoadingBatchMedia(true);
      try {
        const fetchBatch = (id: string) => invoke<MediaItem[]>("list_batch_media_cmd", {
          projectDir: project.summary.projectDir,
          batchId: id,
        });
        const items = allAssetBatches
          ? (await Promise.all(project.batches.map((batch) => fetchBatch(batch.id)))).flat()
          : await fetchBatch(batchId);
        if (requestId === mediaRequestRef.current) setBatchMedia(items);
      } catch (err) {
        if (requestId === mediaRequestRef.current) {
          setBatchMediaError(String(err));
          onSystemLog(`[Assets] 读取批次素材失败: ${String(err)}`);
        }
      } finally {
        if (requestId === mediaRequestRef.current) setLoadingBatchMedia(false);
      }
    },
    [project.summary.projectDir, onSystemLog, allAssetBatches, selectedBatchSyncKey]
  );

  useEffect(() => {
    loadBatchMedia(selectedBatchId);
  }, [selectedBatchId, selectedBatchSyncKey, loadBatchMedia]);

  useEffect(() => {
    if (
      lastProcessStatus?.stage === "extract-frames" &&
      lastProcessStatus.status === "completed" &&
      selectedBatchId
    ) {
      loadBatchMedia(selectedBatchId);
    }
  }, [lastProcessStatus, selectedBatchId, loadBatchMedia]);

  const handlePickImportSource = async () => {
    if (importType === "video") {
      const selected = await open({
        multiple: false,
        filters: [{ name: "Video", extensions: ["mp4", "mov", "avi", "mkv"] }],
      });
      if (typeof selected === "string") setImportSourcePath(selected);
    } else {
      const selected = await open({ directory: true, multiple: false });
      if (typeof selected === "string") setImportSourcePath(selected);
    }
  };

  const handleImportAssets = async () => {
    if (!importSourcePath.trim() || activeImportRef.current) return;
    const request = {};
    activeImportRef.current = request;
    setImportingAssets(true);
    setImportError(null);
    setImportResult(null);
    setImportProgress({ phase: "scanning", processedFiles: 0, totalFiles: null, currentFile: null });
    try {
      const onProgress = new Channel<AssetImportProgress>((progress) => {
        if (activeImportRef.current === request) setImportProgress(progress);
      });
      const batch = await invoke<AssetBatch>("import_assets_cmd", {
        req: {
          projectDir: project.summary.projectDir,
          sourceType: importType,
          importMode,
          sourcePath: importSourcePath.trim(),
          batchName: importBatchName.trim() || null,
        },
        onProgress,
      });
      if (activeImportRef.current !== request) return;
      setImportSourcePath("");
      setImportBatchName("");
      setPendingImportedBatchId(batch.id);
      setImportProgress((prev) => prev ? { ...prev, phase: "completed", currentFile: null } : prev);
      await onRefreshProject();
      if (activeImportRef.current !== request) return;
      setImportResult(batch.sourceType === "video"
        ? `已导入视频「${batch.name}」，可在右侧开始抽帧。`
        : `已导入「${batch.name}」，共 ${batch.itemCount.toLocaleString()} 张图片。`);
      onSystemLog(`[Assets] 已导入素材批次 ${batch.name} (${batch.id})`);
    } catch (err) {
      if (activeImportRef.current === request) {
        setImportError(String(err));
        onSystemLog(`[Assets Error] ${String(err)}`);
      }
    } finally {
      if (activeImportRef.current === request) {
        activeImportRef.current = null;
        setImportingAssets(false);
      }
    }
  };

  const importProgressPercent = importProgress?.phase === "importing" && importProgress.totalFiles
    ? Math.min(100, Math.floor(importProgress.processedFiles / importProgress.totalFiles * 100))
    : null;
  const importPhaseLabel = importProgress?.phase === "saving"
    ? "正在保存素材记录…"
    : importProgress?.phase === "completed"
    ? "正在刷新素材列表…"
    : importProgress?.phase === "importing"
    ? ({ copy: "正在复制素材…", move: "正在移动素材…", reference: "正在登记素材…" }[importMode])
    : "正在扫描素材…";

  const handleExtractFrames = async (batch: AssetBatch) => {
    try {
      await invoke("start_extract_frames", {
        req: {
          projectDir: project.summary.projectDir,
          batchId: batch.id,
          videoPath: batch.localPath,
          numFramesTarget,
          intervalSecs: null,
        },
      });
    } catch (err) {
      onSystemLog(`[Extract Error] ${String(err)}`);
    }
  };

  const handleToggleMediaStatus = useCallback(
    async (item: MediaItem) => {
      const nextStatus = item.status === "keep" ? "excluded" : "keep";
      try {
        await invoke("update_media_status_cmd", {
          projectDir: project.summary.projectDir,
          mediaId: item.id,
          status: nextStatus,
        });
        setBatchMedia((prev) =>
          prev.map((m) => (m.id === item.id ? { ...m, status: nextStatus } : m))
        );
        onRefreshProject();
      } catch (err) {
        onSystemLog(`[Assets] 更新状态失败: ${String(err)}`);
      }
    },
    [project.summary.projectDir, onRefreshProject, onSystemLog]
  );

  const handleBatchStatus = useCallback(
    async (ids: number[], status: "keep" | "excluded") => {
      if (ids.length === 0) return;
      try {
        await invoke("batch_update_media_status_cmd", {
          projectDir: project.summary.projectDir,
          mediaIds: ids,
          status,
        });
        const idSet = new Set(ids);
        setBatchMedia((prev) =>
          prev.map((m) => (idSet.has(m.id) ? { ...m, status } : m))
        );
        onRefreshProject();
      } catch (err) {
        onSystemLog(`[Assets] 批量更新失败: ${String(err)}`);
      }
    },
    [project.summary.projectDir, onRefreshProject, onSystemLog]
  );

  const handleDelete = async (
    target:
      | { kind: "media"; mediaIds: number[] }
      | { kind: "batch"; batchId: string }
      | { kind: "model"; modelId: string }
      | { kind: "training"; runId: string }
      | { kind: "geometry"; runId: string },
    name: string,
  ) => {
    if (deleting || runningStage || liveBrushState.isTraining || importingAssets) return;
    setDeleteError(null);
    setDeleting(true);
    try {
      let description =
        target.kind === "model" || target.kind === "training"
          ? "将永久删除此模型版本及其独占的训练文件。"
          : target.kind === "geometry"
          ? "将永久删除此几何重建版本目录与记录（含其坐标校正修订）。"
          : "将永久删除项目内对应素材与记录。引用导入的源文件会保留，已冻结的几何与训练输入也会保留。";
      if (target.kind === "geometry") {
        const refModels = project.modelVersions.filter((v) => v.geometryRunId === target.runId).length;
        const refMasks = project.maskSets.filter((m) => m.geometryRunId === target.runId).length;
        const notes: string[] = [];
        if (refModels > 0) {
          notes.push(`${refModels} 个已训练模型记录了该来源（已冻结输入副本，删除不影响模型与续训）`);
        }
        if (refMasks > 0) {
          notes.push(`${refMasks} 个 Mask 集合绑定了该几何版本`);
        }
        if (project.activeGeometryRunId === target.runId) {
          notes.push("该版本为当前训练输入，删除后将自动切换至其他已完成版本");
        }
        if (notes.length > 0) {
          description = `${notes.join("；")}。\n\n${description}`;
        }
      }
      if (target.kind === "model" || target.kind === "training") {
        try {
          const impact = await invoke<AssetReferenceImpact>("list_asset_references", {
            projectDir: project.summary.projectDir,
            modelId: target.kind === "model" ? target.modelId : null,
            runId: target.kind === "training" ? target.runId : null,
          });
          if (impact.scenes.length > 0) {
            const names = impact.scenes.slice(0, 4).map((s) => `「${s.sceneName}」`).join("、");
            const more = impact.scenes.length > 4 ? `等 ${impact.scenes.length} 个场景` : `${impact.scenes.length} 个场景`;
            const extraSpace = impact.unpinnedBytes > 0
              ? `删除前将先保留旧内容副本（需约 ${formatBytes(impact.unpinnedBytes)}）。`
              : "受管历史副本已保留，删除后场景仍可正常打开。";
            description = `该模型正被 ${names}（共 ${more}）引用。\n${extraSpace}\n\n${description}`;
          }
        } catch {
          // Proceed with backend pre-delete preservation check
        }
      }
      if (!await confirm(`确定删除${name}？\n${description}`, { title: "确认删除", kind: "warning" })) return;
      await invoke("delete_project_items_cmd", { projectDir: project.summary.projectDir, target });
      setLightboxIndex(null);
      if (target.kind === "media") {
        const ids = new Set(target.mediaIds);
        setBatchMedia((items) => items.filter((item) => !ids.has(item.id)));
      } else if (target.kind === "batch") {
        setBatchMedia((items) => items.filter((item) => item.batchId !== target.batchId));
      } else if (target.kind === "geometry") {
        if (inspectedRunId === target.runId) setInspectedRunId("");
        if (trainGeoRunId === target.runId) setTrainGeoRunId("");
        if (baseRunId === target.runId) setBaseRunId("");
        if (colmapSnapshot?.runId === target.runId) onSelectGeometrySnapshot(null);
      } else {
        const removed = project.modelVersions.find((version) => target.kind === "model"
          ? version.id === target.modelId
          : version.runDir.replace(/\\/g, "/").split("/").pop() === target.runId);
        if (removed?.plyPath === activeModelPath) onModelPathChange("");
        if (removed?.plyPath === exportVersionPath) setExportVersionPath("");
        if (target.kind === "training") {
          setTrainingCheckpoints((items) => items.filter((item) => item.runId !== target.runId));
          setResumeRunId("");
          setContinueTraining(false);
        }
      }
      onRefreshProject();
      onSystemLog(`[Delete] 已删除${name}`);
    } catch (error) {
      setDeleteError(String(error));
      onSystemLog(`[Delete] 删除失败: ${String(error)}`);
    } finally {
      setDeleting(false);
    }
  };
  const deletionDisabled = deleting || !!runningStage || liveBrushState.isTraining || importingAssets;

  const handleThinHalf = async () => {
    const toKeep: number[] = [];
    const toExclude: number[] = [];
    batchMedia.forEach((m, idx) => {
      if (idx % 2 === 0) {
        if (m.status !== "keep") toKeep.push(m.id);
      } else if (m.status !== "excluded") {
        toExclude.push(m.id);
      }
    });
    if (toKeep.length === 0 && toExclude.length === 0) return;
    try {
      if (toKeep.length > 0) {
        await invoke("batch_update_media_status_cmd", {
          projectDir: project.summary.projectDir,
          mediaIds: toKeep,
          status: "keep",
        });
      }
      if (toExclude.length > 0) {
        await invoke("batch_update_media_status_cmd", {
          projectDir: project.summary.projectDir,
          mediaIds: toExclude,
          status: "excluded",
        });
      }
      const keepSet = new Set(toKeep);
      const exclSet = new Set(toExclude);
      setBatchMedia((prev) =>
        prev.map((m) =>
          keepSet.has(m.id)
            ? { ...m, status: "keep" }
            : exclSet.has(m.id)
            ? { ...m, status: "excluded" }
            : m
        )
      );
      onRefreshProject();
    } catch (err) {
      onSystemLog(`[Assets] 隔帧保留更新失败: ${String(err)}`);
    }
  };

  const registrationStatuses = useMemo(() => {
    if (!registration.report) return undefined;
    const statuses = new Map<number, RegistrationStatus>(registration.report.images.map((image) => [image.mediaId, image.status]));
    for (const item of batchMedia) if (!statuses.has(item.id)) statuses.set(item.id, "not_in_run");
    return statuses;
  }, [registration.report, batchMedia]);
  const registrationFilteredMedia = useMemo(() => {
    if (registrationFilter === "all") return batchMedia;
    if (!registrationStatuses) return [];
    return batchMedia.filter((item) => {
      const status = registrationStatuses.get(item.id);
      return registrationFilter === "outside_main"
        ? status === "unregistered" || status === "not_extracted" || status === "other_model"
        : status === registrationFilter;
    });
  }, [batchMedia, registrationFilter, registrationStatuses]);
  const { keepCount, excludedCount, filteredMedia } = useMemo(() => {
    const kept = registrationFilteredMedia.filter((item) => item.status === "keep");
    const excluded = registrationFilteredMedia.filter((item) => item.status !== "keep");
    return {
      keepCount: kept.length,
      excludedCount: excluded.length,
      filteredMedia: mediaFilter === "all" ? registrationFilteredMedia : mediaFilter === "keep" ? kept : excluded,
    };
  }, [registrationFilteredMedia, mediaFilter]);
  useEffect(() => { setLightboxIndex(null); }, [mediaFilter, registrationFilter, selectedRegistrationRun, selectedBatchId, allAssetBatches]);

  // Preload adjacent full-res images when lightbox is open
  useEffect(() => {
    if (lightboxIndex === null || !staticPort) return;
    for (const offset of [-1, 1]) {
      const neighbor = filteredMedia[lightboxIndex + offset];
      if (neighbor) {
        const img = new Image();
        img.src = `http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
          neighbor.filePath
        )}`;
      }
    }
  }, [lightboxIndex, filteredMedia, staticPort]);

  // Lightbox keyboard navigation
  useEffect(() => {
    if (lightboxIndex === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxIndex(null);
      else if (e.key === "ArrowLeft")
        setLightboxIndex((i) => (i !== null && i > 0 ? i - 1 : i));
      else if (e.key === "ArrowRight")
        setLightboxIndex((i) =>
          i !== null && i < filteredMedia.length - 1 ? i + 1 : i
        );
      else if (e.key === " ") {
        e.preventDefault();
        const item = filteredMedia[lightboxIndex];
        if (item) handleToggleMediaStatus(item);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lightboxIndex, filteredMedia]);

  // IDE console collapse & resize
  const [consoleCollapsed, setConsoleCollapsed] = useState(false);
  const [autoCollapseLogs, setAutoCollapseLogs] = useState(false);
  const [consoleHeight, setConsoleHeight] = useState(210);
  const draggingConsoleRef = useRef(false);
  const dragStartYRef = useRef(0);
  const dragStartHRef = useRef(210);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingConsoleRef.current) return;
      const dy = dragStartYRef.current - e.clientY;
      const next = Math.max(110, Math.min(480, dragStartHRef.current + dy));
      setConsoleHeight(next);
    };
    const onUp = () => {
      draggingConsoleRef.current = false;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  useEffect(() => {
    if (!lastProcessStatus) return;
    if (lastProcessStatus.status === "failed") {
      setConsoleCollapsed(false);
    } else if (
      autoCollapseLogs &&
      lastProcessStatus.stage === "colmap" &&
      lastProcessStatus.status === "completed"
    ) {
      setConsoleCollapsed(true);
    }
  }, [lastProcessStatus, autoCollapseLogs]);

  useEffect(() => {
    if (project.activeGeometryRunId) {
      setTrainGeoRunId(project.activeGeometryRunId);
      setInspectedRunId((prev) => prev || project.activeGeometryRunId || "");
    }
  }, [project.activeGeometryRunId]);

  useEffect(() => {
    if (project.activeMaskSetId) {
      setTrainMaskSetId(project.activeMaskSetId);
      setTrainUseMasks(true);
    }
  }, [project.activeMaskSetId]);

  useEffect(() => {
    if (aiEnv?.recommendedMaxFrames) {
      setVggtMaxFrames((prev) => (prev === 24 ? aiEnv.recommendedMaxFrames : prev));
    }
  }, [aiEnv?.recommendedMaxFrames]);

  // Load bound geometry snapshot strictly for active model in 06 Scene
  useEffect(() => {
    if (activeModule !== "scene") return;
    const resolvedModelPath =
      activeModelPath ||
      project.summary.latestPly ||
      project.modelVersions[0]?.plyPath ||
      "";
    if (!resolvedModelPath) {
      setSceneBoundSnapshot(colmapSnapshot);
      setSceneGeoNote(null);
      return;
    }
    const ver = project.modelVersions.find((v) => v.plyPath === resolvedModelPath);
    if (!ver) {
      setSceneBoundSnapshot(colmapSnapshot);
      setSceneGeoNote(null);
      return;
    }
    if (!ver.geometryRunId) {
      setSceneBoundSnapshot(null);
      setSceneGeoNote("来源未记录（历史模型未绑定几何版本，请在概览页手动关联）");
      return;
    }
    setSceneGeoNote(`已绑定几何版本: ${ver.geometryRunId}`);
    invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
      projectDir: project.summary.projectDir,
      runId: null,
      modelPlyPath: resolvedModelPath,
      applyAlignment: true,
    })
      .then(setSceneBoundSnapshot)
      .catch(() => setSceneBoundSnapshot(null));
  }, [activeModule, activeModelPath, project.modelVersions, project.summary.latestPly, project.summary.projectDir, colmapSnapshot]);

  const handleAnalyzeBatchQuality = async (applyStatusTags: boolean) => {
    if (!selectedBatchId) return;
    setAnalyzingQuality(true);
    try {
      const res = await invoke<MediaQualitySummary>("analyze_batch_quality_cmd", {
        projectDir: project.summary.projectDir,
        batchId: selectedBatchId,
        applyStatusTags,
      });
      setQualitySummary(res);
      await loadBatchMedia(selectedBatchId);
      onRefreshProject();
      onSystemLog(
        `[Assets] 质检完成 (${res.batchId}): 疑似模糊 ${res.blurCount} 张, 近似重复 ${res.duplicateCount} 张, 低纹理提示 ${res.lowTextureWarningCount} 张`
      );
    } catch (err) {
      onSystemLog(`[Assets Quality Error] ${String(err)}`);
    } finally {
      setAnalyzingQuality(false);
    }
  };

  const handlePreviewVggtKeyframes = async () => {
    try {
      const list = await invoke<KeyframeCandidate[]>("preview_vggt_keyframes_cmd", {
        projectDir: project.summary.projectDir,
        maxFrames: vggtMaxFrames,
        selectedMediaIds: null,
      });
      setKeyframePreview(list);
      setKeyframeEnabledIds(new Set(list.map((c) => c.mediaId)));
    } catch (err) {
      onSystemLog(`[${aiName} Keyframes Error] ${String(err)}`);
    }
  };

  const handleRunColmap = async () => {
    if (startingGeometry) return;
    setStartingGeometry(true);
    setGeometryStartError(null);
    onResetColmap();
    setConsoleCollapsed(false);
    try {
      await invoke("start_geometry_reconstruction", {
        req: {
          projectDir: project.summary.projectDir,
          engine: "colmap",
          selectedMediaIds: null,
          baseGeometryRunId: colmapMode === "continue" ? selectedBaseRun : null,
          cameraType,
          matcherType,
          mapperType: colmapMode === "continue" ? "incremental" : mapperType,
          useGpuColmap,
          useCapturePriors,
          useCapturePairs: useCapturePairs && colmapMode !== "continue" && matcherType === "sequential",
        },
      });
    } catch (err) {
      const error = String(err);
      setGeometryStartError(error);
      onSystemLog(`[COLMAP Error] ${error}`);
      if (useGpuColmap && error.startsWith("COLMAP GPU 不可用。")) {
        const openTools = await confirm(
          `${error}\n\n可在工具链中查看推荐安装包。如需使用 CPU，请手动取消勾选 GPU 加速后重新开始。`,
          { title: "无法启动 GPU 重建", kind: "warning", okLabel: "打开工具管理", cancelLabel: "关闭" }
        ).catch(() => false);
        if (openTools) onOpenToolsModal();
      }
    } finally {
      setStartingGeometry(false);
    }
  };

  const showRegistrationPhotos = (runId: string) => {
    setRegistrationRunId(runId);
    setRegistrationFilter("outside_main");
    setMediaFilter("all");
    setAllAssetBatches(true);
    setActiveModule("assets");
  };

  const handleRunAiGeometry = async (overrideMaxFrames?: number) => {
    onResetColmap();
    setConsoleCollapsed(false);
    const maxF = overrideMaxFrames ?? vggtMaxFrames;
    const selectedIds =
      keyframePreview && keyframeEnabledIds.size > 0 && !overrideMaxFrames
        ? Array.from(keyframeEnabledIds)
        : null;
    try {
      await invoke("start_geometry_reconstruction", {
        req: {
          projectDir: project.summary.projectDir,
          engine: geoEngine,
          selectedMediaIds: selectedIds,
          useBa: geoEngine === "vggt" && !!aiEnv?.lightglueAvailable && vggtUseBa,
          maxFrames: maxF,
          seed: vggtSeed,
          confThres: vggtConfThres,
          maxPoints: vggtMaxPoints,
          maxReprojError: vggtMaxReprojErr,
          visThresh: vggtVisThresh,
          sharedCamera: vggtSharedCam,
          saveDepthDiag: geoEngine === "vggt" && vggtSaveDepth,
        },
      });
    } catch (err) {
      onSystemLog(`[${aiName} Error] ${String(err)}`);
    }
  };

  const handleSetActiveGeometryRun = async (runId: string) => {
    try {
      await invoke("set_active_geometry_run_cmd", {
        projectDir: project.summary.projectDir,
        runId,
      });
      setInspectedRunId(runId);
      setTrainGeoRunId(runId);
      const snap = await invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
        projectDir: project.summary.projectDir,
        runId,
        modelPlyPath: null,
      });
      onSelectGeometrySnapshot(snap);
      onRefreshProject();
      onSystemLog(`[Geometry] 已将 ${runId} 设为当前训练输入`);
    } catch (err) {
      onSystemLog(`[Geometry Error] ${String(err)}`);
    }
  };

  const handleInspectGeometryRun = async (runId: string) => {
    setInspectedRunId(runId);
    try {
      const snap = await invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
        projectDir: project.summary.projectDir,
        runId,
        modelPlyPath: null,
      });
      onSelectGeometrySnapshot(snap);
    } catch (err) {
      onSystemLog(`[Geometry Preview] ${String(err)}`);
    }
  };

  const handleBindModelGeo = async (modelId: string) => {
    const geoId = bindGeoChoices[modelId];
    if (!geoId) return;
    try {
      await invoke("bind_model_geometry_run_cmd", {
        projectDir: project.summary.projectDir,
        modelId,
        geometryRunId: geoId,
      });
      onRefreshProject();
      onSystemLog(`[Provenance] 已将模型 ${modelId} 关联到几何版本 ${geoId}`);
    } catch (err) {
      onSystemLog(`[Provenance Error] ${String(err)}`);
    }
  };

  const handleRunTrain = async () => {
    onResetMetrics();
    setTrainErrorHint(null);
    try {
      await nativeTrainer.startTraining({
        projectDir: project.summary.projectDir,
        geometryRunId: trainGeoRunId || null,
        maskSetId: trainUseMasks && trainMaskSetId ? trainMaskSetId : null,
        useMasks: trainUseMasks,
        maxIterations,
        maxResolution: maxResolution > 0 ? maxResolution : 1920,
        maxSplats,
        shDegree,
        evalEvery: evalEvery > 0 ? evalEvery : 1000,
        evalSplitEvery: evalSplitEvery > 0 ? evalSplitEvery : null,
        extraArgs,
        resumeCheckpoint: resumeCheckpoint
          ? { runId: resumeCheckpoint.runId, fileName: resumeCheckpoint.fileName }
          : null,
        resumeMaxSplats: resumeCheckpoint ? maxSplats : null,
        resumeMaxResolution: resumeCheckpoint ? maxResolution : null,
      });
    } catch (err) {
      const msg = String(err);
      setTrainErrorHint(msg);
      onSystemLog(`[Train Error] ${msg}`);
    }
  };

  const handleExportModel = async () => {
    const src = exportVersionPath || activeModelPath;
    if (!src) {
      onSystemLog("[Export] 请先选择要导出的模型版本");
      return;
    }
    const formatMeta: Record<ExportFormat, { label: string; ext: string }> = {
      spz: { label: "SPZ 压缩高斯 (Niantic / Three.js)", ext: "spz" },
      ksplat: { label: "KSplat 压缩高斯 (GaussianSplats3D)", ext: "ksplat" },
      splat: { label: "SPLAT 通用轻量高斯 (32 B/点)", ext: "splat" },
      ply: { label: "PLY 点云模型", ext: "ply" },
    };
    const meta = formatMeta[exportFormat];
    const baseExports = project.exportsDir.replace(/[\\/]+$/, "");
    const target = await save({
      defaultPath: `${baseExports}/${meta.ext}/${project.summary.name}_scene.${meta.ext}`,
      filters: [{ name: meta.label, extensions: [meta.ext] }],
    });
    if (!target) return;

    setExporting(true);
    setLastExportResult(null);
    try {
      const shOverride =
        exportFormat === "splat"
          ? 0
          : exportShMode === "keep"
          ? null
          : Number(exportShMode);
      const res = await invoke<ExportModelResult>("export_model_cmd", {
        req: {
          srcPath: src,
          destPath: target,
          format: exportFormat,
          shDegree: shOverride,
          minOpacity: exportFilterLowOpacity ? exportMinOpacity : null,
          ksplatCompressionLevel: exportFormat === "ksplat" ? exportKsplatLevel : null,
        },
      });
      setLastExportResult(res);
      const ratio =
        res.sourceSizeBytes > 0
          ? ((1 - res.outputSizeBytes / res.sourceSizeBytes) * 100).toFixed(1)
          : "0.0";
      onSystemLog(
        `[Export] 已导出 ${res.format.toUpperCase()}: ${res.outputPath} (${formatBytes(
          res.sourceSizeBytes
        )} → ${formatBytes(res.outputSizeBytes)}, 缩小 ${ratio}%, ${res.exportedCount.toLocaleString()} 点)`
      );
    } catch (err) {
      onSystemLog(`[Export Error] ${String(err)}`);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="ws-shell">
      {deleteError && <div className="modal-backdrop" onClick={() => setDeleteError(null)}>
        <div className="lightbox-card" role="alert" onClick={(event) => event.stopPropagation()}>
          <p>删除失败：{deleteError}</p>
          <button className="mini-btn" onClick={() => setDeleteError(null)}>关闭</button>
        </div>
      </div>}
      {/* Left 6-Module Navigation Rail */}
      <nav className="ws-nav">
        <div className="ws-nav-project">
          <div className="ws-nav-title">{project.summary.name}</div>
          <button className="mini-btn" onClick={onProjectList}>全部项目</button>
          <button
            className="mini-btn"
            onClick={() => openPath(project.summary.projectDir)}
            title={project.summary.projectDir}
          >
            打开目录
          </button>
        </div>

        <div className="ws-nav-list">
          {MODULES.map((m) => (
            <button
              key={m.id}
              className={`ws-nav-item ${activeModule === m.id ? "active" : ""}`}
              onClick={() => setActiveModule(m.id)}
            >
              {m.icon}
              <span>{m.label}</span>
            </button>
          ))}
        </div>

        <div className="ws-nav-summary">
          <div>素材批次: {project.summary.batchCount}</div>
          <div>保留图片: {project.summary.keepImageCount}</div>
          <div>几何输入: {project.activeGeometryRunId || (project.summary.hasGeometry ? "已就绪" : "未建图")}</div>
          <div>Mask: {project.activeMaskSetId || "未启用"}</div>
          <div>模型版本: {project.summary.modelCount}</div>
        </div>
      </nav>

      {/* Main Content Area */}
      <div className="ws-main">
        {/* 01 Overview */}
        {activeModule === "overview" && (
          <div className="ws-page">
            <div className="ws-page-header">
              <h2>项目概览 — {project.summary.name}</h2>
              <button className="icon-btn" onClick={onRefreshProject}>
                <RefreshCw size={14} /> 刷新状态
              </button>
            </div>

            <div className="overview-stats">
              <div className="stat-card">
                <span className="stat-label">采集批次</span>
                <strong className="stat-val">{project.summary.batchCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">可用训练图片</span>
                <strong className="stat-val">{project.summary.keepImageCount}</strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">当前几何版本</span>
                <strong className="stat-val" style={{ fontSize: 15 }}>
                  {project.activeGeometryRunId || (project.summary.hasGeometry ? "已就绪" : "待重建")}
                </strong>
              </div>
              <div className="stat-card">
                <span className="stat-label">Brush 模型版本</span>
                <strong className="stat-val">{project.summary.modelCount}</strong>
              </div>
            </div>

            <div className="overview-grid">
              <section className="config-card">
                <h3>生产流水线快捷入口</h3>
                <div className="pipeline-steps">
                  <button className="step-btn" onClick={() => setActiveModule("assets")}>
                    <span>2. 素材管理</span>
                    <small>导入视频/照片、抽帧与清晰度筛选</small>
                  </button>
                  <button className="step-btn" onClick={() => setActiveModule("colmap")}>
                    <span>3. 几何重建</span>
                    <small>COLMAP、VGGT 或 MASt3R，支持保留和切换多个版本</small>
                  </button>
                  <button className="step-btn" onClick={() => setActiveModule("masks")}>
                    <span>4. Mask 遮罩与 SAM 2</span>
                    <small>导入外部遮罩或 SAM 2 交互分割排除动态对象</small>
                  </button>
                  <button className="step-btn" onClick={() => setActiveModule("train")}>
                    <span>5. 3DGS 模型训练</span>
                    <small>原版 Brush 训练与实时 3DGS 预览</small>
                  </button>
                  <button className="step-btn" onClick={() => setActiveModule("scene")}>
                    <span>6. 三维场景预览</span>
                    <small>沉浸漫游、绑定几何相机视锥与空间测距</small>
                  </button>
                  <button className="step-btn" onClick={() => setActiveModule("process")}>
                    <span>7. 模型处理工作台</span>
                    <small>框选删伪影、裁剪去噪与姿态校准</small>
                  </button>
                </div>
              </section>

              <section className="config-card">
                <h3>模型版本记录 (models/)</h3>
                {project.modelVersions.length === 0 ? (
                  <div className="empty-hint">暂无训练完成的模型版本</div>
                ) : (
                  <div className="version-list">
                    {project.modelVersions.map((v) => {
                      const completedGeos = project.reconRuns.filter((r) => r.status === "completed");
                      let metaSummary: string | null = null;
                      if (v.toolVersionsJson) {
                        try {
                          const tv = JSON.parse(v.toolVersionsJson) as {
                            brushVersion?: string;
                            buildInfo?: { brushVersion?: string; brushCommit?: string };
                            requestedParams?: {
                              maxResolution?: number;
                              shDegree?: number;
                              maxSplats?: number;
                              useMasks?: boolean;
                            };
                            resolvedBrushConfig?: Record<string, unknown>;
                            finalSplatCount?: number;
                            lastPsnr?: number | null;
                            elapsedSecs?: number;
                          };
                          const parts: string[] = [];
                          if (tv.buildInfo?.brushVersion) parts.push(`Brush ${tv.buildInfo.brushVersion}`);
                          else if (tv.brushVersion) parts.push(tv.brushVersion);
                          else if (tv.buildInfo?.brushCommit) {
                            parts.push(`brush-native @ ${tv.buildInfo.brushCommit.slice(0, 7)}`);
                          }
                          const res =
                            tv.resolvedBrushConfig?.["max-resolution"] ??
                            tv.requestedParams?.maxResolution;
                          const sh =
                            tv.resolvedBrushConfig?.["sh-degree"] ?? tv.requestedParams?.shDegree;
                          if (res) parts.push(`res ${res}`);
                          if (sh !== undefined) parts.push(`SH ${sh}`);
                          if (tv.finalSplatCount) {
                            parts.push(`${tv.finalSplatCount.toLocaleString()} splats`);
                          }
                          if (typeof tv.lastPsnr === "number") {
                            parts.push(`PSNR ${tv.lastPsnr.toFixed(2)} dB`);
                          }
                          if (typeof tv.elapsedSecs === "number") {
                            parts.push(`${tv.elapsedSecs.toFixed(1)}s`);
                          }
                          if (parts.length > 0) metaSummary = parts.join(" · ");
                        } catch {
                          metaSummary = null;
                        }
                      }
                      return (
                        <div key={v.id} className="version-row" style={{ flexWrap: "wrap", gap: 8 }}>
                          <div style={{ flex: 1, minWidth: 220 }}>
                            <strong>{v.name}</strong> ({v.engine}) · {v.totalSteps} steps
                            {v.finalLoss !== null && ` · loss ${v.finalLoss.toFixed(4)}`}
                            <div className="version-sub">
                              {v.createdAt} · 几何:{" "}
                              {v.geometryRunId ? (
                                <span style={{ color: "#38bdf8" }}>{v.geometryRunId}</span>
                              ) : (
                                <span style={{ color: "#fbbf24" }}>来源未记录</span>
                              )}
                              {v.maskSetId && ` · Mask: ${v.maskSetId}`}
                            </div>
                            {metaSummary && (
                              <div className="version-sub" style={{ color: "#94a3b8" }}>
                                {metaSummary}
                              </div>
                            )}
                            {!v.geometryRunId && completedGeos.length > 0 && (
                              <div style={{ display: "flex", gap: 4, marginTop: 4, alignItems: "center" }}>
                                <select
                                  style={{ fontSize: 11, padding: "2px 6px" }}
                                  value={bindGeoChoices[v.id] || ""}
                                  onChange={(e) =>
                                    setBindGeoChoices((prev) => ({ ...prev, [v.id]: e.target.value }))
                                  }
                                >
                                  <option value="">-- 手动关联几何来源 --</option>
                                  {completedGeos.map((g) => (
                                    <option key={g.id} value={g.id}>
                                      {g.id} ({g.engine})
                                    </option>
                                  ))}
                                </select>
                                <button
                                  className="mini-btn"
                                  disabled={!bindGeoChoices[v.id]}
                                  onClick={() => handleBindModelGeo(v.id)}
                                >
                                  关联
                                </button>
                              </div>
                            )}
                          </div>
                          <button
                            className="mini-btn"
                            onClick={() => {
                              onModelPathChange(v.plyPath);
                              setActiveModule("scene");
                            }}
                          >
                            在三维场景打开
                          </button>
                          <button className="mini-btn" disabled={deletionDisabled}
                            onClick={() => handleDelete({ kind: "model", modelId: v.id }, `模型 ${v.name}`)}>
                            <Trash2 size={13} /> 删除版本
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            </div>
          </div>
        )}

        {/* 02 Assets */}
        {activeModule === "assets" && (
          <div className="ws-page">
            <div className="ws-page-header">
              <h2>素材管理（多批次独立存储）</h2>
            </div>

            <div className="assets-layout">
              <div className="assets-left">
                <section className="config-card">
                  <h3>导入新素材批次</h3>
                  <div className="field-row">
                    <label>素材类型</label>
                    <div className="segmented">
                      <button
                        className={importType === "video" ? "active" : ""}
                        disabled={importingAssets}
                        onClick={() => setImportType("video")}
                      >
                        视频
                      </button>
                      <button
                        className={importType === "images" ? "active" : ""}
                        disabled={importingAssets}
                        onClick={() => setImportType("images")}
                      >
                        图片文件夹
                      </button>
                    </div>
                  </div>

                  <div className="field">
                    <label className="label-with-tip">
                      导入策略
                      <HelpTip title="素材导入策略说明">
                        <p><strong>复制（推荐）</strong>：拷贝到项目目录，独立可迁移，原文件删改不影响项目。</p>
                        <p><strong>移动</strong>：剪切到项目目录，省空间但原位置不再保留。</p>
                        <p><strong>引用</strong>：仅记录原路径，零拷贝但原文件不能移动或删除。</p>
                      </HelpTip>
                    </label>
                    <select
                      value={importMode}
                      disabled={importingAssets}
                      onChange={(e) =>
                        setImportMode(e.target.value as "copy" | "move" | "reference")
                      }
                    >
                      <option value="copy">复制到项目目录（推荐，独立可迁移）</option>
                      <option value="move">移动到项目目录</option>
                      <option value="reference">仅引用原始位置（节约磁盘）</option>
                    </select>
                  </div>

                  <div className="field">
                    <label>批次名称（选填）</label>
                    <input
                      value={importBatchName}
                      disabled={importingAssets}
                      onChange={(e) => setImportBatchName(e.target.value)}
                      placeholder="例如：厂房东侧补拍"
                    />
                  </div>

                  <div className="field">
                    <label>{importType === "video" ? "视频文件" : "图片文件夹"}</label>
                    <div className="input-with-btn">
                      <input
                        value={importSourcePath}
                        disabled={importingAssets}
                        onChange={(e) => setImportSourcePath(e.target.value)}
                        placeholder="选择路径..."
                      />
                      <button onClick={handlePickImportSource} disabled={importingAssets}>
                        <FolderOpen size={14} />
                      </button>
                    </div>
                  </div>

                  <button
                    className="primary-btn full-width"
                    disabled={importingAssets || !importSourcePath.trim()}
                    onClick={handleImportAssets}
                  >
                    {importingAssets ? <LoaderCircle size={14} className="loading-spin" /> : <Plus size={14} />}
                    {importingAssets ? "正在导入…" : "导入素材批次"}
                  </button>
                  {importingAssets && (
                    <div className="asset-import-status" role="status" aria-live="polite">
                      <strong>{importPhaseLabel}</strong>
                      {importProgress?.totalFiles != null && (
                        <span>已处理 {importProgress.processedFiles.toLocaleString()} / {importProgress.totalFiles.toLocaleString()} 个文件</span>
                      )}
                      {importProgress?.currentFile && (
                        <span className="asset-import-file" title={importProgress.currentFile}>{importProgress.currentFile}</span>
                      )}
                      <div className="progress-track" role="progressbar" aria-label="素材导入进度"
                        aria-valuemin={0} aria-valuemax={100} aria-valuenow={importProgressPercent ?? undefined}>
                        <div className={`progress-fill ${importProgressPercent === null ? "indeterminate" : ""}`}
                          style={importProgressPercent === null ? undefined : { width: `${importProgressPercent}%` }} />
                      </div>
                    </div>
                  )}
                  {importError && <div className="asset-import-status error-text" role="alert">导入失败：{importError}</div>}
                  {importResult && <div className="asset-import-status tag-ok" role="status">{importResult}</div>}
                  <button
                    className="secondary-btn full-width"
                    style={{ marginTop: 8, display: "flex", alignItems: "center", justifyContent: "center", gap: 6 }}
                    disabled={importingAssets}
                    onClick={() => {
                      setCaptureInitialPath(null);
                      setCaptureImportOpen(true);
                    }}
                  >
                    <Smartphone size={14} /> 导入手机采集包 (.gsCapture)
                  </button>
                  <button
                    className="secondary-btn full-width"
                    style={{ marginTop: 6, display: "flex", alignItems: "center", justifyContent: "center", gap: 6 }}
                    disabled={importingAssets}
                    onClick={() => setLanReceiveOpen(true)}
                  >
                    <Wifi size={14} /> 局域网接收（可选）
                  </button>
                </section>

                <section className="config-card">
                  <h3>已有素材批次 ({project.batches.length})</h3>
                  {project.batches.length > 0 && (
                    <button className={allAssetBatches ? "primary-btn full-width" : "mini-btn full-width"}
                      onClick={() => setAllAssetBatches(true)}>查看全部批次照片</button>
                  )}
                  {project.batches.length === 0 ? (
                    <div className="empty-hint">尚未导入任何素材</div>
                  ) : (
                    <div className="batch-list">
                      {project.batches.map((b) => (
                        <div
                          key={b.id}
                          className={`batch-item ${!allAssetBatches && selectedBatchId === b.id ? "selected" : ""}`}
                          onClick={() => { setAllAssetBatches(false); setSelectedBatchId(b.id); }}
                        >
                          <div className="batch-item-top">
                            <strong>
                              {b.sourceType === "video" ? <Film size={13} /> : <ImageIcon size={13} />}{" "}
                              {b.name}
                            </strong>
                            <span style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
                              {captureSessionByBatchId.has(b.id) && (
                                <span
                                  className="badge capture-source-badge"
                                  title={`手机采集会话 ${captureSessionByBatchId.get(b.id)?.sessionId ?? ""}`}
                                >
                                  <Smartphone size={10} /> 手机采集
                                </span>
                              )}
                              <span className="badge">{b.importMode}</span>
                            </span>
                          </div>
                          <div className="batch-item-sub">
                            保留 {b.keepCount} / {b.itemCount} 张 · {b.createdAt}
                          </div>
                          <button className="mini-btn" disabled={deletionDisabled}
                            onClick={(event) => {
                              event.stopPropagation();
                              handleDelete({ kind: "batch", batchId: b.id }, `批次「${b.name}」`);
                            }}>
                            <Trash2 size={12} /> 删除批次
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>

              <div className="assets-right" aria-busy={loadingBatchMedia}>
                {selectedBatch || allAssetBatches ? (
                  <>
                    <div className="assets-toolbar">
                      <div>
                        {allAssetBatches ? <strong>全部批次照片</strong> : selectedBatch && <>
                          <strong>{selectedBatch.name}</strong> ({selectedBatch.id}) —{" "}
                          {selectedBatch.sourceType === "video" ? "视频源" : "图片集"}
                        </>}
                      </div>
                      {!allAssetBatches && selectedBatch?.sourceType === "video" && (
                        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                          <span className="label-with-tip" style={{ fontSize: 12, color: "#94a3b8" }}>
                            目标帧数
                            <HelpTip title="目标抽帧数填写建议">
                              <p>原则：相邻帧保留 <strong>60%~80%</strong> 重叠度，并非越多越好。</p>
                              <p>• 小物体/桌面（15~30秒）：<strong>80 ~ 150</strong></p>
                              <p>• 单个房间（30~60秒）：<strong>150 ~ 250</strong></p>
                              <p>• 大厅/建筑/航拍（1~3分钟）：<strong>250 ~ 500</strong></p>
                            </HelpTip>
                            :
                          </span>
                          <input
                            type="number"
                            style={{ width: 72 }}
                            value={numFramesTarget}
                            onChange={(e) => setNumFramesTarget(Number(e.target.value))}
                          />
                          <button
                            className="primary-btn"
                            disabled={!!runningStage || !toolchain?.ffmpegPath}
                            onClick={() => handleExtractFrames(selectedBatch)}
                          >
                            <Play size={13} /> FFmpeg 抽帧
                          </button>
                        </div>
                      )}
                    </div>

                    {runningStage === "extract-frames" && (
                      <div
                        style={{
                          padding: "10px 14px",
                          borderBottom: "1px solid #334155",
                          background: "rgba(14, 165, 233, 0.08)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 6,
                        }}
                      >
                        <div style={{ fontSize: 12.5, color: "#38bdf8", fontWeight: 600 }}>
                          {statusText || "正在使用 FFmpeg 抽取视频帧，请稍候..."}
                        </div>
                        <div className="progress-track">
                          <div className="progress-fill indeterminate" />
                        </div>
                        {logs.filter((l) => l.stage === "extract-frames").length > 0 && (
                          <div
                            style={{
                              fontSize: 11,
                              fontFamily: "Consolas, monospace",
                              color: "#94a3b8",
                              maxHeight: 68,
                              overflowY: "auto",
                            }}
                          >
                            {logs
                              .filter((l) => l.stage === "extract-frames")
                              .slice(-4)
                              .map((l, i) => (
                                <div key={i}>{l.line}</div>
                              ))}
                          </div>
                        )}
                      </div>
                    )}

                    {completedColmapRuns.length > 0 && (
                      <div className="registration-toolbar">
                        <div className="registration-controls">
                          <label>注册状态版本
                            <select value={selectedRegistrationRun} onChange={(event) => setRegistrationRunId(event.target.value)}>
                              {completedColmapRuns.map((run) => <option key={run.id} value={run.id}>{run.id}</option>)}
                            </select>
                          </label>
                          <label>筛选照片
                            <select value={registrationFilter} onChange={(event) => setRegistrationFilter(event.target.value as typeof registrationFilter)}>
                              <option value="all">全部注册状态</option>
                              <option value="outside_main">未进入主模型（含其他子模型）</option>
                              <option value="unregistered">未注册到任何模型</option>
                              <option value="other_model">仅在其他子模型</option>
                              <option value="not_extracted">未提取特征</option>
                              <option value="registered">主模型已注册</option>
                              <option value="not_in_run">未参与此版本（含补拍）</option>
                            </select>
                          </label>
                        </div>
                        {registration.loading && <span role="status"><LoaderCircle size={13} className="loading-spin" /> 正在读取注册状态…</span>}
                        {registration.error && <div className="error-text" role="alert">{registration.error} <button className="mini-btn" onClick={registration.reload}>重试</button></div>}
                        {registration.report && <>
                          <div>此版本 {registration.report.totalImages} 张：主模型 {registration.report.registeredCount} · 其他子模型 {registration.report.otherModelCount} · 未注册 {registration.report.unregisteredCount} · 未提取 {registration.report.notExtractedCount}。当前筛选 {filteredMedia.length} 张。</div>
                          <div className="muted">状态对应所选历史版本；点击照片可保留 / 排除，排除后可恢复。补拍导入后在「几何重建 → 增量续建」处理。</div>
                          {registration.report.warnings.map((warning) => <div className="error-text" key={warning}>{warning}</div>)}
                        </>}
                      </div>
                    )}

                    {batchMedia.length > 0 && (
                      <div className="media-curation-bar">
                        <div className="segmented">
                          <button
                            className={mediaFilter === "all" ? "active" : ""}
                            onClick={() => setMediaFilter("all")}
                          >
                            全部 ({registrationFilteredMedia.length})
                          </button>
                          <button
                            className={mediaFilter === "keep" ? "active" : ""}
                            onClick={() => setMediaFilter("keep")}
                          >
                            已保留 ({keepCount})
                          </button>
                          <button
                            className={mediaFilter === "excluded" ? "active" : ""}
                            onClick={() => setMediaFilter("excluded")}
                          >
                            已排除 ({excludedCount})
                          </button>
                        </div>

                        <div className="curation-actions">
                          <button className="mini-btn" disabled={deletionDisabled || filteredMedia.length === 0}
                            onClick={() => handleDelete({ kind: "media", mediaIds: filteredMedia.map((item) => item.id) }, `当前筛选的 ${filteredMedia.length} 张图片`)}>
                            <Trash2 size={12} /> 删除当前筛选 ({filteredMedia.length})
                          </button>
                          <button
                            className="mini-btn"
                            onClick={() =>
                              handleBatchStatus(
                                filteredMedia.filter((m) => m.status !== "keep").map((m) => m.id),
                                "keep"
                              )
                            }
                          >
                            保留当前筛选 ({filteredMedia.length})
                          </button>
                          <button
                            className="mini-btn"
                            onClick={() =>
                              handleBatchStatus(
                                filteredMedia.filter((m) => m.status !== "excluded").map((m) => m.id),
                                "excluded"
                              )
                            }
                          >
                            排除当前筛选 ({filteredMedia.length})
                          </button>
                          <button
                            className="mini-btn"
                            onClick={handleThinHalf}
                            title="每隔一帧保留一张，快速减少冗余帧"
                          >
                            隔帧保留 (1/2)
                          </button>
                          <button
                            className="mini-btn"
                            disabled={analyzingQuality || allAssetBatches}
                            onClick={() => handleAnalyzeBatchQuality(false)}
                            title="计算清晰度与近似重复帧（仅提示低纹理/模糊风险，不自动删除图片）"
                          >
                            <Sparkles size={12} /> {analyzingQuality ? "检测中..." : "清晰度/去重体检"}
                          </button>
                          <div className="segmented" style={{ marginLeft: 4 }}>
                            <button
                              className={thumbSize === "sm" ? "active" : ""}
                              onClick={() => setThumbSize("sm")}
                            >
                              小
                            </button>
                            <button
                              className={thumbSize === "md" ? "active" : ""}
                              onClick={() => setThumbSize("md")}
                            >
                              中
                            </button>
                            <button
                              className={thumbSize === "lg" ? "active" : ""}
                              onClick={() => setThumbSize("lg")}
                            >
                              大
                            </button>
                          </div>
                        </div>
                      </div>
                    )}

                    {!allAssetBatches && qualitySummary && qualitySummary.batchId === selectedBatch?.id && (
                      <div
                        style={{
                          padding: "6px 12px",
                          fontSize: 12,
                          background: "rgba(56, 189, 248, 0.08)",
                          borderBottom: "1px solid #1e293b",
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: 8,
                        }}
                      >
                        <span>
                          质检完成 ({qualitySummary.analyzedCount} 张): 疑似模糊 {qualitySummary.blurCount} · 近似重复{" "}
                          {qualitySummary.duplicateCount} · 低纹理提示 {qualitySummary.lowTextureWarningCount}（不自动删图）
                        </span>
                        <button
                          className="mini-btn"
                          disabled={analyzingQuality}
                          onClick={() => handleAnalyzeBatchQuality(true)}
                        >
                          将模糊/重复标为排除状态
                        </button>
                      </div>
                    )}

                    {loadingBatchMedia && batchMedia.length === 0 ? (
                      <div className="empty-hint" style={{ padding: 40 }} role="status">
                        <LoaderCircle size={20} className="loading-spin" /> 正在加载批次素材…
                      </div>
                    ) : batchMediaError ? (
                      <div className="empty-hint error-text" style={{ padding: 40 }} role="alert">
                        <p>加载素材失败：{batchMediaError}</p>
                        <button className="mini-btn" onClick={() => void loadBatchMedia(selectedBatchId)}>重试加载</button>
                      </div>
                    ) : filteredMedia.length === 0 ? (
                      <div className="empty-hint" style={{ padding: 40 }}>
                        {runningStage === "extract-frames"
                          ? "FFmpeg 正在抽帧中，完成后将自动展示所有帧缩略图..."
                          : batchMedia.length > 0
                          ? "当前筛选条件下没有图片。"
                          : !allAssetBatches && selectedBatch?.sourceType === "video"
                          ? "该视频批次尚未抽帧，请点击右上角「FFmpeg 抽帧」。"
                          : "该批次下暂无图片记录。"}
                      </div>
                    ) : (
                      <VirtualizedMediaGrid
                        items={filteredMedia}
                        registrationStatuses={registrationStatuses}
                        staticPort={staticPort}
                        thumbSize={thumbSize}
                        onToggleStatus={handleToggleMediaStatus}
                        onDelete={(item) => handleDelete({ kind: "media", mediaIds: [item.id] }, `图片「${item.fileName}」`)}
                        deletionDisabled={deletionDisabled}
                        onZoom={setLightboxIndex}
                      />
                    )}

                    {/* Lightbox Modal */}
                    {lightboxIndex !== null && filteredMedia[lightboxIndex] && (
                      <div
                        className="modal-backdrop"
                        onClick={() => setLightboxIndex(null)}
                      >
                        <div
                          className="lightbox-card"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="lightbox-header">
                            <div>
                              <strong>{filteredMedia[lightboxIndex].fileName}</strong>
                              {registrationStatuses && <span className="tag-dim">{selectedRegistrationRun} · {registrationLabels[registrationStatuses.get(filteredMedia[lightboxIndex].id) ?? "not_in_run"]}</span>}
                              <span style={{ marginLeft: 10, fontSize: 12, color: "#94a3b8" }}>
                                {lightboxIndex + 1} / {filteredMedia.length}（快捷键：← → 切换 · Space 保留/排除 · Esc 关闭）
                              </span>
                            </div>
                            <button
                              className="mini-btn"
                              onClick={() => setLightboxIndex(null)}
                            >
                              关闭
                            </button>
                          </div>
                          <div className="lightbox-img-wrap">
                            {staticPort && (
                              <img
                                src={`http://127.0.0.1:${staticPort}/file?path=${encodeURIComponent(
                                  filteredMedia[lightboxIndex].filePath
                                )}`}
                                alt={filteredMedia[lightboxIndex].fileName}
                                decoding="async"
                              />
                            )}
                          </div>
                          <div className="lightbox-footer">
                            <button
                              className="icon-btn"
                              disabled={lightboxIndex <= 0}
                              onClick={() =>
                                setLightboxIndex((i) => (i !== null && i > 0 ? i - 1 : i))
                              }
                            >
                              <ChevronLeft size={15} /> 上一张
                            </button>
                            <button
                              className={
                                filteredMedia[lightboxIndex].status === "keep"
                                  ? "primary-btn"
                                  : "danger-btn"
                              }
                              onClick={() =>
                                handleToggleMediaStatus(filteredMedia[lightboxIndex])
                              }
                            >
                              {filteredMedia[lightboxIndex].status === "keep"
                                ? "当前：已保留（点击改为排除）"
                                : "当前：已排除（点击恢复保留）"}
                            </button>
                            <button
                              className="icon-btn"
                              disabled={lightboxIndex >= filteredMedia.length - 1}
                              onClick={() =>
                                setLightboxIndex((i) =>
                                  i !== null && i < filteredMedia.length - 1 ? i + 1 : i
                                )
                              }
                            >
                              下一张 <ChevronRight size={15} />
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="empty-hint" style={{ padding: 40 }}>
                    请在左侧导入或选择一个素材批次
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* 03 Geometry Reconstruction & 05 3DGS Brush Training */}
        {(activeModule === "colmap" || activeModule === "train") && (
          <div className="ws-page ws-workflow-page ws-workflow-ide">
            <aside className="workflow-sidebar" style={{ overflowY: "auto" }}>
              {activeModule === "colmap" ? (
                <>
                  <section className="config-card">
                    <div className="field-row">
                      <h3>几何重建 ({geoEngine === "colmap" ? "COLMAP" : aiName})</h3>
                      <span className={project.summary.hasGeometry ? "tag-ok" : "tag-dim"}>
                        {project.activeGeometryRunId || (project.summary.hasGeometry ? "已有几何" : "未重建")}
                      </span>
                    </div>

                    <div className="segmented" style={{ marginBottom: 8 }}>
                      <button
                        className={geoEngine === "colmap" ? "active" : ""}
                        onClick={() => setGeoEngine("colmap")}
                      >
                        COLMAP
                      </button>
                      <button
                        className={geoEngine === "vggt" ? "active" : ""}
                        onClick={() => setGeoEngine("vggt")}
                      >
                        VGGT
                      </button>
                      <button
                        className={geoEngine === "mast3r" ? "active" : ""}
                        onClick={() => setGeoEngine("mast3r")}
                      >
                        MASt3R
                      </button>
                    </div>

                    {geoEngine === "colmap" ? (
                      <>
                        <p className="hub-desc">
                          汇总所有「保留」图片（共 <strong>{project.summary.keepImageCount}</strong> 张），在独立运行目录中运行 COLMAP 稀疏重建，不覆盖历史版本。
                        </p>
                        {qualitySummary && qualitySummary.batchId === selectedBatch?.id &&
                          qualitySummary.lowTextureWarningCount > 0 && (
                          <p className="hub-desc">
                            当前批次有 {qualitySummary.lowTextureWarningCount} 张疑似低纹理照片。若匹配不足，先补拍有共同边缘的视角
                            {aiEnv?.vggtReady && aiEnv.vggtCheckpointExists && (
                              <>，或 <button className="mini-btn" onClick={() => setGeoEngine("vggt")}>尝试 VGGT</button></>
                            )}。
                          </p>
                        )}
                        <div className="field">
                          <label>重建方式</label>
                          <select value={colmapMode} onChange={(event) => { setColmapMode(event.target.value as "new" | "continue"); setGeometryStartError(null); }}>
                            <option value="new">新建重建（完整提取与匹配）</option>
                            <option value="continue" disabled={completedColmapRuns.length === 0}>增量续建（复用已有几何版本）</option>
                          </select>
                        </div>
                        {colmapMode === "new" && <div className="field">
                          <label htmlFor="sfm-solver">位姿求解</label>
                          <select id="sfm-solver" value={mapperType} onChange={e => setMapperType(e.target.value)}>
                            <option value="auto">自动选择</option>
                            <option value="global">全局式（GLOMAP）</option>
                            <option value="incremental">增量式（COLMAP）</option>
                          </select>
                          {mapperType !== "incremental" && <small className="muted">
                            {mapperType === "auto" ? "普通镜头至少 80 张、半数以上相机有焦距先验且工具支持时优先全局式，其他情况使用增量式。" : "需要 COLMAP 提供 global_mapper。"}
                            全局式在重建完成后显示点云。
                          </small>}
                        </div>}
                        {colmapMode === "continue" && <div className="field">
                          <label>续建基础版本</label>
                          <select value={selectedBaseRun} onChange={(event) => setBaseRunId(event.target.value)}>
                            {completedColmapRuns.map((run) => <option key={run.id} value={run.id}>{run.id} · {run.registeredImages} 个相机</option>)}
                          </select>
                          <p className="hub-desc">复用旧特征和匹配，仅提取未缓存照片并匹配到保留照片，再从已有主模型继续注册与优化；生成新的几何版本。</p>
                          {baseRegistration.loading && <span role="status">正在检查基础版本…</span>}
                          {(baseRegistration.error || baseRegistration.report?.continuationHint) && <div className="error-text" role="alert">{baseRegistration.error || baseRegistration.report?.continuationHint}</div>}
                        </div>}
                        <div className="two-col">
                          <div className="field">
                            <label className="label-with-tip">
                              {colmapMode === "continue" ? "新增照片相机模型" : "相机模型"}
                              <HelpTip title="相机模型选择">
                                <p><strong>OPENCV</strong>：普通手机、微单、无人机镜头选此项。</p>
                                <p><strong>OPENCV_FISHEYE</strong>：运动相机广角/鱼眼畸变明显时使用。</p>
                              </HelpTip>
                            </label>
                            <select value={cameraType} onChange={(e) => setCameraType(e.target.value)}>
                              <option value="perspective">OPENCV (普通)</option>
                              <option value="fisheye">OPENCV_FISHEYE (鱼眼)</option>
                            </select>
                          </div>
                          <div className="field">
                            <label className="label-with-tip">
                              特征匹配策略
                              <HelpTip title="COLMAP 匹配策略建议">
                                <p><strong>sequential</strong>：单段连续视频抽帧推荐，按时间顺序匹配，速度快。</p>
                                <p><strong>exhaustive</strong>：多段视频合并、补拍照片或无序拍照时推荐。</p>
                              </HelpTip>
                            </label>
                            <select disabled={colmapMode === "continue"} value={matcherType} onChange={(e) => setMatcherType(e.target.value)}>
                              <option value="sequential">sequential (视频序列推荐)</option>
                              <option value="exhaustive">exhaustive (多角度照片推荐)</option>
                            </select>
                            {colmapMode === "continue" && <small className="muted">续建自动匹配新增照片与所有保留照片</small>}
                          </div>
                        </div>
                        <label className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={useGpuColmap}
                            onChange={(e) => setUseGpuColmap(e.target.checked)}
                          />
                          使用 GPU 加速特征提取与匹配
                        </label>
                        {useGpuColmap && toolchain?.colmapGpu && !toolchain.colmapGpu.allowed && (
                          <small className="muted">{toolchain.colmapGpu.message}</small>
                        )}
                        <label className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={useCapturePriors}
                            onChange={(e) => setUseCapturePriors(e.target.checked)}
                          />
                          使用手机相机标定（优先完整内参，缺失时回退到焦距）
                        </label>
                        {colmapMode !== "continue" && matcherType === "sequential" && (
                          <label className="checkbox-row">
                            <input
                              type="checkbox"
                              checked={useCapturePairs}
                              onChange={(e) => setUseCapturePairs(e.target.checked)}
                            />
                            使用手机位姿和连接点补充匹配对（实验性）
                          </label>
                        )}
                        <button
                          className="primary-btn full-width"
                          disabled={
                            !!runningStage ||
                            startingGeometry ||
                            (colmapMode === "continue" && !baseRegistration.report?.canContinue) ||
                            !toolchain?.colmapPath ||
                            project.summary.keepImageCount === 0
                          }
                          onClick={handleRunColmap}
                        >
                          {startingGeometry ? <LoaderCircle size={14} className="loading-spin" /> : <Play size={14} />}
                          {startingGeometry ? "正在启动…" : colmapMode === "continue" ? "增量续建 COLMAP" : "新建运行 COLMAP 重建"}
                        </button>
                        {geometryStartError && <div className="error-text" role="alert">{geometryStartError}</div>}
                      </>
                    ) : (
                      <>
                        <div
                          style={{
                            padding: "6px 8px",
                            borderRadius: 6,
                            fontSize: 11.5,
                            background: aiReady
                              ? "rgba(34, 197, 94, 0.1)"
                              : "rgba(251, 191, 36, 0.1)",
                            border: `1px solid ${aiReady ? "#16a34a" : "#d97706"}`,
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                            gap: 6,
                          }}
                        >
                          <span>
                            {aiReady && aiEnv
                              ? `CUDA 就绪 (${aiEnv.gpu.gpuName || "NVIDIA"}, 建议 ≤${aiEnv.recommendedMaxFrames} 帧)`
                              : `${aiName} 离线环境未就绪`}
                          </span>
                          <button className="mini-btn" onClick={onOpenToolsModal}>
                            配置/检测
                          </button>
                        </div>

                        <p className="hub-desc">
                          {geoEngine === "mast3r"
                            ? "实验性离线推理。请单独准备 tools/mast3r 源码及子模块、工具区 Python 依赖和带 SHA-256 的本地权重。使用前核对 MASt3R 非商业许可及训练数据限制。"
                            : "适用于普通镜头、静态且相互重叠的关键帧。强畸变广角建议用 COLMAP。"}
                        </p>

                        <div className="two-col">
                          <div className="field">
                            <label>最大关键帧数</label>
                            <input
                              type="number"
                              min={2}
                              max={200}
                              value={vggtMaxFrames}
                              onChange={(e) => setVggtMaxFrames(Number(e.target.value))}
                            />
                          </div>
                          <div className="field">
                            <label>置信度阈值</label>
                            <input
                              type="number"
                              step={0.5}
                              value={vggtConfThres}
                              onChange={(e) => setVggtConfThres(Number(e.target.value))}
                            />
                          </div>
                        </div>

                        {geoEngine === "vggt" && <>
                          <label className="checkbox-row">
                            <input
                              type="checkbox"
                              disabled={!aiEnv?.lightglueAvailable}
                              checked={!!aiEnv?.lightglueAvailable && vggtUseBa}
                              onChange={(e) => setVggtUseBa(e.target.checked)}
                            />
                            启用光束法平差 {aiEnv?.lightglueAvailable ? "（pycolmap BA 细化）" : "（工具区缺少 LightGlue）"}
                          </label>
                          <label className="checkbox-row">
                            <input
                              type="checkbox"
                              checked={vggtSaveDepth}
                              onChange={(e) => setVggtSaveDepth(e.target.checked)}
                            />
                            保存诊断深度图到 raw/（仅诊断，不启用深度监督）
                          </label>
                        </>}
                        <button
                          className="mini-btn"
                          style={{ alignSelf: "flex-start" }}
                          onClick={() => setShowVggtAdvanced((v) => !v)}
                        >
                          {showVggtAdvanced ? "收起高级参数" : "展开高级参数"}
                        </button>

                        {showVggtAdvanced && (
                          <div className="two-col" style={{ fontSize: 12 }}>
                            <div className="field">
                              <label>随机种子</label>
                              <input
                                type="number"
                                value={vggtSeed}
                                onChange={(e) => setVggtSeed(Number(e.target.value))}
                              />
                            </div>
                            <div className="field">
                              <label>最大初始点数</label>
                              <input
                                type="number"
                                value={vggtMaxPoints}
                                onChange={(e) => setVggtMaxPoints(Number(e.target.value))}
                              />
                            </div>
                            {geoEngine === "vggt" && vggtUseBa && (
                              <>
                                <div className="field">
                                  <label>BA 重投影阈值 (px)</label>
                                  <input
                                    type="number"
                                    step={0.5}
                                    value={vggtMaxReprojErr}
                                    onChange={(e) => setVggtMaxReprojErr(Number(e.target.value))}
                                  />
                                </div>
                                <div className="field">
                                  <label>轨迹可见度阈值</label>
                                  <input
                                    type="number"
                                    step={0.05}
                                    value={vggtVisThresh}
                                    onChange={(e) => setVggtVisThresh(Number(e.target.value))}
                                  />
                                </div>
                              </>
                            )}
                            {geoEngine === "vggt" && vggtUseBa && (
                              <label className="checkbox-row" style={{ gridColumn: "1 / -1" }}>
                                <input
                                  type="checkbox"
                                  checked={vggtSharedCam}
                                  onChange={(e) => setVggtSharedCam(e.target.checked)}
                                />
                                共享相机内参 (--shared_camera)
                              </label>
                            )}
                          </div>
                        )}

                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            className="icon-btn"
                            disabled={project.summary.keepImageCount === 0}
                            onClick={handlePreviewVggtKeyframes}
                          >
                            预览关键帧采样
                          </button>
                          <button
                            className="primary-btn"
                            style={{ flex: 1 }}
                            disabled={
                              !!runningStage ||
                              !aiReady ||
                              project.summary.keepImageCount === 0
                            }
                            onClick={() => handleRunAiGeometry()}
                          >
                            <Play size={14} /> 运行 {aiName} 重建
                          </button>
                        </div>

                        {lastProcessStatus?.stage === geoEngine &&
                          lastProcessStatus.status === "failed" &&
                          lastProcessStatus.message.includes("CUDA_OOM") && (
                            <div className="warning-box" style={{ marginTop: 6 }}>
                              <AlertTriangle size={14} />
                              <div style={{ flex: 1 }}>
                                显存不足 (CUDA OOM)。
                                <button
                                  className="mini-btn"
                                  style={{ marginLeft: 8 }}
                                  onClick={() => {
                                    const halved = Math.max(4, Math.floor(vggtMaxFrames / 2));
                                    setVggtMaxFrames(halved);
                                    handleRunAiGeometry(halved);
                                  }}
                                >
                                  降为 {Math.max(4, Math.floor(vggtMaxFrames / 2))} 帧新建重试
                                </button>
                              </div>
                            </div>
                          )}

                        {keyframePreview && (
                          <div
                            style={{
                              maxHeight: 150,
                              overflowY: "auto",
                              border: "1px solid #1e293b",
                              borderRadius: 6,
                              padding: 6,
                              fontSize: 11,
                            }}
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                              <strong>
                                候选关键帧 ({keyframeEnabledIds.size}/{keyframePreview.length})
                              </strong>
                              <button className="mini-btn" onClick={() => setKeyframePreview(null)}>
                                收起
                              </button>
                            </div>
                            {keyframePreview.map((kf) => (
                              <label
                                key={kf.mediaId}
                                style={{ display: "flex", alignItems: "center", gap: 6, padding: "2px 0" }}
                              >
                                <input
                                  type="checkbox"
                                  checked={keyframeEnabledIds.has(kf.mediaId)}
                                  onChange={(e) => {
                                    setKeyframeEnabledIds((prev) => {
                                      const next = new Set(prev);
                                      if (e.target.checked) next.add(kf.mediaId);
                                      else next.delete(kf.mediaId);
                                      return next;
                                    });
                                  }}
                                />
                                <span>
                                  {kf.batchId}/{kf.fileName}
                                  {kf.lowTextureWarning ? " ⚠弱纹理" : ""}
                                </span>
                              </label>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </section>

                  {/* Geometry Run History & Quality Report */}
                  <section className="config-card">
                    <div className="field-row">
                      <h3>几何版本历史 ({project.reconRuns.length})</h3>
                      {project.summary.hasGeometry && (
                        <button className="mini-btn" onClick={() => setActiveModule("train")}>
                          去训练 →
                        </button>
                      )}
                    </div>
                    {project.reconRuns.length === 0 ? (
                      <div className="empty-hint">暂无几何重建记录</div>
                    ) : (
                      <div className="version-list" style={{ maxHeight: 220, overflowY: "auto" }}>
                        {project.reconRuns.map((r) => {
                          const isActive = project.activeGeometryRunId === r.id;
                          const isInspected = inspectedRunId === r.id;
                          return (
                            <div
                              key={r.id}
                              className="version-row"
                              style={{
                                cursor: "pointer",
                                flexDirection: "column",
                                alignItems: "stretch",
                                gap: 4,
                                padding: "8px 10px",
                                borderColor: isInspected ? "#38bdf8" : undefined,
                                background: isInspected ? "rgba(56, 189, 248, 0.08)" : undefined,
                              }}
                              onClick={() => r.status === "completed" && handleInspectGeometryRun(r.id)}
                            >
                              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                                <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
                                  <strong style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                                    {r.id}
                                  </strong>
                                  <span
                                    className={r.status === "completed" ? "tag-ok" : "tag-dim"}
                                    style={{ flexShrink: 0, whiteSpace: "nowrap" }}
                                  >
                                    {r.status}
                                  </span>
                                </div>
                                <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                                  {r.status === "completed" && (
                                    <button
                                      className="mini-btn"
                                      style={{
                                        whiteSpace: "nowrap",
                                        padding: "2px 8px",
                                        fontSize: 11,
                                        background: isActive ? "#38bdf8" : undefined,
                                        borderColor: isActive ? "#38bdf8" : undefined,
                                        color: isActive ? "#082f49" : undefined,
                                        fontWeight: isActive ? 600 : undefined,
                                      }}
                                      title={isActive ? "当前训练使用的几何输入" : `将 ${r.id} 设为当前训练输入`}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleSetActiveGeometryRun(r.id);
                                      }}
                                    >
                                      {isActive ? "当前输入" : "设为输入"}
                                    </button>
                                  )}
                                  <button
                                    className="mini-btn"
                                    disabled={deleting || !!runningStage || liveBrushState.isTraining || importingAssets || r.status === "running"}
                                    title={r.status === "running" ? "运行中不可删除" : `删除几何版本 ${r.id}`}
                                    style={{ color: "#f87171", padding: "3px 6px", flexShrink: 0 }}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      void handleDelete({ kind: "geometry", runId: r.id }, `几何版本 ${r.id}`);
                                    }}
                                  >
                                    <Trash2 size={12} />
                                  </button>
                                </div>
                              </div>
                              <div className="version-sub" style={{ marginTop: 0, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                                {r.engine.toUpperCase()} · {r.registeredImages}/{r.imageCount} 相机 ·{" "}
                                {r.pointCount.toLocaleString()} 点{r.isLegacy ? " · Legacy" : ""}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {completedColmapRuns.some((run) => run.id === inspectedRunId) && (
                      <div className="registration-history-actions">
                        <button className="mini-btn" onClick={() => showRegistrationPhotos(inspectedRunId)}>查看未进入主模型的照片</button>
                        <button className="mini-btn" onClick={() => { setGeoEngine("colmap"); setBaseRunId(inspectedRunId); setColmapMode("continue"); }}>基于此版本续建</button>
                      </div>
                    )}
                    <ReshootGuidancePanel
                      projectDir={project.summary.projectDir}
                      completedRunIds={project.reconRuns
                        .filter((r) => r.status === "completed")
                        .map((r) => r.id)}
                      activeRunId={inspectedRunId || project.activeGeometryRunId || null}
                    />
                    {(() => {
                      const insp = project.reconRuns.find((r) => r.id === inspectedRunId);
                      if (!insp?.qualityJson) return null;
                      try {
                        const q = JSON.parse(insp.qualityJson) as GeometryQualityReport;
                        return (
                          <div
                            style={{
                              marginTop: 8,
                              padding: 8,
                              borderRadius: 6,
                              background: "#090d14",
                              border: "1px solid #1e293b",
                              fontSize: 11.5,
                              display: "flex",
                              flexDirection: "column",
                              gap: 3,
                            }}
                          >
                            <strong>诊断报告 ({q.runId})</strong>
                            <div>
                              尺度: {q.scaleStatus === "relative" ? "相对尺度 (relative)" : q.scaleStatus} ·{" "}
                              BA: {q.usedBa ? "已执行" : "未执行"} · 耗时 {q.elapsedSecs.toFixed(1)}s
                              {q.peakVramMb ? ` · 峰值显存 ${q.peakVramMb.toFixed(0)} MB` : ""}
                            </div>
                            <div>
                              重投影误差:{" "}
                              {q.reprojErrorAvailable && q.meanReprojError !== null
                                ? `${q.meanReprojError.toFixed(3)} px (${q.reprojErrorSource})`
                                : `不可用 (${q.reprojErrorSource})`}
                            </div>
                            {q.trajectoryWarnings.map((w, idx) => (
                              <div key={idx} style={{ color: "#fbbf24" }}>
                                • {w}
                              </div>
                            ))}
                          </div>
                        );
                      } catch {
                        return null;
                      }
                    })()}
                  </section>
                </>
              ) : (
                <section className="config-card">
                  <div className="field-row">
                    <h3>3DGS 训练</h3>
                    {resumeCheckpoint && trainMode === "normal" && (
                      <span className="tag-ok">{resumeCheckpoint.versionName}</span>
                    )}
                  </div>

                  {/* Mode Switcher: Ordinary vs Large-Scene */}
                  <div className="ls-mode-switch">
                    <button
                      type="button"
                      className={`ls-mode-btn ${trainMode === "normal" ? "active" : ""}`}
                      disabled={lsRunningTrial}
                      onClick={() => setTrainMode("normal")}
                    >
                      普通训练
                    </button>
                    <button
                      type="button"
                      className={`ls-mode-btn ${trainMode === "large-scene" ? "active" : ""}`}
                      disabled={!!runningStage || liveBrushState.isTraining}
                      onClick={() => setTrainMode("large-scene")}
                    >
                      大场景分块 (LS)
                    </button>
                  </div>

                  {trainMode === "large-scene" ? (
                    <TrainingSettings
                      project={project}
                      settings={lsTraining}
                      {...{ trainGeoRunId, trainUseMasks, trainMaskSetId, setTrainGeoRunId, setTrainUseMasks, setTrainMaskSetId }}
                      trainingBusy={!!runningStage || liveBrushState.isTraining}
                      engineUnavailable={nativeEngineInfo !== null && !nativeEngineInfo.available}
                    />
                  ) : (
                    <>
                      <p className="hub-desc">
                        {resumeCheckpoint
                          ? "继续使用原训练的图片和 Mask，训练结果写回同一模型版本。"
                          : <>启动训练前将把选定几何与 Mask 冻结复制到 <code>models/version/input-dataset/</code>，训练中途切换版本不影响当前任务。</>}
                      </p>

                  <div className="field">
                    <label>训练方式</label>
                    {failedCheckpoint && !continueTraining && !runningStage && (
                      <button className="mini-btn" onClick={() => selectResumeVersion(failedCheckpoint)}>
                        载入上次失败前的保存点 · 第 {failedCheckpoint.iteration.toLocaleString()} 步
                      </button>
                    )}
                    <select
                      value={continueTraining ? "continue" : "restart"}
                      disabled={!!runningStage || liveBrushState.isTraining}
                      onChange={(event) => {
                        const resume = event.target.value === "continue";
                        setContinueTraining(resume);
                        if (resume && trainingVersions[0]) {
                          selectResumeVersion(trainingVersions[0]);
                        } else {
                          setMaxIterations(30000);
                        }
                      }}
                    >
                      <option value="restart">新建版本训练</option>
                      <option value="continue" disabled={trainingVersions.length === 0}>选择版本继续训练</option>
                    </select>
                    {continueTraining && <div className="field">
                      <label>继续训练的模型版本</label>
                      <select value={resumeRunId} disabled={!!runningStage || liveBrushState.isTraining}
                        onChange={(event) => {
                          const checkpoint = trainingVersions.find((item) => item.runId === event.target.value);
                          if (checkpoint) selectResumeVersion(checkpoint);
                        }}>
                        {trainingVersions.map((checkpoint) => (
                          <option key={checkpoint.runId} value={checkpoint.runId}>
                            {checkpoint.versionName} · 已保存 {checkpoint.iteration.toLocaleString()} 步 · {checkpoint.splatCount.toLocaleString()} 个高斯
                          </option>
                        ))}
                      </select>
                      <button className="mini-btn" disabled={deletionDisabled || !resumeCheckpoint}
                        onClick={() => resumeCheckpoint && handleDelete(
                          { kind: "training", runId: resumeCheckpoint.runId },
                          `训练版本 ${resumeCheckpoint.versionName}`,
                        )}>
                        <Trash2 size={13} /> 删除此训练版本
                      </button>
                    </div>}
                    {resumeCheckpoint && (
                      <p className="hub-desc">
                        保留已有高斯模型，从第 {resumeCheckpoint.iteration.toLocaleString()} 步继续至下方“总步数”。
                        可调整分辨率和高斯数量上限。Adam 动量和随机状态会重新初始化。
                        {resumeCheckpoint.gpuMemoryError && <> 上次显存不足，已将上限设为当前点数，分辨率限制在 1280 以内。</>}
                      </p>
                    )}
                    <p className="hub-desc">非 LOD 训练在第 100 步首次自动保存，此后每 1,000 步保存一次。报错后可从最近保存点继续。</p>
                    {checkpointLoadError && <p className="hub-desc">检查点读取失败：{checkpointLoadError}</p>}
                  </div>

                  <div className="field">
                    <label>训练引擎</label>
                    <div
                      style={{
                        fontSize: 12,
                        padding: "6px 10px",
                        borderRadius: 6,
                        background: "rgba(15, 23, 42, 0.7)",
                        border: "1px solid rgba(51, 65, 85, 0.8)",
                      }}
                    >
                      brush-native (原生 Rust GPU 引擎)
                    </div>
                    {nativeEngineInfo && (
                      <div
                        style={{
                          fontSize: 11,
                          marginTop: 4,
                          color: nativeEngineInfo.available ? "#6ee7b7" : "#fca5a5",
                        }}
                      >
                        {nativeEngineInfo.available
                          ? `Brush ${nativeEngineInfo.brushVersion ?? nativeEngineInfo.brushCommit.slice(0, 7)} · ${nativeEngineInfo.device?.deviceDebug ?? "GPU"} 就绪`
                          : `原生引擎不可用: ${nativeEngineInfo.reason || "未知原因"}`}
                      </div>
                    )}
                  </div>

                  <div className="field">
                    <label>几何输入版本</label>
                    <select
                      value={trainGeoRunId}
                      disabled={Boolean(resumeCheckpoint)}
                      onChange={(e) => setTrainGeoRunId(e.target.value)}
                    >
                      <option value="">-- 使用当前激活几何 ({project.activeGeometryRunId || "无"}) --</option>
                      {project.reconRuns
                        .filter((r) => r.status === "completed")
                        .map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.id} ({r.engine.toUpperCase()} · {r.registeredImages} 帧 · {r.pointCount.toLocaleString()} 点)
                          </option>
                        ))}
                    </select>
                  </div>

                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={trainUseMasks}
                      disabled={Boolean(resumeCheckpoint)}
                      onChange={(e) => setTrainUseMasks(e.target.checked)}
                    />
                    启用训练 Mask 排除无关区域 (Brush masks/)
                  </label>

                  {trainUseMasks && (
                    <div className="field">
                      <label>Mask 集合版本</label>
                      <select
                        value={trainMaskSetId}
                        disabled={Boolean(resumeCheckpoint)}
                        onChange={(e) => setTrainMaskSetId(e.target.value)}
                      >
                        <option value="">-- 选择 Mask 集合 --</option>
                        {project.maskSets.map((ms) => (
                          <option key={ms.id} value={ms.id}>
                            {ms.name} ({ms.coveredCount}/{ms.totalCount} 帧
                            {ms.invertPolarity ? ", 反相" : ""})
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  {trainErrorHint && (
                    <div className="warning-box">
                      <AlertTriangle size={14} />
                      <div style={{ flex: 1 }}>
                        {trainErrorHint}
                        {trainErrorHint.includes("MASK_MISSING") && (
                          <div style={{ marginTop: 4 }}>
                            <button className="mini-btn" onClick={() => setActiveModule("masks")}>
                              前往 04 Mask 遮罩补全 →
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  <div className="two-col">
                    <div className="field">
                      <label className="label-with-tip">
                        总步数 (--total-train-iters)
                        <HelpTip title="训练总步数建议">
                          <p>• 快速预览/测试效果：<strong>7000 ~ 15000</strong></p>
                          <p>• 正式精细重建：<strong>30000</strong>（默认推荐）</p>
                        </HelpTip>
                      </label>
                      <input
                        type="number"
                        value={maxIterations}
                        onChange={(e) => setMaxIterations(Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="label-with-tip">
                        SH 球谐阶数 (--sh-degree)
                        <HelpTip title="球谐阶数设置">
                          <p>默认 <strong>3</strong>（色彩视角相关性最佳）；若显存紧张或追求更高速度可设为 <strong>1</strong> 或 <strong>2</strong>。</p>
                        </HelpTip>
                      </label>
                      <input
                        type="number"
                        min={0}
                        max={3}
                        value={resumeCheckpoint?.shDegree ?? shDegree}
                        disabled={Boolean(resumeCheckpoint)}
                        onChange={(e) => setShDegree(Math.max(0, Math.min(3, Number(e.target.value))))}
                      />
                    </div>
                  </div>
                  <div className="two-col">
                    <div className="field">
                      <label className="label-with-tip">
                        验证集抽帧 (--eval-split-every)
                        <HelpTip title="PSNR / SSIM 验证集">
                          <p>每隔 N 帧保留 1 帧作为验证集评估 PSNR/SSIM。设为 <strong>0</strong> 则全部图像用于训练（不计算 Eval 指标）。</p>
                        </HelpTip>
                      </label>
                      <input
                        type="number"
                        min={0}
                        value={resumeCheckpoint?.evalSplitEvery ?? evalSplitEvery}
                        disabled={Boolean(resumeCheckpoint)}
                        onChange={(e) => setEvalSplitEvery(Math.max(0, Number(e.target.value)))}
                      />
                    </div>
                    <div className="field">
                      <label>Eval 评估间隔 (--eval-every)</label>
                      <input
                        type="number"
                        min={100}
                        value={resumeCheckpoint?.evalEvery ?? evalEvery}
                        disabled={Boolean(resumeCheckpoint)}
                        onChange={(e) => setEvalEvery(Math.max(100, Number(e.target.value)))}
                      />
                    </div>
                  </div>
                  <div className="two-col">
                    <div className="field">
                      <label className="label-with-tip">
                        最大分辨率
                        <HelpTip title="训练图像最大分辨率">
                          <p>默认 <strong>1920</strong>。若显存紧张（8GB 以下）或图片数量很多，可降为 <strong>1280</strong> 或 <strong>1024</strong>。</p>
                        </HelpTip>
                      </label>
                      <input
                        type="number"
                        value={maxResolution}
                        min={1}
                        onChange={(e) => (resumeCheckpoint ? setResumeResolution : setNewResolution)(Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="label-with-tip">
                        最大高斯点数
                        <HelpTip title="最大高斯点数上限">
                          <p>填 0 按训练需要增密，不设置数量上限。也可填写显存预算允许的上限。增密和裁剪由训练误差决定，点数与训练步数没有固定比例。</p>
                        </HelpTip>
                      </label>
                      <input
                        type="number"
                        value={maxSplats}
                        min={0}
                        step={1}
                        onChange={(e) => (resumeCheckpoint ? setResumeSplatLimit : setNewSplatLimit)(Number(e.target.value))}
                      />
                      <p className="hub-desc">0 = 不限制点数，显存占用可能随增密增加。
                        {suggestedLimit > 0 && (resumeCheckpoint?.splatCount ?? 0) <= suggestedLimit && (
                          <> 检测到 8 GB 或更小显存，建议先试 150 万点以内。</>
                        )}
                        {resumeCheckpoint && <> 手动上限须至少为 {resumeCheckpoint.splatCount.toLocaleString()}。续训会重新开放增密阶段。</>}
                      </p>
                    </div>
                  </div>
                  <div className="field">
                    <label>附加 Brush 参数</label>
                    <input
                      value={extraArgs}
                      disabled={Boolean(resumeCheckpoint)}
                      onChange={(e) => setExtraArgs(e.target.value)}
                      placeholder="可选，例如 --ssim-weight 0.2"
                    />
                  </div>
                  <button
                    className="primary-btn full-width"
                    disabled={
                      !!runningStage ||
                      liveBrushState.isTraining ||
                      !Number.isInteger(maxResolution) || maxResolution < 1 ||
                      !Number.isInteger(maxSplats) || maxSplats < 0 ||
                      (continueTraining && !resumeCheckpoint) ||
                      (!resumeCheckpoint && !project.summary.hasGeometry) ||
                      (resumeCheckpoint !== undefined && maxIterations <= resumeCheckpoint.iteration) ||
                      (resumeCheckpoint !== undefined && maxSplats !== 0 && maxSplats < resumeCheckpoint.splatCount) ||
                      (nativeEngineInfo !== null && !nativeEngineInfo.available)
                    }
                    onClick={handleRunTrain}
                  >
                    <Cpu size={14} /> {resumeCheckpoint
                      ? "继续训练"
                      : "开始训练（新建版本）"}
                  </button>
                  {!project.summary.hasGeometry && (
                    <button
                      className="icon-btn full-width"
                      onClick={() => setActiveModule("colmap")}
                    >
                      ← 先前往 03 几何重建
                    </button>
                  )}
                    </>
                  )}
                </section>
              )}
            </aside>

            <div className="workflow-ide-main">
              {/* Top: Real-time 3D Viewport (Geometry Sparse OR Brush Live Training) */}
              <div className="ide-viewport-pane">
                {activeModule === "colmap" ? (
                  <Suspense
                    fallback={
                      <div className="empty-overlay">
                        <span>正在加载几何重建 3D 视口...</span>
                      </div>
                    }
                  >
                    <ColmapViewport
                      snapshot={colmapSnapshot}
                      progress={colmapProgress}
                      geometryProgress={geometryProgress}
                      isRunning={taskOwnedByProject && (runningStage === "colmap" || runningStage === "vggt" || runningStage === "mast3r")}
                      runningEngine={runningEngine || geoEngine}
                      hasColmap={project.summary.hasGeometry}
                      keepImageCount={project.summary.keepImageCount}
                      staticPort={staticPort}
                      colmapStatus={
                        lastProcessStatus?.stage === "colmap" || lastProcessStatus?.stage === "vggt" || lastProcessStatus?.stage === "mast3r"
                          ? lastProcessStatus.status
                          : null
                      }
                      onAlignmentSaved={(runId) => {
                        invoke<ColmapSparseSnapshot>("get_geometry_sparse_data", {
                          projectDir: project.summary.projectDir,
                          runId,
                          modelPlyPath: null,
                          applyAlignment: true,
                        })
                          .then((snap) => onSelectGeometrySnapshot(snap))
                          .catch((err) => onSystemLog(`[Alignment Refresh Error] ${String(err)}`));
                      }}
                    />
                  </Suspense>
                ) : trainMode === "large-scene" ? (
                  <Suspense
                    fallback={
                      <div className="empty-overlay">
                        <span>正在加载大场景只读分析与试训视口...</span>
                      </div>
                    }
                  >
                    <LargeScenePreviewViewport
                      projectDir={project.summary.projectDir}
                      staticPort={staticPort}
                      analysis={lsAnalysis}
                      trialReport={lsTrialReport}
                      queueSnapshot={lsQueueSnapshot}
                      parentRuns={lsParentRuns}
                      queueBusy={lsQueueBusy}
                      isAnalyzing={lsAnalyzing}
                      isRunningTrial={lsRunningTrial}
                      isAnalysisStale={isLsAnalysisStale}
                      onReanalyze={handleLsAnalyze}
                      onCancelPreview={handleLsCancelPreview}
                      onSelectParentRun={handleLsSelectParentRun}
                      onPauseQueue={handleLsPauseQueue}
                      onResumePausedQueue={handleLsResumePausedQueue}
                      onStopAndSaveQueue={handleLsStopAndSaveQueue}
                      onResumeUnfinishedQueue={handleLsResumeUnfinishedQueue}
                      onRetrainPrepared={(runId) =>
                        void refreshLsParentRuns().then(() => handleLsSelectParentRun(runId))
                      }
                    />
                  </Suspense>
                ) : (
                  <Suspense
                    fallback={
                      <div className="empty-overlay">
                        <span>正在加载 Brush 训练实时视口...</span>
                      </div>
                    }
                  >
                    <TrainLiveViewport
                      staticPort={staticPort}
                      isTraining={taskOwnedByProject && runningStage === "train" || liveBrushState.isTraining}
                      hasColmap={project.summary.hasGeometry}
                      progress={progress}
                      trainSnapshot={trainSnapshot}
                      colmapSnapshot={colmapSnapshot}
                      latestModelPly={
                        project.summary.latestPly || project.modelVersions[0]?.plyPath || null
                      }
                      trainStatus={
                        lastProcessStatus?.stage === "train" ? lastProcessStatus.status : null
                      }
                      liveBrushState={liveBrushState}
                      webGpuSupport={webGpuSupport}
                      onSystemLog={onSystemLog}
                    />
                  </Suspense>
                )}
              </div>

              {/* Resizer Handle */}
              {!consoleCollapsed && (
                <div
                  className="ide-resizer"
                  title="拖拽调整日志面板高度"
                  onMouseDown={(e) => {
                    draggingConsoleRef.current = true;
                    dragStartYRef.current = e.clientY;
                    dragStartHRef.current = consoleHeight;
                  }}
                />
              )}

              {/* Bottom: Collapsible & Scrollable Console + Loss Chart */}
              <div
                className={`console-area ide-console ${consoleCollapsed ? "collapsed" : ""}`}
                style={{ height: consoleCollapsed ? 36 : consoleHeight }}
              >
                <div className="console-status-bar">
                  <div className="status-left">
                    <button
                      className="mini-btn"
                      onClick={() => setConsoleCollapsed((v) => !v)}
                      title={consoleCollapsed ? "展开日志面板" : "折叠日志面板"}
                    >
                      {consoleCollapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    </button>
                    <Terminal size={14} />
                    <span className="status-label">{statusText}</span>
                    {lastProcessStatus?.status === "completed" && !runningStage && (
                      <span className="tag-ok">已完成</span>
                    )}
                    {lastProcessStatus?.status === "failed" && !runningStage && (
                      <span className="tag-err">任务异常，请检查末尾日志</span>
                    )}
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
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <label
                      style={{
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 4,
                        fontSize: 11,
                        color: "#94a3b8",
                        cursor: "pointer",
                      }}
                      title="开启后 COLMAP 跑完时自动折叠底部日志面板"
                    >
                      <input
                        type="checkbox"
                        checked={autoCollapseLogs}
                        onChange={(e) => setAutoCollapseLogs(e.target.checked)}
                      />
                      跑完自动收起
                    </label>
                    <button className="mini-btn" onClick={onClearLogs}>
                      <Trash2 size={13} /> 清空
                    </button>
                  </div>
                </div>

                {!consoleCollapsed && (
                  <>
                    {progress ? (
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${progress.percent}%` }} />
                      </div>
                    ) : runningStage ? (
                      <div className="progress-track">
                        <div className="progress-fill indeterminate" />
                      </div>
                    ) : null}

                    <div className="console-split">
                      <div className="log-stream">
                        {logs.length === 0 ? (
                          <div className="log-empty">等待重建或训练任务启动...</div>
                        ) : (
                          logs.map((l, idx) => {
                            const isTailError =
                              lastProcessStatus?.status === "failed" &&
                              idx >= Math.max(0, logs.length - 5);
                            return (
                              <div
                                key={idx}
                                className={`log-line stream-${l.stream} ${
                                  isTailError ? "log-error-highlight" : ""
                                }`}
                              >
                                <span className="log-tag">[{l.stage}]</span>
                                <span>{l.line}</span>
                              </div>
                            );
                          })
                        )}
                        <div ref={logEndRef} />
                      </div>
                      <div className="chart-panel">
                        <LossChart points={metrics} />
                      </div>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {/* 04 Mask & SAM 2 Interactive Segmentation */}
        {activeModule === "masks" && (
          <MaskWorkspace
            project={project}
            staticPort={staticPort}
            aiEnv={aiEnv}
            runningStage={runningStage}
            onRefreshProject={onRefreshProject}
            onStopProcess={onStopProcess}
            onSystemLog={onSystemLog}
          />
        )}

        {/* 06 3D Scene (Pure Preview, Model-Bound Geometry Overlay, 3D Measure & Inspector) */}
        {activeModule === "scene" && (() => {
          const resolvedModelPath =
            activeModelPath ||
            project.summary.latestPly ||
            project.modelVersions[0]?.plyPath ||
            "";
          const activeVer =
            project.modelVersions.find((v) => v.plyPath === resolvedModelPath) ?? null;
          return (
            <div className="ws-page ws-scene-page">
              <div className="scene-version-bar">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Layers size={15} />
                  <strong>模型质检</strong>
                  {sceneGeoNote && (
                    <span className={activeVer?.geometryRunId ? "tag-ok" : "tag-dim"}>
                      {sceneGeoNote}
                    </span>
                  )}
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 12, color: "#94a3b8" }}>切换模型版本:</span>
                  <select
                    value={resolvedModelPath}
                    onChange={(e) => onModelPathChange(e.target.value)}
                  >
                    <option value="">-- 选择已训练版本 --</option>
                    {project.modelVersions.map((v) => (
                      <option key={v.id} value={v.plyPath}>
                        {v.name} ({v.engine}
                        {v.totalSteps > 0 ? `, ${v.totalSteps} steps` : ""})
                      </option>
                    ))}
                  </select>
                  <button className="mini-btn" disabled={!activeVer} onClick={() => onAddModelToScene([resolvedModelPath], hasActiveScene ? "add" : "library")}>
                    {hasActiveScene ? "加入当前场景" : "在模型库查看"}
                  </button>
                  {project.modelVersions.length > 1 && (
                    <button className="mini-btn" disabled={!selectedOutcomePaths.length}
                      onClick={() => onAddModelToScene(selectedOutcomePaths, "new")}>
                      用所选 {selectedOutcomePaths.length} 个新建场景
                    </button>
                  )}
                  <button className="mini-btn" disabled={deletionDisabled || !activeVer}
                    onClick={() => activeVer && handleDelete({ kind: "model", modelId: activeVer.id }, `模型 ${activeVer.name}`)}>
                    <Trash2 size={13} /> 删除版本
                  </button>
                </div>
              </div>
              {project.modelVersions.length > 1 && (
                <div className="scene-version-multi" style={{ display: "flex", alignItems: "center", gap: 10, padding: "6px 12px", background: "#0f172a", borderBottom: "1px solid #263248", flexWrap: "wrap" }}>
                  <span style={{ fontSize: 12, color: "#94a3b8" }}>多选拼接:</span>
                  {project.modelVersions.map((v) => (
                    <label key={v.id} style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12, cursor: "pointer" }}>
                      <input type="checkbox" checked={selectedOutcomePaths.includes(v.plyPath)}
                        onChange={(e) => setSelectedOutcomePaths((prev) =>
                          e.target.checked ? [...prev, v.plyPath] : prev.filter((p) => p !== v.plyPath))} />
                      <span>{v.name}</span>
                    </label>
                  ))}
                </div>
              )}

              <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
                <Suspense
                  fallback={
                    <div className="empty-overlay">
                      <span>正在加载三维场景视口...</span>
                    </div>
                  }
                >
                  <SceneViewport
                    projectDir={project.summary.projectDir}
                    isTraining={taskOwnedByProject && runningStage === "train"}
                    exportDir={
                      project.modelVersions[0]?.runDir
                        ? `${project.summary.projectDir}\\models`
                        : ""
                    }
                    staticPort={staticPort}
                    activeModelPath={resolvedModelPath}
                    activeVersion={activeVer}
                    colmapSnapshot={sceneBoundSnapshot}
                    onModelPathChange={onModelPathChange}
                    onSystemLog={onSystemLog}
                  />
                </Suspense>
              </div>
            </div>
          );
        })()}

        {/* 06 Model Processing Workbench (Crop, Denoise, Transform, Stats) */}
        {activeModule === "process" && (() => {
          const resolvedModelPath =
            activeModelPath ||
            project.summary.latestPly ||
            project.modelVersions[0]?.plyPath ||
            "";
          return (
            <div className="ws-page ws-scene-page">
              <div className="scene-version-bar">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Scissors size={15} />
                  <strong>单模型处理工作台（框选删伪影 · 裁剪去噪 · 姿态校准）</strong>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 12, color: "#94a3b8" }}>源模型版本:</span>
                  <select
                    value={resolvedModelPath}
                    onChange={(e) => onModelPathChange(e.target.value)}
                  >
                    <option value="">-- 选择待处理版本 --</option>
                    {project.modelVersions.map((v) => (
                      <option key={v.id} value={v.plyPath}>
                        {v.name} ({v.engine}
                        {v.totalSteps > 0 ? `, ${v.totalSteps} steps` : ""})
                      </option>
                    ))}
                  </select>
                  <button className="mini-btn" disabled={deletionDisabled || !project.modelVersions.some((version) => version.plyPath === resolvedModelPath)}
                    onClick={() => {
                      const version = project.modelVersions.find((item) => item.plyPath === resolvedModelPath);
                      if (version) handleDelete({ kind: "model", modelId: version.id }, `模型 ${version.name}`);
                    }}>
                    <Trash2 size={13} /> 删除版本
                  </button>
                </div>
              </div>

              <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
                <Suspense
                  fallback={
                    <div className="empty-overlay">
                      <span>正在加载模型处理工作台...</span>
                    </div>
                  }
                >
                  <ModelProcessViewport
                    projectDir={project.summary.projectDir}
                    staticPort={staticPort}
                    activeModelPath={resolvedModelPath}
                    activeTab={processTab}
                    onTabChange={onProcessTabChange}
                    onModelPathChange={onModelPathChange}
                    onProjectMutated={onRefreshProject}
                    onSystemLog={onSystemLog}
                  />
                </Suspense>
              </div>
            </div>
          );
        })()}

        {/* 07 Export & Publish */}
        {activeModule === "export" && (
          <div className="ws-page">
            <div className="ws-page-header">
              <h2>单模型导出与发布</h2>
              <button className="icon-btn" onClick={() => openPath(project.exportsDir)}>
                <FolderOpen size={14} /> 打开项目导出目录
              </button>
            </div>

            <section className="config-card" style={{ maxWidth: 680 }}>
              <h3>导出 3DGS 模型成果（支持 Three.js 轻量压缩格式）</h3>
              <div className="field">
                <label>选择要导出的模型版本</label>
                <select
                  value={exportVersionPath}
                  onChange={(e) => setExportVersionPath(e.target.value)}
                >
                  <option value="">-- 选择模型版本 --</option>
                  {project.modelVersions.map((v) => (
                    <option key={v.id} value={v.plyPath}>
                      {v.name} — {v.plyPath}
                    </option>
                  ))}
                </select>
              </div>

              <div className="two-col">
                <div className="field">
                  <label>导出格式</label>
                  <select
                    value={exportFormat}
                    onChange={(e) => setExportFormat(e.target.value as ExportFormat)}
                  >
                    <option value="spz">.spz — 推荐 · 最小体积 (约 1/10~1/15，支持 Three.js + SH)</option>
                    <option value="ksplat">.ksplat — Three.js / GaussianSplats3D 极速加载</option>
                    <option value="splat">.splat — 通用轻量格式 (固定 32 B/点，无高阶 SH)</option>
                    <option value="ply">.ply — 标准原始二进制 PLY</option>
                  </select>
                </div>

                {exportFormat !== "splat" && (
                  <div className="field">
                    <label>球谐光照阶数 (SH)</label>
                    <select
                      value={exportShMode}
                      onChange={(e) =>
                        setExportShMode(e.target.value as "keep" | "0" | "1" | "2")
                      }
                    >
                      <option value="keep">
                        {exportFormat === "ksplat" ? "保留 (最高 2 阶)" : "保持原模型阶数"}
                      </option>
                      <option value="0">0 阶 (仅基础色，体积最小)</option>
                      <option value="1">1 阶 (基础高光)</option>
                      <option value="2">2 阶 (较丰富高光)</option>
                    </select>
                  </div>
                )}
              </div>

              {exportFormat === "ksplat" && (
                <div className="field">
                  <label>KSplat 压缩等级</label>
                  <select
                    value={exportKsplatLevel}
                    onChange={(e) => setExportKsplatLevel(Number(e.target.value) as 1 | 2)}
                  >
                    <option value={1}>Level 1 (float16 半精度，画质优先)</option>
                    <option value={2}>Level 2 (SH 8-bit 量化，体积更小)</option>
                  </select>
                </div>
              )}

              <div className="two-col" style={{ alignItems: "center" }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={exportFilterLowOpacity}
                    onChange={(e) => setExportFilterLowOpacity(e.target.checked)}
                  />
                  导出时自动剔除极低不透明度雾点
                </label>
                {exportFilterLowOpacity && (
                  <div className="field">
                    <label>最低不透明度阈值 (0 ~ 1)</label>
                    <input
                      type="number"
                      min={0}
                      max={0.5}
                      step={0.01}
                      value={exportMinOpacity}
                      onChange={(e) =>
                        setExportMinOpacity(Math.max(0, Math.min(0.5, Number(e.target.value))))
                      }
                    />
                  </div>
                )}
              </div>

              <div style={{ display: "flex", gap: 10, marginTop: 10 }}>
                <button
                  className="primary-btn"
                  disabled={exporting}
                  onClick={handleExportModel}
                >
                  <Download size={14} />{" "}
                  {exporting
                    ? `正在转换并导出 .${exportFormat}...`
                    : `导出 .${exportFormat} 文件`}
                </button>
                <button
                  className="icon-btn"
                  onClick={() => openPath(project.summary.projectDir)}
                >
                  <CheckCircle2 size={14} /> 打开完整项目归档目录
                </button>
              </div>

              {lastExportResult && (
                <div
                  style={{
                    marginTop: 12,
                    padding: "10px 12px",
                    borderRadius: 6,
                    background: "rgba(16, 185, 129, 0.12)",
                    border: "1px solid rgba(16, 185, 129, 0.35)",
                    fontSize: 12,
                    lineHeight: 1.6,
                  }}
                >
                  <div>
                    <strong>导出成功 ({lastExportResult.format.toUpperCase()})：</strong>
                    {lastExportResult.outputPath}
                  </div>
                  <div>
                    体积变化：<strong>{formatBytes(lastExportResult.sourceSizeBytes)}</strong> →{" "}
                    <strong>{formatBytes(lastExportResult.outputSizeBytes)}</strong>
                    {lastExportResult.sourceSizeBytes > 0 && (
                      <>
                        {" "}
                        （减小{" "}
                        {(
                          (1 - lastExportResult.outputSizeBytes / lastExportResult.sourceSizeBytes) *
                          100
                        ).toFixed(1)}
                        %）
                      </>
                    )}{" "}
                    · 导出点数：{lastExportResult.exportedCount.toLocaleString()} /{" "}
                    {lastExportResult.originalCount.toLocaleString()} · SH {lastExportResult.shDegree} 阶
                  </div>
                </div>
              )}
            </section>
          </div>
        )}
      </div>
      {captureImportOpen && (
        <CaptureImportModal
          key={`${project.summary.projectDir}:${captureInitialPath ?? ""}`}
          projectDir={project.summary.projectDir}
          initialPackagePath={captureInitialPath}
          onClose={() => {
            setCaptureImportOpen(false);
            setCaptureInitialPath(null);
          }}
          onImported={handleCaptureImported}
          onSystemLog={onSystemLog}
        />
      )}
      {lanReceiveOpen && (
        <LanReceiveModal
          key={project.summary.projectDir}
          onClose={() => setLanReceiveOpen(false)}
          onReceived={(pkgPath) => {
            setLanReceiveOpen(false);
            setCaptureInitialPath(pkgPath);
            setCaptureImportOpen(true);
          }}
          onSystemLog={onSystemLog}
        />
      )}
    </div>
  );
};
