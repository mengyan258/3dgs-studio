import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { openPath } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  Film,
  FolderOpen,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import {
  AiEnvReport,
  AppPaths,
  ProcessLogPayload,
  ToolchainInfo,
  ToolsConfig,
  ToolsProgressPayload,
} from "../types";

interface ToolsModalProps {
  appPaths: AppPaths | null;
  toolchain: ToolchainInfo | null;
  aiEnv: AiEnvReport | null;
  probingAi: boolean;
  runningStage: string | null;
  toolsProgress: ToolsProgressPayload | null;
  statusText: string;
  setupLogs: ProcessLogPayload[];
  onRefresh: () => void;
  onProbeAi: () => void;
  onStop: () => void;
  onClose: () => void;
  onLog: (msg: string) => void;
}

type ToolsTab = "core" | "ai" | "advanced";

export const ToolsModal: React.FC<ToolsModalProps> = ({
  appPaths,
  toolchain,
  aiEnv,
  probingAi,
  runningStage,
  toolsProgress,
  statusText,
  setupLogs,
  onRefresh,
  onProbeAi,
  onStop,
  onClose,
  onLog,
}) => {
  const [activeTab, setActiveTab] = useState<ToolsTab>("core");
  const [dlFfmpeg, setDlFfmpeg] = useState(true);
  const [dlColmap, setDlColmap] = useState(true);
  const [colmapCudaPreference, setColmapCudaPreference] = useState<boolean | null>(null);
  const [useMirror, setUseMirror] = useState(true);
  const [showLogs, setShowLogs] = useState(false);
  const [coreVersions, setCoreVersions] = useState<Partial<Record<"ffmpeg" | "colmap", string | null>>>({});

  const [cfg, setCfg] = useState<ToolsConfig>({
    pythonPath: null,
    vggtRepoPath: null,
    vggtCheckpointPath: null,
    vggtCheckpointSha256: null,
    sam2CheckpointPath: null,
    sam2CheckpointSha256: null,
    aiCacheDir: null,
    aiPackUrl: null,
    aiPackSha256: null,
  });
  const [savingCfg, setSavingCfg] = useState(false);
  const [cfgSavedMsg, setCfgSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    if (toolchain) {
      setDlFfmpeg(!toolchain.ffmpegPath);
      setDlColmap(!toolchain.colmapPath || !!toolchain.colmapGpu?.recommendedDownload);
    }
  }, [toolchain]);

  useEffect(() => {
    let active = true;
    setCoreVersions({});
    for (const [toolName, path] of [
      ["ffmpeg", toolchain?.ffmpegPath],
      ["colmap", toolchain?.colmapPath],
    ] as const) {
      if (!path) continue;
      invoke<string | null>("get_core_tool_version", { toolName })
        .catch(() => null)
        .then((version) => {
          if (active) setCoreVersions((prev) => ({ ...prev, [toolName]: version }));
        });
    }
    return () => { active = false; };
  }, [toolchain]);

  useEffect(() => {
    invoke<ToolsConfig>("get_tools_config_cmd")
      .then(setCfg)
      .catch(() => {});
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const isDownloading = runningStage === "env-setup";
  const isWindows = toolchain?.platform === "windows-x86_64";
  const isLinux = toolchain?.platform === "linux-x86_64";
  const colmapCuda = (isWindows || isLinux) && (colmapCudaPreference ?? isWindows);
  const coreReady = Boolean(toolchain?.valid && toolchain?.canProcessData);
  const aiReadyCount = (aiEnv?.vggtReady ? 1 : 0) + (aiEnv?.sam2Ready ? 1 : 0);
  const toolsDirToOpen = toolchain?.writableToolsDir || toolchain?.toolsDir || "";

  const handleOpenDir = async (dirPath: string, label: string) => {
    try {
      await openPath(dirPath);
    } catch (err) {
      setShowLogs(true);
      onLog(`[OpenDir Error] 打开 ${label} 失败 (${dirPath}): ${String(err)}`);
    }
  };

  const handleRefreshAll = () => {
    onRefresh();
    onProbeAi();
  };

  const handleStart = async () => {
    setShowLogs(true);
    try {
      await invoke("start_tools_setup", {
        req: {
          downloadBrush: false,
          downloadFfmpeg: dlFfmpeg,
          downloadColmap: dlColmap,
          colmapCuda,
          useMirror,
        },
      });
    } catch (err) {
      onLog(`[ToolsSetup Error] ${String(err)}`);
    }
  };

  const handleSaveAiConfig = async () => {
    setSavingCfg(true);
    setCfgSavedMsg(null);
    try {
      const saved = await invoke<ToolsConfig>("save_tools_config_cmd", { cfg });
      setCfg(saved);
      setCfgSavedMsg("配置已保存并触发重新检测");
      onRefresh();
      onProbeAi();
    } catch (err) {
      onLog(`[ToolsConfig Error] ${String(err)}`);
    } finally {
      setSavingCfg(false);
    }
  };

  const handleImportOfflineArchive = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "AI Pack Archive", extensions: ["zip", "gz", "tgz", "tar"] }],
    });
    if (typeof sel !== "string" || !sel) return;
    setShowLogs(true);
    try {
      await invoke("start_install_ai_pack", {
        req: {
          mode: "offline_archive",
          source: sel,
          expectedSha256: cfg.aiPackSha256?.trim() || null,
          useMirror,
        },
      });
    } catch (err) {
      onLog(`[AI-Pack Error] ${String(err)}`);
    }
  };

  const handleImportOfflineDir = async () => {
    const sel = await open({ directory: true, multiple: false });
    if (typeof sel !== "string" || !sel) return;
    setShowLogs(true);
    try {
      await invoke("start_install_ai_pack", {
        req: {
          mode: "offline_dir",
          source: sel,
          expectedSha256: null,
          useMirror,
        },
      });
    } catch (err) {
      onLog(`[AI-Pack Error] ${String(err)}`);
    }
  };

  const handleDownloadOnlineAiPack = async () => {
    const url = cfg.aiPackUrl?.trim();
    if (!url) {
      onLog("[AI-Pack Error] 请先填写 AI 引擎在线压缩包 URL，或直接点击导入本地离线包");
      return;
    }
    setShowLogs(true);
    try {
      await invoke<ToolsConfig>("save_tools_config_cmd", { cfg }).catch(() => {});
      await invoke("start_install_ai_pack", {
        req: {
          mode: "online_url",
          source: url,
          expectedSha256: cfg.aiPackSha256?.trim() || null,
          useMirror,
        },
      });
    } catch (err) {
      onLog(`[AI-Pack Error] ${String(err)}`);
    }
  };

  const pickFile = async (field: keyof ToolsConfig, exts?: string[]) => {
    const sel = await open({
      multiple: false,
      filters: exts && exts.length > 0 ? [{ name: "File", extensions: exts }] : undefined,
    });
    if (typeof sel === "string") {
      setCfg((prev) => ({ ...prev, [field]: sel }));
    }
  };

  const pickDir = async (field: keyof ToolsConfig) => {
    const sel = await open({ directory: true, multiple: false });
    if (typeof sel === "string") {
      setCfg((prev) => ({ ...prev, [field]: sel }));
    }
  };

  const pythonPickerExts = toolchain?.platform === "windows" ? ["exe"] : undefined;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card tools-modal-card" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="tools-modal-header">
          <div>
            <h3>环境与工具链管理</h3>
            <p className="tools-modal-subtitle">
              查看各项组件的功能用途与就绪状态，缺失的基础工具可在此一键安装。
            </p>
          </div>
          <div className="tools-header-actions">
            {toolsDirToOpen && (
              <button
                type="button"
                className="mini-btn"
                onClick={() => void handleOpenDir(toolsDirToOpen, "tools 目录")}
                title={toolsDirToOpen}
              >
                <FolderOpen size={12} /> 打开 tools 目录
              </button>
            )}
            {appPaths?.logsDir && (
              <button
                type="button"
                className="mini-btn"
                onClick={() => void handleOpenDir(appPaths.logsDir, "logs 目录")}
                title={appPaths.logsDir}
              >
                <FolderOpen size={12} /> 打开 logs 目录
              </button>
            )}
            <button
              type="button"
              className="mini-btn"
              disabled={probingAi}
              onClick={handleRefreshAll}
            >
              <RefreshCw size={12} className={probingAi ? "spin-icon" : undefined} /> 重新检测
            </button>
            <button
              type="button"
              className="tools-close-btn"
              onClick={onClose}
              aria-label="关闭"
              title="关闭"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Summary Banner */}
        <div className={`tools-summary-banner ${coreReady ? "ok" : "warn"}`}>
          <div className="tools-summary-main">
            {coreReady ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
            <div>
              <div className="tools-summary-title">
                {coreReady
                  ? "基础重建工具链已就绪"
                  : "基础重建工具未完整安装（可点击下方一键下载）"}
              </div>
              <div className="tools-summary-desc">
                {coreReady
                  ? "已支持视频抽帧、COLMAP 位姿计算与原生 GPU 3DGS 训练；AI 扩展按需启用即可。"
                  : "导入视频需要 FFmpeg，传统相机位姿重建需要 COLMAP；Brush 训练引擎已内置。"}
              </div>
            </div>
          </div>
          <span className={`tools-pill-badge ${aiReadyCount === 2 ? "ok" : "dim"}`}>
            AI 扩展 {aiReadyCount}/2 就绪
          </span>
        </div>

        {/* Tabs */}
        <div className="tools-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "core"}
            className={`tools-tab-btn ${activeTab === "core" ? "active" : ""}`}
            onClick={() => setActiveTab("core")}
          >
            <Box size={14} />
            <span>基础工具</span>
            <span className={`tools-tab-dot ${coreReady ? "ok" : "warn"}`}>
              {coreReady ? "就绪" : "待配置"}
            </span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "ai"}
            className={`tools-tab-btn ${activeTab === "ai" ? "active" : ""}`}
            onClick={() => setActiveTab("ai")}
          >
            <Sparkles size={14} />
            <span>AI 扩展 (VGGT / SAM 2)</span>
            <span className={`tools-tab-dot ${aiReadyCount > 0 ? "ok" : "dim"}`}>
              {aiReadyCount > 0 ? `${aiReadyCount}/2` : "可选"}
            </span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "advanced"}
            className={`tools-tab-btn ${activeTab === "advanced" ? "active" : ""}`}
            onClick={() => setActiveTab("advanced")}
          >
            <SlidersHorizontal size={14} />
            <span>高级路径与校验</span>
          </button>
        </div>

        {/* Tab Body */}
        <div className="tools-modal-body">
          {activeTab === "core" && (
            <div className="tools-tab-panel">
              <div className="tool-item-list">
                {/* Brush Native */}
                <div className="tool-item-card">
                  <div className="tool-item-icon accent">
                    <Cpu size={18} />
                  </div>
                  <div className="tool-item-content">
                    <div className="tool-item-top">
                      <span className="tool-item-name">Brush Native · 3DGS 训练引擎</span>
                      <span
                        className={`tools-pill-badge ${
                          toolchain?.nativeEngineCompiled ? "ok" : "warn"
                        }`}
                      >
                        {toolchain?.nativeEngineCompiled ? "已内置" : "未启用"}
                      </span>
                    </div>
                    <p className="tool-item-desc">
                      核心生产引擎，负责把照片和相机位姿直接训练成 3D 高斯模型（.ply），已随软件内置，无需手动下载。
                    </p>
                    {toolchain?.nativeEngineCompiled && (
                      <div className="tool-item-meta">
                        Brush {toolchain.nativeBrushVersion} · 上游 {toolchain.nativeBrushCommit?.slice(0, 7) ?? "—"} · CubeCL{" "}
                        {toolchain.nativeCubeclCommit?.slice(0, 7) ?? "—"}
                      </div>
                    )}
                  </div>
                  <div className="tool-item-action dim-note">无需安装</div>
                </div>

                {/* FFmpeg */}
                <div className="tool-item-card">
                  <div className="tool-item-icon">
                    <Film size={18} />
                  </div>
                  <div className="tool-item-content">
                    <div className="tool-item-top">
                      <span className="tool-item-name">FFmpeg · 视频抽帧工具</span>
                      <span
                        className={`tools-pill-badge ${toolchain?.ffmpegPath ? "ok" : "warn"}`}
                      >
                        {toolchain?.ffmpegPath ? "已就绪" : "缺失 · 导入视频必需"}
                      </span>
                    </div>
                    <p className="tool-item-desc">
                      当你导入 MP4 / MOV 等视频文件时，自动按帧率提取为清晰训练照片。若只导入现成图片可暂不安装。
                    </p>
                    {toolchain?.ffmpegPath && (
                      <>
                        <div className="tool-item-meta" title={coreVersions.ffmpeg ?? undefined}>
                          版本：{coreVersions.ffmpeg === undefined ? "检测中…" : coreVersions.ffmpeg ?? "无法读取"}
                        </div>
                        <div className="tool-item-meta" title={toolchain.ffmpegPath}>
                          路径：{toolchain.ffmpegPath}
                        </div>
                      </>
                    )}
                  </div>
                  <label className="tool-item-toggle">
                    <input
                      type="checkbox"
                      checked={dlFfmpeg}
                      disabled={isDownloading}
                      onChange={(e) => setDlFfmpeg(e.target.checked)}
                    />
                    <span>{toolchain?.ffmpegPath ? "重装" : "下载"}</span>
                  </label>
                </div>

                {/* COLMAP */}
                <div className="tool-item-card">
                  <div className="tool-item-icon">
                    <Box size={18} />
                  </div>
                  <div className="tool-item-content">
                    <div className="tool-item-top">
                      <span className="tool-item-name">COLMAP · 相机位姿与稀疏重建</span>
                      <span
                        className={`tools-pill-badge ${toolchain?.colmapPath ? "ok" : "warn"}`}
                      >
                        {toolchain?.colmapPath
                          ? toolchain.colmapGpu
                            ? toolchain.colmapGpu.allowed ? "GPU 驱动符合要求" : "GPU 不可用"
                            : "已找到"
                          : "缺失 · 传统建图必需"}
                      </span>
                    </div>
                    <p className="tool-item-desc">
                      通过多视角几何匹配计算每张照片的相机位置与 3D 稀疏点云，是传统 3DGS 训练的标准前置工具。
                    </p>
                    {toolchain?.colmapPath && (
                      <>
                        <div className="tool-item-meta" title={coreVersions.colmap ?? undefined}>
                          版本：{coreVersions.colmap === undefined ? "检测中…" : coreVersions.colmap ?? "无法读取"}
                        </div>
                        <div className="tool-item-meta" title={toolchain.colmapPath}>
                          路径：{toolchain.colmapPath}
                        </div>
                        {toolchain.colmapGpu && (
                          <div className="tool-item-meta">{toolchain.colmapGpu.message}</div>
                        )}
                      </>
                    )}
                    {toolchain?.colmapGpu?.recommendedDownload && (
                      <div className="tool-item-meta">
                        建议下载 COLMAP {toolchain.colmapGpu.recommendedDownload.version}{" "}
                        {toolchain.colmapGpu.recommendedDownload.cudaVersion
                          ? `CUDA ${toolchain.colmapGpu.recommendedDownload.cudaVersion} 版`
                          : "CPU 版"}
                      </div>
                    )}
                    {dlColmap && (isWindows || isLinux) && (
                      <label className="tool-sub-option">
                        <input
                          type="checkbox"
                          checked={colmapCuda}
                          disabled={isDownloading}
                          onChange={(e) => setColmapCudaPreference(e.target.checked)}
                        />
                        <span>{isWindows ? "根据 NVIDIA 驱动自动选择 CUDA 版或 CPU 版" : "优先安装 CUDA 版"}</span>
                      </label>
                    )}
                  </div>
                  <label className="tool-item-toggle">
                    <input
                      type="checkbox"
                      checked={dlColmap}
                      disabled={isDownloading}
                      onChange={(e) => setDlColmap(e.target.checked)}
                    />
                    <span>{toolchain?.colmapPath ? "重装" : "下载"}</span>
                  </label>
                </div>
              </div>

              <div className="tools-action-bar">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={useMirror}
                    disabled={isDownloading}
                    onChange={(e) => setUseMirror(e.target.checked)}
                  />
                  <span>优先使用 GitHub 加速镜像 (ghfast.top)，失败自动直连</span>
                </label>

                <button
                  type="button"
                  className="primary-btn"
                  disabled={!!runningStage || (!dlFfmpeg && !dlColmap)}
                  onClick={handleStart}
                >
                  <Download size={14} />
                  <span>
                    {dlFfmpeg || dlColmap
                      ? "一键下载并配置选中工具"
                      : "请在上方勾选需要下载的工具"}
                  </span>
                </button>
              </div>
            </div>
          )}

          {activeTab === "ai" && (
            <div className="tools-tab-panel">
              <div className="tools-info-callout">
                <strong>说明：</strong>
                只用传统的「COLMAP + Brush」流程时无需配置此页。部署 AI 扩展包后，可使用
                VGGT 快速三维重建和 SAM 2 一键智能抠图。
              </div>

              <div className="ai-env-cards">
                <div className="ai-env-card">
                  <div className="ai-env-card-head">
                    <span className="ai-env-card-title">显卡与算力 (GPU / CUDA)</span>
                    <span
                      className={`tools-pill-badge ${
                        aiEnv?.gpu.nvidiaSmiOk && aiEnv?.cudaAvailable ? "ok" : "dim"
                      }`}
                    >
                      {aiEnv?.cudaAvailable
                        ? `CUDA ${aiEnv.cudaVersion || "可用"}`
                        : aiEnv?.gpu.nvidiaSmiOk
                        ? "已检出显卡"
                        : "未检出 N 卡"}
                    </span>
                  </div>
                  <p className="ai-env-card-desc">提供 AI 几何推理与分割加速所需的 GPU 显存环境。</p>
                  <div className="ai-env-card-meta">
                    {aiEnv?.gpu.gpuName || "未检测到 NVIDIA GPU"}
                    {aiEnv?.gpu.vramTotalMb
                      ? ` · ${Math.round(aiEnv.gpu.vramTotalMb)} MB 显存`
                      : ""}
                    {aiEnv ? ` · 建议最多 ${aiEnv.recommendedMaxFrames} 帧` : ""}
                  </div>
                </div>

                <div className="ai-env-card">
                  <div className="ai-env-card-head">
                    <span className="ai-env-card-title">独立 Python 运行时</span>
                    <span className={`tools-pill-badge ${aiEnv?.pythonPath ? "ok" : "dim"}`}>
                      {aiEnv?.pythonPath ? "已配置" : "未安装"}
                    </span>
                  </div>
                  <p className="ai-env-card-desc">
                    工具区内置隔离的 Python 与 PyTorch，不依赖也不污染系统全局环境。
                  </p>
                  <div className="ai-env-card-meta" title={aiEnv?.pythonPath || undefined}>
                    {aiEnv?.pythonVersion ? `Python ${aiEnv.pythonVersion} · ` : ""}
                    PyTorch: {aiEnv?.pytorchVersion || "未安装"} · 来源:{" "}
                    {aiEnv?.pythonSource || "未配置"}
                  </div>
                </div>

                <div className="ai-env-card">
                  <div className="ai-env-card-head">
                    <span className="ai-env-card-title">VGGT · AI 几何重建</span>
                    <span className={`tools-pill-badge ${aiEnv?.vggtReady ? "ok" : "dim"}`}>
                      {aiEnv?.vggtReady ? "就绪" : "未就绪"}
                    </span>
                  </div>
                  <p className="ai-env-card-desc">
                    利用前馈大模型快速估计相机位姿与点云，适合弱纹理或快速预览场景。
                  </p>
                  {aiEnv?.vggtAvailable && (
                    <div className="ai-env-card-meta">包版本：{aiEnv.vggtVersion ?? "无法读取"}</div>
                  )}
                  <div className="ai-env-card-meta">
                    权重：{aiEnv?.vggtCheckpointExists ? "已缓存" : "未缓存"} · pycolmap:{" "}
                    {aiEnv?.pycolmapVersion || "未装"} · LightGlue:{" "}
                    {aiEnv?.lightglueAvailable ? "已装" : "未装"}
                  </div>
                </div>

                <div className="ai-env-card">
                  <div className="ai-env-card-head">
                    <span className="ai-env-card-title">SAM 2 · 智能前景分割</span>
                    <span className={`tools-pill-badge ${aiEnv?.sam2Ready ? "ok" : "dim"}`}>
                      {aiEnv?.sam2Ready ? "就绪" : "未就绪"}
                    </span>
                  </div>
                  <p className="ai-env-card-desc">
                    在「掩码工作台」点选目标主体后自动识别并追踪全部帧掩码，剔除背景干扰。
                  </p>
                  {aiEnv?.sam2Available && (
                    <div className="ai-env-card-meta">包版本：{aiEnv.sam2Version ?? "无法读取"}</div>
                  )}
                  <div className="ai-env-card-meta">
                    权重：{aiEnv?.sam2CheckpointExists ? "已缓存" : "未缓存"} · 模块:{" "}
                    {aiEnv?.sam2Available ? "已安装" : "未安装"}
                  </div>
                </div>
              </div>

              {aiEnv && (aiEnv.diagnostics.length > 0 || aiEnv.vggtLicenseNote) && (
                <div className="tools-diag-box">
                  {aiEnv.vggtLicenseNote && (
                    <div className="tools-diag-warn">提示：{aiEnv.vggtLicenseNote}</div>
                  )}
                  {aiEnv.diagnostics.map((d, i) => (
                    <div key={i} className="tools-diag-err">
                      • {d}
                    </div>
                  ))}
                </div>
              )}

              <div className="tools-aipack-box">
                <div className="tools-aipack-head">
                  <div>
                    <div className="tools-aipack-title">安装或导入 AI 扩展包</div>
                    <div className="tools-aipack-desc">
                      支持一键导入包含 <code>ai_python/</code> 与模型权重的离线包（不会覆盖 FFmpeg / COLMAP）。
                    </div>
                  </div>
                  <div className="tools-aipack-btns">
                    <button
                      type="button"
                      className="icon-btn"
                      disabled={!!runningStage}
                      onClick={handleImportOfflineArchive}
                    >
                      <FolderOpen size={13} /> 导入离线压缩包
                    </button>
                    <button
                      type="button"
                      className="icon-btn"
                      disabled={!!runningStage}
                      onClick={handleImportOfflineDir}
                    >
                      <FolderOpen size={13} /> 导入已解压目录
                    </button>
                  </div>
                </div>

                <div className="tools-aipack-url-row">
                  <input
                    value={cfg.aiPackUrl || ""}
                    disabled={!!runningStage}
                    onChange={(e) => setCfg({ ...cfg, aiPackUrl: e.target.value || null })}
                    placeholder="在线 AI-Pack 直链 URL（可选，如 https://.../3DGS-Studio-AI-Pack.zip）"
                  />
                  <button
                    type="button"
                    className="primary-btn"
                    disabled={!!runningStage || !(cfg.aiPackUrl || "").trim()}
                    onClick={handleDownloadOnlineAiPack}
                  >
                    <Download size={13} /> 在线部署
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === "advanced" && (
            <div className="tools-tab-panel">
              <div className="tools-info-callout">
                <strong>高级设置：</strong>
                软件默认会自动扫描安装目录下的 <code>tools/</code>。仅当你需要使用外部自定义
                Python、本地源码、商业授权权重或 SHA-256 校验时才需修改此页。
              </div>

              <div className="tools-adv-group">
                <div className="tools-adv-group-title">运行时与目录</div>
                <div className="field">
                  <label>自定义 Python 可执行文件路径</label>
                  <div className="input-with-btn">
                    <input
                      value={cfg.pythonPath || ""}
                      onChange={(e) => setCfg({ ...cfg, pythonPath: e.target.value || null })}
                      placeholder={toolchain?.pythonPath || "留空则自动扫描 tools/ai_python"}
                    />
                    <button type="button" onClick={() => pickFile("pythonPath", pythonPickerExts)}>
                      <FolderOpen size={13} />
                    </button>
                  </div>
                </div>

                <div className="two-col">
                  <div className="field">
                    <label>AI 缓存目录 (HF_HOME / TORCH_HOME)</label>
                    <div className="input-with-btn">
                      <input
                        value={cfg.aiCacheDir || ""}
                        onChange={(e) => setCfg({ ...cfg, aiCacheDir: e.target.value || null })}
                        placeholder={toolchain?.aiCacheDir || "默认 tools/ai_cache"}
                      />
                      <button type="button" onClick={() => pickDir("aiCacheDir")}>
                        <FolderOpen size={13} />
                      </button>
                    </div>
                  </div>
                  <div className="field">
                    <label>VGGT 本地仓库路径（未 pip 安装时选填）</label>
                    <div className="input-with-btn">
                      <input
                        value={cfg.vggtRepoPath || ""}
                        onChange={(e) => setCfg({ ...cfg, vggtRepoPath: e.target.value || null })}
                        placeholder="本地 vggt 源码根目录"
                      />
                      <button type="button" onClick={() => pickDir("vggtRepoPath")}>
                        <FolderOpen size={13} />
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              <div className="tools-adv-group">
                <div className="tools-adv-group-title">模型权重与 SHA-256 校验（选填）</div>
                <div className="two-col">
                  <div className="field">
                    <label>VGGT 权重路径 (.pt)</label>
                    <div className="input-with-btn">
                      <input
                        value={cfg.vggtCheckpointPath || ""}
                        onChange={(e) =>
                          setCfg({ ...cfg, vggtCheckpointPath: e.target.value || null })
                        }
                        placeholder="留空则从缓存/HF 加载"
                      />
                      <button
                        type="button"
                        onClick={() => pickFile("vggtCheckpointPath", ["pt", "pth", "safetensors"])}
                      >
                        <FolderOpen size={13} />
                      </button>
                    </div>
                  </div>
                  <div className="field">
                    <label>VGGT 权重期望 SHA-256</label>
                    <input
                      value={cfg.vggtCheckpointSha256 || ""}
                      onChange={(e) =>
                        setCfg({ ...cfg, vggtCheckpointSha256: e.target.value || null })
                      }
                      placeholder="64 位 SHA-256 哈希"
                    />
                  </div>
                </div>

                <div className="two-col">
                  <div className="field">
                    <label>SAM 2 权重路径 (.pt)</label>
                    <div className="input-with-btn">
                      <input
                        value={cfg.sam2CheckpointPath || ""}
                        onChange={(e) =>
                          setCfg({ ...cfg, sam2CheckpointPath: e.target.value || null })
                        }
                        placeholder="留空则加载 sam2.1_hiera_small.pt"
                      />
                      <button
                        type="button"
                        onClick={() => pickFile("sam2CheckpointPath", ["pt", "pth"])}
                      >
                        <FolderOpen size={13} />
                      </button>
                    </div>
                  </div>
                  <div className="field">
                    <label>SAM 2 权重期望 SHA-256</label>
                    <input
                      value={cfg.sam2CheckpointSha256 || ""}
                      onChange={(e) =>
                        setCfg({ ...cfg, sam2CheckpointSha256: e.target.value || null })
                      }
                      placeholder="64 位 SHA-256 哈希"
                    />
                  </div>
                </div>

                <div className="field" style={{ marginBottom: 0 }}>
                  <label>AI 引擎包默认期望 SHA-256（导入/下载前自动校验）</label>
                  <input
                    value={cfg.aiPackSha256 || ""}
                    onChange={(e) => setCfg({ ...cfg, aiPackSha256: e.target.value || null })}
                    placeholder="可选 64 位 SHA-256 哈希"
                  />
                </div>
              </div>

              <div className="tools-action-bar">
                <div>
                  {cfgSavedMsg && <span style={{ fontSize: 12, color: "#4ade80" }}>{cfgSavedMsg}</span>}
                </div>
                <button
                  type="button"
                  className="primary-btn"
                  disabled={savingCfg}
                  onClick={handleSaveAiConfig}
                >
                  <Save size={13} /> {savingCfg ? "保存中..." : "保存高级配置并重新检测"}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Shared Active Progress / Logs Footer */}
        {(isDownloading || setupLogs.length > 0) && (
          <div className="tools-progress-footer">
            {isDownloading && (
              <div className="tools-progress-row">
                <div className="tools-progress-top">
                  <span>
                    {toolsProgress
                      ? `${toolsProgress.tool} · ${
                          toolsProgress.phase === "extracting"
                            ? "正在解压..."
                            : toolsProgress.phase === "done"
                            ? "完成"
                            : "正在下载..."
                        }`
                      : statusText}
                  </span>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    {toolsProgress && (
                      <span style={{ color: "#38bdf8", fontWeight: 600 }}>
                        {toolsProgress.downloadedMb.toFixed(1)} MB
                        {toolsProgress.totalMb
                          ? ` / ${toolsProgress.totalMb.toFixed(1)} MB (${toolsProgress.percent.toFixed(1)}%)`
                          : ""}
                      </span>
                    )}
                    <button type="button" className="danger-btn" onClick={onStop}>
                      <Square size={12} /> 取消
                    </button>
                  </div>
                </div>
                <div className="progress-track">
                  {toolsProgress && toolsProgress.percent > 0 ? (
                    <div
                      className="progress-fill"
                      style={{ width: `${toolsProgress.percent}%` }}
                    />
                  ) : (
                    <div className="progress-fill indeterminate" />
                  )}
                </div>
              </div>
            )}

            {setupLogs.length > 0 && (
              <div className="tools-logs-wrap">
                <button
                  type="button"
                  className="tools-logs-toggle"
                  onClick={() => setShowLogs((prev) => !prev)}
                >
                  {showLogs ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  <span>安装与配置日志 ({setupLogs.length})</span>
                </button>
                {showLogs && (
                  <div className="tools-logs-box">
                    {setupLogs.slice(-12).map((l, i) => (
                      <div key={i}>{l.line}</div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
