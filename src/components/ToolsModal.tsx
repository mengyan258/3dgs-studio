import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { Cpu, Download, FolderOpen, RefreshCw, Save, Square } from "lucide-react";
import {
  AiEnvReport,
  ProcessLogPayload,
  ToolchainInfo,
  ToolsConfig,
  ToolsProgressPayload,
} from "../types";

interface ToolsModalProps {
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

export const ToolsModal: React.FC<ToolsModalProps> = ({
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
  const [dlFfmpeg, setDlFfmpeg] = useState(true);
  const [dlColmap, setDlColmap] = useState(true);
  const [colmapCuda, setColmapCuda] = useState(false);
  const [useMirror, setUseMirror] = useState(true);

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
      setDlColmap(!toolchain.colmapPath);
    }
  }, [toolchain]);

  useEffect(() => {
    invoke<ToolsConfig>("get_tools_config_cmd")
      .then(setCfg)
      .catch(() => {});
  }, []);

  const isDownloading = runningStage === "env-setup";

  const handleStart = async () => {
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
      setCfgSavedMsg("AI 环境配置已保存");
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
      filters: exts ? [{ name: "File", extensions: exts }] : undefined,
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

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card"
        style={{ maxWidth: 760, maxHeight: "90vh", overflowY: "auto" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h3>工具链与 AI 环境设置 (Brush / COLMAP / VGGT / SAM 2)</h3>
          <button className="mini-btn" onClick={onClose}>
            关闭
          </button>
        </div>
        <p className="modal-desc">
          自动扫描安装目录 <code>{toolchain?.toolsDir || "tools/"}</code> 及配置文件{" "}
          <code>tools_config.json</code>。3DGS 训练引擎已内置 <code>brush-js (WebGPU)</code>，无需额外下载独立可执行文件。
        </p>

        {toolchain && (
          <div className="env-check-grid">
            <span className="ok">
              Brush 引擎: 内置 brush-js (WebGPU)
            </span>
            <span className={toolchain.ffmpegPath ? "ok" : "miss"}>
              FFmpeg: {toolchain.ffmpegPath ? "已就绪" : "缺失"}
            </span>
            <span className={toolchain.colmapPath ? "ok" : "miss"}>
              COLMAP: {toolchain.colmapPath ? "已就绪" : "缺失"}
            </span>
          </div>
        )}

        <div className="detected-section">
          <div className="detected-header">
            <span>原生工具链路径与引擎状态</span>
            <button className="mini-btn" onClick={onRefresh}>
              <RefreshCw size={12} /> 重新检测
            </button>
          </div>
          <div className="detected-list" style={{ fontSize: 12, gap: 4 }}>
            <div>
              Brush 训练引擎: {toolchain?.brushVersion || "内置 WASM + WebGPU (brush-js)"}
              {toolchain?.brushSha256 ? (
                <span style={{ color: "#94a3b8", marginLeft: 6 }}>
                  (WASM SHA-256: {toolchain.brushSha256.slice(0, 12)}…{" "}
                  {toolchain.brushPinnedMatch ? "✓ 已校验" : "⚠ 哈希不匹配"})
                </span>
              ) : (
                toolchain && (
                  <span style={{ color: "#f59e0b", marginLeft: 6 }}>
                    (未检测到可校验的运行时 WASM，未校验)
                  </span>
                )
              )}
            </div>
            {toolchain?.brushWasm && (
              <div style={{ color: "#94a3b8", fontSize: 11 }}>
                上游提交: <code>{toolchain.brushWasm.upstreamCommit.slice(0, 12)}</code> · 构建:{" "}
                <code>{toolchain.brushWasm.buildMethod.command}</code>
              </div>
            )}
            <div>
              原生 Rust 训练引擎 (brush-native):{" "}
              {toolchain?.nativeEngineCompiled
                ? `已编译内置 (Brush ${toolchain.nativeBrushCommit?.slice(0, 7) ?? "—"} / CubeCL ${
                    toolchain.nativeCubeclCommit?.slice(0, 7) ?? "—"
                  })`
                : "未启用 (需开启 brush-native feature 编译)"}
            </div>
            <div>FFmpeg: {toolchain?.ffmpegPath || "未找到"}</div>
            <div>COLMAP: {toolchain?.colmapPath || "未找到"}</div>
          </div>
        </div>

        {/* AI Environment Config & Probe */}
        <div className="setup-section" style={{ marginTop: 12 }}>
          <div className="detected-header">
            <span>
              <Cpu size={13} style={{ verticalAlign: "text-bottom", marginRight: 5 }} />
              AI 几何与分割环境 (VGGT / SAM 2 — 独立 Python 虚拟环境)
            </span>
            <button className="mini-btn" disabled={probingAi} onClick={onProbeAi}>
              <RefreshCw size={12} /> {probingAi ? "正在探测..." : "检测 AI 环境"}
            </button>
          </div>

          <div className="field">
            <label>Python 可执行路径（默认自动扫描 tools/ai_python 与 tools/ai_venv）</label>
            <div className="input-with-btn">
              <input
                value={cfg.pythonPath || ""}
                onChange={(e) => setCfg({ ...cfg, pythonPath: e.target.value || null })}
                placeholder={toolchain?.pythonPath || "默认 tools/ai_python/python.exe"}
              />
              <button onClick={() => pickFile("pythonPath", ["exe"])}>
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
                <button onClick={() => pickDir("aiCacheDir")}>
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
            <div className="field">
              <label>VGGT 本地仓库路径（可选，未 pip 安装时填写）</label>
              <div className="input-with-btn">
                <input
                  value={cfg.vggtRepoPath || ""}
                  onChange={(e) => setCfg({ ...cfg, vggtRepoPath: e.target.value || null })}
                  placeholder="可选，本地 vggt 源码根目录"
                />
                <button onClick={() => pickDir("vggtRepoPath")}>
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
          </div>

          <div className="two-col">
            <div className="field">
              <label>VGGT 权重路径 (.pt，商业用途请指定授权权重)</label>
              <div className="input-with-btn">
                <input
                  value={cfg.vggtCheckpointPath || ""}
                  onChange={(e) => setCfg({ ...cfg, vggtCheckpointPath: e.target.value || null })}
                  placeholder="留空则从缓存/HF加载 facebook/VGGT-1B"
                />
                <button onClick={() => pickFile("vggtCheckpointPath", ["pt", "pth", "safetensors"])}>
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
            <div className="field">
              <label>VGGT 权重期望 SHA-256（可选校验）</label>
              <input
                value={cfg.vggtCheckpointSha256 || ""}
                onChange={(e) => setCfg({ ...cfg, vggtCheckpointSha256: e.target.value || null })}
                placeholder="可选 64 位 SHA-256 哈希"
              />
            </div>
          </div>

          <div className="two-col">
            <div className="field">
              <label>SAM 2 权重路径 (.pt，可选)</label>
              <div className="input-with-btn">
                <input
                  value={cfg.sam2CheckpointPath || ""}
                  onChange={(e) => setCfg({ ...cfg, sam2CheckpointPath: e.target.value || null })}
                  placeholder="留空则加载 sam2.1_hiera_small.pt"
                />
                <button onClick={() => pickFile("sam2CheckpointPath", ["pt", "pth"])}>
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
            <div className="field">
              <label>SAM 2 权重期望 SHA-256（可选）</label>
              <input
                value={cfg.sam2CheckpointSha256 || ""}
                onChange={(e) => setCfg({ ...cfg, sam2CheckpointSha256: e.target.value || null })}
                placeholder="可选 64 位 SHA-256 哈希"
              />
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <button className="icon-btn" disabled={savingCfg} onClick={handleSaveAiConfig}>
              <Save size={13} /> {savingCfg ? "保存中..." : "保存配置并重新探测"}
            </button>
            {cfgSavedMsg && <span style={{ fontSize: 12, color: "#4ade80" }}>{cfgSavedMsg}</span>}
          </div>

          {aiEnv && (
            <div
              style={{
                marginTop: 8,
                padding: "8px 10px",
                borderRadius: 6,
                background: "#0b1120",
                border: "1px solid #1e293b",
                fontSize: 12,
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
                <span className={aiEnv.gpu.nvidiaSmiOk ? "tag-ok" : "tag-dim"}>
                  GPU: {aiEnv.gpu.gpuName || "未检测到"}{" "}
                  {aiEnv.gpu.vramTotalMb ? `(${Math.round(aiEnv.gpu.vramTotalMb)} MB)` : ""}
                </span>
                <span className={aiEnv.cudaAvailable ? "tag-ok" : "tag-dim"}>
                  PyTorch: {aiEnv.pytorchVersion || "未安装"}{" "}
                  {aiEnv.cudaAvailable ? `CUDA ${aiEnv.cudaVersion || ""}` : "(CUDA 不可用)"}
                </span>
                <span className={aiEnv.vggtReady ? "tag-ok" : "tag-dim"}>
                  VGGT: {aiEnv.vggtReady ? "就绪" : "未就绪"}
                </span>
                <span className={aiEnv.sam2Ready ? "tag-ok" : "tag-dim"}>
                  SAM 2: {aiEnv.sam2Ready ? "就绪" : "未就绪"}
                </span>
              </div>
              <div style={{ color: "#94a3b8" }}>
                Python ({aiEnv.pythonSource}): {aiEnv.pythonPath || "未配置"} · 建议最大帧数:{" "}
                <strong>{aiEnv.recommendedMaxFrames}</strong> 张
              </div>
              <div style={{ color: "#94a3b8" }}>
                pycolmap: {aiEnv.pycolmapVersion || "未安装"} · LightGlue:{" "}
                {aiEnv.lightglueAvailable ? "已安装" : "未安装 (BA 仍可检查 tracker)"} · VGGT 权重:{" "}
                {aiEnv.vggtCheckpointExists
                  ? `已缓存 (${aiEnv.vggtCheckpointPath})`
                  : "未缓存"}
              </div>
              {aiEnv.vggtLicenseNote && (
                <div style={{ color: "#fbbf24", fontSize: 11 }}>{aiEnv.vggtLicenseNote}</div>
              )}
              {aiEnv.diagnostics.length > 0 && (
                <div style={{ color: "#f87171", fontSize: 11 }}>
                  {aiEnv.diagnostics.map((d, i) => (
                    <div key={i}>• {d}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          <div
            style={{
              marginTop: 8,
              padding: "10px",
              borderRadius: 6,
              background: "#0f172a",
              border: "1px solid #1e293b",
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: "#e2e8f0" }}>
                AI 引擎包安装（支持本地离线包导入 &amp; 在线下载到 tools/）
              </span>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button className="mini-btn" disabled={!!runningStage} onClick={handleImportOfflineArchive}>
                  <FolderOpen size={12} /> 导入离线压缩包 (.zip / .tar.gz)
                </button>
                <button className="mini-btn" disabled={!!runningStage} onClick={handleImportOfflineDir}>
                  <FolderOpen size={12} /> 导入已解压 AI 目录
                </button>
              </div>
            </div>

            <div className="two-col">
              <div className="field" style={{ marginBottom: 0 }}>
                <label>在线 AI 引擎包 URL（可选，支持 Release / CDN / 对象存储直链）</label>
                <input
                  value={cfg.aiPackUrl || ""}
                  disabled={!!runningStage}
                  onChange={(e) => setCfg({ ...cfg, aiPackUrl: e.target.value || null })}
                  placeholder="https://.../3DGS-Studio-AI-Pack.zip"
                />
              </div>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>压缩包期望 SHA-256（可选，下载或离线解压前自动校验）</label>
                <input
                  value={cfg.aiPackSha256 || ""}
                  disabled={!!runningStage}
                  onChange={(e) => setCfg({ ...cfg, aiPackSha256: e.target.value || null })}
                  placeholder="可选 64 位 SHA-256 哈希"
                />
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
              <span style={{ fontSize: 11, color: "#94a3b8" }}>
                离线包支持包含 <code>ai_python/</code>、<code>ai_cache/checkpoints/</code> 或 <code>tools/</code> 的压缩包或文件夹，导入时不会覆盖 Brush / COLMAP / FFmpeg。
              </span>
              <button
                className="icon-btn"
                disabled={!!runningStage || !(cfg.aiPackUrl || "").trim()}
                onClick={handleDownloadOnlineAiPack}
              >
                <Download size={13} /> 在线下载并部署 AI 引擎包
              </button>
            </div>
          </div>
        </div>

        <div className="setup-section" style={{ marginTop: 12 }}>
          <div className="detected-header">
            <span>原生二进制一键下载（保存到安装目录 tools/）</span>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={dlFfmpeg}
              disabled={isDownloading}
              onChange={(e) => setDlFfmpeg(e.target.checked)}
            />
            下载 FFmpeg (用于视频抽帧)
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={dlColmap}
              disabled={isDownloading}
              onChange={(e) => setDlColmap(e.target.checked)}
            />
            下载 COLMAP (用于传统相机位姿估计与稀疏重建)
          </label>
          {dlColmap && (
            <label className="checkbox-row" style={{ paddingLeft: 20 }}>
              <input
                type="checkbox"
                checked={colmapCuda}
                disabled={isDownloading}
                onChange={(e) => setColmapCuda(e.target.checked)}
              />
              下载 COLMAP CUDA 加速版（体积较大，无 N 卡请勿勾选）
            </label>
          )}
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={useMirror}
              disabled={isDownloading}
              onChange={(e) => setUseMirror(e.target.checked)}
            />
            优先使用 GitHub 加速镜像 (ghfast.top)，失败自动回退直连
          </label>

          {isDownloading && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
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
                {toolsProgress && (
                  <span style={{ color: "#38bdf8", fontWeight: 600 }}>
                    {toolsProgress.downloadedMb.toFixed(1)} MB
                    {toolsProgress.totalMb
                      ? ` / ${toolsProgress.totalMb.toFixed(1)} MB (${toolsProgress.percent.toFixed(1)}%)`
                      : ""}
                  </span>
                )}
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

          {isDownloading ? (
            <button className="danger-btn full-width" onClick={onStop}>
              <Square size={14} /> 取消下载
            </button>
          ) : (
            <button
              className="primary-btn full-width"
              disabled={!!runningStage || (!dlFfmpeg && !dlColmap)}
              onClick={handleStart}
            >
              <Download size={14} /> 一键自动下载并配置到 tools/
            </button>
          )}

          {setupLogs.length > 0 && (
            <div
              style={{
                maxHeight: 110,
                overflowY: "auto",
                background: "#090d14",
                border: "1px solid #334155",
                borderRadius: 6,
                padding: "6px 8px",
                fontSize: 11,
                fontFamily: "Consolas, monospace",
                color: "#cbd5e1",
              }}
            >
              {setupLogs.slice(-8).map((l, i) => (
                <div key={i}>{l.line}</div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
