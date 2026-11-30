import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { Download, RefreshCw, Square } from "lucide-react";
import { ProcessLogPayload, ToolchainInfo, ToolsProgressPayload } from "../types";

interface ToolsModalProps {
  toolchain: ToolchainInfo | null;
  runningStage: string | null;
  toolsProgress: ToolsProgressPayload | null;
  statusText: string;
  setupLogs: ProcessLogPayload[];
  onRefresh: () => void;
  onStop: () => void;
  onClose: () => void;
  onLog: (msg: string) => void;
}

export const ToolsModal: React.FC<ToolsModalProps> = ({
  toolchain,
  runningStage,
  toolsProgress,
  statusText,
  setupLogs,
  onRefresh,
  onStop,
  onClose,
  onLog,
}) => {
  const [dlBrush, setDlBrush] = useState(true);
  const [dlFfmpeg, setDlFfmpeg] = useState(true);
  const [dlColmap, setDlColmap] = useState(true);
  const [colmapCuda, setColmapCuda] = useState(false);
  const [useMirror, setUseMirror] = useState(true);

  useEffect(() => {
    if (toolchain) {
      setDlBrush(!toolchain.brushPath);
      setDlFfmpeg(!toolchain.ffmpegPath);
      setDlColmap(!toolchain.colmapPath);
    }
  }, [toolchain]);

  const isDownloading = runningStage === "env-setup";

  const handleStart = async () => {
    try {
      await invoke("start_tools_setup", {
        req: {
          downloadBrush: dlBrush,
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

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Brush 工具链检测与一键自动下载</h3>
          <button className="mini-btn" onClick={onClose}>
            关闭
          </button>
        </div>
        <p className="modal-desc">
          自动扫描安装目录 <code>{toolchain?.toolsDir || "tools/"}</code> 及系统{" "}
          <code>PATH</code>（调试与打包均统一使用程序 exe 所在目录作为安装目录）。
        </p>

        {toolchain && (
          <div className="env-check-grid">
            <span className={toolchain.brushPath ? "ok" : "miss"}>
              Brush: {toolchain.brushPath ? "已就绪" : "缺失"}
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
            <span>当前已定位的工具路径</span>
            <button className="mini-btn" onClick={onRefresh}>
              <RefreshCw size={12} /> 重新检测
            </button>
          </div>
          <div className="detected-list" style={{ fontSize: 12, gap: 4 }}>
            <div>Brush: {toolchain?.brushPath || "未找到"}</div>
            <div>FFmpeg: {toolchain?.ffmpegPath || "未找到"}</div>
            <div>COLMAP: {toolchain?.colmapPath || "未找到"}</div>
          </div>
        </div>

        <div className="setup-section">
          <div className="detected-header">
            <span>选择需要自动下载的工具（保存到安装目录 tools/）</span>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={dlBrush}
              disabled={isDownloading}
              onChange={(e) => setDlBrush(e.target.checked)}
            />
            下载 Brush 官方 Windows 预编译版 (GitHub Releases)
          </label>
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
            下载 COLMAP (用于相机位姿估计与稀疏重建)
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
              disabled={!!runningStage || (!dlBrush && !dlFfmpeg && !dlColmap)}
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
