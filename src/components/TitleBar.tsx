import React, { useEffect, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { openPath } from "@tauri-apps/plugin-opener";
import { AppVersion } from "./AppVersion";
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
  AppPaths,
  ProjectDetail,
  ToolchainInfo,
  ToolsProgressPayload,
} from "../types";

interface TitleBarProps {
  activeProject: ProjectDetail | null;
  appPaths: AppPaths | null;
  toolchain: ToolchainInfo | null;
  runningStage: string | null;
  runningEngine: string | null;
  isNativeTraining: boolean;
  toolsProgress: ToolsProgressPayload | null;
  showToolsModal: boolean;
  onBackToHub: () => void;
  onToggleToolsModal: () => void;
  onStop: () => void;
}

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const TitleBar: React.FC<TitleBarProps> = ({
  activeProject,
  appPaths,
  toolchain,
  runningStage,
  runningEngine,
  isNativeTraining,
  toolsProgress,
  showToolsModal,
  onBackToHub,
  onToggleToolsModal,
  onStop,
}) => {
  const [isMaximized, setIsMaximized] = useState(false);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;

    try {
      const appWindow = getCurrentWindow();
      const syncMaximized = () => {
        appWindow
          .isMaximized()
          .then((max) => {
            if (!disposed) setIsMaximized(max);
          })
          .catch(() => {});
      };

      syncMaximized();
      appWindow
        .onResized(() => {
          syncMaximized();
        })
        .then((fn) => {
          if (disposed) {
            fn();
          } else {
            unlisten = fn;
          }
        })
        .catch(() => {});
    } catch {
      // Ignore outside Tauri runtime
    }

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const handleMinimize = () => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().minimize().catch(() => {});
  };

  const handleToggleMaximize = () => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().toggleMaximize().catch(() => {});
  };

  const handleClose = () => {
    if (!isTauriRuntime()) return;
    void getCurrentWindow().close().catch(() => {});
  };

  const allToolsReady = Boolean(toolchain?.valid && toolchain?.canProcessData);

  return (
    <header className="studio-header" data-tauri-drag-region>
      <div className="titlebar-left" data-tauri-drag-region>
        {activeProject && (
          <button
            type="button"
            className="icon-btn titlebar-back-btn"
            onClick={onBackToHub}
            title="返回项目管理首页"
          >
            <ArrowLeft size={14} />
            <span>项目首页</span>
          </button>
        )}

        <div className="brand" data-tauri-drag-region>
          <Cpu size={18} className="brand-icon" />
          <div className="brand-text">
            <h1>3DGS Studio</h1>
            <span className="subtitle">
              {activeProject
                ? `当前项目: ${activeProject.summary.name}`
                : "Brush Native (Rust GPU) 三维重建工作台"}
            </span>
          </div>
        </div>
        <AppVersion busy={Boolean(runningStage) || isNativeTraining} />
      </div>

      <div className="titlebar-drag-spacer" data-tauri-drag-region />

      <div className="header-right" data-tauri-drag-region>
        <button
          type="button"
          className={`env-pill ${allToolsReady ? "ok" : "warn"}`}
          onClick={onToggleToolsModal}
          title="点击查看或自动下载 Brush / FFmpeg / COLMAP 工具链"
        >
          {allToolsReady ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
          <span>
            {runningStage === "env-setup" && toolsProgress
              ? `正在${toolsProgress.phase === "extracting" ? "解压" : "下载"} ${toolsProgress.tool} (${toolsProgress.percent.toFixed(0)}%)`
              : allToolsReady
              ? "工具链就绪 (Rust GPU + FFmpeg + COLMAP)"
              : toolchain?.valid
              ? "原生引擎已内置 (缺少 FFmpeg/COLMAP)"
              : "工具链未就绪 (点击配置)"}
          </span>
        </button>

        {appPaths && (
          <button
            type="button"
            className="icon-btn"
            onClick={() => void openPath(appPaths.installDir)}
            title={appPaths.installDir}
          >
            <FolderOpen size={14} />
            <span>安装目录</span>
          </button>
        )}

        <button
          type="button"
          className={`icon-btn ${showToolsModal ? "active-btn" : ""}`}
          onClick={onToggleToolsModal}
        >
          <Settings size={14} />
          <span>工具链设置</span>
        </button>

        {runningStage && (
          <button type="button" className="danger-btn" onClick={onStop}>
            <Square size={13} />
            <span>
              {runningEngine === "brush-native" || isNativeTraining
                ? "保存并停止训练"
                : "停止任务并释放显存"}
            </span>
          </button>
        )}

        <div className="titlebar-divider" data-tauri-drag-region />

        <div className="window-controls" role="group" aria-label="窗口控制">
          <button
            type="button"
            className="window-ctrl-btn"
            onClick={handleMinimize}
            title="最小化"
            aria-label="最小化"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path d="M1 5h8" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
            </svg>
          </button>

          <button
            type="button"
            className="window-ctrl-btn"
            onClick={handleToggleMaximize}
            title={isMaximized ? "向下还原" : "最大化"}
            aria-label={isMaximized ? "向下还原" : "最大化"}
          >
            {isMaximized ? (
              <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                <path
                  d="M3 2.5V1.5h5.5V7H7.5M1.5 3.5h5.5V9H1.5z"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.1"
                  strokeLinejoin="round"
                />
              </svg>
            ) : (
              <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
                <rect
                  x="1.5"
                  y="1.5"
                  width="7"
                  height="7"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.1"
                  rx="0.5"
                />
              </svg>
            )}
          </button>

          <button
            type="button"
            className="window-ctrl-btn close"
            onClick={handleClose}
            title="关闭"
            aria-label="关闭"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
              <path
                d="M1.75 1.75l6.5 6.5M8.25 1.75l-6.5 6.5"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinecap="round"
              />
            </svg>
          </button>
        </div>
      </div>
    </header>
  );
};
