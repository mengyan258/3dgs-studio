import React, { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { openPath } from "@tauri-apps/plugin-opener";
import {
  AlertTriangle,
  CheckCircle2,
  FolderOpen,
  FolderPlus,
  Layers,
  RefreshCw,
} from "lucide-react";
import { AppPaths, ProjectDetail, StudioProjectSummary, ToolchainInfo } from "../types";
import { validateColmapPath } from "../utils/pathCheck";

interface ProjectHubProps {
  initiallyCreating?: boolean;
  projects: StudioProjectSummary[];
  appPaths: AppPaths | null;
  toolchain: ToolchainInfo | null;
  onRefreshProjects: () => void;
  onOpenProject: (detail: ProjectDetail) => void;
  onOpenToolsModal: () => void;
  onLog: (msg: string) => void;
}

export const ProjectHub: React.FC<ProjectHubProps> = ({
  initiallyCreating = false,
  projects,
  appPaths,
  toolchain,
  onRefreshProjects,
  onOpenProject,
  onOpenToolsModal,
  onLog,
}) => {
  const [showCreate, setShowCreate] = useState(initiallyCreating);
  const [name, setName] = useState("");
  const [parentDir, setParentDir] = useState("");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const effectiveParent = parentDir.trim() || appPaths?.projectsDir || "";
  const nameWarning = name.trim() ? validateColmapPath(name, false) : null;
  const pathWarning = name.trim()
    ? (nameWarning ? `项目名称${nameWarning}` : null) || (effectiveParent ? validateColmapPath(effectiveParent, true) : null)
    : null;

  const handlePickParentDir = async () => {
    const selected = await open({ directory: true, multiple: false });
    if (typeof selected === "string") setParentDir(selected);
  };

  const handleCreate = async () => {
    if (!name.trim()) {
      setErrorMsg("请输入项目名称（仅限英文/数字/下划线）");
      return;
    }
    setErrorMsg(null);
    setCreating(true);
    try {
      const detail = await invoke<ProjectDetail>("create_project_cmd", {
        req: {
          name: name.trim(),
          parentDir: parentDir.trim() || null,
          projectType: null,
          description: description.trim() || null,
        },
      });
      onRefreshProjects();
      onOpenProject(detail);
    } catch (err) {
      setErrorMsg(String(err));
      onLog(`[ProjectHub] 创建项目失败: ${String(err)}`);
    } finally {
      setCreating(false);
    }
  };

  const handleOpenExistingFolder = async () => {
    const selected = await open({
      directory: true,
      multiple: false,
      defaultPath: appPaths?.projectsDir,
    });
    if (typeof selected === "string") {
      try {
        const detail = await invoke<ProjectDetail>("open_project_cmd", {
          projectDir: selected,
        });
        onRefreshProjects();
        onOpenProject(detail);
      } catch (err) {
        setErrorMsg(String(err));
      }
    }
  };

  const handleEnterProject = async (proj: StudioProjectSummary) => {
    try {
      const detail = await invoke<ProjectDetail>("open_project_cmd", {
        projectDir: proj.projectDir,
      });
      onOpenProject(detail);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  return (
    <div className="hub-container">
      <div className={"hub-grid" + (showCreate ? "" : " hub-list-only")}>
        {/* Left: Create New Project */}
        {showCreate && <section className="hub-card hub-create-card">
          <div className="hub-card-header">
            <FolderPlus size={18} />
            <h2>新建 3DGS 重建项目</h2>
            <button className="mini-btn" onClick={() => setShowCreate(false)} disabled={creating}>关闭</button>
          </div>
          <p className="hub-desc">
            采用独立项目制：原始素材、COLMAP 相机位姿、多轮 Brush 训练与模型版本全部隔离存储，互不覆盖。
          </p>

          <div className="field">
            <label>项目名称（ASCII 英文/数字/下划线，兼容 COLMAP）</label>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如 campus_east_01"
              onKeyDown={(e) => {
                if (e.key === "Enter") handleCreate();
              }}
            />
          </div>

          <div className="field">
            <label>保存位置</label>
            <div className="input-with-btn">
              <div className="path-picker-display" title={effectiveParent || "projects"}>
                {effectiveParent || "安装目录下 projects/"}
              </div>
              <button onClick={handlePickParentDir} title="选择保存文件夹">
                <FolderOpen size={14} /> 选择文件夹
              </button>
              {parentDir && (
                <button
                  className="mini-btn"
                  onClick={() => setParentDir("")}
                  title="恢复默认位置"
                >
                  默认
                </button>
              )}
            </div>
          </div>

          <div className="field">
            <label>项目描述（选填）</label>
            <input
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="例如：厂房东侧无人机绕飞 + 地面补拍"
            />
          </div>

          {(pathWarning || errorMsg) && (
            <div className="warning-box">
              <AlertTriangle size={14} />
              <div>{pathWarning || errorMsg}</div>
            </div>
          )}

          <button
            className="primary-btn full-width"
            disabled={creating || !!pathWarning}
            onClick={handleCreate}
          >
            <FolderPlus size={15} /> {creating ? "正在创建..." : "创建并进入项目工作台"}
          </button>

          <div className="hub-toolchain-box" onClick={onOpenToolsModal}>
            {toolchain?.valid && toolchain?.canProcessData ? (
              <CheckCircle2 size={15} className="ok-icon" />
            ) : (
              <AlertTriangle size={15} className="warn-icon" />
            )}
            <div style={{ flex: 1 }}>
              <div style={{ fontSize: 12, fontWeight: 600 }}>
                {toolchain?.valid && toolchain?.canProcessData
                  ? "Brush Native (Rust GPU) + FFmpeg + COLMAP 工具链已就绪"
                  : "工具链未完整配置（点击一键自动下载）"}
              </div>
              <div style={{ fontSize: 11, color: "#94a3b8" }}>
                基础流程无需 Python；若启用 VGGT / SAM 2 可在设置中探测独立 AI 环境
              </div>
            </div>
          </div>
        </section>}

        {/* Right: Existing / Recent Projects */}
        <section className="hub-card hub-list-card">
          <div className="hub-list-header">
            <div className="hub-card-header">
              <Layers size={18} />
              <h2>训练项目</h2>
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              {!showCreate && <button className="primary-btn" onClick={() => { setErrorMsg(null); setShowCreate(true); }}>
                <FolderPlus size={14} /> 新建训练项目
              </button>}
              <button className="icon-btn" onClick={handleOpenExistingFolder}>
                <FolderOpen size={14} /> 打开已有项目目录
              </button>
              <button className="icon-btn" onClick={onRefreshProjects}>
                <RefreshCw size={14} /> 刷新
              </button>
            </div>
          </div>
          {!showCreate && errorMsg && <p className="workbench-error" role="alert">{errorMsg}</p>}

          {projects.length === 0 ? (
            <div className="hub-empty">
              <p>当前还没有任何项目</p>
              <span>新建训练项目或打开已有项目目录。</span>
            </div>
          ) : (
            <div className="project-grid">
              {projects.map((p) => (
                <div key={p.projectDir} className="project-tile">
                  <div className="project-tile-top">
                    <div>
                      <div className="project-tile-name">{p.name}</div>
                    </div>
                    <button
                      className="mini-btn"
                      onClick={() => openPath(p.projectDir)}
                      title={p.projectDir}
                    >
                      打开目录
                    </button>
                  </div>

                  {p.description && (
                    <div className="project-tile-desc">{p.description}</div>
                  )}

                  <div className="project-tile-stats">
                    <span>批次: {p.batchCount}</span>
                    <span>保留图片: {p.keepImageCount}</span>
                    <span className={p.hasGeometry || p.hasColmap ? "tag-ok" : "tag-dim"}>
                      {p.hasGeometry || p.hasColmap ? "已建图" : "未建图"}
                    </span>
                    <span className={p.modelCount > 0 ? "tag-ok" : "tag-dim"}>
                      模型版本: {p.modelCount}
                    </span>
                  </div>

                  <div className="project-tile-footer">
                    <span className="project-tile-time">更新: {p.updatedAt}</span>
                    <button
                      className="primary-btn"
                      onClick={() => handleEnterProject(p)}
                    >
                      进入工作台
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
