import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Camera,
  CheckCircle2,
  FolderOpen,
  GitBranch,
  Plus,
  RefreshCw,
  Settings,
  Share2,
  ShieldCheck,
  Smartphone,
  Trash2,
  Wifi,
} from "lucide-react";
import { createCaptureBridge } from "./platform/captureBridge";
import {
  CaptureProjectItem,
  CaptureSessionItem,
  DeviceCapabilities,
  ExportResult,
} from "./types";

type Screen = "home" | "project" | "camera" | "export" | "settings" | "lan";

const STORAGE_KEY = "3dgs_capture_local_projects_v1";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
}

function makeId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID().replace(/-/g, "").slice(0, 12)}`;
  }
  return `${prefix}_${Date.now().toString(36)}`;
}

function loadProjects(): CaptureProjectItem[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as CaptureProjectItem[]) : [];
  } catch {
    return [];
  }
}

function Thumbnail({ load, sessionId, frameId }: {
  load: (sessionId: string, frameId: string) => Promise<ArrayBuffer>;
  sessionId: string;
  frameId: string;
}) {
  const ref = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const img = ref.current;
    if (!img) return;
    let url: string | undefined;
    let disposed = false;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting) return;
      observer.disconnect();
      void load(sessionId, frameId).then((bytes) => {
        if (disposed) return;
        url = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
        img.src = url;
      }).catch(() => { img.alt = "预览不可用"; });
    });
    observer.observe(img);
    return () => {
      disposed = true;
      observer.disconnect();
      if (url) URL.revokeObjectURL(url);
    };
  }, [load, sessionId, frameId]);
  return <img ref={ref} alt="照片预览" />;
}

export const App: React.FC = () => {
  const bridge = useMemo(() => createCaptureBridge(), []);
  const [screen, setScreen] = useState<Screen>("home");
  const [caps, setCaps] = useState<DeviceCapabilities | null>(null);
  const [freeBytes, setFreeBytes] = useState<number | null>(null);
  const [projects, setProjects] = useState<CaptureProjectItem[]>(() =>
    bridge.isTauriBackend ? [] : loadProjects()
  );
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [newProjectName, setNewProjectName] = useState("");
  const [selectedExportSessions, setSelectedExportSessions] = useState<Set<string>>(new Set());
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const finder = useRef<HTMLDivElement>(null);

  const runAction = async (action: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    try {
      await action();
    } catch (error) {
      setNotice(String(error));
      if (screen === "camera") setScreen("project");
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (screen !== "camera" || !finder.current) return;
    const element = finder.current;
    let generation = 0;
    const refresh = () => {
      const token = ++generation;
      setReady(false);
      if (document.hidden) {
        void bridge.stopPreview().catch(() => {});
        return;
      }
      void bridge.startPreview(element.getBoundingClientRect()).then(() => {
        if (token === generation) setReady(true);
      }).catch((err) => {
        if (token !== generation) return;
        setNotice(`取景失败：${String(err)}`);
        setScreen("project");
      });
    };
    refresh();
    window.addEventListener("resize", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      generation++;
      setReady(false);
      window.removeEventListener("resize", refresh);
      document.removeEventListener("visibilitychange", refresh);
      void bridge.stopPreview().catch((err) => setNotice(String(err)));
    };
  }, [bridge, screen]);

  useEffect(() => {
    if (!bridge.isTauriBackend) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(projects));
    }
  }, [projects, bridge.isTauriBackend]);

  useEffect(() => {
    void bridge.getCapabilities().then(setCaps).catch((err) => setNotice(String(err)));
    void bridge.getAvailableSpaceBytes().then(setFreeBytes).catch(() => setFreeBytes(null));
    if (bridge.listProjects) {
      void bridge
        .listProjects()
        .then(setProjects)
        .catch((err) => setNotice(`读取本地项目失败：${String(err)}`));
    }
  }, [bridge]);

  const activeProject = useMemo(
    () => projects.find((p) => p.projectId === activeProjectId) ?? null,
    [projects, activeProjectId]
  );

  const activeSession = useMemo(
    () => activeProject?.sessions.find((s) => s.sessionId === activeSessionId) ?? null,
    [activeProject, activeSessionId]
  );

  const createProjectAndStart = async () => {
    const label = newProjectName.trim() || `采集 ${projects.length + 1}`;
    let project: CaptureProjectItem;
    if (bridge.createProject) {
      try {
        project = await bridge.createProject(label);
      } catch (err) {
        setNotice(`创建项目失败：${String(err)}`);
        return;
      }
    } else {
      const now = new Date().toISOString();
      project = {
        projectId: makeId("proj"),
        name: label,
        createdAt: now,
        updatedAt: now,
        sessions: [],
      };
    }
    setProjects((prev) => [project, ...prev]);
    setNewProjectName("");
    setActiveProjectId(project.projectId);
    setScreen("project");
    setNotice("已在本地创建离线项目（无需登录或联网）。");
  };

  const startNewSession = async (project: CaptureProjectItem, kind: "capture" | "reshoot") => {
    if (!caps?.photoCapture.available) {
      setNotice(caps?.photoCapture.reason ?? "当前设备不支持拍照。");
      return;
    }
    const perm =
      caps.cameraPermission === "granted"
        ? "granted"
        : await bridge.requestCameraPermission();
    const updatedCaps = await bridge.getCapabilities();
    setCaps(updatedCaps);
    if (perm !== "granted") {
      setNotice("相机权限被拒绝。你仍可查看、整理和导出已有本地项目。");
      return;
    }
    let session: CaptureSessionItem;
    if (bridge.createSession) {
      try {
        session = await bridge.createSession(
          project.projectId,
          kind === "reshoot" ? activeSessionId : null,
          kind
        );
      } catch (err) {
        setNotice(`创建会话失败：${String(err)}`);
        return;
      }
    } else {
      session = {
        sessionId: makeId("s"),
        projectId: project.projectId,
        parentSessionId: kind === "reshoot" ? activeSessionId : null,
        kind,
        createdAt: new Date().toISOString(),
        frames: [],
      };
    }
    setProjects((prev) =>
      prev.map((p) =>
        p.projectId === project.projectId
          ? { ...p, updatedAt: new Date().toISOString(), sessions: [session, ...p.sessions] }
          : p
      )
    );
    setActiveSessionId(session.sessionId);
    setNotice(null);
    setScreen("camera");
  };

  const handleCaptureShot = async () => {
    if (!activeProject || !activeSession) return;
    const shot = await bridge.capturePhoto(activeSession.sessionId, activeProject.projectId);
    void bridge.getAvailableSpaceBytes().then(setFreeBytes).catch(() => setFreeBytes(null));
    setProjects((prev) =>
      prev.map((p) => {
        if (p.projectId !== activeProject.projectId) return p;
        return {
          ...p,
          updatedAt: new Date().toISOString(),
          sessions: p.sessions.map((s) =>
            s.sessionId !== activeSession.sessionId
              ? s
              : {
                  ...s,
                  frames: [
                    ...s.frames,
                    {
                      frameId: shot.frameId,
                      sessionId: s.sessionId,
                      tUs: shot.tUs,
                      width: shot.width,
                      height: shot.height,
                      byteLen: shot.byteLen,
                      selected: true,
                      blurHint: false,
                      duplicateHint: false,
                      state: "committed",
                    },
                  ],
                }
          ),
        };
      })
    );
  };

  const toggleFrameSelected = async (session: CaptureSessionItem, frameId: string) => {
    if (!activeProject) return;
    if (session.exportedAt) {
      setNotice("该会话已导出。修改选片请使用「另存重选」，以保证历史导出不可变。");
      return;
    }
    const target = session.frames.find((f) => f.frameId === frameId);
    if (!target) return;
    const nextSelected = !target.selected;
    if (bridge.setFrameSelected) {
      try {
        await bridge.setFrameSelected(session.sessionId, frameId, nextSelected);
      } catch (err) {
        setNotice(`更新选片失败：${String(err)}`);
        return;
      }
    }
    setProjects((prev) =>
      prev.map((p) =>
        p.projectId !== activeProject.projectId
          ? p
          : {
              ...p,
              sessions: p.sessions.map((s) =>
                s.sessionId !== session.sessionId
                  ? s
                  : {
                      ...s,
                      frames: s.frames.map((f) =>
                        f.frameId === frameId ? { ...f, selected: nextSelected } : f
                      ),
                    }
              ),
            }
      )
    );
  };

  const handleBranchReselection = async (session: CaptureSessionItem) => {
    if (!activeProject) return;
    const selectedIds = session.frames.filter((f) => f.selected).map((f) => f.frameId);
    if (selectedIds.length === 0) {
      setNotice("请至少保留一张照片再另存重选会话。");
      return;
    }
    let branched: CaptureSessionItem;
    if (bridge.branchReselection) {
      try {
        branched = await bridge.branchReselection(
          activeProject.projectId,
          session.sessionId,
          selectedIds
        );
      } catch (err) {
        setNotice(`另存重选会话失败：${String(err)}`);
        return;
      }
    } else {
      branched = {
        sessionId: makeId("s"),
        projectId: activeProject.projectId,
        parentSessionId: session.sessionId,
        kind: "reselection",
        createdAt: new Date().toISOString(),
        frames: session.frames
          .filter((f) => f.selected)
          .map((f, idx) => ({ ...f, frameId: String(idx + 1).padStart(6, "0") })),
      };
    }
    setProjects((prev) =>
      prev.map((p) =>
        p.projectId === activeProject.projectId
          ? { ...p, sessions: [branched, ...p.sessions] }
          : p
      )
    );
    setNotice(`已另存新重选会话 ${branched.sessionId}（原会话保持不变）。`);
  };

  const handleAnalyzeQuality = async (session: CaptureSessionItem) => {
    if (!bridge.analyzeSessionQuality) {
      setNotice("当前浏览器调试模式未链接 Rust 质检模块；原生构建自动启用 Laplacian + dHash 提示。");
      return;
    }
    try {
      const summary = await bridge.analyzeSessionQuality(session.sessionId);
      setNotice(
        `质检完成：分析 ${summary.analyzedCount} 张，模糊提示 ${summary.blurHintCount} 张，近似重复 ${summary.duplicateHintCount} 张（原片未修改）。`
      );
      if (bridge.listProjects) {
        setProjects(await bridge.listProjects());
      }
    } catch (err) {
      setNotice(`质检失败：${String(err)}`);
    }
  };

  const handleClearThumbCache = async () => {
    if (!bridge.clearThumbnailCache) {
      setNotice("缩略图缓存仅在原生端存在；清理缓存绝不会删除原片。");
      return;
    }
    try {
      const freed = await bridge.clearThumbnailCache();
      setNotice(`已清理缩略图缓存，释放 ${formatBytes(freed)}，原始照片未受影响。`);
    } catch (err) {
      setNotice(`清理缓存失败：${String(err)}`);
    }
  };

  const handleExport = async () => {
    if (!activeProject) return;
    const ids = Array.from(selectedExportSessions);
    const chosen = activeProject.sessions.filter((s) => ids.includes(s.sessionId));
    const frameCount = chosen.reduce(
      (sum, s) => sum + s.frames.filter((f) => f.state === "committed" && f.selected).length,
      0
    );
    const estimatedBytes = chosen.reduce(
      (sum, s) =>
        sum +
        s.frames
          .filter((f) => f.state === "committed" && f.selected)
          .reduce((a, f) => a + f.byteLen, 0),
      0
    );
    const res = await bridge.exportPackage(
      activeProject.projectId,
      activeProject.name,
      ids,
      frameCount,
      estimatedBytes
    );
    setExportResult(res);
    if (res.status === "succeeded") {
      const now = new Date().toISOString();
      setProjects((prev) =>
        prev.map((p) =>
          p.projectId !== activeProject.projectId
            ? p
            : {
                ...p,
                sessions: p.sessions.map((s) =>
                  ids.includes(s.sessionId) ? { ...s, exportedAt: now } : s
                ),
              }
        )
      );
    }
  };

  const handleDeleteProject = async (project: CaptureProjectItem) => {
    let sessions = project.sessions.length;
    let frames = project.sessions.reduce((s, x) => s + x.frames.length, 0);
    let extra = "";
    if (bridge.deleteProjectImpact) {
      try {
        const impact = await bridge.deleteProjectImpact(project.projectId);
        sessions = impact.sessionCount;
        frames = impact.frameCount;
        extra = `（约 ${formatBytes(impact.totalBytes)}，含 ${impact.exportedSessionCount} 个已导出会话）`;
      } catch {
        // Fallback to local summary.
      }
    }
    if (
      !window.confirm(
        `确认删除本地项目「${project.name}」？\n影响范围：${sessions} 个会话、${frames} 张照片${extra}。已导出的 .gsCapture 文件不受影响。`
      )
    ) {
      return;
    }
    if (bridge.deleteProject) {
      try {
        await bridge.deleteProject(project.projectId);
      } catch (err) {
        setNotice(`删除项目失败：${String(err)}`);
        return;
      }
    }
    setProjects((prev) => prev.filter((p) => p.projectId !== project.projectId));
    setActiveProjectId(null);
    setScreen("home");
  };

  return (
    <div className="cap-shell">
      <header className="cap-header">
        <div className="cap-header-left">
          {screen !== "home" && (
            <button
              className="cap-icon-btn"
              disabled={busy}
              onClick={() => {
                setScreen(
                  activeProject && screen !== "project" && screen !== "settings" && screen !== "lan"
                    ? "project"
                    : "home"
                );
              }}
              aria-label="返回"
            >
              <ArrowLeft size={18} />
            </button>
          )}
          <h1>
            <Smartphone size={18} /> 3DGS Capture
          </h1>
        </div>
        {screen !== "camera" && !busy && <div className="cap-header-actions">
          <button className="cap-icon-btn" onClick={() => setScreen("lan")} title="局域网传输（可选）">
            <Wifi size={18} />
          </button>
          <button className="cap-icon-btn" onClick={() => setScreen("settings")} title="设置与存储">
            <Settings size={18} />
          </button>
        </div>}
      </header>

      {caps?.isSimulator && (
        <div className="cap-banner warn">
          <AlertTriangle size={14} /> 开发调试模拟设备：不代表真机相机能力。生产构建不会启用模拟。
        </div>
      )}
      {notice && (
        <div className="cap-banner info" onClick={() => setNotice(null)}>
          {notice}
        </div>
      )}

      <main className="cap-main">
        {screen === "home" && (
          <div className="cap-stack">
            <section className="cap-card">
              <h2>新建采集</h2>
              <p className="cap-muted">
                完全离线工作，无需账号、联网或扫码。可用空间：{freeBytes != null ? formatBytes(freeBytes) : "未知"}
              </p>
              <div className="cap-row">
                <input
                  value={newProjectName}
                  onChange={(e) => setNewProjectName(e.target.value)}
                  placeholder="项目名称（可选）"
                />
                <button className="cap-primary" onClick={() => void createProjectAndStart()}>
                  <Plus size={16} /> 新建
                </button>
              </div>
            </section>

            <section className="cap-card">
              <h2>本地项目 ({projects.length})</h2>
              {projects.length === 0 ? (
                <p className="cap-muted">暂无本地项目。创建项目后即可分多次拍摄与导出。</p>
              ) : (
                <div className="cap-list">
                  {projects.map((p) => {
                    const frameTotal = p.sessions.reduce((sum, s) => sum + s.frames.length, 0);
                    return (
                      <button
                        key={p.projectId}
                        className="cap-list-item"
                        onClick={() => {
                          setActiveProjectId(p.projectId);
                          setActiveSessionId(p.sessions[0]?.sessionId ?? null);
                          setScreen("project");
                        }}
                      >
                        <div>
                          <strong>{p.name}</strong>
                          <small>
                            {p.sessions.length} 个会话 · {frameTotal} 张照片
                          </small>
                        </div>
                        <FolderOpen size={16} />
                      </button>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
        )}

        {screen === "project" && activeProject && (
          <div className="cap-stack">
            <section className="cap-card">
              <div className="cap-row-between">
                <div>
                  <h2>{activeProject.name}</h2>
                  <small className="cap-muted">ID: {activeProject.projectId}</small>
                </div>
                <button
                  className="cap-danger-btn"
                  onClick={() => void handleDeleteProject(activeProject)}
                  title="删除项目"
                >
                  <Trash2 size={15} />
                </button>
              </div>
              <div className="cap-row" style={{ marginTop: 12 }}>
                <button
                  className="cap-primary"
                  disabled={busy}
                  onClick={() => void runAction(() => startNewSession(activeProject, "capture"))}
                >
                  <Camera size={16} /> 开始新会话
                </button>
                <button
                  className="cap-secondary"
                  disabled={busy || !activeProject.sessions.length}
                  onClick={() => void runAction(() => startNewSession(activeProject, "reshoot"))}
                >
                  <RefreshCw size={16} /> 补拍
                </button>
                <button
                  className="cap-secondary"
                  disabled={activeProject.sessions.length === 0}
                  onClick={() => {
                    setSelectedExportSessions(
                      new Set(activeProject.sessions.filter((s) =>
                        s.frames.some((f) => f.selected && f.state === "committed")
                      ).map((s) => s.sessionId))
                    );
                    setExportResult(null);
                    setScreen("export");
                  }}
                >
                  <Share2 size={16} /> 导出包
                </button>
              </div>
            </section>

            {activeProject.sessions.map((s) => {
              const selectedCount = s.frames.filter((f) => f.selected).length;
              return (
                <section key={s.sessionId} className="cap-card">
                  <div className="cap-row-between">
                    <strong>
                      会话 {s.sessionId} ·{" "}
                      {s.kind === "reshoot" ? "补拍" : s.kind === "reselection" ? "重选" : "拍摄"}
                    </strong>
                    <span className="cap-badge">
                      入选 {selectedCount} / {s.frames.length}
                    </span>
                  </div>
                  <div className="cap-row" style={{ marginTop: 8 }}>
                    <button
                      className="cap-secondary"
                      onClick={() => void handleAnalyzeQuality(s)}
                    >
                      <ShieldCheck size={14} /> 质检提示
                    </button>
                    <button
                      className="cap-secondary"
                      onClick={() => void handleBranchReselection(s)}
                    >
                      <GitBranch size={14} /> 另存重选
                    </button>
                  </div>
                  {s.exportedAt && <small className="cap-muted">已导出于 {s.exportedAt}</small>}
                  <div className="cap-frame-grid">
                    {s.frames.map((f) => (
                      <button
                        key={f.frameId}
                        className={`cap-frame-tile ${f.selected ? "selected" : "excluded"}`}
                        onClick={() => void toggleFrameSelected(s, f.frameId)}
                      >
                        {bridge.thumbnail && f.state === "committed" &&
                          <Thumbnail load={bridge.thumbnail} sessionId={s.sessionId} frameId={f.frameId} />}
                        <span>#{f.frameId}</span>
                        <small>{f.selected ? "保留" : "排除"}</small>
                        {f.blurHint && <small className="warn-text">模糊提示</small>}
                        {f.duplicateHint && <small className="warn-text">重复提示</small>}
                      </button>
                    ))}
                  </div>
                </section>
              );
            })}
          </div>
        )}

        {screen === "camera" && activeProject && activeSession && (
          <div className="cap-camera-screen">
            <div className="cap-viewfinder" ref={finder}>
              <Camera size={40} />
              <p>{caps?.isSimulator ? "调试模拟取景框" : "原生相机取景"}</p>
            </div>
            <small>
                已保存 {activeSession.frames.length} 张 · 剩余{" "}
                {freeBytes != null ? formatBytes(freeBytes) : "未知"}
            </small>
            <div className="cap-camera-controls">
              <button className="cap-primary cap-shutter" disabled={!ready || busy}
                onClick={() => void runAction(handleCaptureShot)}>
                {busy ? "保存中…" : ready ? "拍照" : "正在启动…"}
              </button>
              <button
                className="cap-secondary"
                disabled={busy}
                onClick={() => setScreen("project")}
              >
                停止并返回
              </button>
            </div>
          </div>
        )}

        {screen === "export" && activeProject && (
          <div className="cap-stack">
            <section className="cap-card">
              <h2>导出 v1 采集包 (.gsCapture)</h2>
              <p className="cap-muted">
                导出仅包含已提交且入选的照片，自动剥离 MPF/Ultra HDR 尾段与敏感 EXIF，仅可选保留非敏感焦距先验，不自动清理本地原片。
              </p>
              <div className="cap-list">
                {activeProject.sessions.map((s) => {
                  const checked = selectedExportSessions.has(s.sessionId);
                  return (
                    <label key={s.sessionId} className="cap-check-row">
                      <input
                        type="checkbox"
                        disabled={busy || !s.frames.some((f) => f.selected && f.state === "committed")}
                        checked={checked}
                        onChange={() =>
                          setSelectedExportSessions((prev) => {
                            const next = new Set(prev);
                            if (next.has(s.sessionId)) next.delete(s.sessionId);
                            else next.add(s.sessionId);
                            return next;
                          })
                        }
                      />
                      <span>
                        {s.sessionId} · {s.frames.filter((f) => f.selected).length} 张已选
                      </span>
                    </label>
                  );
                })}
              </div>
              <button
                className="cap-primary"
                style={{ width: "100%", marginTop: 12 }}
                disabled={busy || selectedExportSessions.size === 0}
                onClick={() => void runAction(handleExport)}
              >
                {busy ? "导出中…" : "导出所选会话"}
              </button>
              {exportResult && (
                <div
                  className={`cap-banner ${exportResult.status === "succeeded" ? "ok" : "warn"}`}
                  style={{ marginTop: 12 }}
                >
                  <CheckCircle2 size={14} /> {exportResult.message}
                </div>
              )}
            </section>
          </div>
        )}

        {screen === "lan" && (
          <section className="cap-card">
            <h2>可选局域网传输</h2>
            <p className="cap-muted">
              默认关闭，不常驻监听端口，也不自动上传。请先在 3DGS Studio 桌面端点击「局域网接收」生成一次性 6 位短码或配对载荷，再建立加密传输。
            </p>
            <p className="cap-muted">
              协议层与桌面端接收窗口均已就绪；真机扫码与跨设备无线实测待原生端接入后启用。
            </p>
          </section>
        )}

        {screen === "settings" && (
          <div className="cap-stack">
            <section className="cap-card">
              <h2>设备能力报告</h2>
              {caps ? (
                <ul className="cap-cap-list">
                  <li>平台：{caps.platform}（级别：{caps.tier}）</li>
                  <li>后端模式：{bridge.isTauriBackend ? "Tauri Rust 存储" : "浏览器前端模式"}</li>
                  <li>相机权限：{caps.cameraPermission}</li>
                  <li>基础拍照：{caps.photoCapture.available ? "可用" : caps.photoCapture.reason}</li>
                  <li>AR 追踪：{caps.spatialTracking.available ? "可用" : caps.spatialTracking.reason}</li>
                  <li>深度：{caps.depth.available ? "可用" : caps.depth.reason}</li>
                  <li>真机验证：{caps.hardwareVerified ? "已验证" : "未在真机验证"}</li>
                </ul>
              ) : (
                <p className="cap-muted">正在检测…</p>
              )}
            </section>
            <section className="cap-card">
              <h2>存储与备份提示</h2>
              <p className="cap-muted">
                卸载应用前请先导出所有重要项目为 .gsCapture 文件。清理缩略图缓存不会删除原始照片。
              </p>
              <button className="cap-secondary" onClick={() => void handleClearThumbCache()}>
                清理缩略图缓存
              </button>
            </section>
          </div>
        )}
      </main>
    </div>
  );
};
