import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Camera,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  GitBranch,
  ImageOff,
  Pencil,
  Plus,
  QrCode,
  RefreshCw,
  Send,
  Settings,
  Share2,
  ShieldCheck,
  Smartphone,
  Trash2,
  Wifi,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { createCaptureBridge } from "./platform/captureBridge";
import {
  CaptureFrameItem,
  CaptureProjectItem,
  CaptureSessionItem,
  DeviceCapabilities,
  ExportEstimate,
  ExportProgress,
  ExportResult,
  LanPairingOffer,
  LanSendProgress,
  LanSendResult,
  RecoveryReport,
} from "./types";

type Screen = "home" | "project" | "camera" | "export" | "settings" | "lan";

const STORAGE_KEY = "3dgs_capture_local_projects_v1";
const LOW_STORAGE_WARN_BYTES = 256 * 1024 * 1024;
const LOW_STORAGE_BLOCK_BYTES = 64 * 1024 * 1024;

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

function LightboxPreview({
  load,
  fallbackLoad,
  sessionId,
  frameId,
  zoomed,
  onToggleZoom,
}: {
  load?: (sessionId: string, frameId: string) => Promise<ArrayBuffer>;
  fallbackLoad?: (sessionId: string, frameId: string) => Promise<ArrayBuffer>;
  sessionId: string;
  frameId: string;
  zoomed: boolean;
  onToggleZoom: () => void;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let url: string | undefined;
    let disposed = false;
    setSrc(null);
    setErr(null);
    const fn = load ?? fallbackLoad;
    if (!fn) {
      setErr("当前模式无原生照片预览");
      return;
    }
    void fn(sessionId, frameId)
      .then((bytes) => {
        if (disposed) return;
        url = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
        setSrc(url);
      })
      .catch((e) => {
        if (!disposed) setErr(`加载失败：${String(e)}`);
      });
    return () => {
      disposed = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [load, fallbackLoad, sessionId, frameId]);

  if (err) {
    return (
      <div className="cap-muted" style={{ textAlign: "center", padding: 20 }}>
        <ImageOff size={28} />
        <p>{err}</p>
      </div>
    );
  }
  if (!src) {
    return <p className="cap-muted">正在加载高清预览…</p>;
  }
  return (
    <img
      src={src}
      alt={`照片 ${frameId}`}
      className={zoomed ? "zoomed" : undefined}
      onClick={onToggleZoom}
    />
  );
}

export const App: React.FC = () => {
  const bridge = useMemo(() => createCaptureBridge(), []);
  const [screen, setScreen] = useState<Screen>("home");
  const [caps, setCaps] = useState<DeviceCapabilities | null>(null);
  const [freeBytes, setFreeBytes] = useState<number | null>(null);
  const [recoveryReport, setRecoveryReport] = useState<RecoveryReport | null>(null);
  const [projects, setProjects] = useState<CaptureProjectItem[]>(() =>
    bridge.isTauriBackend ? [] : loadProjects()
  );
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [newProjectName, setNewProjectName] = useState("");
  const [editingName, setEditingName] = useState<string | null>(null);
  const [reselectDraft, setReselectDraft] = useState<Record<string, Set<string>>>({});
  const [lightbox, setLightbox] = useState<{ sessionId: string; frameId: string } | null>(null);
  const [lightboxZoomed, setLightboxZoomed] = useState(false);
  const [selectedExportSessions, setSelectedExportSessions] = useState<Set<string>>(new Set());
  const [exportEstimate, setExportEstimate] = useState<ExportEstimate | null>(null);
  const [exportProgress, setExportProgress] = useState<ExportProgress | null>(null);
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  // Optional LAN send state (CAP-P3-06).
  const [lanProjectId, setLanProjectId] = useState<string>("");
  const [lanSessionIds, setLanSessionIds] = useState<Set<string>>(new Set());
  const [lanHost, setLanHost] = useState("");
  const [lanPort, setLanPort] = useState("");
  const [lanShortCode, setLanShortCode] = useState("");
  const [lanToken, setLanToken] = useState("");
  const [lanReceiverName, setLanReceiverName] = useState<string | null>(null);
  const [lanExpiresAt, setLanExpiresAt] = useState<number | null>(null);
  const [lanSenderName, setLanSenderName] = useState("3DGS Capture 手机");
  const [lanRawQr, setLanRawQr] = useState("");
  const [lanSending, setLanSending] = useState(false);
  const [lanProgress, setLanProgress] = useState<LanSendProgress | null>(null);
  const [lanResult, setLanResult] = useState<LanSendResult | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [noticeKind, setNoticeKind] = useState<"info" | "warn" | "error">("info");
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const finder = useRef<HTMLDivElement>(null);

  const showNotice = (msg: string | null, kind: "info" | "warn" | "error" = "info") => {
    setNotice(msg);
    setNoticeKind(kind);
  };

  const runAction = async (action: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    try {
      await action();
    } catch (error) {
      const msg = String(error);
      if (msg.includes("NO_SPACE")) {
        showNotice("剩余存储空间不足，已停止操作以保护已保存照片。", "error");
      } else if (msg.includes("PERMISSION_REVOKED")) {
        showNotice("相机权限被撤回，请重新授权或打开系统设置。已保存照片不受影响。", "warn");
      } else {
        showNotice(msg, "error");
      }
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
        const savedCount = activeSession?.frames.filter((f) => f.state === "committed").length ?? 0;
        showNotice(
          `相机预览中断或启动失败：${String(err)}（当前会话已安全保存 ${savedCount} 张照片，可返回后补拍新会话）`,
          "error"
        );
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
    if (bridge.getLastRecoveryReport) {
      void bridge
        .getLastRecoveryReport()
        .then((rep) => {
          if (rep && (rep.recoveredFrames > 0 || rep.quarantinedFiles > 0 || rep.missingFrames > 0)) {
            setRecoveryReport(rep);
          }
        })
        .catch(() => {});
    }
    if (bridge.listProjects) {
      void bridge
        .listProjects()
        .then(setProjects)
        .catch((err) => showNotice(`读取本地项目失败：${String(err)}`, "error"));
    }
  }, [bridge]);

  // Refresh export size estimate whenever selection changes on export screen.
  useEffect(() => {
    if (screen !== "export" || !activeProjectId || selectedExportSessions.size === 0) {
      setExportEstimate(null);
      return;
    }
    const ids = Array.from(selectedExportSessions);
    if (bridge.estimateExport) {
      let cancelled = false;
      void bridge
        .estimateExport(activeProjectId, ids)
        .then((est) => {
          if (!cancelled) setExportEstimate(est);
        })
        .catch(() => {
          if (!cancelled) setExportEstimate(null);
        });
      return () => {
        cancelled = true;
      };
    }
    const proj = projects.find((p) => p.projectId === activeProjectId);
    if (!proj) return;
    const chosen = proj.sessions.filter((s) => ids.includes(s.sessionId));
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
    setExportEstimate({
      projectId: activeProjectId,
      sessionIds: ids,
      frameCount,
      estimatedBytes,
      recommendedFreeBytes: estimatedBytes * 2 + 32 * 1024 * 1024,
      exceedsLimits: false,
      limitReason: null,
    });
  }, [bridge, screen, activeProjectId, selectedExportSessions, projects]);

  // Subscribe to native export progress events.
  useEffect(() => {
    if (!bridge.onExportProgress) return;
    let dispose: (() => void) | undefined;
    let stopped = false;
    void bridge.onExportProgress((prog) => {
      if (!stopped) setExportProgress(prog);
    }).then((fn) => {
      if (stopped) fn();
      else dispose = fn;
    });
    return () => {
      stopped = true;
      if (dispose) dispose();
    };
  }, [bridge]);

  // Subscribe to native LAN send progress events.
  useEffect(() => {
    if (!bridge.onLanSendProgress) return;
    let dispose: (() => void) | undefined;
    let stopped = false;
    void bridge.onLanSendProgress((prog) => {
      if (!stopped) setLanProgress(prog);
    }).then((fn) => {
      if (stopped) fn();
      else dispose = fn;
    });
    return () => {
      stopped = true;
      if (dispose) dispose();
    };
  }, [bridge]);

  // Preselect active or first project when entering LAN screen.
  useEffect(() => {
    if (screen !== "lan") return;
    const chosenId = lanProjectId && projects.some((p) => p.projectId === lanProjectId)
      ? lanProjectId
      : activeProjectId ?? projects[0]?.projectId ?? "";
    if (chosenId !== lanProjectId) {
      setLanProjectId(chosenId);
      const proj = projects.find((p) => p.projectId === chosenId);
      setLanSessionIds(
        new Set(
          (proj?.sessions ?? [])
            .filter((s) => s.frames.some((f) => f.state === "committed" && f.selected))
            .map((s) => s.sessionId)
        )
      );
    }
  }, [screen, projects, activeProjectId, lanProjectId]);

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

  const isLowStorageWarn = freeBytes != null && freeBytes < LOW_STORAGE_WARN_BYTES;
  const isLowStorageBlocked = freeBytes != null && freeBytes < LOW_STORAGE_BLOCK_BYTES;

  const isFrameDraftSelected = (session: CaptureSessionItem, frame: CaptureFrameItem): boolean => {
    const draft = reselectDraft[session.sessionId];
    if (draft) return draft.has(frame.frameId);
    return frame.selected;
  };

  const handleRenameProject = async (project: CaptureProjectItem) => {
    const trimmed = (editingName ?? "").trim();
    if (!trimmed) {
      showNotice("项目名称不能为空。", "warn");
      return;
    }
    if (bridge.renameProject) {
      try {
        await bridge.renameProject(project.projectId, trimmed);
      } catch (err) {
        showNotice(`重命名失败：${String(err)}`, "error");
        return;
      }
    }
    setProjects((prev) =>
      prev.map((p) =>
        p.projectId === project.projectId
          ? { ...p, name: trimmed, updatedAt: new Date().toISOString() }
          : p
      )
    );
    setEditingName(null);
    showNotice("项目名称已更新（来源 ID 保持不变）。");
  };

  const startNewSession = async (project: CaptureProjectItem, kind: "capture" | "reshoot") => {
    if (isLowStorageBlocked) {
      showNotice("剩余存储空间不足 64 MB，无法开始新拍摄。请先导出或清理缓存。", "error");
      return;
    }
    if (!caps?.photoCapture.available) {
      showNotice(caps?.photoCapture.reason ?? "当前设备不支持拍照。", "warn");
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
    const target = session.frames.find((f) => f.frameId === frameId);
    if (!target) return;
    if (target.state !== "committed") {
      showNotice("该照片处于异常或未提交状态，不能加入导出。", "warn");
      return;
    }
    // Exported sessions stay immutable: allow local draft selection to branch a reselection session.
    if (session.exportedAt) {
      setReselectDraft((prev) => {
        const base =
          prev[session.sessionId] ??
          new Set(
            session.frames
              .filter((f) => f.state === "committed" && f.selected)
              .map((f) => f.frameId)
          );
        const next = new Set(base);
        if (next.has(frameId)) next.delete(frameId);
        else next.add(frameId);
        return { ...prev, [session.sessionId]: next };
      });
      showNotice(
        "已导出会话保持只读。当前修改仅保存在重选草稿中，请点击「另存重选」生成新会话。",
        "warn"
      );
      return;
    }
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
    const draft = reselectDraft[session.sessionId];
    const selectedIds = draft
      ? session.frames
          .filter((f) => f.state === "committed" && draft.has(f.frameId))
          .map((f) => f.frameId)
      : session.frames
          .filter((f) => f.state === "committed" && f.selected)
          .map((f) => f.frameId);
    if (selectedIds.length === 0) {
      showNotice("请至少保留一张有效照片再另存重选会话。", "warn");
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
        showNotice(`另存重选会话失败：${String(err)}`, "error");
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
          .filter((f) => selectedIds.includes(f.frameId))
          .map((f, idx) => ({ ...f, frameId: String(idx + 1).padStart(6, "0"), selected: true })),
      };
    }
    setReselectDraft((prev) => {
      const next = { ...prev };
      delete next[session.sessionId];
      return next;
    });
    setProjects((prev) =>
      prev.map((p) =>
        p.projectId === activeProject.projectId
          ? { ...p, sessions: [branched, ...p.sessions] }
          : p
      )
    );
    showNotice(
      session.exportedAt
        ? `已另存重选会话 ${branched.sessionId}（原已导出会话保持不变；提示：新会话与旧导入批次可能存在重叠照片）。`
        : `已另存新重选会话 ${branched.sessionId}（原会话保持不变）。`,
      session.exportedAt ? "warn" : "info"
    );
  };

  const handleAnalyzeQuality = async (session: CaptureSessionItem) => {
    if (!bridge.analyzeSessionQuality) {
      showNotice("当前浏览器调试模式未链接 Rust 质检模块；原生构建自动启用 Laplacian + dHash 提示。");
      return;
    }
    try {
      const summary = await bridge.analyzeSessionQuality(session.sessionId);
      const corruptPart = summary.corruptCount ? `，损坏 ${summary.corruptCount} 张` : "";
      showNotice(
        `质检完成：分析 ${summary.analyzedCount} 张，模糊提示 ${summary.blurHintCount} 张，近似重复 ${summary.duplicateHintCount} 张${corruptPart}（原片未修改）。`,
        summary.corruptCount ? "warn" : "info"
      );
      if (bridge.listProjects) {
        setProjects(await bridge.listProjects());
      }
    } catch (err) {
      showNotice(`质检失败：${String(err)}`, "error");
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

  const applyPairingOffer = (offer: LanPairingOffer) => {
    setLanShortCode(offer.shortCode);
    setLanToken(offer.sessionToken);
    setLanPort(String(offer.port));
    setLanReceiverName(offer.receiverName);
    setLanExpiresAt(offer.expiresAtUnix);
    if (offer.receiverHost) setLanHost(offer.receiverHost);
    setLanResult(null);
    showNotice(
      `已解析配对码：${offer.receiverName}（${offer.receiverHost ?? "请确认 IP"}:${offer.port}）`
    );
  };

  const handleParseLanQr = async (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    if (bridge.parseLanQr) {
      try {
        const offer = await bridge.parseLanQr(trimmed);
        applyPairingOffer(offer);
      } catch (err) {
        showNotice(`解析配对码失败：${String(err)}`, "error");
      }
      return;
    }
    try {
      const parsed = JSON.parse(trimmed) as LanPairingOffer;
      if (parsed.version !== 1 || !parsed.sessionToken || !parsed.shortCode || !parsed.port) {
        throw new Error("配对 JSON 字段不完整");
      }
      applyPairingOffer(parsed);
    } catch (err) {
      showNotice(`解析配对码失败：${String(err)}`, "error");
    }
  };

  const handleScanLanQr = async () => {
    if (!bridge.scanQrCode) {
      showNotice("当前运行环境不支持原生扫码，请粘贴配对 JSON 或手动输入配对信息。", "warn");
      return;
    }
    const perm =
      caps?.cameraPermission === "granted"
        ? "granted"
        : await bridge.requestCameraPermission();
    const updatedCaps = await bridge.getCapabilities();
    setCaps(updatedCaps);
    if (perm !== "granted") {
      showNotice("需要相机权限才能扫码配对；你仍可使用手动配对或离线文件导出。", "warn");
      return;
    }
    try {
      const raw = await bridge.scanQrCode();
      setLanRawQr(raw);
      await handleParseLanQr(raw);
    } catch (err) {
      const msg = String(err);
      if (!msg.includes("SCAN_CANCELLED")) {
        showNotice(`扫码失败：${msg}`, "error");
      }
    }
  };

  const handleLanSend = async () => {
    if (lanSending) return;
    const proj = projects.find((p) => p.projectId === lanProjectId);
    if (!proj || lanSessionIds.size === 0) {
      showNotice("请先选择要发送的项目与会话。", "warn");
      return;
    }
    const portNum = Number(lanPort.trim());
    if (!lanHost.trim() || !Number.isInteger(portNum) || portNum <= 0 || portNum > 65535) {
      showNotice("请输入有效的桌面端 IP 地址和端口。", "warn");
      return;
    }
    if (!/^\d{6}$/.test(lanShortCode.trim())) {
      showNotice("配对短码应为 6 位数字。", "warn");
      return;
    }
    if (!lanToken.trim()) {
      showNotice("请先扫码配对或填写会话令牌。", "warn");
      return;
    }
    if (!bridge.sendLanPackage) {
      showNotice("当前浏览器调试模式未链接 Rust 加密传输层，请在 Android 原生应用中使用。", "warn");
      return;
    }
    setLanSending(true);
    setLanResult(null);
    setLanProgress({
      stage: "preparing",
      bytesTransferred: 0,
      totalBytes: 0,
      resumedFromBytes: 0,
      message: "正在准备发送任务…",
    });
    try {
      const res = await bridge.sendLanPackage({
        projectId: proj.projectId,
        sessionIds: Array.from(lanSessionIds),
        receiverHost: lanHost.trim(),
        receiverPort: portNum,
        shortCode: lanShortCode.trim(),
        sessionToken: lanToken.trim(),
        receiverName: lanReceiverName,
        expiresAtUnix: lanExpiresAt,
        senderName: lanSenderName.trim() || "3DGS Capture 手机",
      });
      setLanResult(res);
    } catch (err) {
      setLanResult({
        status: "failed",
        bytesSent: 0,
        duplicateSkipped: false,
        resumeAvailable: true,
        message: `发送异常：${String(err)}`,
      });
    } finally {
      setLanSending(false);
    }
  };

  const handleLanCancel = async () => {
    if (bridge.cancelLanSend) {
      await bridge.cancelLanSend();
      setLanProgress((prev) =>
        prev ? { ...prev, message: "正在取消发送，已传输分片可用于断点续传…" } : null
      );
    }
  };

  const handleExport = async () => {
    if (!activeProject || exporting) return;
    if (exportEstimate?.exceedsLimits) {
      showNotice(exportEstimate.limitReason ?? "所选内容超过 v1 格式上限，请按会话拆分导出。", "error");
      return;
    }
    const ids = Array.from(selectedExportSessions);
    const chosen = activeProject.sessions.filter((s) => ids.includes(s.sessionId));
    const frameCount = exportEstimate?.frameCount ?? chosen.reduce(
      (sum, s) => sum + s.frames.filter((f) => f.state === "committed" && f.selected).length,
      0
    );
    const estimatedBytes = exportEstimate?.estimatedBytes ?? chosen.reduce(
      (sum, s) =>
        sum +
        s.frames
          .filter((f) => f.state === "committed" && f.selected)
          .reduce((a, f) => a + f.byteLen, 0),
      0
    );
    setExporting(true);
    setExportResult(null);
    setExportProgress({
      stage: "preparing",
      current: 0,
      total: frameCount,
      packageBytes: 0,
      message: "正在准备导出任务…",
    });
    try {
      const res = await bridge.exportPackage(
        activeProject.projectId,
        activeProject.name,
        ids,
        frameCount,
        estimatedBytes
      );
      setExportResult(res);
      if (res.status === "succeeded") {
        if (bridge.listProjects) {
          setProjects(await bridge.listProjects());
        } else {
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
      }
    } finally {
      setExporting(false);
    }
  };

  const handleCancelExport = async () => {
    if (bridge.cancelExport) {
      await bridge.cancelExport();
      setExportProgress((prev) =>
        prev ? { ...prev, message: "正在取消导出，保留源会话与已有导出…" } : null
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
      {recoveryReport && (
        <div className="cap-banner warn" onClick={() => setRecoveryReport(null)}>
          <AlertTriangle size={14} /> 上次异常中断已自动恢复：找回 {recoveryReport.recoveredFrames} 张完整帧，隔离{" "}
          {recoveryReport.quarantinedFiles} 个损坏/临时文件，缺失 {recoveryReport.missingFrames} 张（点击关闭提示）。
        </div>
      )}
      {isLowStorageWarn && (
        <div className={`cap-banner ${isLowStorageBlocked ? "error" : "warn"}`}>
          <AlertTriangle size={14} />{" "}
          {isLowStorageBlocked
            ? `可用存储不足（${formatBytes(freeBytes!)}），已阻止继续拍照。请先导出或清理缩略图缓存。`
            : `存储空间偏低（剩余 ${formatBytes(freeBytes!)}），建议尽快导出备份。`}
        </div>
      )}
      {caps?.cameraPermission === "denied" && screen !== "camera" && (
        <div className="cap-banner warn cap-row-between">
          <span>相机权限已拒绝，仍可管理与导出旧项目。</span>
          {bridge.openAppSettings && (
            <button
              className="cap-secondary"
              style={{ padding: "4px 10px", fontSize: 12 }}
              onClick={() => void bridge.openAppSettings?.()}
            >
              打开系统设置
            </button>
          )}
        </div>
      )}
      {notice && (
        <div className={`cap-banner ${noticeKind}`} onClick={() => setNotice(null)}>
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
                <div style={{ flex: 1 }}>
                  {editingName !== null ? (
                    <div className="cap-row">
                      <input
                        value={editingName}
                        onChange={(e) => setEditingName(e.target.value)}
                        placeholder="输入新项目名称"
                        autoFocus
                      />
                      <button
                        className="cap-primary"
                        onClick={() => void handleRenameProject(activeProject)}
                      >
                        <Check size={14} /> 保存
                      </button>
                      <button
                        className="cap-secondary"
                        onClick={() => setEditingName(null)}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ) : (
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <h2 style={{ margin: 0 }}>{activeProject.name}</h2>
                      <button
                        className="cap-icon-btn"
                        title="重命名项目（来源 ID 不变）"
                        onClick={() => setEditingName(activeProject.name)}
                      >
                        <Pencil size={14} />
                      </button>
                    </div>
                  )}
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
                  disabled={busy || isLowStorageBlocked}
                  onClick={() => void runAction(() => startNewSession(activeProject, "capture"))}
                >
                  <Camera size={16} /> 开始新会话
                </button>
                <button
                  className="cap-secondary"
                  disabled={busy || isLowStorageBlocked || !activeProject.sessions.length}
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
                    setExportProgress(null);
                    setScreen("export");
                  }}
                >
                  <Share2 size={16} /> 导出包
                </button>
              </div>
            </section>

            {activeProject.sessions.map((s) => {
              const validFrames = s.frames.filter((f) => f.state === "committed");
              const abnormalCount = s.frames.length - validFrames.length;
              const hasDraft = Boolean(reselectDraft[s.sessionId]);
              const selectedCount = validFrames.filter((f) => isFrameDraftSelected(s, f)).length;
              return (
                <section key={s.sessionId} className="cap-card">
                  <div className="cap-row-between">
                    <strong>
                      会话 {s.sessionId} ·{" "}
                      {s.kind === "reshoot" ? "补拍" : s.kind === "reselection" ? "重选" : "拍摄"}
                    </strong>
                    <span className="cap-badge">
                      入选 {selectedCount} / {validFrames.length}
                      {abnormalCount > 0 ? `（异常 ${abnormalCount}）` : ""}
                    </span>
                  </div>
                  {s.parentSessionId && (
                    <small className="cap-muted">
                      源自 {s.parentSessionId}
                      {s.kind === "reselection" ? " · 可能与旧导入批次存在重叠照片" : ""}
                    </small>
                  )}
                  <div className="cap-row" style={{ marginTop: 8 }}>
                    <button
                      className="cap-secondary"
                      onClick={() => void handleAnalyzeQuality(s)}
                    >
                      <ShieldCheck size={14} /> 质检提示
                    </button>
                    <button
                      className={hasDraft ? "cap-primary" : "cap-secondary"}
                      onClick={() => void handleBranchReselection(s)}
                    >
                      <GitBranch size={14} /> {hasDraft ? "保存重选新会话" : "另存重选"}
                    </button>
                    {hasDraft && (
                      <button
                        className="cap-secondary"
                        onClick={() =>
                          setReselectDraft((prev) => {
                            const next = { ...prev };
                            delete next[s.sessionId];
                            return next;
                          })
                        }
                      >
                        取消草稿
                      </button>
                    )}
                  </div>
                  {s.exportedAt && (
                    <small className="cap-muted">
                      已导出于 {s.exportedAt}（原会话只读；点击右上角标记可进入重选草稿并另存新会话）
                    </small>
                  )}
                  <div className="cap-frame-grid">
                    {s.frames.map((f) => {
                      const abnormal = f.state !== "committed";
                      const chosen = isFrameDraftSelected(s, f);
                      return (
                        <div
                          key={f.frameId}
                          className={`cap-frame-tile ${abnormal ? "abnormal" : chosen ? "selected" : "excluded"}`}
                        >
                          {!abnormal && (
                            <button
                              type="button"
                              className={`cap-frame-toggle ${chosen ? "on" : ""}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                void toggleFrameSelected(s, f.frameId);
                              }}
                              title={s.exportedAt ? "加入/移出重选草稿" : "切换保留/排除"}
                            >
                              {chosen ? "保留" : "排除"}
                            </button>
                          )}
                          <button
                            type="button"
                            className="cap-frame-open"
                            onClick={() => {
                              setLightboxZoomed(false);
                              setLightbox({ sessionId: s.sessionId, frameId: f.frameId });
                            }}
                          >
                            {bridge.thumbnail && !abnormal ? (
                              <Thumbnail load={bridge.thumbnail} sessionId={s.sessionId} frameId={f.frameId} />
                            ) : (
                              <div className="cap-frame-placeholder">
                                <ImageOff size={18} />
                                <span>
                                  {f.state === "quarantined"
                                    ? "已隔离"
                                    : f.state === "missing"
                                      ? "缺失"
                                      : f.state === "pending"
                                        ? "待恢复"
                                        : "无缩略图"}
                                </span>
                              </div>
                            )}
                            <span>#{f.frameId}</span>
                            {abnormal && (
                              <small className="danger-text">
                                {f.state === "quarantined" ? "损坏已隔离" : f.state === "missing" ? "原件缺失" : "待恢复"}
                              </small>
                            )}
                            {f.blurHint && <small className="warn-text">模糊提示</small>}
                            {f.duplicateHint && <small className="warn-text">重复提示</small>}
                            {!abnormal && f.qualityNote?.includes("损坏") && (
                              <small className="danger-text">解码损坏</small>
                            )}
                          </button>
                        </div>
                      );
                    })}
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
              <button className="cap-primary cap-shutter" disabled={!ready || busy || isLowStorageBlocked}
                onClick={() => void runAction(handleCaptureShot)}>
                {isLowStorageBlocked ? "空间不足" : busy ? "保存中…" : ready ? "拍照" : "正在启动…"}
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
                  const exportableCount = s.frames.filter((f) => f.selected && f.state === "committed").length;
                  return (
                    <label key={s.sessionId} className="cap-check-row">
                      <input
                        type="checkbox"
                        disabled={exporting || exportableCount === 0}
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
                        {s.sessionId} · {exportableCount} 张有效已选
                        {s.exportedAt ? "（已导出过）" : ""}
                      </span>
                    </label>
                  );
                })}
              </div>
              {exportEstimate && (
                <div className="cap-banner info" style={{ margin: "12px 0 0" }}>
                  预计导出 {exportEstimate.frameCount} 张 · 约 {formatBytes(exportEstimate.estimatedBytes)}
                  {freeBytes != null ? `（当前可用 ${formatBytes(freeBytes)}）` : ""}
                </div>
              )}
              {exportEstimate?.exceedsLimits && (
                <div className="cap-banner error" style={{ margin: "8px 0 0" }}>
                  <AlertTriangle size={14} /> {exportEstimate.limitReason}
                </div>
              )}
              {exportEstimate &&
                freeBytes != null &&
                freeBytes < exportEstimate.recommendedFreeBytes && (
                  <div className="cap-banner warn" style={{ margin: "8px 0 0" }}>
                    <AlertTriangle size={14} /> 空间较紧张：建议预留约{" "}
                    {formatBytes(exportEstimate.recommendedFreeBytes)} 以容纳临时包与回读校验。
                  </div>
                )}
              <div className="cap-row" style={{ marginTop: 12 }}>
                <button
                  className="cap-primary"
                  style={{ flex: 1 }}
                  disabled={
                    exporting ||
                    selectedExportSessions.size === 0 ||
                    Boolean(exportEstimate?.exceedsLimits)
                  }
                  onClick={() => void handleExport()}
                >
                  {exporting
                    ? "导出中…"
                    : exportResult && exportResult.status !== "succeeded"
                      ? "重试导出"
                      : "导出所选会话"}
                </button>
                {exporting && bridge.cancelExport && (
                  <button
                    className="cap-secondary"
                    onClick={() => void handleCancelExport()}
                  >
                    取消
                  </button>
                )}
              </div>
              {exporting && exportProgress && (
                <div style={{ marginTop: 10 }}>
                  <div className="cap-progress-track">
                    <div
                      className="cap-progress-bar"
                      style={{
                        width: `${
                          exportProgress.total > 0
                            ? Math.min(100, Math.round((exportProgress.current / exportProgress.total) * 100))
                            : exportProgress.stage === "verifying" || exportProgress.stage === "delivering"
                              ? 95
                              : 10
                        }%`,
                      }}
                    />
                  </div>
                  <small className="cap-muted">{exportProgress.message}</small>
                </div>
              )}
              {exportResult && (
                <div
                  className={`cap-banner ${
                    exportResult.status === "succeeded"
                      ? "ok"
                      : exportResult.status === "cancelled"
                        ? "warn"
                        : "error"
                  }`}
                  style={{ margin: "12px 0 0" }}
                >
                  {exportResult.status === "succeeded" ? (
                    <CheckCircle2 size={14} />
                  ) : (
                    <AlertTriangle size={14} />
                  )}{" "}
                  {exportResult.message}
                </div>
              )}
            </section>
          </div>
        )}

        {screen === "lan" && (() => {
          const lanProject = projects.find((p) => p.projectId === lanProjectId) ?? null;
          const lanChosenSessions = (lanProject?.sessions ?? []).filter((s) =>
            lanSessionIds.has(s.sessionId)
          );
          const lanFrameCount = lanChosenSessions.reduce(
            (sum, s) => sum + s.frames.filter((f) => f.state === "committed" && f.selected).length,
            0
          );
          const lanEstBytes = lanChosenSessions.reduce(
            (sum, s) =>
              sum +
              s.frames
                .filter((f) => f.state === "committed" && f.selected)
                .reduce((a, f) => a + f.byteLen, 0),
            0
          );
          const pct =
            lanProgress && lanProgress.totalBytes > 0
              ? Math.min(100, Math.round((lanProgress.bytesTransferred / lanProgress.totalBytes) * 100))
              : lanProgress?.stage === "verifying"
                ? 98
                : 0;
          return (
            <div className="cap-stack">
              <section className="cap-card">
                <h2>可选局域网发送（加密直传）</h2>
                <p className="cap-muted">
                  仅在用户主动发起时连接桌面端一次性接收端口。采用 X25519 + AES-256-GCM 认证加密；传输完成后仅存入桌面端隔离接收区，不会自动入库或训练。
                </p>
                <div className="cap-row" style={{ marginTop: 8 }}>
                  <button
                    className="cap-primary"
                    disabled={lanSending}
                    onClick={() => void handleScanLanQr()}
                  >
                    <QrCode size={16} /> 扫码配对
                  </button>
                  <button
                    className="cap-secondary"
                    disabled={lanSending}
                    onClick={() => {
                      setLanResult(null);
                      setLanProgress(null);
                      if (bridge.clearLanCache) void bridge.clearLanCache();
                      setScreen(activeProject ? "project" : "home");
                    }}
                  >
                    改用离线文件导出
                  </button>
                </div>
              </section>

              <section className="cap-card">
                <h2>1. 选择待发送项目与会话</h2>
                {projects.length === 0 ? (
                  <p className="cap-muted">暂无本地项目，请先新建并拍摄照片。</p>
                ) : (
                  <>
                    <div className="cap-row" style={{ marginBottom: 8 }}>
                      <select
                        value={lanProjectId}
                        disabled={lanSending}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          setLanProjectId(nextId);
                          setLanResult(null);
                          const nextProj = projects.find((p) => p.projectId === nextId);
                          setLanSessionIds(
                            new Set(
                              (nextProj?.sessions ?? [])
                                .filter((s) =>
                                  s.frames.some((f) => f.state === "committed" && f.selected)
                                )
                                .map((s) => s.sessionId)
                            )
                          );
                        }}
                        style={{
                          flex: 1,
                          padding: "10px 12px",
                          borderRadius: 8,
                          border: "1px solid var(--border)",
                          background: "#0b1120",
                          color: "var(--text)",
                        }}
                      >
                        {projects.map((p) => (
                          <option key={p.projectId} value={p.projectId}>
                            {p.name}（{p.sessions.length} 会话）
                          </option>
                        ))}
                      </select>
                    </div>
                    {lanProject && (
                      <div className="cap-list">
                        {lanProject.sessions.map((s) => {
                          const validCount = s.frames.filter(
                            (f) => f.state === "committed" && f.selected
                          ).length;
                          const checked = lanSessionIds.has(s.sessionId);
                          return (
                            <label key={s.sessionId} className="cap-check-row">
                              <input
                                type="checkbox"
                                disabled={lanSending || validCount === 0}
                                checked={checked}
                                onChange={() =>
                                  setLanSessionIds((prev) => {
                                    const next = new Set(prev);
                                    if (next.has(s.sessionId)) next.delete(s.sessionId);
                                    else next.add(s.sessionId);
                                    return next;
                                  })
                                }
                              />
                              <span>
                                {s.sessionId} · {validCount} 张有效已选
                              </span>
                            </label>
                          );
                        })}
                      </div>
                    )}
                    <small className="cap-muted" style={{ display: "block", marginTop: 8 }}>
                      已选 {lanSessionIds.size} 个会话 · {lanFrameCount} 张 · 预计 {formatBytes(lanEstBytes)}
                    </small>
                  </>
                )}
              </section>

              <section className="cap-card">
                <h2>2. 配对信息（扫码自动填入或手动输入）</h2>
                {lanReceiverName && (
                  <div className="cap-banner ok" style={{ margin: "0 0 10px" }}>
                    <CheckCircle2 size={14} /> 已配对接收端：{lanReceiverName}（{lanHost || "待填 IP"}:{lanPort}）
                  </div>
                )}
                <div className="cap-stack" style={{ gap: 8 }}>
                  <div className="cap-row">
                    <input
                      value={lanHost}
                      disabled={lanSending}
                      onChange={(e) => setLanHost(e.target.value)}
                      placeholder="桌面端 IP（如 192.168.1.10）"
                    />
                    <input
                      value={lanPort}
                      disabled={lanSending}
                      onChange={(e) => setLanPort(e.target.value)}
                      placeholder="端口"
                      style={{ maxWidth: 110 }}
                    />
                  </div>
                  <div className="cap-row">
                    <input
                      value={lanShortCode}
                      disabled={lanSending}
                      onChange={(e) => setLanShortCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                      placeholder="6 位一次性短码"
                    />
                    <input
                      value={lanSenderName}
                      disabled={lanSending}
                      onChange={(e) => setLanSenderName(e.target.value)}
                      placeholder="本机显示名称（可选）"
                    />
                  </div>
                  <div className="cap-row">
                    <input
                      value={lanToken}
                      disabled={lanSending}
                      onChange={(e) => setLanToken(e.target.value)}
                      placeholder="会话令牌（扫码自动填入或从桌面复制）"
                    />
                  </div>
                  <details>
                    <summary className="cap-muted" style={{ cursor: "pointer" }}>
                      粘贴桌面端配对载荷 JSON
                    </summary>
                    <div className="cap-stack" style={{ gap: 6, marginTop: 6 }}>
                      <textarea
                        rows={3}
                        value={lanRawQr}
                        disabled={lanSending}
                        onChange={(e) => setLanRawQr(e.target.value)}
                        placeholder='{"version":1,"sessionToken":"...","shortCode":"..."}'
                        style={{
                          width: "100%",
                          padding: 8,
                          borderRadius: 8,
                          border: "1px solid var(--border)",
                          background: "#0b1120",
                          color: "var(--text)",
                          fontSize: 12,
                        }}
                      />
                      <button
                        className="cap-secondary"
                        disabled={lanSending || !lanRawQr.trim()}
                        onClick={() => void handleParseLanQr(lanRawQr)}
                      >
                        解析配对 JSON
                      </button>
                    </div>
                  </details>
                </div>

                <div className="cap-row" style={{ marginTop: 12 }}>
                  <button
                    className="cap-primary"
                    style={{ flex: 1 }}
                    disabled={lanSending || lanFrameCount === 0}
                    onClick={() => void handleLanSend()}
                  >
                    <Send size={15} />{" "}
                    {lanSending
                      ? "正在加密发送…"
                      : lanResult?.resumeAvailable
                        ? "断点续传 / 重试发送"
                        : "加密发送至桌面端"}
                  </button>
                  {lanSending && bridge.cancelLanSend && (
                    <button className="cap-secondary" onClick={() => void handleLanCancel()}>
                      取消
                    </button>
                  )}
                </div>

                {lanSending && lanProgress && (
                  <div style={{ marginTop: 10 }}>
                    <div className="cap-progress-track">
                      <div className="cap-progress-bar" style={{ width: `${pct}%` }} />
                    </div>
                    <small className="cap-muted">
                      {lanProgress.message}
                      {lanProgress.totalBytes > 0 &&
                      (lanProgress.stage === "sending" || lanProgress.stage === "verifying")
                        ? ` (${formatBytes(lanProgress.bytesTransferred)} / ${formatBytes(lanProgress.totalBytes)})`
                        : ""}
                      {lanProgress.resumedFromBytes > 0
                        ? ` · 自 ${formatBytes(lanProgress.resumedFromBytes)} 续传`
                        : ""}
                    </small>
                  </div>
                )}

                {lanResult && (
                  <div
                    className={`cap-banner ${
                      lanResult.status === "succeeded"
                        ? "ok"
                        : lanResult.status === "cancelled"
                          ? "warn"
                          : "error"
                    }`}
                    style={{ margin: "12px 0 0" }}
                  >
                    {lanResult.status === "succeeded" ? (
                      <CheckCircle2 size={14} />
                    ) : (
                      <AlertTriangle size={14} />
                    )}{" "}
                    {lanResult.message}
                  </div>
                )}
              </section>
            </div>
          );
        })()}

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

      {lightbox && activeProject && (() => {
        const session = activeProject.sessions.find((s) => s.sessionId === lightbox.sessionId);
        const index = session ? session.frames.findIndex((f) => f.frameId === lightbox.frameId) : -1;
        const frame = session && index >= 0 ? session.frames[index] : null;
        if (!session || !frame) return null;
        const abnormal = frame.state !== "committed";
        const chosen = isFrameDraftSelected(session, frame);
        const go = (delta: number) => {
          const next = session.frames[index + delta];
          if (!next) return;
          setLightboxZoomed(false);
          setLightbox({ sessionId: session.sessionId, frameId: next.frameId });
        };
        return (
          <div className="cap-lightbox" role="dialog" aria-modal="true" aria-label="照片放大查看">
            <div className="cap-lightbox-head">
              <strong>
                {session.sessionId} · #{frame.frameId} ({index + 1}/{session.frames.length})
              </strong>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="cap-icon-btn"
                  disabled={abnormal}
                  onClick={() => setLightboxZoomed((z) => !z)}
                  title={lightboxZoomed ? "还原" : "放大 2x"}
                >
                  {lightboxZoomed ? <ZoomOut size={18} /> : <ZoomIn size={18} />}
                </button>
                <button
                  className="cap-icon-btn"
                  onClick={() => setLightbox(null)}
                  aria-label="关闭预览"
                >
                  <X size={18} />
                </button>
              </div>
            </div>
            <div className="cap-lightbox-stage">
              {abnormal ? (
                <div className="cap-muted" style={{ textAlign: "center", padding: 24 }}>
                  <ImageOff size={32} />
                  <p>
                    {frame.state === "quarantined"
                      ? "文件损坏或写入中断，已安全隔离"
                      : frame.state === "missing"
                        ? "本地原件缺失"
                        : "待恢复帧"}
                  </p>
                  {frame.qualityNote && <small>{frame.qualityNote}</small>}
                </div>
              ) : (
                <LightboxPreview
                  load={bridge.previewImage}
                  fallbackLoad={bridge.thumbnail}
                  sessionId={session.sessionId}
                  frameId={frame.frameId}
                  zoomed={lightboxZoomed}
                  onToggleZoom={() => setLightboxZoomed((z) => !z)}
                />
              )}
            </div>
            <div className="cap-lightbox-meta">
              <span>{frame.width}×{frame.height}</span>
              <span>{formatBytes(frame.byteLen)}</span>
              <span>t={Math.round(frame.tUs / 1000)}ms</span>
              {frame.sharpnessScore != null && (
                <span>清晰度 {frame.sharpnessScore.toFixed(1)}</span>
              )}
              {frame.blurHint && <span className="warn-text">模糊提示</span>}
              {frame.duplicateHint && <span className="warn-text">重复提示</span>}
              {frame.qualityNote && <span>{frame.qualityNote}</span>}
            </div>
            <div className="cap-lightbox-actions">
              <button className="cap-secondary" disabled={index <= 0} onClick={() => go(-1)}>
                <ChevronLeft size={16} /> 上一张
              </button>
              {!abnormal && (
                <button
                  className={chosen ? "cap-primary" : "cap-secondary"}
                  onClick={() => void toggleFrameSelected(session, frame.frameId)}
                >
                  {session.exportedAt
                    ? chosen
                      ? "重选草稿：保留"
                      : "重选草稿：排除"
                    : chosen
                      ? "已保留（点击排除）"
                      : "已排除（点击恢复）"}
                </button>
              )}
              <button
                className="cap-secondary"
                disabled={index >= session.frames.length - 1}
                onClick={() => go(1)}
              >
                下一张 <ChevronRight size={16} />
              </button>
            </div>
          </div>
        );
      })()}
    </div>
  );
};
