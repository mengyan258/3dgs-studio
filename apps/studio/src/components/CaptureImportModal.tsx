import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  CheckCircle2,
  FolderOpen,
  LoaderCircle,
  Smartphone,
  X,
} from "lucide-react";
import {
  CaptureImportPlan,
  CaptureImportProgressEvent,
  CaptureImportResult,
  CaptureSessionDisposition,
} from "../types";
import { formatBytes } from "../utils/splatViewerUtils";

const PROGRESS_EVENT = "capture-import-progress";

interface CaptureImportModalProps {
  projectDir: string;
  initialPackagePath?: string | null;
  onClose: () => void;
  onImported: (result: CaptureImportResult) => Promise<void> | void;
  onSystemLog: (line: string) => void;
}

interface ParsedCaptureError {
  code: string | null;
  summary: string;
  detail: string;
  suggestion: string;
}

const DISPOSITION_LABELS: Record<CaptureSessionDisposition, { text: string; tone: string }> = {
  new: { text: "新增", tone: "tag-ok" },
  duplicate: { text: "已导入（跳过）", tone: "tag-muted" },
  conflict: { text: "冲突（中止）", tone: "tag-error" },
  deletedEarlier: { text: "此前已删除", tone: "tag-warn" },
};

function makeOperationId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `cap_${crypto.randomUUID()}`;
  }
  return `cap_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function parseCaptureError(raw: unknown): ParsedCaptureError {
  const message = String(raw);
  if (message.includes("CAPTURE_IMPORT_CANCELLED")) {
    return {
      code: "CAPTURE_IMPORT_CANCELLED",
      summary: "操作已取消",
      detail: message,
      suggestion: "未写入任何批次或项目记录，原采集包保持不变，可重新选择或再次导入。",
    };
  }
  if (message.includes("CAPTURE_IMPORT_CONFLICT")) {
    return {
      code: "CAPTURE_IMPORT_CONFLICT",
      summary: "检测到同名会话内容冲突，已中止整次导入",
      detail: message,
      suggestion: "请保留原包，并在手机端为补拍或重选内容导出新的会话 ID，或将冲突包导入新项目。",
    };
  }
  if (message.includes("CAPTURE_IMPORT_DELETED")) {
    return {
      code: "CAPTURE_IMPORT_DELETED",
      summary: "包含此前已删除的会话",
      detail: message,
      suggestion: "默认不会自动复活已删除素材。如需重新导入，请先在预览列表中显式勾选对应会话。",
    };
  }
  if (message.includes("CAPTURE_IMPORT_CHANGED")) {
    return {
      code: "CAPTURE_IMPORT_CHANGED",
      summary: "预览后采集包文件发生变化",
      detail: message,
      suggestion: "请重新选择并检查该采集包，确认内容稳定后再执行导入。",
    };
  }
  if (message.includes("CAPTURE_IMPORT_NO_SPACE")) {
    return {
      code: "CAPTURE_IMPORT_NO_SPACE",
      summary: "项目所在磁盘可用空间不足",
      detail: message,
      suggestion: "请清理磁盘空间后重试，原采集包与现有项目记录均未修改。",
    };
  }
  return {
    code: null,
    summary: "采集包校验或导入失败",
    detail: message,
    suggestion: "原采集包未被修改，项目内也未写入半成品批次。请确认文件完整且符合 v1 格式规范。",
  };
}

function phaseLabel(event: CaptureImportProgressEvent | null, busyMode: "plan" | "import" | null): string {
  const phase = event?.phase;
  if (phase === "checking") return busyMode === "plan" ? "正在扫描并校验采集包…" : "正在复核采集包完整性…";
  if (phase === "copying") return "正在复制照片到项目目录…";
  if (phase === "registering") return "正在写入项目数据库（事务提交中，禁止取消）…";
  if (phase === "completed") return "导入已完成，正在刷新项目批次…";
  return busyMode === "plan" ? "正在扫描并校验采集包…" : "正在准备导入…";
}

export const CaptureImportModal: React.FC<CaptureImportModalProps> = ({
  projectDir,
  initialPackagePath,
  onClose,
  onImported,
  onSystemLog,
}) => {
  const [packagePath, setPackagePath] = useState(initialPackagePath ?? "");
  const [plan, setPlan] = useState<CaptureImportPlan | null>(null);
  const [reimportIds, setReimportIds] = useState<Set<string>>(new Set());
  const [busyMode, setBusyMode] = useState<"plan" | "import" | null>(null);
  const [progress, setProgress] = useState<CaptureImportProgressEvent | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [errorInfo, setErrorInfo] = useState<ParsedCaptureError | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const activeOpIdRef = useRef<string | null>(null);
  const mountedProjectRef = useRef(projectDir);
  const isMountedRef = useRef(true);
  const autoPlannedRef = useRef(false);

  const cancelActiveIfAny = useCallback(async () => {
    const opId = activeOpIdRef.current;
    if (!opId) return;
    try {
      await invoke<boolean>("cancel_capture_import_cmd", { operationId: opId });
    } catch {
      // Ignore cancellation errors during unmount or completion race.
    }
  }, []);

  useEffect(() => {
    mountedProjectRef.current = projectDir;
  }, [projectDir]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      void cancelActiveIfAny();
    };
  }, [cancelActiveIfAny]);

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let disposed = false;

    listen<CaptureImportProgressEvent>(PROGRESS_EVENT, (event) => {
      if (disposed || !isMountedRef.current) return;
      const payload = event.payload;
      if (payload.projectDir !== mountedProjectRef.current) return;
      if (!activeOpIdRef.current || payload.operationId !== activeOpIdRef.current) return;
      setProgress(payload);
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {
        // Fallback: UI still receives completion/failure from command return value.
      });

    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, []);

  const runPlan = useCallback(
    async (selectedPath: string) => {
      const trimmed = selectedPath.trim();
      if (!trimmed || activeOpIdRef.current) return;
      const opId = makeOperationId();
      const targetProject = projectDir;
      activeOpIdRef.current = opId;
      setBusyMode("plan");
      setCancelling(false);
      setPlan(null);
      setReimportIds(new Set());
      setErrorInfo(null);
      setStatusNote(null);
      setProgress({
        operationId: opId,
        projectDir: targetProject,
        mode: "plan",
        phase: "checking",
        processedFiles: 0,
        totalFiles: null,
        currentFile: null,
      });

      try {
        const nextPlan = await invoke<CaptureImportPlan>("plan_capture_import_cmd", {
          projectDir: targetProject,
          packagePath: trimmed,
          operationId: opId,
        });
        if (!isMountedRef.current || mountedProjectRef.current !== targetProject) return;
        if (activeOpIdRef.current !== opId) return;
        setPlan(nextPlan);
        onSystemLog(
          `[Capture] 已检查采集包 ${nextPlan.packageId}（项目「${nextPlan.projectName}」）：${nextPlan.sessionCount} 个会话，${nextPlan.frameCount} 张照片`
        );
      } catch (err) {
        if (!isMountedRef.current || mountedProjectRef.current !== targetProject) return;
        if (activeOpIdRef.current !== opId) return;
        const parsed = parseCaptureError(err);
        setErrorInfo(parsed);
        onSystemLog(`[Capture] ${parsed.summary}: ${parsed.detail}`);
      } finally {
        if (activeOpIdRef.current === opId) {
          activeOpIdRef.current = null;
          if (isMountedRef.current) {
            setBusyMode(null);
            setCancelling(false);
          }
        }
      }
    },
    [projectDir, onSystemLog]
  );

  useEffect(() => {
    if (initialPackagePath && !autoPlannedRef.current) {
      autoPlannedRef.current = true;
      setPackagePath(initialPackagePath);
      void runPlan(initialPackagePath);
    }
  }, [initialPackagePath, runPlan]);

  const handlePickPackage = async () => {
    if (busyMode) return;
    const selected = await open({
      multiple: false,
      title: "选择手机采集包 (.gsCapture)",
      filters: [
        { name: "3DGS Capture Package", extensions: ["gsCapture", "gscapture", "GSCAPTURE"] },
        { name: "All Files", extensions: ["*"] },
      ],
    });
    if (typeof selected === "string" && selected.trim()) {
      setPackagePath(selected);
      await runPlan(selected);
    }
  };

  const handleConfirmImport = async () => {
    if (!plan || !packagePath.trim() || activeOpIdRef.current) return;
    const opId = makeOperationId();
    const targetProject = projectDir;
    const selectedReimports = Array.from(reimportIds);
    activeOpIdRef.current = opId;
    setBusyMode("import");
    setCancelling(false);
    setErrorInfo(null);
    setStatusNote(null);
    setProgress({
      operationId: opId,
      projectDir: targetProject,
      mode: "import",
      phase: "checking",
      processedFiles: 0,
      totalFiles: null,
      currentFile: null,
    });

    try {
      const result = await invoke<CaptureImportResult>("import_capture_package_cmd", {
        projectDir: targetProject,
        packagePath: packagePath.trim(),
        operationId: opId,
        expectedFingerprint: plan.fingerprint,
        reimportSessions: selectedReimports,
      });
      if (!isMountedRef.current || mountedProjectRef.current !== targetProject) return;
      if (activeOpIdRef.current !== opId) return;
      setProgress({
        operationId: opId,
        projectDir: targetProject,
        mode: "import",
        phase: "completed",
        processedFiles: result.frameCount,
        totalFiles: result.frameCount,
        currentFile: null,
      });
      await onImported(result);
      if (!isMountedRef.current) return;
      if (result.batches.length === 0) {
        setStatusNote(`全部 ${result.skipped.length} 个会话已存在，本次未新增批次。`);
      } else {
        onClose();
      }
    } catch (err) {
      if (!isMountedRef.current || mountedProjectRef.current !== targetProject) return;
      if (activeOpIdRef.current !== opId) return;
      const parsed = parseCaptureError(err);
      setErrorInfo(parsed);
      onSystemLog(`[Capture Error] ${parsed.summary}: ${parsed.detail}`);
    } finally {
      if (activeOpIdRef.current === opId) {
        activeOpIdRef.current = null;
        if (isMountedRef.current) {
          setBusyMode(null);
          setCancelling(false);
        }
      }
    }
  };

  const handleCancelOperation = async () => {
    const opId = activeOpIdRef.current;
    if (!opId || cancelling) return;
    setCancelling(true);
    try {
      await invoke<boolean>("cancel_capture_import_cmd", { operationId: opId });
    } catch {
      setCancelling(false);
    }
  };

  const toggleReimportSession = (sessionId: string) => {
    setReimportIds((prev) => {
      const next = new Set(prev);
      if (next.has(sessionId)) next.delete(sessionId);
      else next.add(sessionId);
      return next;
    });
  };

  const selectedBytes = useMemo(() => {
    if (!plan) return 0;
    return plan.sessions.reduce((sum, s) => {
      if (s.disposition === "new") return sum + s.fileBytes;
      if (s.disposition === "deletedEarlier" && reimportIds.has(s.sessionId)) return sum + s.fileBytes;
      return sum;
    }, 0);
  }, [plan, reimportIds]);

  const toImportCount = useMemo(() => {
    if (!plan) return 0;
    return plan.newSessionCount + reimportIds.size;
  }, [plan, reimportIds]);

  const hasConflict = (plan?.conflictSessionCount ?? 0) > 0;
  const insufficientSpace =
    plan != null &&
    plan.availableBytes != null &&
    selectedBytes > 0 &&
    selectedBytes > plan.availableBytes;
  const allDuplicate =
    plan != null &&
    plan.newSessionCount === 0 &&
    plan.conflictSessionCount === 0 &&
    plan.deletedSessionCount === 0;
  const canConfirm =
    !busyMode &&
    plan != null &&
    !hasConflict &&
    !insufficientSpace &&
    toImportCount > 0;
  const canCancelCurrentOp =
    busyMode !== null &&
    progress?.phase !== "registering" &&
    progress?.phase !== "completed";

  const progressPercent =
    progress?.totalFiles && progress.totalFiles > 0
      ? Math.min(100, Math.floor((progress.processedFiles / progress.totalFiles) * 100))
      : null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="capture-import-title"
    >
      <div className="modal-card capture-import-modal">
        <div className="modal-header">
          <h3 id="capture-import-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Smartphone size={18} /> 导入手机采集包 (.gsCapture)
          </h3>
          <button
            className="icon-btn"
            onClick={() => {
              if (busyMode && canCancelCurrentOp) void handleCancelOperation();
              onClose();
            }}
            disabled={progress?.phase === "registering"}
            aria-label="关闭采集包导入弹窗"
          >
            <X size={16} />
          </button>
        </div>

        <p className="modal-desc">
          始终以复制方式导入项目内部目录，不会修改或引用原始采集包；每个新会话会生成一个独立素材批次，可继续用于筛图、Mask、COLMAP / VGGT 重建和训练。
        </p>

        <div className="field">
          <label>采集包文件</label>
          <div className="input-with-btn">
            <input
              value={packagePath}
              disabled={busyMode !== null}
              onChange={(e) => {
                setPackagePath(e.target.value);
                setPlan(null);
                setErrorInfo(null);
                setStatusNote(null);
              }}
              placeholder="选择 .gsCapture 文件路径…"
            />
            <button onClick={handlePickPackage} disabled={busyMode !== null} title="浏览文件">
              <FolderOpen size={14} />
            </button>
            <button
              className="mini-btn"
              onClick={() => void runPlan(packagePath)}
              disabled={busyMode !== null || !packagePath.trim()}
            >
              重新检查
            </button>
          </div>
        </div>

        {busyMode && (
          <div className="asset-import-status" role="status" aria-live="polite">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <strong style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <LoaderCircle size={14} className="loading-spin" />
                {cancelling ? "正在取消…" : phaseLabel(progress, busyMode)}
              </strong>
              {canCancelCurrentOp && (
                <button className="mini-btn" onClick={() => void handleCancelOperation()} disabled={cancelling}>
                  取消
                </button>
              )}
            </div>
            {progress?.totalFiles != null && (
              <span>
                已处理 {progress.processedFiles.toLocaleString()} / {progress.totalFiles.toLocaleString()} 个文件
              </span>
            )}
            {progress?.currentFile && (
              <span className="asset-import-file" title={progress.currentFile}>
                {progress.currentFile}
              </span>
            )}
            <div
              className="progress-track"
              role="progressbar"
              aria-label="采集包导入进度"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progressPercent ?? undefined}
            >
              <div
                className={`progress-fill ${progressPercent === null ? "indeterminate" : ""}`}
                style={progressPercent === null ? undefined : { width: `${progressPercent}%` }}
              />
            </div>
          </div>
        )}

        {errorInfo && (
          <div className="capture-import-alert error" role="alert">
            <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <AlertTriangle size={15} />
              {errorInfo.summary}
              {errorInfo.code && <span className="badge">{errorInfo.code}</span>}
            </div>
            <div className="capture-import-alert-detail">{errorInfo.detail}</div>
            <div className="capture-import-alert-tip">建议：{errorInfo.suggestion}</div>
          </div>
        )}

        {statusNote && (
          <div className="capture-import-alert ok" role="status">
            <CheckCircle2 size={15} /> {statusNote}
          </div>
        )}

        {plan && (
          <div className="capture-plan-panel">
            <div className="capture-plan-grid">
              <div>
                <span className="muted">来源项目</span>
                <strong title={plan.projectId}>
                  {plan.projectName || "未命名项目"} <small className="muted">({plan.projectId})</small>
                </strong>
              </div>
              <div>
                <span className="muted">采集包 ID</span>
                <strong>{plan.packageId}</strong>
              </div>
              <div>
                <span className="muted">会话 / 照片</span>
                <strong>
                  {plan.sessionCount} 个会话 · {plan.frameCount} 张照片
                </strong>
              </div>
              <div>
                <span className="muted">预计占用 / 可用空间</span>
                <strong className={insufficientSpace ? "error-text" : undefined}>
                  {formatBytes(selectedBytes)} /{" "}
                  {plan.availableBytes != null ? formatBytes(plan.availableBytes) : "未知"}
                </strong>
              </div>
            </div>

            {hasConflict && (
              <div className="capture-import-alert error" role="alert">
                <AlertTriangle size={14} /> 存在 {plan.conflictSessionCount} 个冲突会话，已禁止本次导入，现有批次与原包均不会被修改。
              </div>
            )}
            {insufficientSpace && (
              <div className="capture-import-alert error" role="alert">
                <AlertTriangle size={14} /> 项目磁盘剩余空间不足以容纳所选会话，请清理空间后重试。
              </div>
            )}
            {allDuplicate && (
              <div className="capture-import-alert ok" role="status">
                <CheckCircle2 size={14} /> 所有会话均已导入过，无需重复写入。
              </div>
            )}

            <div className="capture-session-list">
              <div className="capture-session-head">
                <span>会话 ID</span>
                <span>照片</span>
                <span>大小</span>
                <span>处置</span>
                <span>操作</span>
              </div>
              {plan.sessions.map((session) => {
                const badge = DISPOSITION_LABELS[session.disposition];
                const checked = reimportIds.has(session.sessionId);
                return (
                  <div key={session.sessionId} className="capture-session-row">
                    <span className="mono">{session.sessionId}</span>
                    <span>{session.frameCount}</span>
                    <span>{formatBytes(session.fileBytes)}</span>
                    <span>
                      <span className={`badge ${badge.tone}`}>{badge.text}</span>
                      {session.batchId && (
                        <small className="muted" style={{ marginLeft: 4 }}>
                          ({session.batchId})
                        </small>
                      )}
                    </span>
                    <span>
                      {session.disposition === "deletedEarlier" ? (
                        <label className="capture-reimport-check">
                          <input
                            type="checkbox"
                            disabled={busyMode !== null}
                            checked={checked}
                            onChange={() => toggleReimportSession(session.sessionId)}
                          />
                          显式重导
                        </label>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="capture-modal-footer">
          <button
            className="secondary-btn"
            onClick={() => {
              if (busyMode && canCancelCurrentOp) void handleCancelOperation();
              onClose();
            }}
            disabled={progress?.phase === "registering"}
          >
            {allDuplicate ? "关闭" : "取消"}
          </button>
          <button
            className="primary-btn"
            disabled={!canConfirm}
            onClick={() => void handleConfirmImport()}
          >
            {busyMode === "import" ? (
              <>
                <LoaderCircle size={14} className="loading-spin" /> 正在导入…
              </>
            ) : (
              <>确认导入{toImportCount > 0 ? ` (${toImportCount} 个会话)` : ""}</>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
