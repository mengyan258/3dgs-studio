import React, { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import QRCode from "qrcode";
import { AlertTriangle, CheckCircle2, Copy, LoaderCircle, Wifi, X } from "lucide-react";
import { formatBytes } from "../utils/splatViewerUtils";

interface LanOffer {
  version: number;
  sessionToken: string;
  shortCode: string;
  receiverName: string;
  receiverHost?: string | null;
  port: number;
  expiresAtUnix: number;
}

interface LanOfferInfo {
  offer: LanOffer;
  qrJson: string;
  receiveDir: string;
  hostHint: string;
}

interface LanProposalEvent {
  sessionToken: string;
  senderName: string;
  projectId: string;
  projectName: string;
  packageId: string;
  fileName: string;
  totalBytes: number;
}

interface LanProgressEvent {
  sessionToken: string;
  stage: string;
  bytesTransferred: number;
  totalBytes: number;
  resumedFromBytes: number;
}

interface LanCompletedEvent {
  sessionToken: string;
  packagePath: string;
  packageId: string;
  projectName: string;
  totalBytes: number;
  duplicateSkipped: boolean;
}

interface LanErrorEvent {
  sessionToken: string;
  message: string;
}

interface LanReceiveModalProps {
  onClose: () => void;
  onReceived: (packagePath: string) => void;
  onSystemLog: (line: string) => void;
}

export const LanReceiveModal: React.FC<LanReceiveModalProps> = ({
  onClose,
  onReceived,
  onSystemLog,
}) => {
  const [info, setInfo] = useState<LanOfferInfo | null>(null);
  const [qrSvg, setQrSvg] = useState<string>("");
  const [remainingSecs, setRemainingSecs] = useState<number>(0);
  const [copiedLabel, setCopiedLabel] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [proposal, setProposal] = useState<LanProposalEvent | null>(null);
  const [progress, setProgress] = useState<LanProgressEvent | null>(null);
  const [receiving, setReceiving] = useState(false);
  const [completed, setCompleted] = useState<LanCompletedEvent | null>(null);
  const [error, setError] = useState<string | null>(null);
  const tokenRef = useRef<string | null>(null);

  const copyText = (text: string, label: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedLabel(label);
      window.setTimeout(() => setCopiedLabel(null), 1600);
    });
  };

  useEffect(() => {
    if (!info) {
      setQrSvg("");
      setRemainingSecs(0);
      return;
    }
    let cancelled = false;
    void QRCode.toString(info.qrJson, {
      type: "svg",
      errorCorrectionLevel: "M",
      margin: 2,
      width: 196,
      color: { dark: "#0f172a", light: "#ffffff" },
    })
      .then((svg) => {
        if (!cancelled) setQrSvg(svg);
      })
      .catch(() => {
        if (!cancelled) setQrSvg("");
      });
    const tick = () => {
      const left = Math.max(0, info.offer.expiresAtUnix - Math.floor(Date.now() / 1000));
      setRemainingSecs(left);
    };
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [info]);

  const stopReceiver = async () => {
    try {
      await invoke("stop_lan_receiver_cmd");
    } catch {
      // Ignore cleanup errors.
    }
    tokenRef.current = null;
  };

  useEffect(() => {
    let unlisteners: Array<() => void> = [];
    let disposed = false;

    const bind = async () => {
      const u1 = await listen<LanProposalEvent>("lan-transfer-proposal", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setProposal(ev.payload);
        setError(null);
      });
      const u2 = await listen<LanProgressEvent>("lan-transfer-progress", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setReceiving(true);
        setProgress(ev.payload);
      });
      const u3 = await listen<LanCompletedEvent>("lan-transfer-completed", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setReceiving(false);
        setProposal(null);
        setProgress(null);
        setCompleted(ev.payload);
        onSystemLog(
          `[LAN] 已接收采集包 ${ev.payload.packageId}（项目「${ev.payload.projectName}」），未自动入库或训练。`
        );
      });
      const u4 = await listen<LanErrorEvent>("lan-transfer-error", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setReceiving(false);
        setProposal(null);
        setProgress(null);
        setError(ev.payload.message);
      });
      if (disposed) {
        u1();
        u2();
        u3();
        u4();
      } else {
        unlisteners = [u1, u2, u3, u4];
      }
    };
    void bind();

    return () => {
      disposed = true;
      for (const fn of unlisteners) fn();
      void stopReceiver();
    };
  }, [onSystemLog]);

  const handleStart = async () => {
    setStarting(true);
    setError(null);
    setCompleted(null);
    setProposal(null);
    try {
      const next = await invoke<LanOfferInfo>("start_lan_receiver_cmd", {
        receiverName: "3DGS Studio",
        ttlSecs: 180,
      });
      tokenRef.current = next.offer.sessionToken;
      setInfo(next);
      onSystemLog(
        `[LAN] 已开启一次性接收监听 ${next.hostHint}:${next.offer.port}（短码 ${next.offer.shortCode}，180 秒后过期）`
      );
    } catch (err) {
      setError(String(err));
    } finally {
      setStarting(false);
    }
  };

  const handleDecision = async (accepted: boolean) => {
    if (!proposal) return;
    try {
      await invoke("decide_lan_transfer_cmd", {
        sessionToken: proposal.sessionToken,
        accepted,
      });
      if (accepted) {
        setReceiving(true);
      } else {
        setProposal(null);
        setError("已拒绝本次接收，未写入任何素材。");
      }
    } catch (err) {
      setError(String(err));
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="lan-recv-title">
      <div className="modal-card capture-import-modal">
        <div className="modal-header">
          <h3 id="lan-recv-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Wifi size={18} /> 局域网接收（可选 · 一次性配对）
          </h3>
          <button
            className="icon-btn"
            onClick={() => {
              void stopReceiver();
              onClose();
            }}
            aria-label="关闭局域网接收弹窗"
          >
            <X size={16} />
          </button>
        </div>

        <p className="modal-desc">
          默认关闭且不常驻监听端口。接收完成后仅保存到隔离目录，不会自动入库或启动训练；你可以继续通过同一采集包导入预览检查后再确认。关闭窗口即撤销配对码。
        </p>

        {!info && !completed && (
          <button className="primary-btn" disabled={starting} onClick={() => void handleStart()}>
            {starting ? <LoaderCircle size={14} className="loading-spin" /> : <Wifi size={14} />}
            {starting ? "正在开启监听…" : "开启一次性接收"}
          </button>
        )}

        {info && !completed && (
          <div className="capture-plan-panel">
            <div style={{ display: "flex", gap: 16, alignItems: "flex-start", flexWrap: "wrap" }}>
              {qrSvg && (
                <div
                  style={{
                    background: "#ffffff",
                    padding: 8,
                    borderRadius: 10,
                    lineHeight: 0,
                    flexShrink: 0,
                  }}
                  aria-label="一次性配对二维码"
                  dangerouslySetInnerHTML={{ __html: qrSvg }}
                />
              )}
              <div style={{ flex: 1, minWidth: 180, display: "flex", flexDirection: "column", gap: 8 }}>
                <div>
                  <span className="muted" style={{ display: "block", fontSize: 12 }}>6 位一次性短码</span>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <strong style={{ fontSize: 22, letterSpacing: 4 }}>{info.offer.shortCode}</strong>
                    <button
                      type="button"
                      className="icon-btn"
                      title="复制短码"
                      onClick={() => copyText(info.offer.shortCode, "短码")}
                    >
                      <Copy size={13} />
                    </button>
                  </div>
                </div>
                <div>
                  <span className="muted" style={{ display: "block", fontSize: 12 }}>监听地址（IP:端口）</span>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <strong className="mono">
                      {info.hostHint}:{info.offer.port}
                    </strong>
                    <button
                      type="button"
                      className="icon-btn"
                      title="复制地址"
                      onClick={() => copyText(`${info.hostHint}:${info.offer.port}`, "地址")}
                    >
                      <Copy size={13} />
                    </button>
                  </div>
                </div>
                <div>
                  <span className="muted" style={{ display: "block", fontSize: 12 }}>
                    会话令牌（手动配对需填写）· 剩余 {remainingSecs}s
                  </span>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <code style={{ fontSize: 11, wordBreak: "break-all" }}>{info.offer.sessionToken}</code>
                    <button
                      type="button"
                      className="icon-btn"
                      title="复制令牌"
                      onClick={() => copyText(info.offer.sessionToken, "令牌")}
                    >
                      <Copy size={13} />
                    </button>
                  </div>
                </div>
                {copiedLabel && (
                  <small style={{ color: "#4ade80" }}>已复制{copiedLabel}</small>
                )}
              </div>
            </div>
            <details style={{ marginTop: 8 }}>
              <summary className="muted" style={{ fontSize: 12, cursor: "pointer" }}>
                查看/复制原始配对载荷 JSON（备用手动粘贴）
              </summary>
              <div className="field" style={{ marginTop: 6 }}>
                <textarea readOnly rows={3} value={info.qrJson} className="mono" style={{ fontSize: 11 }} />
                <button
                  type="button"
                  className="secondary-btn"
                  style={{ marginTop: 4 }}
                  onClick={() => copyText(info.qrJson, "配对 JSON")}
                >
                  <Copy size={13} /> 复制配对 JSON
                </button>
              </div>
            </details>
            {remainingSecs === 0 && (
              <div className="capture-import-alert error" style={{ marginTop: 8 }}>
                <AlertTriangle size={14} /> 配对码已过期，请重新开启一次性接收。
                <button className="secondary-btn" onClick={() => void handleStart()}>
                  重新生成
                </button>
              </div>
            )}
          </div>
        )}

        {proposal && (
          <div className="capture-plan-panel">
            <div className="capture-import-alert ok">
              收到发送请求：<strong>{proposal.senderName}</strong> → 项目「{proposal.projectName}」（
              {formatBytes(proposal.totalBytes)}）
            </div>
            <div className="capture-modal-footer">
              <button className="secondary-btn" onClick={() => void handleDecision(false)}>
                拒绝
              </button>
              <button className="primary-btn" onClick={() => void handleDecision(true)}>
                确认接收
              </button>
            </div>
          </div>
        )}

        {receiving && (
          <div className="asset-import-status" role="status">
            <strong style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <LoaderCircle size={14} className="loading-spin" />{" "}
              {progress?.stage === "verifying"
                ? "正在校验 SHA-256 与采集包结构…"
                : "正在通过 AES-256-GCM 认证接收…"}
            </strong>
            {progress && progress.totalBytes > 0 && (
              <div style={{ marginTop: 6 }}>
                <div
                  style={{
                    height: 8,
                    borderRadius: 999,
                    background: "rgba(255,255,255,0.1)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, Math.round((progress.bytesTransferred / progress.totalBytes) * 100))}%`,
                      height: "100%",
                      background: "#38bdf8",
                      transition: "width 120ms ease",
                    }}
                  />
                </div>
                <small className="muted">
                  {formatBytes(progress.bytesTransferred)} / {formatBytes(progress.totalBytes)}
                  {progress.resumedFromBytes > 0
                    ? `（自 ${formatBytes(progress.resumedFromBytes)} 处断点续传）`
                    : ""}
                </small>
              </div>
            )}
          </div>
        )}

        {error && (
          <div className="capture-import-alert error" role="alert">
            <AlertTriangle size={14} /> {error}
          </div>
        )}

        {completed && (
          <div className="capture-plan-panel">
            <div className="capture-import-alert ok" role="status">
              <CheckCircle2 size={15} /> 已校验接收包「{completed.packageId}」（
              {formatBytes(completed.totalBytes)}）{completed.duplicateSkipped ? "（重复包已跳过重传）" : ""}。
            </div>
            <div className="capture-modal-footer">
              <button
                className="secondary-btn"
                onClick={() => {
                  void stopReceiver();
                  onClose();
                }}
              >
                稍后手动导入
              </button>
              <button
                className="primary-btn"
                onClick={() => {
                  void stopReceiver();
                  onReceived(completed.packagePath);
                }}
              >
                进入导入预览
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
