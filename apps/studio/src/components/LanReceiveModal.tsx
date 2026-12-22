import React, { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { AlertTriangle, CheckCircle2, LoaderCircle, Wifi, X } from "lucide-react";
import { formatBytes } from "../utils/splatViewerUtils";

interface LanOffer {
  version: number;
  sessionToken: string;
  shortCode: string;
  receiverName: string;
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
  const [starting, setStarting] = useState(false);
  const [proposal, setProposal] = useState<LanProposalEvent | null>(null);
  const [receiving, setReceiving] = useState(false);
  const [completed, setCompleted] = useState<LanCompletedEvent | null>(null);
  const [error, setError] = useState<string | null>(null);
  const tokenRef = useRef<string | null>(null);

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
      const u2 = await listen<LanCompletedEvent>("lan-transfer-completed", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setReceiving(false);
        setProposal(null);
        setCompleted(ev.payload);
        onSystemLog(
          `[LAN] 已接收采集包 ${ev.payload.packageId}（项目「${ev.payload.projectName}」），未自动入库或训练。`
        );
      });
      const u3 = await listen<LanErrorEvent>("lan-transfer-error", (ev) => {
        if (disposed || ev.payload.sessionToken !== tokenRef.current) return;
        setReceiving(false);
        setProposal(null);
        setError(ev.payload.message);
      });
      if (disposed) {
        u1();
        u2();
        u3();
      } else {
        unlisteners = [u1, u2, u3];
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
            <div className="capture-plan-grid">
              <div>
                <span className="muted">6 位一次性短码</span>
                <strong style={{ fontSize: 20, letterSpacing: 4 }}>{info.offer.shortCode}</strong>
              </div>
              <div>
                <span className="muted">监听地址</span>
                <strong className="mono">
                  {info.hostHint}:{info.offer.port}
                </strong>
              </div>
            </div>
            <div className="field">
              <label>配对载荷（不含永久凭据，供扫码或手动粘贴）</label>
              <textarea readOnly rows={3} value={info.qrJson} className="mono" style={{ fontSize: 11 }} />
            </div>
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
              <LoaderCircle size={14} className="loading-spin" /> 正在通过 AES-256-GCM 认证接收并校验完整性…
            </strong>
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
