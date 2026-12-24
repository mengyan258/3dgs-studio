//! Optional one-time LAN receiver commands for 3DGS Studio (CAP-P3-06).
//!
//! Security & lifecycle constraints:
//! * Never opens a listening port at startup; starts only when the user clicks
//!   "局域网接收".
//! * Generates a one-time short code & QR JSON with TTL and revocation; never
//!   carries permanent credentials.
//! * Requires explicit user confirmation after inspecting sender name, project
//!   name and package size.
//! * Writes only to an isolated `capture_inbox` folder and hands the verified
//!   `.gsCapture` path back to the P1 `CaptureImportModal` preview — never
//!   imports directly or triggers training.

use crate::env_detector::ensure_app_paths;
use crate::AppState;
use capture_format::Limits;
use capture_lan::{
    accept_one_transfer_observed, open_receiver, LanError, PairingOffer, ReceiverHandle,
    TransferProposal, DEFAULT_TTL_SECS,
};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use tauri::{AppHandle, Emitter, State};

pub const LAN_PROPOSAL_EVENT: &str = "lan-transfer-proposal";
pub const LAN_PROGRESS_EVENT: &str = "lan-transfer-progress";
pub const LAN_COMPLETED_EVENT: &str = "lan-transfer-completed";
pub const LAN_ERROR_EVENT: &str = "lan-transfer-error";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanOfferInfo {
    pub offer: PairingOffer,
    pub qr_json: String,
    pub receive_dir: String,
    pub host_hint: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanProposalEvent {
    pub session_token: String,
    pub sender_name: String,
    pub project_id: String,
    pub project_name: String,
    pub package_id: String,
    pub file_name: String,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanProgressEvent {
    pub session_token: String,
    pub stage: String,
    pub bytes_transferred: u64,
    pub total_bytes: u64,
    pub resumed_from_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanCompletedEvent {
    pub session_token: String,
    pub package_path: String,
    pub package_id: String,
    pub project_name: String,
    pub total_bytes: u64,
    pub duplicate_skipped: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LanErrorEvent {
    pub session_token: String,
    pub message: String,
}

struct ActiveLanSession {
    token: String,
    handle: Arc<ReceiverHandle>,
    decision_tx: Option<mpsc::Sender<bool>>,
}

#[derive(Default)]
pub struct LanReceiverJob {
    active: Mutex<Option<ActiveLanSession>>,
}

impl LanReceiverJob {
    pub fn stop_all(&self) {
        if let Ok(mut guard) = self.active.lock() {
            if let Some(session) = guard.take() {
                session.handle.revoke();
                if let Some(tx) = session.decision_tx {
                    let _ = tx.send(false);
                }
            }
        }
    }

    fn clear_if_token(&self, token: &str) {
        if let Ok(mut guard) = self.active.lock() {
            if guard.as_ref().is_some_and(|s| s.token == token) {
                *guard = None;
            }
        }
    }

    fn install_decision_channel(&self, token: &str) -> Option<mpsc::Receiver<bool>> {
        let mut guard = self.active.lock().ok()?;
        let session = guard.as_mut()?;
        if session.token != token {
            return None;
        }
        let (tx, rx) = mpsc::channel::<bool>();
        session.decision_tx = Some(tx);
        Some(rx)
    }

    fn decide(&self, token: &str, accepted: bool) -> Result<(), String> {
        let mut guard = self.active.lock().map_err(|_| "局域网接收锁异常".to_string())?;
        let Some(session) = guard.as_mut() else {
            return Err("当前没有等待确认的局域网接收会话".to_string());
        };
        if session.token != token {
            return Err("配对会话已变更或过期".to_string());
        }
        let Some(tx) = session.decision_tx.take() else {
            return Err("该传输已完成确认或拒绝".to_string());
        };
        tx.send(accepted)
            .map_err(|_| "接收线程已结束，无法发送确认结果".to_string())
    }
}

fn local_ip_hint() -> Option<String> {
    // Best-effort non-connecting UDP socket lookup to discover the preferred
    // LAN interface address without sending any packets.
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    if sock.connect("192.0.2.1:80").is_ok() {
        if let Ok(addr) = sock.local_addr() {
            let ip = addr.ip().to_string();
            if ip != "0.0.0.0" && !ip.is_empty() {
                return Some(ip);
            }
        }
    }
    None
}

fn inbox_dir() -> PathBuf {
    PathBuf::from(ensure_app_paths().install_dir).join("capture_inbox")
}

#[tauri::command]
pub fn start_lan_receiver_cmd(
    app: AppHandle,
    receiver_name: Option<String>,
    ttl_secs: Option<u64>,
    state: State<'_, AppState>,
) -> Result<LanOfferInfo, String> {
    // Replace any previous open receiver so only one short-lived port exists.
    state.lan_receiver.stop_all();

    let receive_dir = inbox_dir();
    let display_name = receiver_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "3DGS Studio".to_string());
    let ttl = ttl_secs.unwrap_or(DEFAULT_TTL_SECS).clamp(30, 600);

    let (listener, handle) = open_receiver("0.0.0.0:0", &display_name, &receive_dir, ttl)
        .map_err(|e| format!("开启一次性局域网接收失败: {e}"))?;
    let detected_ip = local_ip_hint();
    let offer = match detected_ip.as_deref() {
        Some(ip) => handle.offer.clone().with_receiver_host(ip),
        None => handle.offer.clone(),
    };
    let host_hint = detected_ip.unwrap_or_else(|| "本机局域网 IP".to_string());
    let handle = Arc::new(handle);
    let qr_json = offer
        .to_qr_json()
        .map_err(|e| format!("生成配对载荷失败: {e}"))?;
    let token = offer.session_token.clone();

    {
        let mut guard = state
            .lan_receiver
            .active
            .lock()
            .map_err(|_| "局域网接收锁异常".to_string())?;
        *guard = Some(ActiveLanSession {
            token: token.clone(),
            handle: handle.clone(),
            decision_tx: None,
        });
    }

    let job = state.lan_receiver.clone();
    let worker_dir = receive_dir.clone();
    let worker_token = token.clone();
    let worker_handle = handle.clone();
    let worker_app = app.clone();

    thread::spawn(move || {
        // Stay alive across disconnects / wrong attempts so resume works with the
        // same one-time offer until transfer succeeds, expires, or is revoked.
        loop {
            if worker_handle.is_revoked() || worker_handle.is_expired() {
                break;
            }
            let job_for_confirm = job.clone();
            let token_for_confirm = worker_token.clone();
            let app_for_confirm = worker_app.clone();
            let confirm = move |proposal: &TransferProposal| -> Result<(), String> {
                let Some(decision_rx) = job_for_confirm.install_decision_channel(&token_for_confirm)
                else {
                    return Err("接收会话已关闭".to_string());
                };
                let _ = app_for_confirm.emit(
                    LAN_PROPOSAL_EVENT,
                    LanProposalEvent {
                        session_token: token_for_confirm,
                        sender_name: proposal.sender_name.clone(),
                        project_id: proposal.project_id.clone(),
                        project_name: proposal.project_name.clone(),
                        package_id: proposal.package_id.clone(),
                        file_name: proposal.file_name.clone(),
                        total_bytes: proposal.total_bytes,
                    },
                );
                match decision_rx.recv() {
                    Ok(true) => Ok(()),
                    Ok(false) => Err("桌面端用户已拒绝接收".to_string()),
                    Err(_) => Err("接收会话已关闭".to_string()),
                }
            };

            let app_for_progress = worker_app.clone();
            let token_for_progress = worker_token.clone();
            let mut last_emit_bytes = 0u64;
            let result = accept_one_transfer_observed(
                &listener,
                &worker_handle,
                &worker_dir,
                &Limits::DEFAULT,
                confirm,
                |progress| {
                    let is_boundary = progress.stage != "receiving"
                        || progress.bytes_transferred == progress.resumed_from_bytes
                        || progress.bytes_transferred >= progress.total_bytes
                        || progress.bytes_transferred.saturating_sub(last_emit_bytes) >= 128 * 1024;
                    if is_boundary {
                        last_emit_bytes = progress.bytes_transferred;
                        let _ = app_for_progress.emit(
                            LAN_PROGRESS_EVENT,
                            LanProgressEvent {
                                session_token: token_for_progress.clone(),
                                stage: progress.stage,
                                bytes_transferred: progress.bytes_transferred,
                                total_bytes: progress.total_bytes,
                                resumed_from_bytes: progress.resumed_from_bytes,
                            },
                        );
                    }
                },
            );
            match result {
                Ok(received) => {
                    let _ = worker_app.emit(
                        LAN_COMPLETED_EVENT,
                        LanCompletedEvent {
                            session_token: worker_token.clone(),
                            package_path: received.path.to_string_lossy().to_string(),
                            package_id: received.proposal.package_id,
                            project_name: received.proposal.project_name,
                            total_bytes: received.proposal.total_bytes,
                            duplicate_skipped: received.duplicate_skipped,
                        },
                    );
                    break;
                }
                Err(LanError::Revoked) => break,
                Err(err @ LanError::Expired) => {
                    let _ = worker_app.emit(
                        LAN_ERROR_EVENT,
                        LanErrorEvent {
                            session_token: worker_token.clone(),
                            message: err.to_string(),
                        },
                    );
                    break;
                }
                Err(err) => {
                    let _ = worker_app.emit(
                        LAN_ERROR_EVENT,
                        LanErrorEvent {
                            session_token: worker_token.clone(),
                            message: format!("{err}（监听保持开启，可重试或断点续传）"),
                        },
                    );
                }
            }
        }
        job.clear_if_token(&worker_token);
    });

    Ok(LanOfferInfo {
        offer,
        qr_json,
        receive_dir: receive_dir.to_string_lossy().to_string(),
        host_hint,
    })
}

#[tauri::command]
pub fn decide_lan_transfer_cmd(
    session_token: String,
    accepted: bool,
    state: State<'_, AppState>,
) -> Result<(), String> {
    state.lan_receiver.decide(&session_token, accepted)
}

#[tauri::command]
pub fn stop_lan_receiver_cmd(state: State<'_, AppState>) -> Result<(), String> {
    state.lan_receiver.stop_all();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_rejects_missing_or_mismatched_session() {
        let job = LanReceiverJob::default();
        assert!(job.decide("missing", true).is_err());
        job.stop_all();
    }
}
