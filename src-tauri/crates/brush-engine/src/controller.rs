use serde::{Deserialize, Serialize};

use crate::events::{EngineError, EngineStateSnapshot, EngineStatus};
use crate::snapshot::{EncodedPreviewFrame, PreviewConfig};

/// Acknowledgement returned immediately by control commands (`pause`, `resume`, `cancel`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ControlAck {
    pub accepted: bool,
    pub session_id: String,
    pub status: EngineStatus,
    pub message: String,
    pub state: EngineStateSnapshot,
}

/// Request payload for `set_preview_config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewUpdateRequest {
    pub session_id: String,
    pub enabled: Option<bool>,
    pub max_points: Option<u32>,
    pub max_hz: Option<f32>,
    pub max_bytes: Option<usize>,
    pub sh_degree: Option<u32>,
}

/// Apply a preview configuration patch to an existing config.
pub fn apply_preview_patch(cfg: &mut PreviewConfig, req: &PreviewUpdateRequest) {
    if let Some(enabled) = req.enabled {
        cfg.enabled = enabled;
    }
    if let Some(max_points) = req.max_points {
        cfg.max_points = max_points;
    }
    if let Some(max_hz) = req.max_hz {
        cfg.max_hz = max_hz;
    }
    if let Some(max_bytes) = req.max_bytes {
        cfg.max_bytes = max_bytes;
    }
    if let Some(sh_degree) = req.sh_degree {
        cfg.sh_degree = sh_degree;
    }
    *cfg = cfg.clone().sanitized();
}

/// Check that the requested session matches the currently active session.
pub fn ensure_matching_session<'a>(
    active_sid: Option<&'a str>,
    requested_sid: &str,
) -> Result<&'a str, EngineError> {
    match active_sid {
        Some(sid) if sid == requested_sid => Ok(sid),
        other => Err(EngineError::SessionMismatch {
            expected: other.map(str::to_string),
            actual: requested_sid.to_string(),
        }),
    }
}

/// Outcome of polling the preview buffer for a session.
#[derive(Debug, Clone)]
pub enum PreviewFetchResult {
    /// A newer encoded frame than `last_seen_seq` was available.
    Frame(EncodedPreviewFrame),
    /// No newer frame is available yet (caller should keep previous frame).
    NoNewFrame,
}
