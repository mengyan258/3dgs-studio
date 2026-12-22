//! Photo quality hints shared algorithmically with Studio's
//! `analyze_batch_media_quality` (Laplacian variance sharpness + 9x8 dHash
//! near-duplicate detection, CAP-P2-03).
//!
//! Blur detection only writes advisory hints — it never deletes or modifies
//! original image bytes, and any frame can be re-selected by the user.

use std::path::Path;

use image::GenericImageView;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::store::{CaptureStore, FrameState};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionQualitySummary {
    pub session_id: String,
    pub analyzed_count: usize,
    pub blur_hint_count: usize,
    pub duplicate_hint_count: usize,
    pub low_texture_count: usize,
    pub corrupt_count: usize,
    pub sharpness_threshold: f64,
}

/// Pure sharpness & dHash computation aligned with Studio's
/// `compute_sharpness_and_dhash`.
pub fn compute_sharpness_and_dhash(path: &Path) -> Option<(u32, u32, f64, u64)> {
    let img = image::open(path).ok()?;
    let (w, h) = img.dimensions();
    let max_side = 512u32;
    let scaled = if w.max(h) > max_side {
        img.resize(max_side, max_side, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let gray = scaled.to_luma8();
    let gw = gray.width() as usize;
    let gh = gray.height() as usize;
    let raw = gray.as_raw();

    // Laplacian variance for sharpness.
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0.0f64;
    if gw >= 3 && gh >= 3 {
        for y in 1..(gh - 1) {
            let row = y * gw;
            for x in 1..(gw - 1) {
                let c = raw[row + x] as f64;
                let lap = raw[row - gw + x] as f64
                    + raw[row + gw + x] as f64
                    + raw[row + x - 1] as f64
                    + raw[row + x + 1] as f64
                    - 4.0 * c;
                sum += lap;
                sum_sq += lap * lap;
                cnt += 1.0;
            }
        }
    }
    let var = if cnt > 0.0 {
        let mean = sum / cnt;
        (sum_sq / cnt - mean * mean).max(0.0)
    } else {
        0.0
    };

    // 9x8 dHash for near-duplicate detection.
    let small = image::imageops::resize(&gray, 9, 8, image::imageops::FilterType::Triangle);
    let sraw = small.as_raw();
    let mut hash = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            if sraw[y * 9 + x] > sraw[y * 9 + x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    Some((w, h, var, hash))
}

/// Runs advisory quality analysis on all committed frames of `session_id`.
/// Does not mutate original JPEG bytes or auto-delete any frame.
pub fn analyze_session_quality(
    store: &CaptureStore,
    session_id: &str,
) -> Result<SessionQualitySummary, String> {
    let frames = store.list_frames(session_id)?;
    let committed: Vec<_> = frames
        .into_iter()
        .filter(|f| f.state == FrameState::Committed)
        .collect();

    let mut scores = Vec::new();
    let mut computed = Vec::with_capacity(committed.len());
    for frame in &committed {
        let abs = store.abs_path(&frame.rel_path);
        if let Some((w, h, sharp, dh)) = compute_sharpness_and_dhash(&abs) {
            scores.push(sharp);
            computed.push((frame.frame_id.clone(), Some((w, h, sharp, dh))));
        } else {
            computed.push((frame.frame_id.clone(), None));
        }
    }

    let mut sorted = scores;
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if sorted.is_empty() {
        100.0
    } else {
        sorted[sorted.len() / 2]
    };
    let blur_threshold = (median * 0.35).max(12.0);

    let mut conn = store.conn()?;
    let tx = conn.transaction().map_err(|e| format!("开启质检事务失败: {e}"))?;
    let mut prev_keep_dhash: Option<u64> = None;
    let mut blur_hint_count = 0usize;
    let mut duplicate_hint_count = 0usize;
    let mut low_texture_count = 0usize;
    let mut corrupt_count = 0usize;

    for (frame_id, info_opt) in computed {
        if let Some((_w, _h, sharp, dh)) = info_opt {
            let is_blur = sharp < blur_threshold;
            let is_dup = prev_keep_dhash
                .map(|prev| (prev ^ dh).count_ones() <= 4)
                .unwrap_or(false);
            let is_low_tex = sharp < 30.0 && !is_blur;

            let note = if is_dup {
                duplicate_hint_count += 1;
                Some("近似重复帧（提示，可人工恢复）".to_string())
            } else if is_blur {
                blur_hint_count += 1;
                Some("清晰度偏低/可能模糊或弱纹理（提示，可人工恢复）".to_string())
            } else if is_low_tex {
                low_texture_count += 1;
                Some("弱纹理区域风险提示".to_string())
            } else {
                None
            };

            if !is_dup {
                prev_keep_dhash = Some(dh);
            }

            tx.execute(
                "UPDATE frames
                 SET blur_hint = ?1, duplicate_hint = ?2, sharpness_score = ?3,
                     dhash_hex = ?4, quality_note = ?5
                 WHERE session_id = ?6 AND frame_id = ?7",
                params![
                    if is_blur { 1 } else { 0 },
                    if is_dup { 1 } else { 0 },
                    sharp,
                    format!("{dh:016x}"),
                    note,
                    session_id,
                    frame_id
                ],
            )
            .map_err(|e| format!("更新帧质检提示失败: {e}"))?;
        } else {
            corrupt_count += 1;
            tx.execute(
                "UPDATE frames
                 SET blur_hint = 0, duplicate_hint = 0, sharpness_score = NULL,
                     quality_note = '原片读取或解码损坏（建议排除或补拍）'
                 WHERE session_id = ?1 AND frame_id = ?2",
                params![session_id, frame_id],
            )
            .map_err(|e| format!("标记损坏帧提示失败: {e}"))?;
        }
    }
    tx.commit().map_err(|e| format!("提交质检结果失败: {e}"))?;

    Ok(SessionQualitySummary {
        session_id: session_id.to_string(),
        analyzed_count: committed.len(),
        blur_hint_count,
        duplicate_hint_count,
        low_texture_count,
        corrupt_count,
        sharpness_threshold: blur_threshold,
    })
}
