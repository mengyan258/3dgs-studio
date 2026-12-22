//! Capture package v1 exporter (CAP-P2-04).
//!
//! Reuses `capture_format::write_package`, writes to a temporary sibling file
//! first, validates by reading back via `capture_format::read_package`, and
//! never leaks GPS, device identifiers or absolute local paths into the package.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use capture_format::{
    extract_focal_length_px, read_package, strip_trailing_after_primary_eoi, write_package, Frame,
    Limits, Manifest, PayloadSource, Session, WriteOptions, SCHEMA_VERSION,
};
use chrono::Utc;
use image::{codecs::jpeg::{JpegDecoder, JpegEncoder}, metadata::Orientation, DynamicImage, ImageDecoder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::store::{CaptureStore, ExportRecord, FrameState};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportEstimate {
    pub project_id: String,
    pub session_ids: Vec<String>,
    pub frame_count: usize,
    pub estimated_bytes: u64,
    pub exceeds_limits: bool,
    pub limit_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportOutcome {
    pub export_id: String,
    pub package_id: String,
    pub output_path: String,
    pub package_bytes: u64,
    pub package_sha256: String,
    pub session_count: usize,
    pub frame_count: usize,
}

struct FramePathSource {
    paths: BTreeMap<String, PathBuf>,
}

impl PayloadSource for FramePathSource {
    fn open(&mut self, path: &str) -> io::Result<Box<dyn Read + '_>> {
        let abs = self.paths.get(path).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing payload `{path}`"))
        })?;
        // Strip trailing MPF / Ultra HDR gain-map containers after the primary
        // JPEG EOI marker so real smartphone photos always satisfy v1 format.
        let bytes = fs::read(abs)?;
        Ok(Box::new(io::Cursor::new(upright_jpeg(bytes)?)))
    }
}

// CameraX may store the sensor pixels sideways and set an EXIF orientation.
// v1 removes EXIF, so normalize the exported pixels first, leaving originals intact.
fn upright_jpeg(mut bytes: Vec<u8>) -> io::Result<Vec<u8>> {
    if let Some(primary) = strip_trailing_after_primary_eoi(&bytes) {
        bytes.truncate(primary.len());
    }
    let mut decoder = JpegDecoder::new(io::Cursor::new(&bytes)).map_err(io::Error::other)?;
    let orientation = decoder.orientation().map_err(io::Error::other)?;
    if orientation == Orientation::NoTransforms {
        return Ok(bytes);
    }
    let mut image = DynamicImage::from_decoder(decoder).map_err(io::Error::other)?;
    image.apply_orientation(orientation);
    let mut out = Vec::new();
    JpegEncoder::new_with_quality(&mut out, 95)
        .encode_image(&image).map_err(io::Error::other)?;
    Ok(out)
}

#[cfg(test)]
#[test]
fn portrait_export_rotates_pixels_and_preserves_upright_jpegs() {
    let image = DynamicImage::new_rgb8(64, 32);
    let mut bytes = Vec::new();
    JpegEncoder::new(&mut bytes).encode_image(&image).unwrap();
    assert_eq!(upright_jpeg(bytes.clone()).unwrap(), bytes);
    // EXIF IFD0: orientation = 6 (90 degrees clockwise).
    let exif = b"\xff\xe1\x00\x22Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    bytes.splice(2..2, exif.iter().copied());
    let out = upright_jpeg(bytes).unwrap();
    let mut decoder = JpegDecoder::new(io::Cursor::new(out)).unwrap();
    assert_eq!(decoder.dimensions(), (32, 64));
    assert_eq!(decoder.orientation().unwrap(), Orientation::NoTransforms);
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("读取导出包失败: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 32 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("读取导出包失败: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in hasher.finalize() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(out)
}

pub fn estimate_export(
    store: &CaptureStore,
    project_id: &str,
    session_ids: &[String],
    limits: &Limits,
) -> Result<ExportEstimate, String> {
    let mut frame_count = 0usize;
    let mut estimated_bytes = 0u64;

    for sid in session_ids {
        let frames = store.list_frames(sid)?;
        for f in frames
            .into_iter()
            .filter(|f| f.project_id == project_id && f.state == FrameState::Committed && f.selected)
        {
            frame_count += 1;
            estimated_bytes = estimated_bytes.saturating_add(f.byte_len);
        }
    }

    let entry_count = frame_count + 2;
    let (exceeds_limits, limit_reason) = if entry_count > limits.max_entries {
        (
            true,
            Some(format!(
                "文件数 {entry_count} 超过 v1 上限 {}，请按会话拆分导出",
                limits.max_entries
            )),
        )
    } else if estimated_bytes >= limits.max_package_bytes {
        (
            true,
            Some(format!(
                "预计大小 {estimated_bytes} 字节接近或超过 v1 上限 {}，请按会话拆分导出",
                limits.max_package_bytes
            )),
        )
    } else {
        (false, None)
    };

    Ok(ExportEstimate {
        project_id: project_id.to_string(),
        session_ids: session_ids.to_vec(),
        frame_count,
        estimated_bytes,
        exceeds_limits,
        limit_reason,
    })
}

/// Exports selected sessions to `output_path` using a temporary sibling file
/// and read-back verification. Leaves prior successful exports and local
/// originals untouched on failure or cancellation.
pub fn export_sessions_v1(
    store: &CaptureStore,
    project_id: &str,
    session_ids: &[String],
    output_path: &Path,
    limits: &Limits,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<ExportOutcome, String> {
    export_with_delivery(store, project_id, session_ids, output_path, limits, is_cancelled, |_| Ok(()))
}

/// A document provider may still reject or cancel delivery after ZIP verification.
/// Mark sessions exported only once the destination has accepted the package.
pub(crate) fn export_with_delivery(
    store: &CaptureStore,
    project_id: &str,
    session_ids: &[String],
    output_path: &Path,
    limits: &Limits,
    is_cancelled: &dyn Fn() -> bool,
    deliver: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<ExportOutcome, String> {
    if session_ids.is_empty() {
        return Err("请至少选择一个会话".to_string());
    }
    let project = store
        .list_projects()?
        .into_iter()
        .find(|p| p.project_id == project_id)
        .ok_or_else(|| "项目不存在".to_string())?;

    let mut sessions = Vec::new();
    let mut source_paths = BTreeMap::new();
    let mut total_frames = 0usize;

    for sid in session_ids {
        let frames = store.list_frames(sid)?;
        let selected: Vec<_> = frames
            .into_iter()
            .filter(|f| f.project_id == project_id && f.state == FrameState::Committed && f.selected)
            .collect();
        if selected.is_empty() {
            return Err(format!("会话 {sid} 没有可导出的已选照片"));
        }
        let mut manifest_frames = Vec::with_capacity(selected.len());
        let mut prev_t = 0u64;
        for f in selected {
            let rel_zip = format!("images/{sid}/{}.jpg", f.frame_id);
            let t_us = f.t_us.max(prev_t);
            prev_t = t_us;
            let abs = store.abs_path(&f.rel_path);
            let focal_length_px = fs::read(&abs)
                .ok()
                .and_then(|bytes| extract_focal_length_px(&bytes));
            source_paths.insert(rel_zip.clone(), abs);
            manifest_frames.push(Frame {
                frame_id: f.frame_id,
                path: rel_zip,
                t_us,
                focal_length_px,
            });
            total_frames += 1;
        }
        sessions.push(Session {
            session_id: sid.clone(),
            frames: manifest_frames,
        });
    }

    if is_cancelled() {
        return Err("EXPORT_CANCELLED: 导出已取消".to_string());
    }

    let export_id = format!("exp_{}", &Uuid::new_v4().simple().to_string()[..12]);
    let package_id = format!("pkg_{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created_at = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        package_id: package_id.clone(),
        project_id: project.project_id.clone(),
        project_name: project.name.clone(),
        created_at: created_at.clone(),
        required_features: vec![],
        sessions,
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("无法创建导出目录: {e}"))?;
        }
    }
    let tmp_path = output_path.with_extension(format!("gsCapture.{export_id}.tmp"));
    let mut source = FramePathSource {
        paths: source_paths,
    };

    let write_res = (|| -> Result<(), String> {
        let mut tmp_file = File::create(&tmp_path).map_err(|e| format!("创建临时导出包失败: {e}"))?;
        write_package(
            &mut tmp_file,
            &manifest,
            &mut source,
            limits,
            WriteOptions::default(),
        )
        .map_err(|e| format!("写入采集包失败: {e}"))?;
        tmp_file
            .sync_all()
            .map_err(|e| format!("刷盘临时导出包失败: {e}"))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        let _ = store.record_export(
            &ExportRecord {
                export_id,
                package_id,
                project_id: project_id.to_string(),
                session_ids_json: serde_json::to_string(session_ids).unwrap_or_default(),
                package_bytes: 0,
                package_sha256: String::new(),
                target_label: output_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default(),
                status: "failed".to_string(),
                error_message: Some(err.clone()),
                created_at,
            },
            session_ids,
        );
        return Err(err);
    }

    if is_cancelled() {
        let _ = fs::remove_file(&tmp_path);
        return Err("EXPORT_CANCELLED: 导出已取消".to_string());
    }

    // Read-back verification before replacing target.
    let mut verify_file = File::open(&tmp_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("回读导出包失败: {e}")
    })?;
    if let Err(e) = read_package(&mut verify_file, limits) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("导出包回读校验失败: {e}"));
    }
    drop(verify_file);

    let package_bytes = fs::metadata(&tmp_path)
        .map_err(|e| format!("读取导出包大小失败: {e}"))?
        .len();
    let package_sha256 = sha256_file_hex(&tmp_path)?;

    if output_path.exists() {
        fs::remove_file(output_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("无法替换目标导出文件: {e}")
        })?;
    }
    fs::rename(&tmp_path, output_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("交付导出包失败: {e}")
    })?;

    deliver(output_path)?;
    store.record_export(
        &ExportRecord {
            export_id: export_id.clone(),
            package_id: package_id.clone(),
            project_id: project_id.to_string(),
            session_ids_json: serde_json::to_string(session_ids).unwrap_or_default(),
            package_bytes,
            package_sha256: package_sha256.clone(),
            // Store only file name, never absolute path.
            target_label: output_path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            status: "succeeded".to_string(),
            error_message: None,
            created_at,
        },
        session_ids,
    )?;

    Ok(ExportOutcome {
        export_id,
        package_id,
        output_path: output_path.to_string_lossy().to_string(),
        package_bytes,
        package_sha256,
        session_count: session_ids.len(),
        frame_count: total_frames,
    })
}
