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
    pub imu_frames: usize,
    pub depth_frames: usize,
    pub pose_frames: usize,
    pub recommended_free_bytes: u64,
    pub exceeds_limits: bool,
    pub limit_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportProgress {
    pub stage: String, // "preparing" | "packing" | "verifying" | "delivering" | "completed"
    pub current: usize,
    pub total: usize,
    pub package_bytes: u64,
    pub message: String,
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

struct FramePathSource<'a> {
    paths: BTreeMap<String, PathBuf>,
    processed: usize,
    total: usize,
    is_cancelled: &'a dyn Fn() -> bool,
    on_progress: &'a dyn Fn(ExportProgress),
}

impl PayloadSource for FramePathSource<'_> {
    fn open(&mut self, path: &str) -> io::Result<Box<dyn Read + '_>> {
        if (self.is_cancelled)() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "EXPORT_CANCELLED",
            ));
        }
        let abs = self.paths.get(path).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing payload `{path}`"))
        })?;
        if path.starts_with("sensors/") {
            return Ok(Box::new(File::open(abs)?));
        }
        // Strip trailing MPF / Ultra HDR gain-map containers after the primary
        // JPEG EOI marker so real smartphone photos always satisfy v1 format.
        let bytes = fs::read(abs)?;
        let out = upright_jpeg(bytes)?;
        self.processed += 1;
        (self.on_progress)(ExportProgress {
            stage: "packing".to_string(),
            current: self.processed,
            total: self.total,
            package_bytes: 0,
            message: format!("正在打包第 {} / {} 张照片…", self.processed, self.total),
        });
        Ok(Box::new(io::Cursor::new(out)))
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
    let (mut imu_frames, mut depth_frames, mut pose_frames, mut packets) = (0, 0, 0, 0);

    for sid in session_ids {
        let frames = store.list_frames(sid)?;
        let geometry = store.frame_geometry(sid)?;
        for f in frames
            .into_iter()
            .filter(|f| f.project_id == project_id && f.state == FrameState::Committed && f.selected)
        {
            frame_count += 1;
            if let Some(g) = geometry.get(&f.frame_id) {
                pose_frames += usize::from(g.arcore_pose.is_some());
                if let Some(layout) = g.metadata.as_ref().and_then(|m| m.samples.as_ref()) {
                    estimated_bytes += layout.byte_len().unwrap_or_default() as u64;
                    imu_frames += usize::from(layout.accel_count > 0 || layout.gyro_count > 0);
                    depth_frames += usize::from(layout.depth.is_some());
                    packets += 1;
                }
            }
            estimated_bytes = estimated_bytes.saturating_add(f.byte_len);
        }
    }

    let entry_count = frame_count + packets + 2;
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

    // Reserve headroom for the temporary package + optional delivery copy.
    let recommended_free_bytes = estimated_bytes
        .saturating_mul(2)
        .saturating_add(32 * 1024 * 1024);

    Ok(ExportEstimate {
        project_id: project_id.to_string(),
        session_ids: session_ids.to_vec(),
        frame_count,
        estimated_bytes,
        imu_frames, depth_frames, pose_frames,
        recommended_free_bytes,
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
    export_with_progress_and_delivery(
        store,
        project_id,
        session_ids,
        output_path,
        false,
        limits,
        is_cancelled,
        &|_| {},
        deliver,
    )
}

type FrameSources = (Vec<Session>, BTreeMap<String, PathBuf>, usize);

/// Both delivery paths must package the same selected frames and attachments.
fn collect_frames(
    store: &CaptureStore, project_id: &str, session_ids: &[String], photos_only: bool,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<FrameSources, String> {
    let mut sessions = Vec::new();
    let mut paths = BTreeMap::new();
    let mut total = 0;
    for sid in session_ids {
        let mut geometry = if photos_only { Default::default() } else { store.frame_geometry(sid)? };
        let mut frames = Vec::new();
        let mut origin = None;
        let mut previous = 0;
        // A stripped copy has different content and must not conflict with the full session.
        let session_id = if photos_only { format!("photos_{sid}") } else { sid.clone() };
        for f in store.list_frames(sid)?.into_iter()
            .filter(|f| f.project_id == project_id && f.state == FrameState::Committed && f.selected)
        {
            if is_cancelled() { return Err("EXPORT_CANCELLED: 导出已取消".into()); }
            let start = *origin.get_or_insert(if !photos_only && geometry.is_empty() { 0 } else { f.t_us });
            previous = f.t_us.saturating_sub(start).max(previous);
            let abs = store.abs_path(&f.rel_path);
            let geometry = geometry.remove(&f.frame_id);
            let focal_length_px = if photos_only { None } else {
                geometry.as_ref().and_then(|g| g.intrinsics_fx_fy_cx_cy)
                    .map(|[fx, fy, _, _]| (fx + fy) * 0.5)
                    .or_else(|| fs::read(&abs).ok().and_then(|bytes| extract_focal_length_px(&bytes)))
            };
            let frame = Frame {
                path: format!("images/{session_id}/{}.jpg", f.frame_id),
                frame_id: f.frame_id, t_us: previous, focal_length_px, geometry,
            };
            if let Some(path) = frame.sensor_path(&session_id) {
                paths.insert(path, abs.with_extension("bin"));
            }
            paths.insert(frame.path.clone(), abs);
            frames.push(frame);
            total += 1;
        }
        if frames.is_empty() { return Err(format!("会话 {sid} 没有可导出的已选照片")); }
        sessions.push(Session { session_id, frames });
    }
    Ok((sessions, paths, total))
}

/// Full export pipeline with stage/frame progress callbacks and cooperative cancellation.
#[allow(clippy::too_many_arguments)]
pub fn export_with_progress_and_delivery(
    store: &CaptureStore,
    project_id: &str,
    session_ids: &[String],
    output_path: &Path,
    photos_only: bool,
    limits: &Limits,
    is_cancelled: &dyn Fn() -> bool,
    on_progress: &dyn Fn(ExportProgress),
    deliver: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<ExportOutcome, String> {
    if session_ids.is_empty() {
        return Err("请至少选择一个会话".to_string());
    }
    on_progress(ExportProgress {
        stage: "preparing".to_string(),
        current: 0,
        total: 0,
        package_bytes: 0,
        message: "正在检查已选会话与照片…".to_string(),
    });
    let project = store
        .list_projects()?
        .into_iter()
        .find(|p| p.project_id == project_id)
        .ok_or_else(|| "项目不存在".to_string())?;

    let (sessions, source_paths, total_frames) = collect_frames(
        store, project_id, session_ids, photos_only, is_cancelled,
    )?;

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
        required_features: if source_paths.len() > total_frames {
            vec![capture_format::SENSOR_FEATURE.to_owned()]
        } else { vec![] },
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
        processed: 0,
        total: total_frames,
        is_cancelled,
        on_progress,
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
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("EXPORT_CANCELLED") || is_cancelled() {
                "EXPORT_CANCELLED: 导出已取消".to_string()
            } else {
                format!("写入采集包失败: {msg}")
            }
        })?;
        tmp_file
            .sync_all()
            .map_err(|e| format!("刷盘临时导出包失败: {e}"))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        let is_cancel = err.contains("EXPORT_CANCELLED");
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
                status: if is_cancel { "cancelled" } else { "failed" }.to_string(),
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

    on_progress(ExportProgress {
        stage: "verifying".to_string(),
        current: total_frames,
        total: total_frames,
        package_bytes: fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0),
        message: "正在回读校验采集包完整性…".to_string(),
    });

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

    on_progress(ExportProgress {
        stage: "delivering".to_string(),
        current: total_frames,
        total: total_frames,
        package_bytes,
        message: "等待系统文件选择器保存目标位置…".to_string(),
    });

    if let Err(err) = deliver(output_path) {
        let is_cancel = err.contains("EXPORT_CANCELLED");
        let _ = store.record_export(
            &ExportRecord {
                export_id,
                package_id,
                project_id: project_id.to_string(),
                session_ids_json: serde_json::to_string(session_ids).unwrap_or_default(),
                package_bytes,
                package_sha256,
                target_label: output_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default(),
                status: if is_cancel { "cancelled" } else { "failed" }.to_string(),
                error_message: Some(err.clone()),
                created_at,
            },
            session_ids,
        );
        return Err(err);
    }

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

    on_progress(ExportProgress {
        stage: "completed".to_string(),
        current: total_frames,
        total: total_frames,
        package_bytes,
        message: "导出并校验完成。".to_string(),
    });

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

/// Builds and read-back-verifies a `.gsCapture` v1 package at `output_path`
/// without recording an offline export or locking sessions as `exported_at`.
/// Used by the optional LAN sender so local sessions stay unaffected until the
/// user explicitly imports or exports them.
pub(crate) fn stage_package_v1(
    store: &CaptureStore,
    project_id: &str,
    session_ids: &[String],
    output_path: &Path,
    limits: &Limits,
    is_cancelled: &dyn Fn() -> bool,
    on_progress: &dyn Fn(ExportProgress),
) -> Result<(String, String, u64, String, usize), String> {
    if session_ids.is_empty() {
        return Err("请至少选择一个会话".to_string());
    }
    on_progress(ExportProgress {
        stage: "preparing".to_string(),
        current: 0,
        total: 0,
        package_bytes: 0,
        message: "正在检查待发送会话与照片…".to_string(),
    });
    let project = store
        .list_projects()?
        .into_iter()
        .find(|p| p.project_id == project_id)
        .ok_or_else(|| "项目不存在".to_string())?;

    let (sessions, source_paths, total_frames) = collect_frames(
        store, project_id, session_ids, false, is_cancelled,
    )?;

    let package_id = format!("pkg_{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created_at = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        package_id: package_id.clone(),
        project_id: project.project_id.clone(),
        project_name: project.name.clone(),
        created_at,
        required_features: if source_paths.len() > total_frames {
            vec![capture_format::SENSOR_FEATURE.to_owned()]
        } else { vec![] },
        sessions,
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("无法创建发送暂存目录: {e}"))?;
        }
    }
    let tmp_path = output_path.with_extension(format!("gsCapture.{package_id}.tmp"));
    let mut source = FramePathSource {
        paths: source_paths,
        processed: 0,
        total: total_frames,
        is_cancelled,
        on_progress,
    };

    let write_res = (|| -> Result<(), String> {
        let mut tmp_file = File::create(&tmp_path).map_err(|e| format!("创建发送暂存包失败: {e}"))?;
        write_package(
            &mut tmp_file,
            &manifest,
            &mut source,
            limits,
            WriteOptions::default(),
        )
        .map_err(|e| {
            if e.to_string().contains("EXPORT_CANCELLED") || is_cancelled() {
                "LAN_CANCELLED: 传输已取消".to_string()
            } else {
                format!("打包采集包失败: {e}")
            }
        })?;
        tmp_file
            .sync_all()
            .map_err(|e| format!("刷盘暂存包失败: {e}"))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    on_progress(ExportProgress {
        stage: "verifying".to_string(),
        current: total_frames,
        total: total_frames,
        package_bytes: fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0),
        message: "正在校验待发送采集包…".to_string(),
    });
    let mut verify_file = File::open(&tmp_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("回读暂存包失败: {e}")
    })?;
    if let Err(e) = read_package(&mut verify_file, limits) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("待发送包校验失败: {e}"));
    }
    drop(verify_file);

    let package_bytes = fs::metadata(&tmp_path)
        .map_err(|e| format!("读取暂存包大小失败: {e}"))?
        .len();
    let package_sha256 = sha256_file_hex(&tmp_path)?;

    if output_path.exists() {
        let _ = fs::remove_file(output_path);
    }
    fs::rename(&tmp_path, output_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("准备暂存包失败: {e}")
    })?;

    Ok((
        package_id,
        project.name,
        package_bytes,
        package_sha256,
        total_frames,
    ))
}
