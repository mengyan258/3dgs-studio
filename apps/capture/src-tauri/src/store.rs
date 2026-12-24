//! Local SQLite storage (`capture.db`), atomic per-frame persistence, crash
//! recovery, session branching (reshoots & re-selection), thumbnails cache
//! cleanup and safe project deletion impact reporting (CAP-P2-02).
//!
//! Layout under the app persistent data root:
//! * `capture.db`
//! * `projects/<projectId>/sessions/<sessionId>/images/<frameId>.jpg`
//! * `quarantine/<sessionId>/...` (truncated/orphan files moved here on recovery)
//! * `cache/thumbs/<projectId>/<sessionId>/<frameId>.jpg` (rebuildable; clearing
//!   never deletes original images)

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub const DB_FILE_NAME: &str = "capture.db";
pub const DB_SCHEMA_VERSION: i32 = 1;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum FrameState {
    Pending,
    Committed,
    Missing,
    Quarantined,
}

impl FrameState {
    fn parse(s: &str) -> Self {
        match s {
            "committed" => Self::Committed,
            "missing" => Self::Missing,
            "quarantined" => Self::Quarantined,
            _ => Self::Pending,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureProject {
    pub project_id: String,
    pub name: String,
    pub created_at: String,
    pub updated_at: String,
    pub session_count: usize,
    pub committed_frame_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureSession {
    pub session_id: String,
    pub project_id: String,
    pub parent_session_id: Option<String>,
    pub kind: String, // "capture" | "reshoot" | "reselection"
    pub created_at: String,
    pub closed_at: Option<String>,
    pub exported_at: Option<String>,
    pub committed_frame_count: usize,
    pub selected_frame_count: usize,
    pub quarantined_frame_count: usize,
    pub missing_frame_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureFrame {
    pub frame_id: String,
    pub session_id: String,
    pub project_id: String,
    pub rel_path: String,
    pub sha256: String,
    pub byte_len: u64,
    pub width: u32,
    pub height: u32,
    pub t_us: u64,
    pub state: FrameState,
    pub selected: bool,
    pub blur_hint: bool,
    pub duplicate_hint: bool,
    pub sharpness_score: Option<f64>,
    pub dhash_hex: Option<String>,
    pub quality_note: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RecoveryReport {
    pub recovered_frames: usize,
    pub quarantined_files: usize,
    pub missing_frames: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DeleteProjectImpact {
    pub project_id: String,
    pub name: String,
    pub session_count: usize,
    pub frame_count: usize,
    pub total_bytes: u64,
    pub exported_session_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportRecord {
    pub export_id: String,
    pub package_id: String,
    pub project_id: String,
    pub session_ids_json: String,
    pub package_bytes: u64,
    pub package_sha256: String,
    pub target_label: String,
    pub status: String, // "succeeded" | "cancelled" | "failed"
    pub error_message: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct StagedFrame {
    pub frame: CaptureFrame,
    pub tmp_path: PathBuf,
    pub final_path: PathBuf,
}

pub(crate) struct CommittedFrameData {
    pub frame: CaptureFrame,
    pub thumb: image::DynamicImage,
    pub exif_focal_px: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CaptureStore {
    root: PathBuf,
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn make_stable_id(prefix: &str) -> String {
    let raw = Uuid::new_v4().simple().to_string();
    format!("{prefix}_{}", &raw[..16])
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl CaptureStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, String> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(|e| format!("创建数据目录失败: {e}"))?;
        let store = Self { root };
        let conn = store.conn()?;
        init_schema(&conn)?;
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> PathBuf {
        self.root.join(DB_FILE_NAME)
    }

    pub fn thumb_cache_dir(&self) -> PathBuf {
        self.root.join("cache").join("thumbs")
    }

    pub fn quarantine_dir(&self) -> PathBuf {
        self.root.join("quarantine")
    }

    pub fn abs_path(&self, rel_path: &str) -> PathBuf {
        let mut path = self.root.clone();
        for seg in rel_path.split('/') {
            if !seg.is_empty() && seg != "." && seg != ".." {
                path.push(seg);
            }
        }
        path
    }

    pub(crate) fn conn(&self) -> Result<Connection, String> {
        let conn = Connection::open(self.db_path()).map_err(|e| format!("打开 capture.db 失败: {e}"))?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(|e| format!("配置数据库超时失败: {e}"))?;
        conn.pragma_update(None, "journal_mode", "WAL")
            .map_err(|e| format!("配置 WAL 失败: {e}"))?;
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(|e| format!("配置外键约束失败: {e}"))?;
        Ok(conn)
    }

    pub fn create_project(&self, name: &str) -> Result<CaptureProject, String> {
        let project_id = make_stable_id("proj");
        let display_name = if name.trim().is_empty() {
            "未命名采集项目".to_string()
        } else {
            name.trim().to_string()
        };
        let now = now_rfc3339();
        let conn = self.conn()?;
        conn.execute(
            "INSERT INTO projects (project_id, name, created_at, updated_at) VALUES (?1, ?2, ?3, ?4)",
            params![project_id, display_name, now, now],
        )
        .map_err(|e| format!("创建项目失败: {e}"))?;
        fs::create_dir_all(self.root.join("projects").join(&project_id).join("sessions"))
            .map_err(|e| format!("创建项目目录失败: {e}"))?;
        Ok(CaptureProject {
            project_id,
            name: display_name,
            created_at: now.clone(),
            updated_at: now,
            session_count: 0,
            committed_frame_count: 0,
        })
    }

    pub fn rename_project(&self, project_id: &str, new_name: &str) -> Result<(), String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("项目名称不能为空".to_string());
        }
        let conn = self.conn()?;
        let updated = conn
            .execute(
                "UPDATE projects SET name = ?1, updated_at = ?2 WHERE project_id = ?3",
                params![trimmed, now_rfc3339(), project_id],
            )
            .map_err(|e| format!("重命名项目失败: {e}"))?;
        if updated == 0 {
            return Err("项目不存在".to_string());
        }
        Ok(())
    }

    pub fn list_projects(&self) -> Result<Vec<CaptureProject>, String> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT p.project_id, p.name, p.created_at, p.updated_at,
                        (SELECT COUNT(*) FROM sessions s WHERE s.project_id = p.project_id),
                        (SELECT COUNT(*) FROM frames f WHERE f.project_id = p.project_id AND f.state = 'committed')
                 FROM projects p
                 ORDER BY p.updated_at DESC, p.rowid DESC",
            )
            .map_err(|e| format!("查询项目失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(CaptureProject {
                    project_id: r.get(0)?,
                    name: r.get(1)?,
                    created_at: r.get(2)?,
                    updated_at: r.get(3)?,
                    session_count: r.get::<_, i64>(4)? as usize,
                    committed_frame_count: r.get::<_, i64>(5)? as usize,
                })
            })
            .map_err(|e| format!("读取项目失败: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("读取项目行失败: {e}"))
    }

    pub fn create_session(
        &self,
        project_id: &str,
        parent_session_id: Option<&str>,
        kind: &str,
    ) -> Result<CaptureSession, String> {
        let session_id = make_stable_id("s");
        let now = now_rfc3339();
        let conn = self.conn()?;
        let exists: Option<String> = conn
            .query_row(
                "SELECT project_id FROM projects WHERE project_id = ?1",
                params![project_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("查询项目失败: {e}"))?;
        if exists.is_none() {
            return Err("目标项目不存在".to_string());
        }
        conn.execute(
            "INSERT INTO sessions (session_id, project_id, parent_session_id, kind, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![session_id, project_id, parent_session_id, kind, now],
        )
        .map_err(|e| format!("创建采集会话失败: {e}"))?;
        conn.execute(
            "UPDATE projects SET updated_at = ?1 WHERE project_id = ?2",
            params![now, project_id],
        )
        .map_err(|e| format!("更新项目时间失败: {e}"))?;
        fs::create_dir_all(
            self.root
                .join("projects")
                .join(project_id)
                .join("sessions")
                .join(&session_id)
                .join("images"),
        )
        .map_err(|e| format!("创建会话图片目录失败: {e}"))?;
        Ok(CaptureSession {
            session_id,
            project_id: project_id.to_string(),
            parent_session_id: parent_session_id.map(ToOwned::to_owned),
            kind: kind.to_string(),
            created_at: now,
            closed_at: None,
            exported_at: None,
            committed_frame_count: 0,
            selected_frame_count: 0,
            quarantined_frame_count: 0,
            missing_frame_count: 0,
        })
    }

    pub fn list_sessions(&self, project_id: &str) -> Result<Vec<CaptureSession>, String> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT s.session_id, s.project_id, s.parent_session_id, s.kind, s.created_at, s.closed_at, s.exported_at,
                        (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id AND f.state = 'committed'),
                        (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id AND f.state = 'committed' AND f.selected = 1),
                        (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id AND f.state = 'quarantined'),
                        (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.session_id AND f.state = 'missing')
                 FROM sessions s
                 WHERE s.project_id = ?1
                 ORDER BY s.created_at DESC, s.rowid DESC",
            )
            .map_err(|e| format!("查询会话失败: {e}"))?;
        let rows = stmt
            .query_map(params![project_id], |r| {
                Ok(CaptureSession {
                    session_id: r.get(0)?,
                    project_id: r.get(1)?,
                    parent_session_id: r.get(2)?,
                    kind: r.get(3)?,
                    created_at: r.get(4)?,
                    closed_at: r.get(5)?,
                    exported_at: r.get(6)?,
                    committed_frame_count: r.get::<_, i64>(7)? as usize,
                    selected_frame_count: r.get::<_, i64>(8)? as usize,
                    quarantined_frame_count: r.get::<_, i64>(9)? as usize,
                    missing_frame_count: r.get::<_, i64>(10)? as usize,
                })
            })
            .map_err(|e| format!("读取会话失败: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("读取会话行失败: {e}"))
    }

    pub fn list_frames(&self, session_id: &str) -> Result<Vec<CaptureFrame>, String> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT frame_id, session_id, project_id, rel_path, sha256, byte_len, width, height,
                        t_us, state, selected, blur_hint, duplicate_hint, sharpness_score,
                        dhash_hex, quality_note, created_at
                 FROM frames
                 WHERE session_id = ?1
                 ORDER BY t_us ASC, frame_id ASC",
            )
            .map_err(|e| format!("查询帧失败: {e}"))?;
        let rows = stmt
            .query_map(params![session_id], |r| {
                Ok(CaptureFrame {
                    frame_id: r.get(0)?,
                    session_id: r.get(1)?,
                    project_id: r.get(2)?,
                    rel_path: r.get(3)?,
                    sha256: r.get(4)?,
                    byte_len: r.get::<_, i64>(5)? as u64,
                    width: r.get::<_, i64>(6)? as u32,
                    height: r.get::<_, i64>(7)? as u32,
                    t_us: r.get::<_, i64>(8)? as u64,
                    state: FrameState::parse(&r.get::<_, String>(9)?),
                    selected: r.get::<_, i64>(10)? != 0,
                    blur_hint: r.get::<_, i64>(11)? != 0,
                    duplicate_hint: r.get::<_, i64>(12)? != 0,
                    sharpness_score: r.get(13)?,
                    dhash_hex: r.get(14)?,
                    quality_note: r.get(15)?,
                    created_at: r.get(16)?,
                })
            })
            .map_err(|e| format!("读取帧失败: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("读取帧行失败: {e}"))
    }

    /// Atomic per-frame save sequence mandated by CAP-P2-02:
    /// 1. Allocate frame ID and record `pending` row in `capture.db`.
    /// 2. Write JPEG bytes to a sibling `.tmp` file, flush & sync.
    /// 3. Verify image decodes cleanly and record SHA-256 + dimensions.
    /// 4. Rename `.tmp` to `<frameId>.jpg`.
    /// 5. Commit row as `committed` in a transaction.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
            params![key, value],
        )
        .map_err(|e| format!("写入元数据失败: {e}"))?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, String> {
        let conn = self.conn()?;
        conn.query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![key],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| format!("读取元数据失败: {e}"))
    }

    /// Keep large sensor data beside its JPEG. The database declares the
    /// attachment only after the complete, bounded packet has been validated.
    pub fn record_staged_capture(
        &self, staged: &StagedFrame, geometry: &capture_format::FrameGeometry, packet: &Path,
    ) -> Result<(), String> {
        let frame = &staged.frame;
        let target = staged.final_path.with_extension("bin");
        let result = (|| {
            if let Some(layout) = geometry.metadata.as_ref().and_then(|m| m.samples.as_ref()) {
                let size = fs::metadata(packet).map_err(|e| e.to_string())?.len();
                if Some(size) != layout.byte_len().map(|n| n as u64) {
                    return Err("传感器附件长度错误".into());
                }
                let bytes = fs::read(packet).map_err(|e| e.to_string())?;
                layout.validate_bytes(&bytes).map_err(|e| e.to_string())?;
                move_file_with_fallback(packet, &target).map_err(|e| format_write_error(&e))?;
            }
            self.record_frame_geometry(&frame.session_id, &frame.frame_id, geometry)
        })();
        if let Err(error) = &result {
            let _ = fs::remove_file(target);
            let _ = fs::remove_file(&staged.tmp_path);
            self.mark_quarantined(&self.conn()?, &frame.session_id, &frame.frame_id, error);
        }
        result
    }

    pub fn mark_link(&self, session_id: &str, frame_id: &str) -> Result<(), String> {
        let n = self.conn()?.execute(
            "UPDATE frame_geometry SET geometry_json = json_set(geometry_json, '$.metadata.route.isLink', json('true'))
             WHERE session_id=?1 AND frame_id=?2 AND json_type(geometry_json,'$.metadata.route')='object'
             AND EXISTS(SELECT 1 FROM sessions WHERE session_id=?1 AND exported_at IS NULL AND closed_at IS NULL)",
            params![session_id, frame_id],
        ).map_err(|e| e.to_string())?;
        if n != 1 { return Err("当前帧无法标记连接点".into()); }
        Ok(())
    }

    pub fn record_frame_geometry(
        &self,
        session_id: &str,
        frame_id: &str,
        geometry: &capture_format::FrameGeometry,
    ) -> Result<(), String> {
        if !geometry.is_valid() {
            return Err("相机几何数据无效".to_string());
        }
        let data = serde_json::to_string(geometry).map_err(|error| error.to_string())?;
        self.conn()?.execute(
            "INSERT INTO frame_geometry (session_id, frame_id, geometry_json) VALUES (?1, ?2, ?3)",
            params![session_id, frame_id, data],
        ).map_err(|error| format!("保存帧几何失败: {error}"))?;
        Ok(())
    }

    pub fn frame_geometry(&self, session_id: &str) -> Result<std::collections::HashMap<String, capture_format::FrameGeometry>, String> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare(
            "SELECT frame_id, geometry_json FROM frame_geometry WHERE session_id = ?1",
        ).map_err(|error| error.to_string())?;
        let rows = stmt.query_map(params![session_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        }).map_err(|error| error.to_string())?;
        rows.map(|row| {
            let (id, json) = row.map_err(|error| error.to_string())?;
            Ok((id, serde_json::from_str(&json).map_err(|error| error.to_string())?))
        }).collect()
    }

    pub fn save_frame(
        &self,
        project_id: &str,
        session_id: &str,
        jpeg_bytes: &[u8],
        t_us: u64,
    ) -> Result<CaptureFrame, String> {
        self.save_frame_with_thumb(project_id, session_id, jpeg_bytes, t_us)
            .map(|committed| committed.frame)
    }

    pub(crate) fn save_frame_with_thumb(
        &self,
        project_id: &str,
        session_id: &str,
        jpeg_bytes: &[u8],
        t_us: u64,
    ) -> Result<CommittedFrameData, String> {
        let mut conn = self.conn()?;
        let (frame_id, rel_path, final_path, tmp_path, created_at) =
            self.allocate_pending_frame(&conn, project_id, session_id, t_us)?;

        // Step 2: write temp file & sync.
        let write_res = (|| -> io::Result<()> {
            let mut f = File::create(&tmp_path)?;
            f.write_all(jpeg_bytes)?;
            f.flush()?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            let label = format_write_error(&e);
            self.mark_quarantined(&conn, session_id, &frame_id, &label);
            return Err(label);
        }

        let staged = StagedFrame {
            frame: CaptureFrame {
                frame_id,
                session_id: session_id.to_string(),
                project_id: project_id.to_string(),
                rel_path,
                sha256: String::new(),
                byte_len: 0,
                width: 0,
                height: 0,
                t_us,
                state: FrameState::Pending,
                selected: true,
                blur_hint: false,
                duplicate_hint: false,
                sharpness_score: None,
                dhash_hex: None,
                quality_note: None,
                created_at,
            },
            tmp_path,
            final_path,
        };
        self.finish_staged_bytes(&mut conn, &staged, jpeg_bytes)
    }

    /// Fast staging step for decoupled capture: inserts a `pending` row and
    /// moves the camera temp file into the session's `images/<id>.jpg.tmp`
    /// without decoding the full-resolution JPEG or computing SHA-256 yet.
    pub fn stage_frame_from_file(
        &self,
        project_id: &str,
        session_id: &str,
        source_path: &Path,
        t_us: u64,
    ) -> Result<StagedFrame, String> {
        let conn = self.conn()?;
        let (frame_id, rel_path, final_path, tmp_path, created_at) =
            self.allocate_pending_frame(&conn, project_id, session_id, t_us)?;

        let move_res = move_file_with_fallback(source_path, &tmp_path);
        if let Err(e) = move_res {
            let _ = fs::remove_file(&tmp_path);
            let label = format_write_error(&e);
            self.mark_quarantined(&conn, session_id, &frame_id, &label);
            return Err(label);
        }

        let byte_len = fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0);
        Ok(StagedFrame {
            frame: CaptureFrame {
                frame_id,
                session_id: session_id.to_string(),
                project_id: project_id.to_string(),
                rel_path,
                sha256: String::new(),
                byte_len,
                width: 0,
                height: 0,
                t_us,
                state: FrameState::Pending,
                selected: true,
                blur_hint: false,
                duplicate_hint: false,
                sharpness_score: None,
                dhash_hex: None,
                quality_note: None,
                created_at,
            },
            tmp_path,
            final_path,
        })
    }

    /// Completes background verification for a staged frame: reads the staged
    /// JPEG once, decodes once to verify integrity and produce the oriented
    /// 320x320 thumbnail cache, computes SHA-256, renames into place, and
    /// transitions the database row to `committed`.
    pub(crate) fn commit_staged_frame(
        &self,
        staged: &StagedFrame,
    ) -> Result<CommittedFrameData, String> {
        let mut conn = self.conn()?;
        let jpeg_bytes = match fs::read(&staged.tmp_path) {
            Ok(b) => b,
            Err(e) => {
                let msg = format!("读取待校验帧失败: {e}");
                self.mark_quarantined(&conn, &staged.frame.session_id, &staged.frame.frame_id, &msg);
                return Err(msg);
            }
        };
        self.finish_staged_bytes(&mut conn, staged, &jpeg_bytes)
    }

    fn allocate_pending_frame(
        &self,
        conn: &Connection,
        project_id: &str,
        session_id: &str,
        t_us: u64,
    ) -> Result<(String, String, PathBuf, PathBuf, String), String> {
        let next_idx: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(CAST(frame_id AS INTEGER)), 0) + 1 FROM frames WHERE session_id = ?1",
                params![session_id],
                |r| r.get(0),
            )
            .map_err(|e| format!("分配帧号失败: {e}"))?;
        let frame_id = format!("{next_idx:06}");
        let rel_path = format!("projects/{project_id}/sessions/{session_id}/images/{frame_id}.jpg");
        let final_path = self.abs_path(&rel_path);
        let images_dir = final_path
            .parent()
            .ok_or_else(|| "无效的图片目录".to_string())?;
        fs::create_dir_all(images_dir).map_err(|e| format!("创建图片目录失败: {e}"))?;
        let tmp_path = images_dir.join(format!("{frame_id}.jpg.tmp"));
        let created_at = now_rfc3339();

        conn.execute(
            "INSERT INTO frames (frame_id, session_id, project_id, rel_path, sha256, byte_len, width, height, t_us, state, selected, created_at)
             VALUES (?1, ?2, ?3, ?4, '', 0, 0, 0, ?5, 'pending', 1, ?6)",
            params![frame_id, session_id, project_id, rel_path, t_us as i64, created_at],
        )
        .map_err(|e| format!("登记待写帧失败: {e}"))?;

        Ok((frame_id, rel_path, final_path, tmp_path, created_at))
    }

    fn mark_quarantined(&self, conn: &Connection, session_id: &str, frame_id: &str, note: &str) {
        let _ = conn.execute(
            "UPDATE frames SET state = 'quarantined', quality_note = ?1 WHERE session_id = ?2 AND frame_id = ?3",
            params![note, session_id, frame_id],
        );
    }

    fn finish_staged_bytes(
        &self,
        conn: &mut Connection,
        staged: &StagedFrame,
        jpeg_bytes: &[u8],
    ) -> Result<CommittedFrameData, String> {
        let frame_id = &staged.frame.frame_id;
        let session_id = &staged.frame.session_id;
        let project_id = &staged.frame.project_id;

        // Single-pass JPEG decode: verify integrity, capture raw dimensions,
        // and immediately downsample to an oriented 320x320 thumbnail so the
        // full-resolution buffer is dropped right away.
        let (width, height, thumb) = match decode_jpeg_and_thumb(jpeg_bytes) {
            Ok(decoded) => decoded,
            Err(e) => {
                let q_dir = self.quarantine_dir().join(session_id);
                let _ = fs::create_dir_all(&q_dir);
                let _ = fs::rename(&staged.tmp_path, q_dir.join(format!("{frame_id}.jpg.corrupt")));
                self.mark_quarantined(conn, session_id, frame_id, &format!("JPEG 解码校验失败: {e}"));
                return Err(format!("帧图像校验失败: {e}"));
            }
        };

        let sha256 = sha256_bytes(jpeg_bytes);
        let byte_len = jpeg_bytes.len() as u64;
        let exif_focal_px = capture_format::extract_focal_length_px(jpeg_bytes);

        // Atomic rename into final path.
        if let Err(e) = fs::rename(&staged.tmp_path, &staged.final_path) {
            let _ = fs::remove_file(&staged.tmp_path);
            let msg = format!("提交帧文件失败: {e}");
            self.mark_quarantined(conn, session_id, frame_id, &msg);
            return Err(msg);
        }

        // Write-through thumbnail cache (best-effort; never fails photo commit).
        let _ = self.write_thumb_cache(project_id, session_id, frame_id, &thumb);

        // Commit frame record in transaction.
        let tx = conn.transaction().map_err(|e| format!("开启提交事务失败: {e}"))?;
        tx.execute(
            "UPDATE frames
             SET sha256 = ?1, byte_len = ?2, width = ?3, height = ?4, state = 'committed'
             WHERE session_id = ?5 AND frame_id = ?6",
            params![
                sha256,
                byte_len as i64,
                width as i64,
                height as i64,
                session_id,
                frame_id
            ],
        )
        .map_err(|e| format!("提交帧记录失败: {e}"))?;
        tx.execute(
            "UPDATE projects SET updated_at = ?1 WHERE project_id = ?2",
            params![now_rfc3339(), project_id],
        )
        .map_err(|e| format!("更新项目时间失败: {e}"))?;
        tx.commit().map_err(|e| format!("提交事务失败: {e}"))?;

        let frame = CaptureFrame {
            frame_id: frame_id.clone(),
            session_id: session_id.clone(),
            project_id: project_id.clone(),
            rel_path: staged.frame.rel_path.clone(),
            sha256,
            byte_len,
            width,
            height,
            t_us: staged.frame.t_us,
            state: FrameState::Committed,
            selected: true,
            blur_hint: false,
            duplicate_hint: false,
            sharpness_score: None,
            dhash_hex: None,
            quality_note: None,
            created_at: staged.frame.created_at.clone(),
        };
        Ok(CommittedFrameData {
            frame,
            thumb,
            exif_focal_px,
        })
    }

    pub fn set_frame_selected(
        &self,
        session_id: &str,
        frame_id: &str,
        selected: bool,
    ) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute(
            "UPDATE frames SET selected = ?1 WHERE session_id = ?2 AND frame_id = ?3 AND state = 'committed'",
            params![if selected { 1 } else { 0 }, session_id, frame_id],
        )
        .map_err(|e| format!("更新选片状态失败: {e}"))?;
        Ok(())
    }

    /// Re-selection on an already exported session branches a new session ID so
    /// exported sessions remain immutable (required by the v1 package contract).
    pub fn branch_reselection_session(
        &self,
        project_id: &str,
        source_session_id: &str,
        selected_frame_ids: &[String],
    ) -> Result<CaptureSession, String> {
        let new_session = self.create_session(project_id, Some(source_session_id), "reselection")?;
        let source_frames = self.list_frames(source_session_id)?;
        let source_geometry = self.frame_geometry(source_session_id)?;
        let mut remap = std::collections::HashMap::new();
        let mut t_offset = 0u64;
        for (idx, frame) in source_frames
            .iter()
            .filter(|f| f.state == FrameState::Committed && selected_frame_ids.contains(&f.frame_id))
            .enumerate()
        {
            let bytes = fs::read(self.abs_path(&frame.rel_path))
                .map_err(|e| format!("读取原帧失败: {e}"))?;
            if idx == 0 {
                t_offset = frame.t_us;
            }
            let copied = self.save_frame(
                project_id,
                &new_session.session_id,
                &bytes,
                frame.t_us.saturating_sub(t_offset),
            )?;
            if let Some(geometry) = source_geometry.get(&frame.frame_id) {
                remap.insert(frame.frame_id.clone(), copied.frame_id.clone());
                let mut geometry = geometry.clone();
                if let Some(m) = geometry.metadata.as_mut() {
                    if let Some(route) = m.route.as_mut() {
                        route.source_session_id = Some(source_session_id.to_owned());
                        route.link_frame_id = route.link_frame_id.as_ref().and_then(|id| remap.get(id).cloned());
                    }
                    if let Some(q) = m.quality.as_mut() {
                        q.reference_frame_id = q.reference_frame_id.as_ref().and_then(|id| remap.get(id).cloned());
                        if q.reference_frame_id.is_none() {
                            q.matched_features = 0;
                            q.parallax_residual_px = None;
                            q.shared_feature_ratio = None;
                        }
                    }
                    if m.samples.is_some() {
                        fs::copy(self.abs_path(&frame.rel_path).with_extension("bin"),
                                 self.abs_path(&copied.rel_path).with_extension("bin"))
                            .map_err(|e| format!("复制传感器附件失败: {e}"))?;
                    }
                }
                self.record_frame_geometry(&new_session.session_id, &copied.frame_id, &geometry)?;
            }
        }
        let refreshed = self
            .list_sessions(project_id)?
            .into_iter()
            .find(|s| s.session_id == new_session.session_id)
            .ok_or_else(|| "无法读取新建重选会话".to_string())?;
        Ok(refreshed)
    }

    /// Recovers after an interrupted write or killed process (CAP-P2-02 / C09):
    /// * Complete committed files stay intact.
    /// * `pending` rows whose final file exists and decodes cleanly are promoted.
    /// * Truncated / corrupt `.tmp` or `pending` files are moved to `quarantine/`.
    /// * Committed rows whose file vanished are flagged `missing`.
    pub fn recover(&self) -> Result<RecoveryReport, String> {
        let conn = self.conn()?;
        let mut report = RecoveryReport {
            recovered_frames: 0,
            quarantined_files: 0,
            missing_frames: 0,
        };

        let pending_rows: Vec<(String, String, String, String)> = {
            let mut stmt = conn
                .prepare("SELECT project_id, session_id, frame_id, rel_path FROM frames WHERE state = 'pending'")
                .map_err(|e| format!("查询待恢复帧失败: {e}"))?;
            let collected = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
                .map_err(|e| format!("读取待恢复帧失败: {e}"))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("读取待恢复行失败: {e}"))?;
            collected
        };

        for (_, session_id, frame_id, rel_path) in pending_rows {
            let final_path = self.abs_path(&rel_path);
            let tmp_path = final_path.with_extension("jpg.tmp");
            let candidate = if final_path.is_file() {
                Some((final_path.clone(), false))
            } else if tmp_path.is_file() {
                Some((tmp_path.clone(), true))
            } else {
                None
            };

            if let Some((path, is_tmp)) = candidate {
                let bytes = fs::read(&path).unwrap_or_default();
                match image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg) {
                    Ok(img) => {
                        if is_tmp {
                            fs::rename(&path, &final_path)
                                .map_err(|e| format!("恢复重命名失败: {e}"))?;
                        }
                        let sha = sha256_bytes(&bytes);
                        conn.execute(
                            "UPDATE frames SET sha256 = ?1, byte_len = ?2, width = ?3, height = ?4, state = 'committed'
                             WHERE session_id = ?5 AND frame_id = ?6",
                            params![sha, bytes.len() as i64, img.width() as i64, img.height() as i64, session_id, frame_id],
                        )
                        .map_err(|e| format!("更新恢复帧失败: {e}"))?;
                        report.recovered_frames += 1;
                    }
                    Err(_) => {
                        let q_dir = self.quarantine_dir().join(&session_id);
                        let _ = fs::create_dir_all(&q_dir);
                        let dst = q_dir.join(format!("{frame_id}.quarantined"));
                        let _ = fs::rename(&path, &dst);
                        conn.execute(
                            "UPDATE frames SET state = 'quarantined', quality_note = '中断导致文件损坏，已隔离'
                             WHERE session_id = ?1 AND frame_id = ?2",
                            params![session_id, frame_id],
                        )
                        .map_err(|e| format!("标记隔离帧失败: {e}"))?;
                        report.quarantined_files += 1;
                    }
                }
            } else {
                conn.execute(
                    "UPDATE frames SET state = 'quarantined', quality_note = '中断后未找到文件'
                     WHERE session_id = ?1 AND frame_id = ?2",
                    params![session_id, frame_id],
                )
                .map_err(|e| format!("标记缺失待写帧失败: {e}"))?;
                report.quarantined_files += 1;
            }
        }

        // Check committed frames for missing files.
        let committed_rows: Vec<(String, String, String)> = {
            let mut stmt = conn
                .prepare("SELECT session_id, frame_id, rel_path FROM frames WHERE state = 'committed'")
                .map_err(|e| format!("查询已提交帧失败: {e}"))?;
            let collected = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .map_err(|e| format!("读取已提交帧失败: {e}"))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("读取已提交行失败: {e}"))?;
            collected
        };
        for (session_id, frame_id, rel_path) in committed_rows {
            if !self.abs_path(&rel_path).is_file() {
                conn.execute(
                    "UPDATE frames SET state = 'missing', quality_note = '本地原件缺失'
                     WHERE session_id = ?1 AND frame_id = ?2",
                    params![session_id, frame_id],
                )
                .map_err(|e| format!("标记缺失帧失败: {e}"))?;
                report.missing_frames += 1;
            }
        }

        // Quarantine any stray `.tmp` files under sessions.
        let projects_dir = self.root.join("projects");
        if let Ok(projects) = fs::read_dir(&projects_dir) {
            for proj in projects.flatten() {
                let sessions_dir = proj.path().join("sessions");
                if let Ok(sessions) = fs::read_dir(&sessions_dir) {
                    for sess in sessions.flatten() {
                        let images_dir = sess.path().join("images");
                        if let Ok(files) = fs::read_dir(&images_dir) {
                            for f in files.flatten() {
                                let name = f.file_name().to_string_lossy().to_string();
                                if name.ends_with(".tmp") {
                                    let q_dir = self.quarantine_dir().join(sess.file_name());
                                    let _ = fs::create_dir_all(&q_dir);
                                    let _ = fs::rename(f.path(), q_dir.join(&name));
                                    report.quarantined_files += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        let _ = conn.execute("PRAGMA optimize", []);
        Ok(report)
    }

    fn thumb_target(&self, project_id: &str, session_id: &str, frame_id: &str) -> (PathBuf, PathBuf) {
        let folder = self.thumb_cache_dir().join(project_id).join(session_id);
        let target = folder.join(format!("{frame_id}.jpg"));
        (folder, target)
    }

    fn write_thumb_cache(
        &self,
        project_id: &str,
        session_id: &str,
        frame_id: &str,
        thumb: &image::DynamicImage,
    ) -> Result<Vec<u8>, String> {
        let mut out = io::Cursor::new(Vec::new());
        thumb
            .write_to(&mut out, image::ImageFormat::Jpeg)
            .map_err(|e| e.to_string())?;
        let bytes = out.into_inner();
        let (folder, target) = self.thumb_target(project_id, session_id, frame_id);
        let tmp = target.with_extension("tmp");
        if fs::create_dir_all(folder).and_then(|_| fs::write(&tmp, &bytes)).is_ok() {
            let _ = fs::rename(tmp, target);
        }
        Ok(bytes)
    }

    /// Reads a cached thumbnail without triggering any full-resolution JPEG decode.
    pub fn cached_thumbnail(&self, session_id: &str, frame_id: &str) -> Result<Option<Vec<u8>>, String> {
        let target = self.thumbnail_file_path(session_id, frame_id)?;
        Ok(fs::read(target).ok())
    }

    /// Resolves the on-disk thumbnail cache path for a committed frame.
    pub fn thumbnail_file_path(&self, session_id: &str, frame_id: &str) -> Result<PathBuf, String> {
        let (project, session, frame): (String, String, String) = self
            .conn()?
            .query_row(
                "SELECT project_id, session_id, frame_id FROM frames
                 WHERE session_id = ?1 AND frame_id = ?2 AND state = 'committed'",
                params![session_id, frame_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .map_err(|e| format!("读取照片记录失败: {e}"))?;
        let (_, target) = self.thumb_target(&project, &session, &frame);
        Ok(target)
    }

    pub fn thumbnail(&self, session_id: &str, frame_id: &str) -> Result<Vec<u8>, String> {
        use image::ImageDecoder;
        // Resolve all path components from an existing committed frame.
        let (project, session, frame, rel): (String, String, String, String) = self.conn()?
            .query_row(
                "SELECT project_id, session_id, frame_id, rel_path FROM frames
                 WHERE session_id = ?1 AND frame_id = ?2 AND state = 'committed'",
                params![session_id, frame_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            ).map_err(|e| format!("读取照片记录失败: {e}"))?;
        let (_, target) = self.thumb_target(&project, &session, &frame);
        if let Ok(bytes) = fs::read(&target) {
            return Ok(bytes);
        }
        let mut decoder = image::ImageReader::open(self.abs_path(&rel))
            .map_err(|e| e.to_string())?.into_decoder().map_err(|e| e.to_string())?;
        let orientation = decoder.orientation().map_err(|e| e.to_string())?;
        let mut thumb = image::DynamicImage::from_decoder(decoder)
            .map_err(|e| e.to_string())?.thumbnail(320, 320);
        thumb.apply_orientation(orientation);
        self.write_thumb_cache(&project, &session, &frame, &thumb)
    }

    /// Returns a bounded high-resolution preview JPEG (max 1600px longest side)
    /// with EXIF orientation applied for the lightbox viewer, without modifying
    /// the original file or loading huge uncompressed bitmaps into the WebView.
    pub fn preview_image(&self, session_id: &str, frame_id: &str) -> Result<Vec<u8>, String> {
        use image::ImageDecoder;
        let rel: String = self
            .conn()?
            .query_row(
                "SELECT rel_path FROM frames
                 WHERE session_id = ?1 AND frame_id = ?2 AND state = 'committed'",
                params![session_id, frame_id],
                |row| row.get(0),
            )
            .map_err(|e| format!("读取照片记录失败: {e}"))?;
        let mut decoder = image::ImageReader::open(self.abs_path(&rel))
            .map_err(|e| format!("读取原片失败: {e}"))?
            .into_decoder()
            .map_err(|e| format!("解码原片失败: {e}"))?;
        let orientation = decoder
            .orientation()
            .map_err(|e| format!("读取图像方向失败: {e}"))?;
        let mut img = image::DynamicImage::from_decoder(decoder)
            .map_err(|e| format!("解码原片像素失败: {e}"))?;
        if img.width().max(img.height()) > 1600 {
            img = img.thumbnail(1600, 1600);
        }
        img.apply_orientation(orientation);
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88)
            .encode_image(&img)
            .map_err(|e| format!("编码预览失败: {e}"))?;
        Ok(out)
    }

    /// Clears only rebuildable thumbnail cache; never touches original images.
    pub fn clear_thumbnail_cache(&self) -> Result<u64, String> {
        let dir = self.thumb_cache_dir();
        if !dir.exists() {
            return Ok(0);
        }
        let freed = dir_size(&dir);
        fs::remove_dir_all(&dir).map_err(|e| format!("清理缩略图缓存失败: {e}"))?;
        Ok(freed)
    }

    pub fn project_delete_impact(&self, project_id: &str) -> Result<DeleteProjectImpact, String> {
        let conn = self.conn()?;
        let name: String = conn
            .query_row(
                "SELECT name FROM projects WHERE project_id = ?1",
                params![project_id],
                |r| r.get(0),
            )
            .map_err(|_| "项目不存在".to_string())?;
        let session_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sessions WHERE project_id = ?1",
                params![project_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let exported_session_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sessions WHERE project_id = ?1 AND exported_at IS NOT NULL",
                params![project_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let frame_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM frames WHERE project_id = ?1 AND state = 'committed'",
                params![project_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let total_bytes: i64 = conn
            .query_row(
                "SELECT COALESCE(SUM(byte_len), 0) FROM frames WHERE project_id = ?1 AND state = 'committed'",
                params![project_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok(DeleteProjectImpact {
            project_id: project_id.to_string(),
            name,
            session_count: session_count as usize,
            frame_count: frame_count as usize,
            total_bytes: total_bytes as u64,
            exported_session_count: exported_session_count as usize,
        })
    }

    pub fn delete_project(&self, project_id: &str) -> Result<(), String> {
        let conn = self.conn()?;
        // Only a persisted, app-generated identifier can name a project directory.
        if !project_id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
            return Err("无效的项目标识".into());
        }
        let deleted = conn.execute(
            "DELETE FROM projects WHERE project_id = ?1",
            params![project_id],
        )
        .map_err(|e| format!("删除项目失败: {e}"))?;
        if deleted == 0 {
            return Ok(());
        }
        let dir = self.root.join("projects").join(project_id);
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        let thumbs = self.thumb_cache_dir().join(project_id);
        if thumbs.exists() {
            let _ = fs::remove_dir_all(&thumbs);
        }
        Ok(())
    }

    pub fn record_export(&self, rec: &ExportRecord, session_ids: &[String]) -> Result<(), String> {
        let mut conn = self.conn()?;
        let tx = conn.transaction().map_err(|e| format!("开启导出记录事务失败: {e}"))?;
        tx.execute(
            "INSERT INTO exports (export_id, package_id, project_id, session_ids_json, package_bytes, package_sha256, target_label, status, error_message, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                rec.export_id,
                rec.package_id,
                rec.project_id,
                rec.session_ids_json,
                rec.package_bytes as i64,
                rec.package_sha256,
                rec.target_label,
                rec.status,
                rec.error_message,
                rec.created_at
            ],
        )
        .map_err(|e| format!("记录导出历史失败: {e}"))?;
        if rec.status == "succeeded" {
            for sid in session_ids {
                tx.execute(
                    "UPDATE sessions SET exported_at = ?1, closed_at = COALESCE(closed_at, ?1) WHERE session_id = ?2",
                    params![rec.created_at, sid],
                )
                .map_err(|e| format!("更新会话导出时间失败: {e}"))?;
            }
        }
        tx.commit().map_err(|e| format!("提交导出记录失败: {e}"))?;
        Ok(())
    }

    pub fn sha256_of_frame_file(&self, frame: &CaptureFrame) -> Result<String, String> {
        let mut f = File::open(self.abs_path(&frame.rel_path))
            .map_err(|e| format!("读取原片失败: {e}"))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 32 * 1024];
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("读取原片失败: {e}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = hasher.finalize();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for b in digest {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        Ok(out)
    }
}

fn format_write_error(e: &io::Error) -> String {
    let is_no_space = matches!(e.raw_os_error(), Some(28) | Some(112));
    if is_no_space {
        format!("NO_SPACE: 存储空间不足，写入失败: {e}")
    } else {
        format!("写入帧文件失败: {e}")
    }
}

fn move_file_with_fallback(src: &Path, dst: &Path) -> io::Result<()> {
    match fs::rename(src, dst) {
        Ok(()) => {
            #[cfg(unix)]
            if let Ok(f) = File::open(dst) {
                let _ = f.sync_all();
            }
            Ok(())
        }
        Err(_) => {
            let mut input = File::open(src)?;
            let mut output = File::create(dst)?;
            io::copy(&mut input, &mut output)?;
            output.flush()?;
            output.sync_all()?;
            drop(input);
            let _ = fs::remove_file(src);
            Ok(())
        }
    }
}

fn decode_jpeg_and_thumb(jpeg_bytes: &[u8]) -> Result<(u32, u32, image::DynamicImage), String> {
    use image::{codecs::jpeg::JpegDecoder, ImageDecoder};

    let mut decoder = JpegDecoder::new(io::Cursor::new(jpeg_bytes)).map_err(|e| e.to_string())?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let img = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    let width = img.width();
    let height = img.height();
    let mut thumb = img.thumbnail(320, 320);
    drop(img);
    thumb.apply_orientation(orientation);
    Ok((width, height, thumb))
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size(&p);
            } else if let Ok(meta) = p.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

fn init_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            parent_session_id TEXT,
            kind TEXT NOT NULL DEFAULT 'capture',
            created_at TEXT NOT NULL,
            closed_at TEXT,
            exported_at TEXT,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS frames (
            frame_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            byte_len INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            t_us INTEGER NOT NULL,
            state TEXT NOT NULL,
            selected INTEGER NOT NULL DEFAULT 1,
            blur_hint INTEGER NOT NULL DEFAULT 0,
            duplicate_hint INTEGER NOT NULL DEFAULT 0,
            sharpness_score REAL,
            dhash_hex TEXT,
            quality_note TEXT,
            created_at TEXT NOT NULL,
            PRIMARY KEY (session_id, frame_id),
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS frame_geometry (
            session_id TEXT NOT NULL,
            frame_id TEXT NOT NULL,
            geometry_json TEXT NOT NULL,
            PRIMARY KEY (session_id, frame_id),
            FOREIGN KEY (session_id, frame_id) REFERENCES frames (session_id, frame_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS exports (
            export_id TEXT PRIMARY KEY,
            package_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            session_ids_json TEXT NOT NULL,
            package_bytes INTEGER NOT NULL,
            package_sha256 TEXT NOT NULL,
            target_label TEXT NOT NULL,
            status TEXT NOT NULL,
            error_message TEXT,
            created_at TEXT NOT NULL
        );",
    )
    .map_err(|e| format!("初始化 capture.db 失败: {e}"))?;
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?1)",
        params![DB_SCHEMA_VERSION.to_string()],
    )
    .map_err(|e| format!("写入 schema 版本失败: {e}"))?;
    Ok(())
}
