//! Capture package import: provenance tables, staging, one-transaction
//! registration, restart recovery and deletion history.
//!
//! The contract is the "写入、中断与回退" table of
//! `docs/实现方案/CAP-离线采集与桌面训练/P1-采集包与桌面导入.md` plus the
//! idempotency rules in `采集包格式.md`:
//!
//! * A session is looked up by `(projectId, sessionId)`. Equal content is
//!   skipped, different content under the same ID aborts the whole import, and
//!   a session that was deleted is only imported again when the caller names it.
//! * Photos are copied into `assets/images/<batchId>/`, provenance into
//!   `assets/captures/<importId>/`. Nothing outside the project is changed and
//!   the package itself is never moved or read again later.
//! * Files are staged under `.capture-imports/<importId>/` together with a
//!   record of what the operation is going to create, moved into place, then
//!   every row is written in one transaction. The `capture_imports` row is the
//!   completion marker: once it exists the files belong to the project, before
//!   that [`recover_capture_imports`] reclaims them on the next open.

use super::*;
use capture_format::{Extractor, Limits, Package, ReadObserver, CHECKSUMS_PATH, MANIFEST_PATH};
use std::fs;
use std::io::{self, BufReader, Write};
use std::time::SystemTime;

/// Staging root inside the project. Living on the same volume as `assets`
/// makes the commit a rename.
const STAGING_ROOT: &str = ".capture-imports";
/// The operation record inside a staging directory.
const OPERATION_RECORD: &str = "operation.json";
const RECORD_VERSION: u32 = 1;
const IMAGE_TARGET: &str = "assets/images";
const CAPTURE_TARGET: &str = "assets/captures";
/// Provenance file written next to the package's own two JSON files.
const SOURCE_RECORD: &str = "import.json";
/// Reserved on top of the package bytes for the records this import writes.
const RECORD_MARGIN: u64 = 64 << 10;
/// Files an operating system drops into folders a person browsed. They hold
/// nothing of the project and must not block reclaiming an import's directory.
const SYSTEM_LITTER: [&str; 3] = ["Thumbs.db", "desktop.ini", ".DS_Store"];

/// Error codes, the prefix of the message this module returns.
pub const ERR_CANCELLED: &str = "CAPTURE_IMPORT_CANCELLED";
pub const ERR_CONFLICT: &str = "CAPTURE_IMPORT_CONFLICT";
pub const ERR_DELETED: &str = "CAPTURE_IMPORT_DELETED";
pub const ERR_CHANGED: &str = "CAPTURE_IMPORT_CHANGED";
pub const ERR_NO_SPACE: &str = "CAPTURE_IMPORT_NO_SPACE";

/// What an import would do with one session of a package.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum SessionDisposition {
    /// Not registered yet; becomes a new batch.
    New,
    /// Registered with the same content; skipped.
    Duplicate,
    /// Registered with other content under the same session ID; aborts the import.
    Conflict,
    /// Registered earlier and deleted since; needs an explicit request.
    DeletedEarlier,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionPlan {
    pub session_id: String,
    pub disposition: SessionDisposition,
    pub frame_count: usize,
    /// Bytes of the session's images.
    pub file_bytes: u64,
    /// The batch that already holds this session, when there is one.
    pub batch_id: Option<String>,
}

/// The outcome of a check, before anything is written.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureImportPlan {
    /// Digest of the package content. Pass it back to the import so a package
    /// that changed in between is refused.
    pub fingerprint: String,
    pub project_id: String,
    pub project_name: String,
    pub package_id: String,
    pub package_bytes: u64,
    pub session_count: usize,
    pub frame_count: usize,
    pub new_session_count: usize,
    pub duplicate_session_count: usize,
    pub conflict_session_count: usize,
    pub deleted_session_count: usize,
    /// Bytes this import would write into the project.
    pub new_bytes: u64,
    /// Free bytes on the project's volume, when the platform can tell.
    pub available_bytes: Option<u64>,
    pub sessions: Vec<SessionPlan>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum CaptureImportPhase {
    Checking,
    Copying,
    Registering,
    Completed,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CaptureImportProgress {
    pub phase: CaptureImportPhase,
    pub processed_files: usize,
    pub total_files: Option<usize>,
    pub current_file: Option<String>,
}

impl CaptureImportProgress {
    const fn new(
        phase: CaptureImportPhase,
        processed_files: usize,
        total_files: Option<usize>,
        current_file: Option<String>,
    ) -> Self {
        Self {
            phase,
            processed_files,
            total_files,
            current_file,
        }
    }
}

/// Options of a check and of an import.
pub struct CaptureImportOptions<'a> {
    /// Fingerprint of the checked package. The import refuses a package whose
    /// content no longer matches it.
    pub expected_fingerprint: Option<String>,
    /// Sessions to import again although they were deleted from this project.
    /// Only the sessions named here are revived.
    pub reimport_sessions: Vec<String>,
    /// Polled between files. Once it returns `true` the import stops and
    /// leaves nothing behind. It is not polled while rows are written.
    pub is_cancelled: &'a dyn Fn() -> bool,
    pub limits: Limits,
}

impl Default for CaptureImportOptions<'_> {
    fn default() -> Self {
        fn never() -> bool {
            false
        }
        Self {
            expected_fingerprint: None,
            reimport_sessions: Vec::new(),
            is_cancelled: &never,
            limits: Limits::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SkippedSession {
    pub session_id: String,
    pub batch_id: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureImportResult {
    /// ID of the import, also the name of its provenance directory. Empty when
    /// nothing was registered.
    pub import_id: String,
    /// The batches this import registered, in session order.
    pub batches: Vec<AssetBatch>,
    /// Sessions that were already registered and therefore left alone.
    pub skipped: Vec<SkippedSession>,
    pub frame_count: usize,
    pub written_bytes: u64,
}

/// A live capture batch, for marking batches that came from a phone.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureSessionInfo {
    pub batch_id: String,
    pub import_id: String,
    pub session_id: String,
    pub project_id: String,
    pub project_name: String,
    pub package_id: String,
    pub imported_at: String,
}

/// Camera geometry and focal prior resolved from an imported capture package's
/// archived `manifest.json` without reading external packages or original EXIF.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureFramePrior {
    pub media_id: i64,
    pub import_id: String,
    pub project_id: String,
    pub session_id: String,
    pub frame_id: String,
    pub focal_length_px: Option<f64>,
    #[serde(default)]
    pub geometry: Option<capture_format::FrameGeometry>,
    pub ref_width: u32,
    pub ref_height: u32,
    pub sha256: String,
    pub source: String,
    pub warning: Option<String>,
}

/// Looks up capture provenance & optional `focalLengthPx` priors for the given
/// local `media_id`s directly from project-internal records (`capture_frames`,
/// `capture_imports`, and archived `assets/captures/<importId>/manifest.json`).
///
/// Ordinary (non-capture) photos have no rows in `capture_frames` and are
/// simply omitted from the returned map. Missing or unreadable archived
/// manifests degrade cleanly to a warning entry without failing reconstruction.
pub fn lookup_capture_priors_for_media(
    project_dir: &Path,
    conn: &Connection,
    media_ids: &[i64],
) -> std::collections::HashMap<i64, CaptureFramePrior> {
    use std::collections::{HashMap, HashSet};

    let mut out: HashMap<i64, CaptureFramePrior> = HashMap::new();
    if media_ids.is_empty() {
        return out;
    }
    let id_set: HashSet<i64> = media_ids.iter().copied().collect();
    let mut stmt = match conn.prepare_cached(
        "SELECT f.media_id, f.import_id, i.project_id, f.session_id, f.frame_id,
                f.width, f.height, f.sha256
         FROM capture_frames f
         JOIN capture_imports i ON i.import_id = f.import_id
         WHERE f.deleted_at IS NULL",
    ) {
        Ok(s) => s,
        Err(_) => return out,
    };

    struct FrameRow {
        media_id: i64,
        import_id: String,
        project_id: String,
        session_id: String,
        frame_id: String,
        width: u32,
        height: u32,
        sha256: String,
    }

    let rows: Vec<FrameRow> = stmt
        .query_map([], |r| {
            Ok(FrameRow {
                media_id: r.get(0)?,
                import_id: r.get(1)?,
                project_id: r.get(2)?,
                session_id: r.get(3)?,
                frame_id: r.get(4)?,
                width: r.get::<_, i64>(5)?.max(0) as u32,
                height: r.get::<_, i64>(6)?.max(0) as u32,
                sha256: r.get(7)?,
            })
        })
        .ok()
        .map(|iter| {
            iter.flatten()
                .filter(|row| id_set.contains(&row.media_id))
                .collect()
        })
        .unwrap_or_default();

    // Reused by camera grouping and the alignment editor. Index once per
    // archive, rather than scanning all frames for each registered image.
    struct ArchivedFrames {
        project_id: String,
        sessions: HashMap<String, HashMap<String, capture_format::Frame>>,
    }
    let mut manifest_cache: HashMap<String, Result<ArchivedFrames, String>> = HashMap::new();

    for row in rows {
        let parsed = manifest_cache
            .entry(row.import_id.clone())
            .or_insert_with(|| {
                if !is_internal_id(&row.import_id, "cap_") {
                    return Err("归档导入 ID 无效".to_string());
                }
                let path = project_dir
                    .join(CAPTURE_TARGET)
                    .join(&row.import_id)
                    .join("manifest.json");
                let bytes = fs::read(&path)
                    .map_err(|e| format!("无法读取归档 manifest.json（{}）: {e}", row.import_id))?;
                let manifest: capture_format::Manifest = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("归档 manifest.json 解析失败（{}）: {e}", row.import_id))?;
                if manifest.schema_version != capture_format::SCHEMA_VERSION {
                    return Err(format!(
                        "归档 manifest schemaVersion {} 不受支持",
                        manifest.schema_version
                    ));
                }
                let mut sessions = HashMap::new();
                for session in manifest.sessions {
                    let mut frames = HashMap::with_capacity(session.frames.len());
                    for frame in session.frames {
                        if frames.insert(frame.frame_id.clone(), frame).is_some() {
                            return Err("归档清单中存在重复帧 ID".into());
                        }
                    }
                    if sessions.insert(session.session_id, frames).is_some() {
                        return Err("归档清单中存在重复会话 ID".into());
                    }
                }
                Ok(ArchivedFrames { project_id: manifest.project_id, sessions })
            });

        let mut geometry = None;
        let (focal, source, warning) = match parsed {
            Err(err) => (None, "capture_manifest_unreadable".to_string(), Some(err.clone())),
            Ok(manifest) if manifest.project_id != row.project_id => (
                None,
                "capture_manifest_mismatch".to_string(),
                Some(format!(
                    "归档清单 projectId 与数据库记录不一致（{} != {}）",
                    manifest.project_id, row.project_id
                )),
            ),
            Ok(manifest) => {
                let frame_opt = manifest.sessions.get(&row.session_id)
                    .and_then(|frames| frames.get(&row.frame_id));
                geometry = frame_opt.and_then(|f| f.geometry.as_ref()).filter(|g| g.is_valid()).cloned();
                match frame_opt {
                    None => (
                        None,
                        "capture_manifest_missing_frame".to_string(),
                        Some(format!(
                            "归档清单中未找到帧 {}/{}",
                            row.session_id, row.frame_id
                        )),
                    ),
                    Some(frame) => match frame.focal_length_px {
                        Some(f) if f.is_finite() && f > 0.0 => (
                            Some(f),
                            "capture_manifest_focal_length_px".to_string(),
                            None,
                        ),
                        Some(f) => (
                            None,
                            "capture_manifest_invalid_focal".to_string(),
                            Some(format!("归档焦距值非法：{f}")),
                        ),
                        None => (None, "capture_manifest_missing_focal".to_string(), None),
                    },
                }
            }
        };

        out.insert(
            row.media_id,
            CaptureFramePrior {
                media_id: row.media_id,
                import_id: row.import_id,
                project_id: row.project_id,
                session_id: row.session_id,
                frame_id: row.frame_id,
                focal_length_px: focal,
                geometry,
                ref_width: row.width,
                ref_height: row.height,
                sha256: row.sha256,
                source,
                warning,
            },
        );
    }

    out
}

/// Live capture batches of a project, oldest first.
pub fn capture_sessions_of(conn: &Connection) -> Result<Vec<CaptureSessionInfo>, String> {
    let mut stmt = conn
        .prepare_cached(
            "SELECT s.batch_id, s.import_id, s.session_id, i.project_id, i.project_name,
                    i.package_id, s.created_at
             FROM capture_sessions s
             JOIN capture_imports i ON i.import_id = s.import_id
             JOIN batches b ON b.id = s.batch_id
             WHERE s.deleted_at IS NULL
             ORDER BY s.created_at ASC, s.rowid ASC",
        )
        .map_err(|e| format!("查询采集包来源失败: {e}"))?;
    let rows = stmt
        .query_map([], |row| {
            Ok(CaptureSessionInfo {
                batch_id: row.get(0)?,
                import_id: row.get(1)?,
                session_id: row.get(2)?,
                project_id: row.get(3)?,
                project_name: row.get(4)?,
                package_id: row.get(5)?,
                imported_at: row.get(6)?,
            })
        })
        .map_err(|e| format!("查询采集包来源失败: {e}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("读取采集包来源失败: {e}"))
}

/// Free bytes on the volume that holds `dir`.
#[cfg(windows)]
pub fn available_space(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let dir = crate::env_detector::strip_windows_verbatim_prefix(dir);
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available = 0u64;
    // SAFETY: `wide` is a valid NUL-terminated path that outlives the call;
    // the two totals are optional and may be null.
    let found = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if found == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(available)
}

/// Free bytes on the volume that holds `dir`.
#[cfg(unix)]
pub fn available_space(dir: &Path) -> io::Result<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let path = CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "路径含有 NUL 字节"))?;
    // SAFETY: `path` is a valid C string and `stat` is a writable output buffer.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(stat.f_bavail as u64 * stat.f_frsize as u64)
}

/// Free bytes on the volume that holds `dir`.
#[cfg(not(any(windows, unix)))]
pub fn available_space(_dir: &Path) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "此平台无法查询磁盘剩余空间",
    ))
}

/// Validates a package and reports what importing it would do. Writes nothing.
pub fn plan_capture_import(
    project_dir: &Path,
    package_path: &Path,
    options: &CaptureImportOptions,
    on_progress: impl FnMut(CaptureImportProgress),
) -> Result<CaptureImportPlan, String> {
    let verified = verify_package_file(package_path, options, on_progress)?;
    let project = canonical_project(project_dir)?;
    let conn = open_project_db(&project)?;
    let sessions = classify(&conn, &verified.package)?;
    let mut plan = describe(&verified.package, &sessions);
    plan.available_bytes = available_space(&project).ok();
    Ok(plan)
}

/// Imports every new session of a package as one commit.
///
/// Holds the asset import lock from start to finish, so a second confirmation
/// of the same package waits and then finds nothing left to register.
pub fn import_capture_package(
    project_dir: &Path,
    package_path: &Path,
    options: &CaptureImportOptions,
    mut on_progress: impl FnMut(CaptureImportProgress),
) -> Result<CaptureImportResult, String> {
    let _guard = ASSET_IMPORT_LOCK
        .lock()
        .map_err(|e| format!("素材导入锁异常: {e}"))?;
    let project = canonical_project(project_dir)?;
    let mut conn = open_project_db(&project)?;
    recover_locked(&project, &conn)?;
    on_progress(CaptureImportProgress::new(
        CaptureImportPhase::Checking,
        0,
        None,
        None,
    ));
    run_import(
        &project,
        &mut conn,
        package_path,
        options,
        &mut |_| Ok(()),
        &mut on_progress,
    )
}

/// Settles staging directories left behind by an interrupted import.
pub fn recover_capture_imports(project_dir: &Path) -> Result<(), String> {
    let _guard = ASSET_IMPORT_LOCK
        .lock()
        .map_err(|e| format!("素材导入锁异常: {e}"))?;
    let project = project_dir
        .canonicalize()
        .map_err(|error| error.to_string())?;
    recover_locked(&project, &open_project_db(&project)?)
}

struct VerifiedPackage {
    package: Package,
    file_len: u64,
    file_modified: Option<SystemTime>,
}

struct Classified {
    session_index: usize,
    disposition: SessionDisposition,
    batch_id: Option<String>,
}

/// What an import is going to register.
struct Selection {
    /// Indices into the manifest of the sessions that become batches.
    new: Vec<usize>,
    skipped: Vec<SkippedSession>,
    frame_count: usize,
    image_bytes: u64,
}

/// The operation record. It is on disk before any file is and rewritten when
/// the plan grows, so a restart can tell the files of an unfinished import
/// from the project's own.
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OperationRecord {
    version: u32,
    operation_id: String,
    state: String,
    created_at: String,
    package_file_name: String,
    targets: Vec<RecordedTarget>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RecordedTarget {
    /// Project-relative, with `/` separators.
    dir: String,
    files: Vec<RecordedFile>,
}

impl RecordedTarget {
    fn file_name(&self) -> Result<&str, String> {
        self.dir
            .rsplit('/')
            .next()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| format!("导入记录中的目标目录无效：{}", self.dir))
    }

    fn staged_dir(&self, stage: &Path) -> Result<PathBuf, String> {
        let folder = match self.dir.split('/').collect::<Vec<_>>().as_slice() {
            ["assets", "images", ..] => "images",
            ["assets", "captures", ..] => "captures",
            _ => return Err(format!("导入记录中的目标目录不受管：{}", self.dir)),
        };
        Ok(stage.join(folder).join(self.file_name()?))
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RecordedFile {
    name: String,
    size: u64,
    sha256: String,
}

struct Operation {
    id: String,
    /// Absolute and canonical. Only used for containment checks; paths handed
    /// out are derived from it without the verbatim prefix.
    project: PathBuf,
    stage: PathBuf,
    record: OperationRecord,
}

impl Operation {
    fn write_record(&self) -> Result<(), String> {
        let text = serde_json::to_vec_pretty(&self.record)
            .map_err(|e| format!("序列化采集包导入记录失败: {e}"))?;
        let temporary = self.stage.join(format!("{OPERATION_RECORD}.tmp"));
        fs::write(&temporary, &text).map_err(|e| format!("写入采集包导入记录失败: {e}"))?;
        fs::rename(&temporary, self.stage.join(OPERATION_RECORD))
            .map_err(|e| format!("保存采集包导入记录失败: {e}"))
    }
}

/// Everything up to the point of no return.
struct Staged<'a> {
    verified: VerifiedPackage,
    operation: &'a mut Operation,
    /// Session index and batch ID of every session to register.
    batches: Vec<(usize, String)>,
    selection: Selection,
    written_bytes: u64,
}

impl Staged<'_> {
    /// The point of no return: moves the staged directories into the project
    /// and registers everything in one transaction. Nothing is cancelled in
    /// between; a failure rolls the rows back and the caller reclaims the files.
    fn publish(&mut self, conn: &mut Connection) -> Result<Vec<AssetBatch>, String> {
        move_into_place(self.operation)?;
        commit(conn, self.operation, &self.verified.package, &self.batches)
    }
}

enum Prepared<'a> {
    /// Every session was already registered.
    Nothing(Selection),
    Ready(Box<Staged<'a>>),
}

/// Provenance of one import, kept in `assets/captures/<importId>/import.json`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceRecord {
    schema_version: u32,
    import_id: String,
    imported_at: String,
    package: SourcePackage,
    project: SourceProject,
    sessions: Vec<SourceSession>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourcePackage {
    id: String,
    file_name: String,
    bytes: u64,
    created_at: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceProject {
    id: String,
    name: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceSession {
    session_id: String,
    session_digest: String,
    batch_id: String,
    frames: Vec<SourceFrame>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SourceFrame {
    frame_id: String,
    t_us: u64,
    sha256: String,
    width: u32,
    height: u32,
    /// Project-relative, with `/` separators.
    file: String,
    /// Optional non-sensitive focal length prior in pixels copied from manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focal_length_px: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sensor_file: Option<String>,
}

struct VerifyObserver<'a> {
    cancelled: &'a dyn Fn() -> bool,
    on_progress: &'a mut dyn FnMut(CaptureImportProgress),
}

impl ReadObserver for VerifyObserver<'_> {
    fn progress(&mut self, done: usize, total: usize, path: &str) {
        (self.on_progress)(CaptureImportProgress::new(
            CaptureImportPhase::Checking,
            done,
            Some(total),
            Some(path.to_owned()),
        ));
    }

    fn is_cancelled(&self) -> bool {
        (self.cancelled)()
    }
}

/// The progress sink and the two hooks of a running import.
struct Hooks<'a> {
    options: &'a CaptureImportOptions<'a>,
    /// Called before the n-th file is written.
    before_write: &'a mut dyn FnMut(usize) -> io::Result<()>,
    on_progress: &'a mut dyn FnMut(CaptureImportProgress),
}

fn check_cancelled(options: &CaptureImportOptions) -> Result<(), String> {
    if (options.is_cancelled)() {
        Err(format!("{ERR_CANCELLED}:采集包导入已取消，未新增任何内容"))
    } else {
        Ok(())
    }
}

fn canonical_project(project_dir: &Path) -> Result<PathBuf, String> {
    if !project_dir.is_dir() {
        return Err("项目目录不存在".to_string());
    }
    ensure_project_subdirs(project_dir)?;
    project_dir
        .canonicalize()
        .map_err(|e| format!("定位项目目录失败: {e}"))
}

/// Paths that are stored or shown keep the plain form the rest of the project
/// uses; the canonical form is only good for containment checks.
fn outward_project(project: &Path) -> PathBuf {
    crate::env_detector::strip_windows_verbatim_prefix(project)
}

fn verify_package_file(
    package_path: &Path,
    options: &CaptureImportOptions,
    mut on_progress: impl FnMut(CaptureImportProgress),
) -> Result<VerifiedPackage, String> {
    check_cancelled(options)?;
    let file = fs::File::open(package_path).map_err(|e| format!("无法打开采集包：{e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("读取采集包信息失败：{e}"))?;
    if !meta.is_file() {
        return Err("采集包不是普通文件".to_string());
    }
    let mut observer = VerifyObserver {
        cancelled: options.is_cancelled,
        on_progress: &mut on_progress,
    };
    let package = capture_format::read_package_observed(file, &options.limits, &mut observer)
        .map_err(|err| match err {
            capture_format::Error::Cancelled => {
                format!("{ERR_CANCELLED}:采集包校验已取消，未新增任何内容")
            }
            other => format!("采集包校验失败：{other}"),
        })?;
    Ok(VerifiedPackage {
        package,
        file_len: meta.len(),
        file_modified: meta.modified().ok(),
    })
}

/// Digest over the content that decides between a new, a duplicate and a
/// conflicting session. Package ID and export time are left out on purpose.
fn fingerprint_of(package: &Package) -> String {
    let mut text = format!("{}\n", package.manifest.project_id);
    for session in &package.manifest.sessions {
        text.push_str(&session.session_id);
        text.push('\t');
        text.push_str(
            package
                .session_digest(&session.session_id)
                .as_deref()
                .unwrap_or(""),
        );
        text.push('\n');
    }
    crate::reconstruction::artifact::sha256_bytes(text.as_bytes())
}

fn classify(conn: &Connection, package: &Package) -> Result<Vec<Classified>, String> {
    let mut out = Vec::with_capacity(package.manifest.sessions.len());
    for (session_index, session) in package.manifest.sessions.iter().enumerate() {
        let digest = package.session_digest(&session.session_id).ok_or_else(|| {
            format!(
                "{ERR_CHANGED}:会话 {} 的图像信息不完整，无法与已登记内容比较",
                session.session_id
            )
        })?;
        let mut stmt = conn
            .prepare_cached(
                "SELECT s.session_digest, s.batch_id, s.deleted_at, b.id IS NOT NULL
                 FROM capture_sessions s LEFT JOIN batches b ON b.id = s.batch_id
                 WHERE s.project_id = ?1 AND s.session_id = ?2 ORDER BY s.rowid ASC",
            )
            .map_err(|e| format!("查询采集包来源失败: {e}"))?;
        let rows = stmt
            .query_map(
                params![package.manifest.project_id, session.session_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, bool>(3)?,
                    ))
                },
            )
            .map_err(|e| format!("查询采集包来源失败: {e}"))?;
        // Digest, batch and whether the registration is still in use.
        let mut known: Vec<(String, String, bool)> = Vec::new();
        for row in rows {
            let (recorded, batch_id, deleted_at, live) =
                row.map_err(|e| format!("读取采集包来源失败: {e}"))?;
            known.push((recorded, batch_id, deleted_at.is_none() && live));
        }
        let live: Vec<&(String, String, bool)> =
            known.iter().filter(|(_, _, live)| *live).collect();
        let (disposition, batch_id) =
            if let Some(conflict) = live.iter().find(|(recorded, _, _)| recorded != &digest) {
                (SessionDisposition::Conflict, Some(conflict.1.clone()))
            } else if let Some((_, batch_id, _)) = live.first() {
                (SessionDisposition::Duplicate, Some(batch_id.clone()))
            } else if let Some((_, batch_id, _)) = known.first() {
                (SessionDisposition::DeletedEarlier, Some(batch_id.clone()))
            } else {
                (SessionDisposition::New, None)
            };
        out.push(Classified {
            session_index,
            disposition,
            batch_id,
        });
    }
    Ok(out)
}

fn session_bytes(package: &Package, session_index: usize) -> u64 {
    let session = &package.manifest.sessions[session_index];
    session
        .frames
        .iter()
        .map(|frame| {
            let image = package.frame_image(&session.session_id, &frame.frame_id);
            let packet = frame.sensor_path(&session.session_id).and_then(|path| package.file(&path));
            image.map_or(0, |f| f.size) + packet.map_or(0, |f| f.size)
        })
        .sum()
}

fn describe(package: &Package, sessions: &[Classified]) -> CaptureImportPlan {
    let count = |disposition| {
        sessions
            .iter()
            .filter(|entry| entry.disposition == disposition)
            .count()
    };
    let new_bytes = sessions
        .iter()
        .filter(|entry| entry.disposition == SessionDisposition::New)
        .map(|entry| session_bytes(package, entry.session_index))
        .sum::<u64>()
        + package.file(MANIFEST_PATH).map_or(0, |info| info.size)
        + package.file(CHECKSUMS_PATH).map_or(0, |info| info.size)
        + RECORD_MARGIN;
    CaptureImportPlan {
        fingerprint: fingerprint_of(package),
        project_id: package.manifest.project_id.clone(),
        project_name: package.manifest.project_name.clone(),
        package_id: package.manifest.package_id.clone(),
        package_bytes: package.stats.package_bytes,
        session_count: package.manifest.sessions.len(),
        frame_count: package.stats.image_count,
        new_session_count: count(SessionDisposition::New),
        duplicate_session_count: count(SessionDisposition::Duplicate),
        conflict_session_count: count(SessionDisposition::Conflict),
        deleted_session_count: count(SessionDisposition::DeletedEarlier),
        new_bytes,
        available_bytes: None,
        sessions: sessions
            .iter()
            .map(|entry| {
                let session = &package.manifest.sessions[entry.session_index];
                SessionPlan {
                    session_id: session.session_id.clone(),
                    disposition: entry.disposition,
                    frame_count: session.frames.len(),
                    file_bytes: session_bytes(package, entry.session_index),
                    batch_id: entry.batch_id.clone(),
                }
            })
            .collect(),
    }
}

/// Decides which sessions become batches. A conflict, or a session that was
/// deleted and not named, stops the whole import before anything is written.
fn select(
    package: &Package,
    sessions: &[Classified],
    reimport_sessions: &[String],
) -> Result<Selection, String> {
    let id_of = |entry: &Classified| {
        package.manifest.sessions[entry.session_index]
            .session_id
            .as_str()
    };
    let conflicts: Vec<String> = sessions
        .iter()
        .filter(|entry| entry.disposition == SessionDisposition::Conflict)
        .map(|entry| match &entry.batch_id {
            Some(batch_id) => format!("{}（已登记为 {batch_id}）", id_of(entry)),
            None => id_of(entry).to_owned(),
        })
        .collect();
    if !conflicts.is_empty() {
        return Err(format!(
            "{ERR_CHANGED}:{ERR_CONFLICT}:以下会话 ID 与已导入的相同但内容不同，已中止整次导入，未覆盖任何内容：{}",
            conflicts.join("、")
        ));
    }
    let deleted: Vec<String> = sessions
        .iter()
        .filter(|entry| {
            entry.disposition == SessionDisposition::DeletedEarlier
                && !reimport_sessions.iter().any(|id| id == id_of(entry))
        })
        .map(|entry| id_of(entry).to_owned())
        .collect();
    if !deleted.is_empty() {
        return Err(format!(
            "{ERR_DELETED}:以下会话此前已从本项目删除，未自动恢复：{}。如需重新导入，请明确确认后再试",
            deleted.join("、")
        ));
    }
    let mut selection = Selection {
        new: Vec::new(),
        skipped: Vec::new(),
        frame_count: 0,
        image_bytes: 0,
    };
    for entry in sessions {
        let session = &package.manifest.sessions[entry.session_index];
        match entry.disposition {
            SessionDisposition::New | SessionDisposition::DeletedEarlier => {
                selection.new.push(entry.session_index);
                selection.frame_count += session.frames.len();
                selection.image_bytes += session_bytes(package, entry.session_index);
            }
            SessionDisposition::Duplicate => selection.skipped.push(SkippedSession {
                session_id: session.session_id.clone(),
                batch_id: entry.batch_id.clone().unwrap_or_default(),
            }),
            SessionDisposition::Conflict => unreachable!("refused above"),
        }
    }
    Ok(selection)
}

/// Next free number for an internal ID: above every number the given database
/// columns hold, history included, and above every directory of that kind.
/// Counting rows instead would hand out an ID twice after a batch in the
/// middle was deleted.
fn next_number(
    conn: &Connection,
    dirs: &[PathBuf],
    prefix: &str,
    columns: &[(&str, &str)],
) -> Result<u64, String> {
    let number_of = |id: &str| {
        id.strip_prefix(prefix)
            .filter(|digits| !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|digits| digits.parse::<u64>().ok())
    };
    let mut highest = 0u64;
    for (table, column) in columns {
        // Both come from this module, never from a package.
        let mut stmt = conn
            .prepare_cached(&format!("SELECT {column} FROM {table}"))
            .map_err(|e| format!("读取已使用的内部编号失败: {e}"))?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| format!("读取已使用的内部编号失败: {e}"))?;
        for id in rows.flatten() {
            if let Some(number) = number_of(&id) {
                highest = highest.max(number);
            }
        }
    }
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if let Some(number) = number_of(&entry.file_name().to_string_lossy()) {
                highest = highest.max(number);
            }
        }
    }
    Ok(highest + 1)
}

fn is_internal_id(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|digits| digits.len() >= 3 && digits.bytes().all(|byte| byte.is_ascii_digit()))
}

/// Resolves the only two kinds of directory an import may create in a project.
fn managed_target(project: &Path, dir: &str) -> Result<PathBuf, String> {
    let valid = match dir.split('/').collect::<Vec<_>>().as_slice() {
        ["assets", "images", name] => is_internal_id(name, "batch_"),
        ["assets", "captures", name] => is_internal_id(name, "cap_"),
        _ => false,
    };
    if !valid {
        return Err(format!("导入记录中的目标目录不受管：{dir}"));
    }
    Ok(project.join(dir))
}

/// Creates the staging directory of one import and its record. The record is
/// on disk before any file is, so a crash can never leave files without an
/// explanation.
fn begin(project: &Path, conn: &Connection, package_file_name: &str) -> Result<Operation, String> {
    let root = project.join(STAGING_ROOT);
    fs::create_dir_all(&root).map_err(|e| format!("创建采集包导入暂存目录失败: {e}"))?;
    let meta =
        fs::symlink_metadata(&root).map_err(|e| format!("读取采集包导入暂存目录失败: {e}"))?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("采集包导入暂存目录不能是符号链接或普通文件".to_string());
    }
    let number = next_number(
        conn,
        &[project.join(CAPTURE_TARGET), root.clone()],
        "cap_",
        &[("capture_imports", "import_id")],
    )?;
    let id = format!("cap_{number:03}");
    let stage = root.join(&id);
    fs::create_dir(&stage).map_err(|e| format!("创建采集包导入暂存目录失败: {e}"))?;
    let operation = Operation {
        id: id.clone(),
        project: project.to_path_buf(),
        stage,
        record: OperationRecord {
            version: RECORD_VERSION,
            operation_id: id,
            state: "checking".to_owned(),
            created_at: now_iso(),
            package_file_name: package_file_name.to_owned(),
            targets: Vec::new(),
        },
    };
    operation.write_record()?;
    Ok(operation)
}

fn ensure_space(project: &Path, required: u64) -> Result<(), String> {
    match available_space(project) {
        Ok(free) if free < required => Err(format!(
            "{ERR_NO_SPACE}:项目所在磁盘空间不足，本次导入约需 {}，剩余 {}",
            display_bytes(required),
            display_bytes(free)
        )),
        _ => Ok(()),
    }
}

fn display_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn write_failure(error: &io::Error, name: &str) -> String {
    if error.kind() == io::ErrorKind::StorageFull {
        format!("{ERR_NO_SPACE}:磁盘空间不足，写入 {name} 失败，已撤销本次导入的全部文件")
    } else {
        format!("写入 {name} 失败：{error}")
    }
}

/// Everything before the point of no return. [`Prepared::Nothing`] means there
/// is nothing to register.
fn prepare<'a>(
    project: &Path,
    conn: &Connection,
    package_path: &Path,
    options: &CaptureImportOptions,
    started: &'a mut Option<Operation>,
    hooks: &mut Hooks,
) -> Result<Prepared<'a>, String> {
    let verified = verify_package_file(package_path, options, &mut *hooks.on_progress)?;
    let fingerprint = fingerprint_of(&verified.package);
    if options
        .expected_fingerprint
        .as_ref()
        .is_some_and(|expected| expected != &fingerprint)
    {
        return Err(format!(
            "{ERR_CHANGED}:采集包内容与预览时不一致，请重新检查后再导入"
        ));
    }
    let sessions = classify(conn, &verified.package)?;
    let selection = select(&verified.package, &sessions, &options.reimport_sessions)?;
    if selection.new.is_empty() {
        return Ok(Prepared::Nothing(selection));
    }
    let package_file_name = package_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "capture".to_owned());
    *started = Some(begin(project, conn, &package_file_name)?);
    ensure_space(project, selection.image_bytes + RECORD_MARGIN)?;
    let first = next_number(
        conn,
        &[project.join(IMAGE_TARGET)],
        "batch_",
        &[("batches", "id"), ("capture_sessions", "batch_id")],
    )?;
    let batches: Vec<(usize, String)> = selection
        .new
        .iter()
        .enumerate()
        .map(|(offset, &session_index)| {
            (session_index, format!("batch_{:03}", first + offset as u64))
        })
        .collect();
    let operation = started.as_mut().expect("stored above");
    let staged = stage_files(operation, verified, package_path, batches, selection, hooks)?;
    Ok(Prepared::Ready(Box::new(staged)))
}

/// Copies the new photos and the provenance into the staging directory and
/// writes the complete inventory into the record.
fn stage_files<'a>(
    operation: &'a mut Operation,
    verified: VerifiedPackage,
    package_path: &Path,
    batches: Vec<(usize, String)>,
    selection: Selection,
    hooks: &mut Hooks,
) -> Result<Staged<'a>, String> {
    let package = &verified.package;
    // The stream must still be the one that was validated.
    let meta = fs::metadata(package_path).map_err(|e| format!("读取采集包信息失败: {e}"))?;
    if meta.len() != verified.file_len || meta.modified().ok() != verified.file_modified {
        return Err(format!(
            "{ERR_CHANGED}:采集包在校验后被修改，请重新检查后再导入"
        ));
    }
    let file = fs::File::open(package_path).map_err(|e| format!("无法打开采集包：{e}"))?;
    let mut extractor = Extractor::new(package, BufReader::new(file))
        .map_err(|e| format!("打开采集包失败: {e}"))?;
    let packet_count = batches.iter().map(|(index, _)| package.manifest.sessions[*index]
        .frames.iter().filter(|f| f.samples().is_some()).count()).sum::<usize>();
    let total = selection.frame_count + packet_count + 3;
    let mut step = 0usize;
    let mut written_bytes = RECORD_MARGIN;
    let mut targets: Vec<RecordedTarget> = Vec::new();

    macro_rules! copy {
        ($info:expr, $name:expr, $target:expr) => {{
            let info: &capture_format::FileInfo = $info;
            let name: &str = &$name;
            check_cancelled(hooks.options)?;
            if let Err(error) = (hooks.before_write)(step) {
                return Err(write_failure(&error, name));
            }
            extractor
                .copy_to(&info.path, &$target)
                .map_err(|err| match err {
                    capture_format::Error::Io(ref error) => write_failure(error, name),
                    other => format!(
                        "{ERR_CHANGED}:采集包内容与校验结果不一致（{}），请重新检查后再导入：{other}",
                        info.path
                    ),
                })?;
            step += 1;
            written_bytes += info.size;
            (hooks.on_progress)(CaptureImportProgress::new(
                CaptureImportPhase::Copying,
                step,
                Some(total),
                Some(info.path.clone()),
            ));
            RecordedFile {
                name: name.to_owned(),
                size: info.size,
                sha256: info.sha256.clone(),
            }
        }};
    }

    for (session_index, batch_id) in &batches {
        let session = &package.manifest.sessions[*session_index];
        let dir = operation.stage.join("images").join(batch_id);
        fs::create_dir_all(&dir).map_err(|e| format!("创建暂存批次目录失败: {e}"))?;
        let mut files = Vec::with_capacity(session.frames.len());
        for frame in &session.frames {
            let info = package
                .frame_image(&session.session_id, &frame.frame_id)
                .ok_or_else(|| {
                    format!(
                        "{ERR_CHANGED}:会话 {} 缺少帧 {} 的图像",
                        session.session_id, frame.frame_id
                    )
                })?;
            let name = format!("{}.jpg", frame.frame_id);
            files.push(copy!(info, name, dir.join(&name)));
        }
        targets.push(RecordedTarget {
            dir: format!("{IMAGE_TARGET}/{batch_id}"),
            files,
        });
    }

    let captures = operation.stage.join("captures").join(&operation.id);
    fs::create_dir_all(&captures).map_err(|e| format!("创建暂存来源目录失败: {e}"))?;
    let mut files = Vec::new();
    for (path, name) in [
        (MANIFEST_PATH, "manifest.json"),
        (CHECKSUMS_PATH, "checksums.json"),
    ] {
        let info = package
            .file(path)
            .ok_or_else(|| format!("{ERR_CHANGED}:采集包缺少 {path}"))?;
        files.push(copy!(info, name, captures.join(name)));
    }
    // Flat, generated filenames keep sensor packets out of the image dataset
    // and under the same rollback journal as the archived manifest.
    for (index, batch_id) in &batches {
        let session = &package.manifest.sessions[*index];
        for frame in &session.frames {
            if let Some(path) = frame.sensor_path(&session.session_id) {
                let info = package.file(&path).ok_or_else(|| format!("{ERR_CHANGED}:缺少 {path}"))?;
                let name = format!("{batch_id}_{}.bin", frame.frame_id);
                files.push(copy!(info, name, captures.join(&name)));
            }
        }
    }
    let record = source_record(operation, package, &batches);
    let text =
        serde_json::to_vec_pretty(&record).map_err(|e| format!("序列化采集包来源记录失败: {e}"))?;
    check_cancelled(hooks.options)?;
    if let Err(error) = (hooks.before_write)(step) {
        return Err(write_failure(&error, SOURCE_RECORD));
    }
    let target = captures.join(SOURCE_RECORD);
    let written = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target)
        .and_then(|mut out| out.write_all(&text));
    if let Err(error) = written {
        drop(extractor);
        let _ = fs::remove_file(&target);
        return Err(write_failure(&error, SOURCE_RECORD));
    }
    step += 1;
    written_bytes += text.len() as u64;
    (hooks.on_progress)(CaptureImportProgress::new(
        CaptureImportPhase::Copying,
        step,
        Some(total),
        Some(SOURCE_RECORD.to_owned()),
    ));
    files.push(RecordedFile {
        name: SOURCE_RECORD.to_owned(),
        size: text.len() as u64,
        sha256: crate::reconstruction::artifact::sha256_bytes(&text),
    });
    targets.push(RecordedTarget {
        dir: format!("{CAPTURE_TARGET}/{}", operation.id),
        files,
    });

    // The inventory is complete before the first directory moves.
    operation.record.state = "moving".to_owned();
    operation.record.targets = targets;
    operation.write_record()?;
    Ok(Staged {
        verified,
        operation,
        batches,
        selection,
        written_bytes,
    })
}

fn source_record(
    operation: &Operation,
    package: &Package,
    batches: &[(usize, String)],
) -> SourceRecord {
    SourceRecord {
        schema_version: capture_format::SCHEMA_VERSION,
        import_id: operation.id.clone(),
        imported_at: now_iso(),
        package: SourcePackage {
            id: package.manifest.package_id.clone(),
            file_name: operation.record.package_file_name.clone(),
            bytes: package.stats.package_bytes,
            created_at: package.manifest.created_at.clone(),
        },
        project: SourceProject {
            id: package.manifest.project_id.clone(),
            name: package.manifest.project_name.clone(),
        },
        sessions: batches
            .iter()
            .map(|(session_index, batch_id)| {
                let session = &package.manifest.sessions[*session_index];
                SourceSession {
                    session_id: session.session_id.clone(),
                    session_digest: package
                        .session_digest(&session.session_id)
                        .unwrap_or_default(),
                    batch_id: batch_id.clone(),
                    frames: session
                        .frames
                        .iter()
                        .map(|frame| {
                            let info = package
                                .frame_image(&session.session_id, &frame.frame_id)
                                .expect("checked while staging");
                            let image = info.image.expect("checked by the format reader");
                            SourceFrame {
                                frame_id: frame.frame_id.clone(),
                                t_us: frame.t_us,
                                sha256: info.sha256.clone(),
                                width: image.width,
                                height: image.height,
                                file: format!("{IMAGE_TARGET}/{batch_id}/{}.jpg", frame.frame_id),
                                sensor_file: frame.samples().map(|_| format!(
                                    "{CAPTURE_TARGET}/{}/{batch_id}_{}.bin", operation.id, frame.frame_id
                                )),
                                focal_length_px: frame
                                    .focal_length_px
                                    .filter(|f| f.is_finite() && *f > 0.0),
                            }
                        })
                        .collect(),
                }
            })
            .collect(),
    }
}

fn move_into_place(operation: &mut Operation) -> Result<(), String> {
    let project = operation.project.clone();
    fs::create_dir_all(project.join(IMAGE_TARGET)).map_err(|e| format!("创建素材目录失败: {e}"))?;
    fs::create_dir_all(project.join(CAPTURE_TARGET))
        .map_err(|e| format!("创建采集包来源目录失败: {e}"))?;
    // Under the import lock: none of the targets may have appeared meanwhile.
    for target in &operation.record.targets {
        let destination = managed_target(&project, &target.dir)?;
        match fs::symlink_metadata(&destination) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("检查目标目录失败: {error}")),
            Ok(_) => {
                return Err(format!(
                    "{ERR_CHANGED}:目标目录 {} 已被占用，未覆盖任何文件",
                    target.dir
                ))
            }
        }
    }
    for target in &operation.record.targets {
        let source = target.staged_dir(&operation.stage)?;
        let destination = managed_target(&project, &target.dir)?;
        fs::rename(&source, &destination)
            .map_err(|e| format!("把 {} 移入项目失败: {e}", target.dir))?;
    }
    Ok(())
}

/// Registers every new batch, photo, source row and the completion marker in
/// one transaction.
fn commit(
    conn: &mut Connection,
    operation: &Operation,
    package: &Package,
    batches: &[(usize, String)],
) -> Result<Vec<AssetBatch>, String> {
    let project_dir = outward_project(&operation.project);
    let created_at = now_iso();
    let mut out = Vec::with_capacity(batches.len());
    let tx = conn
        .transaction()
        .map_err(|e| format!("开启采集包导入事务失败: {e}"))?;
    {
        let mut insert_media = tx
            .prepare_cached(
                "INSERT INTO media_items (batch_id, file_path, file_name, status, frame_index, timestamp_secs, width, height, created_at)
                 VALUES (?1, ?2, ?3, 'keep', ?4, ?5, ?6, ?7, ?8)",
            )
            .map_err(|e| format!("准备采集照片记录失败: {e}"))?;
        let mut insert_frame = tx
            .prepare_cached(
                "INSERT INTO capture_frames (media_id, import_id, session_id, frame_id, frame_index, t_us, sha256, width, height)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .map_err(|e| format!("准备采集来源记录失败: {e}"))?;
        for (session_index, batch_id) in batches {
            let session = &package.manifest.sessions[*session_index];
            let digest = package.session_digest(&session.session_id).ok_or_else(|| {
                format!("{ERR_CHANGED}:会话 {} 的图像信息不完整", session.session_id)
            })?;
            let name = format!("{} · {}", package.manifest.project_name, session.session_id);
            let local_path = project_dir.join("assets").join("images").join(batch_id);
            tx.execute(
                "INSERT INTO batches (id, name, source_type, import_mode, source_path, local_path, extracted_dir, created_at)
                 VALUES (?1, ?2, 'images', 'copy', ?3, ?4, NULL, ?5)",
                params![
                    batch_id,
                    name,
                    operation.record.package_file_name,
                    local_path.to_string_lossy(),
                    created_at
                ],
            )
            .map_err(|e| format!("保存采集批次失败: {e}"))?;
            for (offset, frame) in session.frames.iter().enumerate() {
                let info = package
                    .frame_image(&session.session_id, &frame.frame_id)
                    .ok_or_else(|| {
                        format!(
                            "{ERR_CHANGED}:会话 {} 缺少帧 {} 的图像",
                            session.session_id, frame.frame_id
                        )
                    })?;
                let image = info.image.ok_or_else(|| {
                    format!(
                        "{ERR_CHANGED}:会话 {} 的帧 {} 缺少尺寸",
                        session.session_id, frame.frame_id
                    )
                })?;
                let t_us = i64::try_from(frame.t_us).map_err(|_| {
                    format!(
                        "{ERR_CHANGED}:会话 {} 的帧 {} 时间戳超出范围",
                        session.session_id, frame.frame_id
                    )
                })?;
                let file_name = format!("{}.jpg", frame.frame_id);
                insert_media
                    .execute(params![
                        batch_id,
                        local_path.join(&file_name).to_string_lossy(),
                        file_name,
                        offset as i64 + 1,
                        frame.t_us as f64 / 1_000_000.0,
                        image.width as i64,
                        image.height as i64,
                        created_at
                    ])
                    .map_err(|e| format!("写入采集照片记录失败: {e}"))?;
                insert_frame
                    .execute(params![
                        tx.last_insert_rowid(),
                        operation.id,
                        session.session_id,
                        frame.frame_id,
                        offset as i64 + 1,
                        t_us,
                        info.sha256,
                        image.width as i64,
                        image.height as i64
                    ])
                    .map_err(|e| format!("写入采集来源记录失败: {e}"))?;
            }
            tx.execute(
                "INSERT INTO capture_sessions (import_id, project_id, session_id, session_digest, batch_id, frame_count, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    operation.id,
                    package.manifest.project_id,
                    session.session_id,
                    digest,
                    batch_id,
                    session.frames.len() as i64,
                    created_at
                ],
            )
            .map_err(|e| format!("写入采集会话记录失败: {e}"))?;
            out.push(AssetBatch {
                id: batch_id.clone(),
                name,
                source_type: "images".to_owned(),
                import_mode: "copy".to_owned(),
                source_path: operation.record.package_file_name.clone(),
                local_path: local_path.to_string_lossy().into_owned(),
                extracted_dir: None,
                item_count: session.frames.len(),
                keep_count: session.frames.len(),
                created_at: created_at.clone(),
            });
        }
        // The completion marker: from here on the files belong to the project.
        tx.execute(
            "INSERT INTO capture_imports (import_id, project_id, project_name, package_id, package_file_name, package_bytes, package_created_at, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                operation.id,
                package.manifest.project_id,
                package.manifest.project_name,
                package.manifest.package_id,
                operation.record.package_file_name,
                package.stats.package_bytes as i64,
                package.manifest.created_at,
                created_at
            ],
        )
        .map_err(|e| format!("写入采集导入记录失败: {e}"))?;
    }
    tx.commit()
        .map_err(|e| format!("提交采集包导入记录失败: {e}"))?;
    Ok(out)
}

/// One import from verification to cleanup. `before_write` is called before
/// the n-th file is written; tests use it to fail a write.
fn run_import(
    project: &Path,
    conn: &mut Connection,
    package_path: &Path,
    options: &CaptureImportOptions,
    before_write: &mut dyn FnMut(usize) -> io::Result<()>,
    on_progress: &mut dyn FnMut(CaptureImportProgress),
) -> Result<CaptureImportResult, String> {
    let mut started: Option<Operation> = None;
    let outcome = import_inner(
        project,
        conn,
        package_path,
        options,
        before_write,
        on_progress,
        &mut started,
    );
    // Rows are either all there or all missing. Before the commit every file
    // of this operation is still ours and goes away with the error.
    if let Err(error) = &outcome {
        if let Some(operation) = &started {
            if let Err(reclaim) = reclaim_operation(&operation.project, &operation.record) {
                return Err(format!("{error}；撤销未提交文件时：{reclaim}"));
            }
        }
    }
    if let Some(operation) = &started {
        let _ = remove_tree(&operation.project, &operation.stage);
    }
    outcome
}

fn import_inner(
    project: &Path,
    conn: &mut Connection,
    package_path: &Path,
    options: &CaptureImportOptions,
    before_write: &mut dyn FnMut(usize) -> io::Result<()>,
    on_progress: &mut dyn FnMut(CaptureImportProgress),
    started: &mut Option<Operation>,
) -> Result<CaptureImportResult, String> {
    let mut hooks = Hooks {
        options,
        before_write,
        on_progress,
    };
    let prepared = prepare(project, conn, package_path, options, started, &mut hooks);
    let mut staged = match prepared? {
        Prepared::Nothing(selection) => {
            (hooks.on_progress)(CaptureImportProgress::new(
                CaptureImportPhase::Completed,
                0,
                Some(0),
                None,
            ));
            return Ok(CaptureImportResult {
                import_id: String::new(),
                batches: Vec::new(),
                skipped: selection.skipped,
                frame_count: 0,
                written_bytes: 0,
            });
        }
        Prepared::Ready(staged) => staged,
    };
    let total = staged.selection.frame_count + 3;
    (hooks.on_progress)(CaptureImportProgress::new(
        CaptureImportPhase::Registering,
        total,
        Some(total),
        None,
    ));
    // Last moment to stop: nothing has left the staging directory yet.
    check_cancelled(options)?;
    let batches = staged.publish(conn)?;
    let result = CaptureImportResult {
        import_id: staged.operation.id.clone(),
        batches,
        skipped: staged.selection.skipped.clone(),
        frame_count: staged.selection.frame_count,
        written_bytes: staged.written_bytes,
    };
    (hooks.on_progress)(CaptureImportProgress::new(
        CaptureImportPhase::Completed,
        total,
        Some(total),
        None,
    ));
    Ok(result)
}

/// Files of an operation that was never registered. Only directories that hold
/// exactly what the record says are removed; anything else is kept and reported.
fn reclaim_operation(project: &Path, record: &OperationRecord) -> Result<(), String> {
    for target in &record.targets {
        let dir = managed_target(project, &target.dir)?;
        let meta = match fs::symlink_metadata(&dir) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("检查 {} 失败: {error}", target.dir)),
            Ok(meta) => meta,
        };
        let ours = meta.is_dir()
            && !meta.file_type().is_symlink()
            && holds_only_recorded_files(&dir, &target.files)?;
        if !ours {
            return Err(format!(
                "目录 {} 的内容与导入记录不符，已保留且未删除，请检查项目目录",
                target.dir
            ));
        }
        remove_tree(project, &dir)?;
    }
    Ok(())
}

/// Whether `dir` holds the recorded files and nothing else apart from system
/// litter. Names and sizes are compared; every extra entry means the directory
/// is not ours any more.
fn holds_only_recorded_files(dir: &Path, files: &[RecordedFile]) -> Result<bool, String> {
    let mut remaining: Vec<(&str, u64)> = files
        .iter()
        .map(|file| (file.name.as_str(), file.size))
        .collect();
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let meta = fs::symlink_metadata(entry.path()).map_err(|error| error.to_string())?;
        if !meta.is_file() || meta.file_type().is_symlink() {
            return Ok(false);
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if SYSTEM_LITTER.contains(&name.as_str()) {
            continue;
        }
        match remaining
            .iter()
            .position(|(recorded, size)| *recorded == name && *size == meta.len())
        {
            Some(position) => {
                remaining.swap_remove(position);
            }
            None => return Ok(false),
        }
    }
    Ok(remaining.is_empty())
}

fn remove_tree(project: &Path, dir: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(dir) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.to_string()),
        Ok(meta) => meta,
    };
    if meta.file_type().is_symlink() {
        return Err(format!("拒绝删除符号链接 {}", dir.display()));
    }
    let resolved = dir.canonicalize().map_err(|error| error.to_string())?;
    if !resolved.starts_with(project) || resolved == project {
        return Err(format!(
            "拒绝删除项目目录之外或项目根本身的内容：{}",
            dir.display()
        ));
    }
    fs::remove_dir_all(&resolved).map_err(|error| error.to_string())
}

fn recover_locked(project: &Path, conn: &Connection) -> Result<(), String> {
    let root = project.join(STAGING_ROOT);
    let meta = match fs::symlink_metadata(&root) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("读取采集包导入暂存目录失败: {error}")),
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("采集包导入暂存目录不能是符号链接或普通文件".to_string());
    }
    let mut stages: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&root).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        if !entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            return Err("采集包导入暂存目录包含无效条目，请检查项目目录".to_string());
        }
        stages.push(entry.path());
    }
    stages.sort();
    for stage in &stages {
        settle_stage(project, conn, stage)?;
    }
    Ok(())
}

fn settle_stage(project: &Path, conn: &Connection, stage: &Path) -> Result<(), String> {
    let name = stage
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let Some(record) = read_record(stage, &name)? else {
        // Only the record itself may be missing: an interrupted first write
        // leaves a directory with nothing else in it.
        let stray = fs::read_dir(stage)
            .map_err(|error| error.to_string())?
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy() != format!("{OPERATION_RECORD}.tmp"));
        if stray {
            return Err(format!(
                "采集包导入暂存目录缺少操作记录，已保留，请检查项目目录：{}",
                stage.display()
            ));
        }
        return remove_tree(project, stage);
    };
    for target in &record.targets {
        managed_target(project, &target.dir)?;
    }
    // The import row is the completion marker.
    let committed: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM capture_imports WHERE import_id = ?1)",
            params![record.operation_id],
            |row| row.get(0),
        )
        .map_err(|error| format!("查询采集包导入记录失败: {error}"))?;
    if !committed {
        // The rows never made it, so whatever was moved is an unregistered copy.
        reclaim_operation(project, &record)?;
    }
    // After the commit the staging directory holds nothing but the record.
    if let Err(error) = remove_tree(project, stage) {
        if !committed {
            return Err(error);
        }
        eprintln!(
            "Staging directory of capture import {} awaits cleanup: {error}",
            record.operation_id
        );
    }
    Ok(())
}

fn read_record(stage: &Path, name: &str) -> Result<Option<OperationRecord>, String> {
    let bytes = match fs::read(stage.join(OPERATION_RECORD)) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("读取采集包导入操作记录失败: {error}")),
    };
    let record: OperationRecord = serde_json::from_slice(&bytes).map_err(|_| {
        format!(
            "采集包导入操作记录无法解析，已保留，请检查项目目录：{}",
            stage.display()
        )
    })?;
    if record.version != RECORD_VERSION || record.operation_id != name {
        return Err(format!(
            "采集包导入操作记录与暂存目录不符，已保留，请检查项目目录：{}",
            stage.display()
        ));
    }
    Ok(Some(record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use capture_format::{write_package, Frame, Manifest, Session, WriteOptions};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Fixture(PathBuf);

    impl Fixture {
        fn new(label: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "studio_capture_{label}_{}_{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&root).unwrap();
            Self(root.canonicalize().unwrap())
        }

        fn project(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(&path).unwrap();
            path
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let inside_temp = std::env::temp_dir()
                .canonicalize()
                .ok()
                .is_some_and(|temp| self.0.starts_with(&temp) && self.0 != temp);
            if inside_temp {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
    }

    fn jpeg(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
            .encode_image(&image)
            .unwrap();
        out
    }

    fn session(id: &str, frames: &[(&str, u64)]) -> Session {
        Session {
            session_id: id.to_owned(),
            frames: frames
                .iter()
                .map(|(frame_id, t_us)| Frame {
                    frame_id: (*frame_id).to_owned(),
                    path: format!("images/{id}/{frame_id}.jpg"),
                    t_us: *t_us,
                    focal_length_px: None,
                    geometry: None,
                })
                .collect(),
        }
    }

    fn manifest(project_id: &str, package_id: &str, sessions: Vec<Session>) -> Manifest {
        Manifest {
            schema_version: 1,
            package_id: package_id.to_owned(),
            project_id: project_id.to_owned(),
            project_name: format!("手机项目 {project_id}"),
            created_at: "2026-12-22T09:00:00Z".to_owned(),
            required_features: Vec::new(),
            sessions,
        }
    }

    /// One JPEG per declared frame. The bytes follow from the path, so the same
    /// frame in another package is identical and another frame never is.
    fn payload(manifest: &Manifest) -> BTreeMap<String, Vec<u8>> {
        manifest
            .frame_paths()
            .map(|path| {
                let digest = crate::reconstruction::artifact::sha256_bytes(path.as_bytes());
                let seed: Vec<u8> = (0..5)
                    .map(|index| u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16).unwrap())
                    .collect();
                (
                    path.to_owned(),
                    jpeg(
                        40 + u32::from(seed[3]) % 24,
                        24 + u32::from(seed[4]) % 24,
                        [seed[0], seed[1], seed[2]],
                    ),
                )
            })
            .collect()
    }

    fn package_file(
        dir: &Path,
        name: &str,
        manifest: &Manifest,
        images: &BTreeMap<String, Vec<u8>>,
    ) -> PathBuf {
        let mut cursor = Cursor::new(Vec::new());
        write_package(
            &mut cursor,
            manifest,
            &mut images.clone(),
            &Limits::default(),
            WriteOptions::default(),
        )
        .unwrap();
        let path = dir.join(name);
        fs::write(&path, cursor.into_inner()).unwrap();
        path
    }

    /// A package of project A with the given sessions.
    fn package_a(dir: &Path, name: &str, sessions: Vec<Session>) -> PathBuf {
        let manifest = manifest("proj_a", "pkg_a1", sessions);
        package_file(dir, name, &manifest, &payload(&manifest))
    }

    /// Project A: `s01` with two frames and `s02` with one frame whose file
    /// name repeats in `s01`.
    fn both_sessions() -> Vec<Session> {
        vec![
            session("s01", &[("000001", 0), ("000002", 380_000)]),
            session("s02", &[("000001", 0)]),
        ]
    }

    fn count(project: &Path, table: &str) -> i64 {
        let conn = open_project_db(project).unwrap();
        conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
            row.get(0)
        })
        .unwrap()
    }

    fn assert_empty(project: &Path) {
        for table in [
            "batches",
            "media_items",
            "capture_imports",
            "capture_sessions",
            "capture_frames",
        ] {
            assert_eq!(count(project, table), 0, "{table}");
        }
        assert!(staging_entries(project).is_empty(), "staging is empty");
        assert!(
            !project.join("assets/images/batch_001").exists(),
            "no photo was moved into the project"
        );
        let captures = fs::read_dir(project.join(CAPTURE_TARGET))
            .map(|entries| entries.count())
            .unwrap_or(0);
        assert_eq!(captures, 0, "no provenance directory is left");
    }

    /// Every file below `root`, as sorted `/`-separated relative paths.
    fn tree(root: &Path) -> Vec<String> {
        fn visit(root: &Path, dir: &Path, out: &mut Vec<String>) {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    visit(root, &path, out);
                } else {
                    out.push(
                        path.strip_prefix(root)
                            .unwrap()
                            .to_string_lossy()
                            .replace('\\', "/"),
                    );
                }
            }
        }
        let mut out = Vec::new();
        visit(root, root, &mut out);
        out.sort();
        out
    }

    fn staging_entries(project: &Path) -> Vec<String> {
        let Ok(entries) = fs::read_dir(project.join(STAGING_ROOT)) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn sha256_of(path: &Path) -> String {
        sha256_file(path).unwrap()
    }

    fn import(
        project: &Path,
        package: &Path,
        options: &CaptureImportOptions,
    ) -> Result<CaptureImportResult, String> {
        import_capture_package(project, package, options, |_| {})
    }

    fn rank(phase: CaptureImportPhase) -> u8 {
        match phase {
            CaptureImportPhase::Checking => 0,
            CaptureImportPhase::Copying => 1,
            CaptureImportPhase::Registering => 2,
            CaptureImportPhase::Completed => 3,
        }
    }

    #[test]
    fn sensor_packet_is_archived_and_participates_in_session_identity() {
        let fixture = Fixture::new("sensor_packet");
        let project = fixture.project("project");
        let mut m = manifest("proj_a", "pkg_a", vec![session("s01", &[("000001", 0)])]);
        m.required_features.push(capture_format::SENSOR_FEATURE.into());
        let mut data = payload(&m);
        let frame = &mut m.sessions[0].frames[0];
        data.insert(frame.path.clone(), jpeg(40, 24, [12, 34, 56]));
        frame.geometry = Some(serde_json::from_value(serde_json::json!({
            "timestampNs": 100, "width": 40, "height": 24, "rotationDegrees": 0,
            "intrinsicsFxFyCxCy": [31, 32, 19, 12],
            "metadata": {
                "gravityCamera": [0, 1, 0],
                "samples": {"accelCount": 1, "gyroCount": 0, "imuTruncated": false}
            }
        })).unwrap());
        let path = frame.sensor_path("s01").unwrap();
        let mut bytes = vec![0; 20];
        bytes[0] = 90;
        data.insert(path.clone(), bytes.clone());
        let pkg = package_file(&fixture.0, "a.gsCapture", &m, &data);
        let opts = CaptureImportOptions::default();
        import_capture_package(&project, &pkg, &opts, |_| {}).unwrap();
        assert_eq!(fs::read(project.join(CAPTURE_TARGET).join("cap_001/batch_001_000001.bin")).unwrap(), bytes);
        let input = crate::project_store::materialize_keep_images_to_dir(
            &project, "geo_001_colmap", &project.join("dataset/images"), None,
        ).unwrap();
        let media_id = input.images[0].media_id;
        let priors = lookup_capture_priors_for_media(
            &project, &open_project_db(&project).unwrap(), &[media_id],
        );
        let metadata = priors[&media_id].geometry.as_ref().unwrap().metadata.as_ref().unwrap();
        assert_eq!(metadata.gravity_camera, Some([0.0, 1.0, 0.0]));
        let plan = crate::reconstruction::priors::build_prior_plan(&input, &priors, "perspective", true, false);
        assert_eq!(plan.groups[0].camera_params.as_deref(), Some("31.000,32.000,19.000,12.000,0,0,0,0"));
        data.get_mut(&path).unwrap()[0] += 1;
        let changed = package_file(&fixture.0, "b.gsCapture", &m, &data);
        assert!(import_capture_package(&project, &changed, &opts, |_| {}).unwrap_err().contains(ERR_CONFLICT));
    }

    #[test]
    fn c05_only_new_sessions_become_batches_and_nothing_is_overwritten() {
        let fixture = Fixture::new("sequence");
        let project = fixture.project("project");
        let first = package_a(
            &fixture.0,
            "a-s01.gsCapture",
            vec![session("s01", &[("000001", 0), ("000002", 380_000)])],
        );

        let mut phases = Vec::new();
        let watched = project.clone();
        let first_result = import_capture_package(
            &project,
            &first,
            &CaptureImportOptions::default(),
            |event| {
                if event.phase == CaptureImportPhase::Completed {
                    assert_eq!(
                        count(&watched, "batches"),
                        1,
                        "completion follows the commit"
                    );
                }
                phases.push(rank(event.phase));
            },
        )
        .unwrap();
        assert_eq!(first_result.import_id, "cap_001");
        assert_eq!(first_result.batches.len(), 1);
        assert_eq!(first_result.batches[0].id, "batch_001");
        assert_eq!(first_result.batches[0].name, "手机项目 proj_a · s01");
        assert_eq!(first_result.frame_count, 2);
        assert!(first_result.skipped.is_empty());
        assert!(
            phases.windows(2).all(|pair| pair[0] <= pair[1]),
            "{phases:?}"
        );
        assert_eq!(phases.first(), Some(&0));
        assert_eq!(phases.last(), Some(&3));
        assert!(phases.contains(&1) && phases.contains(&2));

        let expected =
            capture_format::read_package(fs::File::open(&first).unwrap(), &Limits::default())
                .unwrap();
        let s01_image = project.join("assets/images/batch_001/000001.jpg");
        assert_eq!(
            sha256_of(&s01_image),
            expected.frame_image("s01", "000001").unwrap().sha256
        );
        assert_eq!(
            sha256_of(&project.join("assets/images/batch_001/000002.jpg")),
            expected.frame_image("s01", "000002").unwrap().sha256
        );
        for name in ["manifest.json", "checksums.json", SOURCE_RECORD] {
            assert!(
                project.join("assets/captures/cap_001").join(name).is_file(),
                "{name}"
            );
        }
        assert_eq!(
            sha256_of(&project.join("assets/captures/cap_001/manifest.json")),
            expected.file(MANIFEST_PATH).unwrap().sha256
        );
        assert!(staging_entries(&project).is_empty(), "staging is gone");
        let s01_digest = sha256_of(&s01_image);

        // The same project exported with both sessions: only s02 is new.
        let full = package_a(&fixture.0, "a-full.gsCapture", both_sessions());
        let second = import(&project, &full, &CaptureImportOptions::default()).unwrap();
        assert_eq!(second.batches.len(), 1);
        assert_eq!(second.batches[0].id, "batch_002");
        assert_eq!(second.import_id, "cap_002");
        assert_eq!(second.skipped.len(), 1);
        assert_eq!(second.skipped[0].session_id, "s01");
        assert_eq!(second.skipped[0].batch_id, "batch_001");
        assert_eq!(
            sha256_of(&s01_image),
            s01_digest,
            "an existing photo is never replaced"
        );
        // The same file name in another session lands in another directory.
        assert_ne!(
            sha256_of(&project.join("assets/images/batch_002/000001.jpg")),
            s01_digest
        );

        // Another package ID and export time: nothing new.
        let mut reexported = manifest("proj_a", "pkg_a2", both_sessions());
        reexported.created_at = "2027-01-02T18:30:00Z".to_owned();
        let again = package_file(
            &fixture.0,
            "a-again.gsCapture",
            &reexported,
            &payload(&reexported),
        );
        let third = import(&project, &again, &CaptureImportOptions::default()).unwrap();
        assert!(third.batches.is_empty());
        assert!(third.import_id.is_empty());
        assert_eq!(third.skipped.len(), 2);

        // Project B may reuse the session ID `s01`.
        let b = manifest(
            "proj_b",
            "pkg_b1",
            vec![session("s01", &[("000001", 5_000_000)])],
        );
        let other = package_file(&fixture.0, "b.gsCapture", &b, &payload(&b));
        let fourth = import(&project, &other, &CaptureImportOptions::default()).unwrap();
        assert_eq!(fourth.batches.len(), 1);
        assert_eq!(fourth.batches[0].id, "batch_003");
        assert_eq!(fourth.import_id, "cap_003");

        // Rows: ordinary image batches plus the provenance beside them. The
        // re-export registered nothing, so three imports are on record.
        let conn = open_project_db(&project).unwrap();
        for (table, expected) in [
            ("batches", 3),
            ("capture_imports", 3),
            ("capture_sessions", 3),
            ("media_items", 4),
            ("capture_frames", 4),
        ] {
            assert_eq!(count(&project, table), expected, "{table}");
        }
        let batches: Vec<(String, String, String, String)> = conn
            .prepare("SELECT id, source_type, import_mode, source_path FROM batches ORDER BY id")
            .unwrap()
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            batches
                .iter()
                .map(|row| (
                    row.0.as_str(),
                    row.1.as_str(),
                    row.2.as_str(),
                    row.3.as_str()
                ))
                .collect::<Vec<_>>(),
            [
                ("batch_001", "images", "copy", "a-s01.gsCapture"),
                ("batch_002", "images", "copy", "a-full.gsCapture"),
                ("batch_003", "images", "copy", "b.gsCapture"),
            ]
        );
        let item = list_batch_media(&project.to_string_lossy(), "batch_003").unwrap();
        assert_eq!(item.len(), 1);
        assert_eq!(item[0].status, "keep");
        assert_eq!(item[0].file_name, "000001.jpg");
        assert_eq!(item[0].frame_index, Some(1));
        assert_eq!(item[0].timestamp_secs, Some(5.0));
        assert!(item[0].width.is_some() && item[0].height.is_some());
        assert!(Path::new(&item[0].file_path).is_file());
        assert_eq!(list_all_keep_media(&project).unwrap().len(), 4);
        let live = capture_sessions_of(&conn).unwrap();
        assert_eq!(
            live.iter()
                .map(|info| info.batch_id.as_str())
                .collect::<Vec<_>>(),
            ["batch_001", "batch_002", "batch_003"]
        );
        assert_eq!(live[2].project_id, "proj_b");
        assert_eq!(live[2].package_id, "pkg_b1");
        // Only the file name of the package is kept, never where it came from.
        let root = fixture.0.to_string_lossy().into_owned();
        assert!(batches.iter().all(|row| !row.3.contains(&root)));
        let record: serde_json::Value = serde_json::from_slice(
            &fs::read(project.join("assets/captures/cap_002/import.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(record["package"]["fileName"], "a-full.gsCapture");
        assert_eq!(record["package"]["id"], "pkg_a1");
        assert_eq!(record["project"]["name"], "手机项目 proj_a");
        assert_eq!(record["sessions"][0]["batchId"], "batch_002");
        assert_eq!(record["sessions"][0]["sessionId"], "s02");
        assert_eq!(
            record["sessions"][0]["frames"][0]["file"],
            "assets/images/batch_002/000001.jpg"
        );
        assert_eq!(
            record["sessions"][0]["frames"][0]["sha256"],
            capture_format::read_package(fs::File::open(&full).unwrap(), &Limits::default())
                .unwrap()
                .frame_image("s02", "000001")
                .unwrap()
                .sha256
        );
    }

    #[test]
    fn c05_conflicting_session_rolls_the_whole_package_back() {
        let fixture = Fixture::new("conflict");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        import(&project, &full, &CaptureImportOptions::default()).unwrap();
        let before = tree(&project);

        // `s01` re-captured under the same ID, plus a session that is new.
        let mut changed = both_sessions();
        changed[0].frames[1].t_us = 400_000;
        changed.push(session("s03", &[("000001", 0)]));
        let conflicting = manifest("proj_a", "pkg_a9", changed);
        let path = package_file(
            &fixture.0,
            "conflict.gsCapture",
            &conflicting,
            &payload(&conflicting),
        );
        let plan =
            plan_capture_import(&project, &path, &CaptureImportOptions::default(), |_| {}).unwrap();
        assert_eq!(plan.conflict_session_count, 1);
        assert_eq!(plan.new_session_count, 1);
        assert_eq!(plan.sessions[0].disposition, SessionDisposition::Conflict);
        assert_eq!(plan.sessions[0].batch_id.as_deref(), Some("batch_001"));
        assert_eq!(plan.sessions[1].disposition, SessionDisposition::Duplicate);
        assert_eq!(plan.sessions[2].disposition, SessionDisposition::New);
        let error = import(&project, &path, &CaptureImportOptions::default()).unwrap_err();
        assert!(
            error.starts_with(ERR_CHANGED) && error.contains(ERR_CONFLICT) && error.contains("s01"),
            "{error}"
        );
        assert_eq!(
            tree(&project),
            before,
            "not even the new session is registered"
        );
        assert!(staging_entries(&project).is_empty());
    }

    #[test]
    fn c05_deleted_batches_stay_deleted_until_named_and_ids_never_collide() {
        let fixture = Fixture::new("deleted");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        let first = import(&project, &full, &CaptureImportOptions::default()).unwrap();
        let b = manifest("proj_b", "pkg_b1", vec![session("s01", &[("000001", 0)])]);
        let other = package_file(&fixture.0, "b.gsCapture", &b, &payload(&b));
        let second = import(&project, &other, &CaptureImportOptions::default()).unwrap();
        let ids = |result: &CaptureImportResult| -> Vec<String> {
            result
                .batches
                .iter()
                .map(|batch| batch.id.clone())
                .collect()
        };
        assert_eq!(ids(&first), ["batch_001", "batch_002"]);
        assert_eq!(ids(&second), ["batch_003"]);

        // An excluded photo stays excluded when the package comes again.
        let excluded = list_batch_media(&project.to_string_lossy(), "batch_001").unwrap()[1].id;
        update_media_status(&project.to_string_lossy(), excluded, "excluded").unwrap();
        let again = import(&project, &full, &CaptureImportOptions::default()).unwrap();
        assert!(again.batches.is_empty());
        assert_eq!(again.skipped.len(), 2);
        let items = list_batch_media(&project.to_string_lossy(), "batch_001").unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(
            items
                .iter()
                .filter(|item| item.status == "excluded")
                .count(),
            1
        );

        // Deleting a batch in the middle leaves a history entry.
        delete_project_items(
            &project,
            DeletionTarget::Batch {
                batch_id: "batch_002".to_owned(),
            },
        )
        .unwrap();
        let conn = open_project_db(&project).unwrap();
        let deleted: Option<String> = conn
            .query_row(
                "SELECT deleted_at FROM capture_sessions WHERE batch_id = 'batch_002'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(deleted.is_some(), "the session is remembered as deleted");
        let frames_deleted: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM capture_frames
                 WHERE import_id = 'cap_001' AND session_id = 's02' AND deleted_at IS NOT NULL",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(frames_deleted, 1, "the photo is remembered as deleted too");
        assert!(!project.join("assets/images/batch_002/000001.jpg").exists());
        assert_eq!(capture_sessions_of(&conn).unwrap().len(), 2);

        // The same package does not revive it silently.
        let plan =
            plan_capture_import(&project, &full, &CaptureImportOptions::default(), |_| {}).unwrap();
        assert_eq!(
            plan.sessions[1].disposition,
            SessionDisposition::DeletedEarlier
        );
        let error = import(&project, &full, &CaptureImportOptions::default()).unwrap_err();
        assert!(
            error.starts_with(ERR_DELETED) && error.contains("s02"),
            "{error}"
        );
        assert_eq!(count(&project, "batches"), 2);

        // Named explicitly, it comes back under a fresh ID that nothing used.
        let options = CaptureImportOptions {
            reimport_sessions: vec!["s02".to_owned()],
            ..Default::default()
        };
        let revived = import(&project, &full, &options).unwrap();
        assert_eq!(
            ids(&revived),
            ["batch_004"],
            "no collision with the remaining batch_003"
        );
        assert_eq!(revived.skipped[0].session_id, "s01");
        assert!(project.join("assets/images/batch_004/000001.jpg").is_file());
        let conn = open_project_db(&project).unwrap();
        let history: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM capture_sessions WHERE project_id = 'proj_a' AND session_id = 's02'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(history, 2, "the deleted entry stays next to the new one");
        assert_eq!(capture_sessions_of(&conn).unwrap().len(), 3);

        // A new session after the deletion gets the next free number.
        let c = manifest("proj_c", "pkg_c1", vec![session("s01", &[("000001", 0)])]);
        let newer = package_file(&fixture.0, "c.gsCapture", &c, &payload(&c));
        let third = import(&project, &newer, &CaptureImportOptions::default()).unwrap();
        assert_eq!(ids(&third), ["batch_005"]);
        assert_eq!(count(&project, "capture_imports"), 4);
    }

    #[test]
    fn c05_a_second_confirmation_of_the_same_package_registers_once() {
        let fixture = Fixture::new("twice");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        let registered: Vec<usize> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let project = project.clone();
                    let full = full.clone();
                    scope.spawn(move || {
                        import(&project, &full, &CaptureImportOptions::default())
                            .unwrap()
                            .batches
                            .len()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        let mut registered = registered;
        registered.sort();
        assert_eq!(
            registered,
            [0, 2],
            "one run registers both sessions, the other nothing"
        );
        for (table, expected) in [
            ("batches", 2),
            ("capture_frames", 3),
            ("capture_imports", 1),
        ] {
            assert_eq!(count(&project, table), expected, "{table}");
        }
    }

    #[test]
    fn c06_cancelling_before_during_and_after_the_check_leaves_nothing() {
        let fixture = Fixture::new("cancel");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());

        // Cancelled before anything was read.
        let early = fixture.project("early");
        let always = || true;
        let options = CaptureImportOptions {
            is_cancelled: &always,
            ..Default::default()
        };
        let error = import(&early, &full, &options).unwrap_err();
        assert!(error.starts_with(ERR_CANCELLED), "{error}");
        assert!(!early.join(STAGING_ROOT).exists());
        assert_empty(&early);

        // Cancelled while the package is still being checked.
        let checking = fixture.project("checking");
        let stop = AtomicBool::new(false);
        let cancelled = || stop.load(Ordering::SeqCst);
        let options = CaptureImportOptions {
            is_cancelled: &cancelled,
            ..Default::default()
        };
        let error = import_capture_package(&checking, &full, &options, |event| {
            if event.phase == CaptureImportPhase::Checking && event.processed_files == 1 {
                stop.store(true, Ordering::SeqCst);
            }
        })
        .unwrap_err();
        assert!(error.starts_with(ERR_CANCELLED), "{error}");
        assert_empty(&checking);

        // Cancelled while the photos are being copied.
        let copying = fixture.project("copying");
        let stop = AtomicBool::new(false);
        let cancelled = || stop.load(Ordering::SeqCst);
        let options = CaptureImportOptions {
            is_cancelled: &cancelled,
            ..Default::default()
        };
        let error = import_capture_package(&copying, &full, &options, |event| {
            if event.phase == CaptureImportPhase::Copying && event.processed_files == 1 {
                stop.store(true, Ordering::SeqCst);
            }
        })
        .unwrap_err();
        assert!(error.starts_with(ERR_CANCELLED), "{error}");
        assert_empty(&copying);
    }

    #[test]
    fn c06_a_full_disk_while_copying_leaves_nothing() {
        let fixture = Fixture::new("disk");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        let error = {
            let _guard = ASSET_IMPORT_LOCK.lock().unwrap();
            let mut conn = open_project_db(&project).unwrap();
            run_import(
                &project,
                &mut conn,
                &full,
                &CaptureImportOptions::default(),
                &mut |step| {
                    if step == 1 {
                        Err(io::Error::new(io::ErrorKind::StorageFull, "injected"))
                    } else {
                        Ok(())
                    }
                },
                &mut |_| {},
            )
            .unwrap_err()
        };
        assert!(error.starts_with(ERR_NO_SPACE), "{error}");
        assert_empty(&project);

        // The project is untouched and the same import succeeds afterwards.
        let done = import(&project, &full, &CaptureImportOptions::default()).unwrap();
        assert_eq!(done.batches.len(), 2);
    }

    #[derive(Debug, Clone, Copy)]
    enum Stop {
        Staged,
        FirstMoved,
        Moved,
        Committed,
    }

    /// Runs an import up to `stop` and returns the way a crash would: nothing
    /// is cleaned up and everything stays where it was.
    fn drive(project: &Path, package: &Path, stop: Stop) {
        let _guard = ASSET_IMPORT_LOCK.lock().unwrap();
        let mut conn = open_project_db(project).unwrap();
        let options = CaptureImportOptions::default();
        let mut before_write = |_| Ok(());
        let mut on_progress = |_| {};
        let mut started = None;
        let mut staged = {
            let mut hooks = Hooks {
                options: &options,
                before_write: &mut before_write,
                on_progress: &mut on_progress,
            };
            match prepare(project, &conn, package, &options, &mut started, &mut hooks).unwrap() {
                Prepared::Ready(staged) => staged,
                Prepared::Nothing(_) => panic!("a fresh project has nothing registered"),
            }
        };
        match stop {
            Stop::Staged => {}
            Stop::FirstMoved => {
                // The first directory is in place, the rest is still staged.
                let target = staged.operation.record.targets[0].clone();
                let source = target.staged_dir(&staged.operation.stage).unwrap();
                let destination = managed_target(&staged.operation.project, &target.dir).unwrap();
                fs::create_dir_all(destination.parent().unwrap()).unwrap();
                fs::rename(&source, &destination).unwrap();
            }
            Stop::Moved => move_into_place(staged.operation).unwrap(),
            Stop::Committed => {
                staged.publish(&mut conn).unwrap();
            }
        }
        drop(staged);
    }

    #[test]
    fn c06_crash_after_moving_before_the_commit_is_reclaimed() {
        for stop in [Stop::Staged, Stop::FirstMoved, Stop::Moved] {
            let fixture = Fixture::new("reclaim");
            let project = fixture.project("project");
            let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
            drive(&project, &full, stop);
            assert_eq!(
                staging_entries(&project),
                ["cap_001"],
                "{stop:?}: the record is still there"
            );
            let moved = project.join("assets/images/batch_001/000001.jpg").exists();
            assert_eq!(moved, !matches!(stop, Stop::Staged), "{stop:?}");

            recover_capture_imports(&project).unwrap();

            assert_empty(&project);
            // Opening the project settles it and then changes nothing more.
            get_project_detail(&project.to_string_lossy()).unwrap();
            let files = tree(&project);
            get_project_detail(&project.to_string_lossy()).unwrap();
            assert_eq!(tree(&project), files, "{stop:?}");
        }
    }

    #[test]
    fn c06_crash_after_the_commit_keeps_the_registered_files() {
        let fixture = Fixture::new("committed");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        drive(&project, &full, Stop::Committed);
        assert_eq!(staging_entries(&project), ["cap_001"]);

        let detail = get_project_detail(&project.to_string_lossy()).unwrap();
        assert_eq!(detail.batches.len(), 2);
        assert!(staging_entries(&project).is_empty(), "staging is settled");
        let files = tree(&project);
        for (table, expected) in [
            ("batches", 2),
            ("media_items", 3),
            ("capture_imports", 1),
            ("capture_sessions", 2),
            ("capture_frames", 3),
        ] {
            assert_eq!(count(&project, table), expected, "{table}");
        }
        // Reopening does not touch registered files.
        get_project_detail(&project.to_string_lossy()).unwrap();
        get_project_detail(&project.to_string_lossy()).unwrap();
        assert_eq!(tree(&project), files);
        assert_eq!(list_all_keep_media(&project).unwrap().len(), 3);
    }

    #[test]
    fn c06_files_that_are_not_clearly_ours_are_kept_and_reported() {
        let fixture = Fixture::new("foreign");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());

        // A moved directory that gained a file of its own is not reclaimed.
        let project = fixture.project("project");
        drive(&project, &full, Stop::Moved);
        let extra = project.join("assets/images/batch_001/mine.txt");
        fs::write(&extra, "user data").unwrap();
        let error = recover_capture_imports(&project).unwrap_err();
        assert!(error.contains("不符"), "{error}");
        assert_eq!(fs::read_to_string(&extra).unwrap(), "user data");
        assert_eq!(
            staging_entries(&project),
            ["cap_001"],
            "the record stays for a later attempt"
        );
        // Once the foreign file is gone the same record settles normally.
        fs::remove_file(&extra).unwrap();
        recover_capture_imports(&project).unwrap();
        assert_empty(&project);

        // Files an operating system drops into browsed folders do not count.
        let litter = fixture.project("litter");
        drive(&litter, &full, Stop::Moved);
        fs::write(litter.join("assets/images/batch_001/Thumbs.db"), "cache").unwrap();
        recover_capture_imports(&litter).unwrap();
        assert_empty(&litter);

        // A staging directory without a record may only hold an unfinished record.
        let unknown = fixture.project("unknown");
        let stage = unknown.join(STAGING_ROOT).join("cap_001");
        fs::create_dir_all(&stage).unwrap();
        fs::write(stage.join("operation.json.tmp"), b"{").unwrap();
        recover_capture_imports(&unknown).unwrap();
        assert!(!stage.exists());
        fs::create_dir_all(&stage).unwrap();
        fs::write(stage.join("000001.jpg"), b"jpeg").unwrap();
        let error = recover_capture_imports(&unknown).unwrap_err();
        assert!(error.contains("缺少操作记录"), "{error}");
        assert!(stage.join("000001.jpg").is_file());

        // A record naming a directory outside the managed folders is refused.
        let stray = fixture.project("stray");
        let stage = stray.join(STAGING_ROOT).join("cap_001");
        fs::create_dir_all(&stage).unwrap();
        let keep = stray.join("assets/images/keep");
        fs::create_dir_all(&keep).unwrap();
        fs::write(keep.join("a.png"), b"png").unwrap();
        let record = OperationRecord {
            version: RECORD_VERSION,
            operation_id: "cap_001".to_owned(),
            state: "moving".to_owned(),
            created_at: now_iso(),
            package_file_name: "x.gsCapture".to_owned(),
            targets: vec![RecordedTarget {
                dir: "assets/images/keep".to_owned(),
                files: Vec::new(),
            }],
        };
        fs::write(
            stage.join(OPERATION_RECORD),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        let error = recover_capture_imports(&stray).unwrap_err();
        assert!(error.contains("不受管"), "{error}");
        assert!(keep.join("a.png").is_file());
    }

    #[test]
    fn c06_failed_registration_rolls_back_rows_and_files() {
        let fixture = Fixture::new("rollback");
        let project = fixture.project("project");
        let full = package_a(&fixture.0, "a.gsCapture", both_sessions());
        open_project_db(&project)
            .unwrap()
            .execute_batch(
                "CREATE TRIGGER reject_second_frame BEFORE INSERT ON capture_frames
                    WHEN (SELECT COUNT(*) FROM capture_frames) >= 1
                    BEGIN SELECT RAISE(FAIL, 'test failure'); END;",
            )
            .unwrap();
        let mut completed = false;
        let error =
            import_capture_package(&project, &full, &CaptureImportOptions::default(), |event| {
                completed |= event.phase == CaptureImportPhase::Completed
            })
            .unwrap_err();
        assert!(!completed, "{error}");
        assert_empty(&project);
    }

    #[test]
    fn c06_a_package_that_changed_after_the_check_is_refused() {
        let fixture = Fixture::new("changed");
        let project = fixture.project("project");
        let original = manifest("proj_a", "pkg_a1", both_sessions());
        let path = package_file(&fixture.0, "a.gsCapture", &original, &payload(&original));
        let plan =
            plan_capture_import(&project, &path, &CaptureImportOptions::default(), |_| {}).unwrap();
        assert_eq!(plan.new_session_count, 2);
        assert_eq!(plan.session_count, 2);
        assert_eq!(plan.frame_count, 3);
        assert!(plan.available_bytes.is_some());
        assert!(plan.new_bytes >= 3);
        assert!(
            !project.join(STAGING_ROOT).exists(),
            "a check writes nothing"
        );

        // The same file name now holds another photo.
        let mut changed = payload(&original);
        changed.insert("images/s01/000002.jpg".to_owned(), jpeg(64, 64, [9, 9, 9]));
        package_file(&fixture.0, "a.gsCapture", &original, &changed);
        let options = CaptureImportOptions {
            expected_fingerprint: Some(plan.fingerprint.clone()),
            ..Default::default()
        };
        let error = import(&project, &path, &options).unwrap_err();
        assert!(error.starts_with(ERR_CHANGED), "{error}");
        assert_empty(&project);

        // Without the fingerprint the new content is simply another package.
        let fresh = import(&project, &path, &CaptureImportOptions::default()).unwrap();
        assert_eq!(fresh.batches.len(), 2);
        let again =
            plan_capture_import(&project, &path, &CaptureImportOptions::default(), |_| {}).unwrap();
        assert_ne!(again.fingerprint, plan.fingerprint);
        assert_eq!(again.duplicate_session_count, 2);
    }

    #[test]
    fn c04_invalid_packages_leave_the_project_untouched() {
        let fixture = Fixture::new("invalid");
        let project = fixture.project("project");
        let original = manifest("proj_a", "pkg_a1", both_sessions());
        let valid = package_file(&fixture.0, "a.gsCapture", &original, &payload(&original));
        // An opened project with its records in place.
        get_project_detail(&project.to_string_lossy()).unwrap();
        let before = tree(&project);

        // A damaged photo, a file that is no package at all, and limits set low.
        let mut damaged = fs::read(&valid).unwrap();
        let middle = damaged.len() / 2;
        damaged[middle] ^= 0xFF;
        let broken = fixture.0.join("broken.gsCapture");
        fs::write(&broken, &damaged).unwrap();
        let junk = fixture.0.join("junk.gsCapture");
        fs::write(&junk, b"not a zip").unwrap();
        let tight = CaptureImportOptions {
            limits: Limits {
                max_entries: 2,
                ..Limits::default()
            },
            ..Default::default()
        };
        for error in [
            import(&project, &broken, &CaptureImportOptions::default()).unwrap_err(),
            import(&project, &junk, &CaptureImportOptions::default()).unwrap_err(),
            import(&project, &valid, &tight).unwrap_err(),
        ] {
            assert!(error.contains("校验失败"), "{error}");
        }
        assert_eq!(tree(&project), before);
        assert!(!project.join(STAGING_ROOT).exists());

        // A Chinese file name in a Chinese folder is fine and stays out of every path.
        let folder = fixture.0.join("手机 包");
        fs::create_dir_all(&folder).unwrap();
        let named = package_file(
            &folder,
            "花园 采集.GSCAPTURE",
            &original,
            &payload(&original),
        );
        let result = import(&project, &named, &CaptureImportOptions::default()).unwrap();
        assert_eq!(result.batches.len(), 2);
        assert_eq!(result.batches[0].source_path, "花园 采集.GSCAPTURE");
        let created: Vec<String> = tree(&project)
            .into_iter()
            .filter(|path| !before.contains(path))
            .collect();
        assert_eq!(created.len(), 6, "3 photos, 2 package files and 1 record");
        assert!(created.iter().all(|path| path.is_ascii()), "{created:?}");
        assert!(named.is_file(), "the package itself is never moved");
    }

    #[test]
    fn old_v4_database_migrates_once_and_keeps_working() {
        let fixture = Fixture::new("v4");
        let project = fixture.project("project");
        {
            let conn = open_project_db(&project).unwrap();
            conn.execute_batch(
                "DROP TABLE capture_frames; DROP TABLE capture_sessions; DROP TABLE capture_imports;
                 PRAGMA user_version = 4;",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO batches (id, name, source_type, import_mode, source_path, local_path, created_at)
                 VALUES ('batch_001', 'Old', 'images', 'reference', 'elsewhere', 'elsewhere', '2026-01-01 00:00:00')",
                [],
            )
            .unwrap();
            for name in ["a.png", "b.png"] {
                conn.execute(
                    "INSERT INTO media_items (batch_id, file_path, file_name, status, created_at)
                     VALUES ('batch_001', ?1, ?2, 'keep', '2026-01-01 00:00:00')",
                    params![format!("elsewhere/{name}"), name],
                )
                .unwrap();
            }
            conn.execute(
                "UPDATE media_items SET status = 'excluded' WHERE file_name = 'b.png'",
                [],
            )
            .unwrap();
        }
        let dump = |table: &str| -> Vec<String> {
            let conn = open_project_db(&project).unwrap();
            let mut stmt = conn
                .prepare(&format!("SELECT * FROM {table} ORDER BY 1"))
                .unwrap();
            let columns = stmt.column_count();
            let rows: Vec<Vec<String>> = stmt
                .query_map([], |row| {
                    (0..columns)
                        .map(|index| row.get_ref(index).map(|value| format!("{value:?}")))
                        .collect::<Result<Vec<_>, _>>()
                })
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            rows.iter().map(|row| row.join(" | ")).collect()
        };
        let tables = [
            "batches",
            "media_items",
            "model_versions",
            "recon_runs",
            "project_settings",
        ];
        let before: Vec<Vec<String>> = tables.iter().map(|table| dump(table)).collect();

        for _ in 0..2 {
            let detail = get_project_detail(&project.to_string_lossy()).unwrap();
            assert_eq!(detail.batches.len(), 1);
            assert_eq!(detail.batches[0].id, "batch_001");
            assert_eq!(detail.batches[0].item_count, 2);
            assert_eq!(detail.batches[0].keep_count, 1);
            let conn = open_project_db(&project).unwrap();
            let version: i32 = conn
                .query_row("PRAGMA user_version", [], |row| row.get(0))
                .unwrap();
            assert_eq!(version, CURRENT_DB_SCHEMA_VERSION);
            assert!(capture_sessions_of(&conn).unwrap().is_empty());
        }
        let after: Vec<Vec<String>> = tables.iter().map(|table| dump(table)).collect();
        assert_eq!(before, after, "existing rows are not touched");
        assert_eq!(list_all_keep_media(&project).unwrap().len(), 1);

        // The ordinary import works on the migrated database.
        let source = fixture.0.join("plain");
        fs::create_dir_all(&source).unwrap();
        image::RgbImage::new(2, 2)
            .save(source.join("a.png"))
            .unwrap();
        let plain = import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "images".to_owned(),
                import_mode: "copy".to_owned(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(plain.id, "batch_002");

        // A database from a newer build is still refused.
        open_project_db(&project)
            .unwrap()
            .pragma_update(None, "user_version", CURRENT_DB_SCHEMA_VERSION + 1)
            .unwrap();
        let error = open_project_db(&project).unwrap_err();
        assert!(error.contains("高于当前应用支持的版本"), "{error}");
    }

    #[test]
    fn free_space_is_reported_and_checked_before_copying() {
        let fixture = Fixture::new("space");
        let project = fixture.project("project");
        let free = available_space(&project).unwrap();
        assert!(free < 1 << 50, "a plausible number of bytes: {free}");
        assert!(ensure_space(&project, 0).is_ok());
        let error = ensure_space(&project, free + (1 << 30)).unwrap_err();
        assert!(error.starts_with(ERR_NO_SPACE), "{error}");
    }

    fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
        fs::create_dir_all(to)?;
        for entry in fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                copy_tree(&entry.path(), &target)?;
            } else {
                fs::copy(entry.path(), target)?;
            }
        }
        Ok(())
    }

    /// Sorted `relative path: sha256` of every file below `root`.
    fn hashed_tree(root: &Path) -> Vec<String> {
        tree(root)
            .into_iter()
            .map(|path| format!("{path}:{}", sha256_of(&root.join(&path))))
            .collect()
    }

    /// Rows of a table read through a read-only connection, so looking never
    /// migrates. Each row is joined with ` | `.
    fn table_rows(project: &Path, table: &str) -> Vec<String> {
        let conn = read_only(project);
        let mut stmt = conn
            .prepare(&format!("SELECT * FROM {table} ORDER BY 1"))
            .unwrap();
        let columns = stmt.column_count();
        stmt.query_map([], |row| {
            (0..columns)
                .map(|index| row.get_ref(index).map(|value| format!("{value:?}")))
                .collect::<Result<Vec<_>, _>>()
        })
        .unwrap()
        .map(|row| row.unwrap().join(" | "))
        .collect()
    }

    fn read_only(project: &Path) -> Connection {
        Connection::open_with_flags(
            project.join("project.db"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap()
    }

    fn user_version(project: &Path) -> i32 {
        read_only(project)
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap()
    }

    fn keep_count(project: &Path) -> i64 {
        read_only(project)
            .query_row(
                "SELECT COUNT(*) FROM media_items WHERE status = 'keep'",
                [],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// The real old database and the real sample packages, neither of which is
    /// touched: the project is copied to a temporary folder first.
    /// `CAP_F1_PROJECT` is the old project, `CAP_SAMPLES` the folder with the
    /// F2 basic package and the F3 fault packages.
    #[test]
    #[ignore = "needs CAP_F1_PROJECT and CAP_SAMPLES; works on a temporary copy"]
    fn manual_old_project_copy_migrates_and_takes_the_sample_packages() {
        let source = PathBuf::from(std::env::var("CAP_F1_PROJECT").expect("CAP_F1_PROJECT"));
        let samples = PathBuf::from(std::env::var("CAP_SAMPLES").expect("CAP_SAMPLES"));
        assert!(source.join("project.db").is_file() && samples.is_dir());
        let fixture = Fixture::new("manual");
        let project = fixture.0.join("project");
        copy_tree(&source, &project).unwrap();
        let fixture_db = sha256_of(&source.join("project.db"));

        let before_assets = hashed_tree(&project.join("assets"));
        let before_media = table_rows(&project, "media_items");
        let before_models = table_rows(&project, "model_versions");
        let tables = [
            "batches",
            "media_items",
            "recon_runs",
            "model_versions",
            "project_settings",
            "ls_versions",
            "ls_parent_runs",
            "ls_block_states",
            "ls_checkpoints",
        ];
        let before: Vec<usize> = tables
            .iter()
            .map(|table| table_rows(&project, table).len())
            .collect();
        assert_eq!(user_version(&project), 4, "the fixture is a v4 database");
        let keep_before = keep_count(&project);
        println!(
            "[manual] v4 rows: {}",
            tables
                .iter()
                .zip(&before)
                .map(|(table, rows)| format!("{table}={rows}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!("[manual] v4 asset files: {}", before_assets.len());

        // Opening with this build migrates the copy and leaves its rows alone.
        let detail = get_project_detail(&project.to_string_lossy()).unwrap();
        assert_eq!(user_version(&project), CURRENT_DB_SCHEMA_VERSION);
        for (table, rows) in tables.iter().zip(&before) {
            let now = table_rows(&project, table).len();
            assert!(now >= *rows, "{table}: {rows} rows before, {now} after");
        }
        assert_eq!(table_rows(&project, "media_items"), before_media);
        assert_eq!(table_rows(&project, "model_versions"), before_models);
        assert_eq!(hashed_tree(&project.join("assets")), before_assets);
        let after: Vec<usize> = tables
            .iter()
            .map(|table| table_rows(&project, table).len())
            .collect();
        println!(
            "[manual] v5 rows: {}",
            tables
                .iter()
                .zip(&after)
                .map(|(table, rows)| format!("{table}={rows}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            "[manual] batches listed after migration: {}",
            detail.batches.len()
        );

        // The basic sample: every session is new.
        let basic = samples.join("F2-basic.gsCapture");
        let package =
            capture_format::read_package(fs::File::open(&basic).unwrap(), &Limits::default())
                .unwrap();
        let plan = plan_capture_import(&project, &basic, &CaptureImportOptions::default(), |_| {})
            .unwrap();
        assert_eq!(plan.new_session_count, package.manifest.sessions.len());
        let options = CaptureImportOptions {
            expected_fingerprint: Some(plan.fingerprint),
            ..Default::default()
        };
        let mut events = 0;
        let done = import_capture_package(&project, &basic, &options, |_| events += 1).unwrap();
        assert_eq!(done.batches.len(), package.manifest.sessions.len());
        let conn = open_project_db(&project).unwrap();
        assert_eq!(
            capture_sessions_of(&conn).unwrap().len(),
            done.batches.len()
        );
        let mut imported_hashes = Vec::new();
        for (session, batch) in package.manifest.sessions.iter().zip(&done.batches) {
            let items = list_batch_media(&project.to_string_lossy(), &batch.id).unwrap();
            assert_eq!(items.len(), session.frames.len());
            for (frame, item) in session.frames.iter().zip(&items) {
                let expected = package
                    .frame_image(&session.session_id, &frame.frame_id)
                    .unwrap();
                let actual = sha256_of(Path::new(&item.file_path));
                assert_eq!(actual, expected.sha256, "{}", item.file_name);
                assert_eq!(item.timestamp_secs, Some(frame.t_us as f64 / 1_000_000.0));
                imported_hashes.push(format!("{}={}", item.file_name, &actual[..12]));
            }
            println!(
                "[manual] {} <- {}: {} frames, keep {}",
                batch.id,
                session.session_id,
                items.len(),
                batch.keep_count
            );
        }
        println!(
            "[manual] imported photo digests: {}",
            imported_hashes.join(" ")
        );
        println!("[manual] progress events: {events}");
        let with_import = hashed_tree(&project.join("assets"));
        assert!(
            before_assets
                .iter()
                .all(|entry| with_import.contains(entry)),
            "existing assets are untouched"
        );
        let keep: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM media_items WHERE status = 'keep'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let frames: i64 = conn
            .query_row("SELECT COUNT(*) FROM capture_frames", [], |row| row.get(0))
            .unwrap();
        assert_eq!(keep, keep_before + frames);
        println!(
            "[manual] keep photos: {keep_before} before, {keep} after; capture frames: {frames}"
        );

        // The same package again: nothing. Every fault package: an error and no change.
        let again = import(&project, &basic, &CaptureImportOptions::default()).unwrap();
        assert!(again.batches.is_empty() && again.skipped.len() == package.manifest.sessions.len());
        let mut faults: Vec<PathBuf> = fs::read_dir(&samples)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                name.starts_with("f3-") && name.ends_with(".gscapture")
            })
            .collect();
        faults.sort();
        assert!(
            faults.len() >= 10,
            "F3 fault packages found: {}",
            faults.len()
        );
        let provenance = ["capture_imports", "capture_sessions", "capture_frames"];
        let rows = |project: &Path| -> Vec<usize> {
            tables
                .iter()
                .chain(provenance.iter())
                .map(|table| table_rows(project, table).len())
                .collect()
        };
        let snapshot = tree(&project);
        let rows_before = rows(&project);
        for path in &faults {
            let error = import(&project, path, &CaptureImportOptions::default()).unwrap_err();
            println!(
                "[manual] refused {}: {}",
                path.file_name().unwrap().to_string_lossy(),
                error
            );
        }
        assert_eq!(tree(&project), snapshot);
        assert_eq!(rows(&project), rows_before);
        println!(
            "[manual] {} fault packages refused, project unchanged",
            faults.len()
        );

        // Deleting a batch in the middle and importing the package again.
        let middle = &done.batches[0].id;
        delete_project_items(
            &project,
            DeletionTarget::Batch {
                batch_id: middle.clone(),
            },
        )
        .unwrap();
        let error = import(&project, &basic, &CaptureImportOptions::default()).unwrap_err();
        assert!(error.starts_with(ERR_DELETED), "{error}");
        let options = CaptureImportOptions {
            reimport_sessions: vec![package.manifest.sessions[0].session_id.clone()],
            ..Default::default()
        };
        let revived = import(&project, &basic, &options).unwrap();
        assert_eq!(revived.batches.len(), 1);
        println!(
            "[manual] deleted {middle}, refused once, re-imported as {}",
            revived.batches[0].id
        );

        // Reopening twice more changes nothing.
        let first = get_project_detail(&project.to_string_lossy()).unwrap();
        let files = hashed_tree(&project);
        let second = get_project_detail(&project.to_string_lossy()).unwrap();
        assert_eq!(hashed_tree(&project), files);
        assert_eq!(first.batches.len(), second.batches.len());
        assert_eq!(user_version(&project), CURRENT_DB_SCHEMA_VERSION);
        assert_eq!(
            sha256_of(&source.join("project.db")),
            fixture_db,
            "the fixture was not written to"
        );
        println!(
            "[manual] reopened twice: {} batches, {} files, fixture database unchanged",
            second.batches.len(),
            files.len()
        );
    }
}
