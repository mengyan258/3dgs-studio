use crate::env_detector::{ensure_app_paths, find_newest_ply, sha256_file, validate_ascii_path};
use crate::reconstruction::artifact::{
    assign_unique_dataset_filenames, sha256_bytes, InputManifest, InputManifestImage,
};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const CURRENT_DB_SCHEMA_VERSION: i32 = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectMetaJson {
    pub name: String,
    pub project_type: String, // "video_photo" | "photo_only" | "multi_batch"
    pub description: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioProjectSummary {
    pub name: String,
    pub project_dir: String,
    pub project_type: String,
    pub description: String,
    pub created_at: String,
    pub updated_at: String,
    pub batch_count: usize,
    pub keep_image_count: usize,
    pub has_colmap: bool,
    pub has_geometry: bool,
    pub active_geometry_run_id: Option<String>,
    pub active_mask_set_id: Option<String>,
    pub model_count: usize,
    pub latest_ply: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetBatch {
    pub id: String,
    pub name: String,
    pub source_type: String, // "video" | "images"
    pub import_mode: String, // "copy" | "move" | "reference"
    pub source_path: String,
    pub local_path: String,
    pub extracted_dir: Option<String>,
    pub item_count: usize,
    pub keep_count: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaItem {
    pub id: i64,
    pub batch_id: String,
    pub file_path: String,
    pub file_name: String,
    pub status: String, // "keep" | "excluded" | "blur" | "duplicate"
    pub frame_index: Option<i64>,
    pub timestamp_secs: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub sharpness_score: Option<f64>,
    pub dhash: Option<String>,
    pub quality_note: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReconRun {
    pub id: String,
    pub engine: String, // "colmap" | "vggt"
    pub stage: String,
    pub status: String, // "running" | "completed" | "failed" | "cancelled" | "interrupted"
    pub image_count: usize,
    pub registered_images: usize,
    pub point_count: usize,
    pub output_dir: String,
    pub config_json: Option<String>,
    pub input_hash: Option<String>,
    pub artifact_path: Option<String>,
    pub quality_json: Option<String>,
    pub is_legacy: bool,
    pub created_at: String,
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskSet {
    pub id: String,
    pub name: String,
    pub source_type: String, // "imported" | "sam2" | "completed" | "edited"
    pub geometry_run_id: Option<String>,
    pub invert_polarity: bool,
    pub mask_dir: String,
    pub manifest_path: String,
    pub manifest_hash: String,
    pub covered_count: usize,
    pub total_count: usize,
    pub tool_info_json: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelVersion {
    pub id: String,
    pub name: String,
    pub engine: String,
    pub run_dir: String,
    pub ply_path: String,
    pub total_steps: u64,
    pub final_loss: Option<f64>,
    pub geometry_run_id: Option<String>,
    pub mask_set_id: Option<String>,
    pub dataset_summary_json: Option<String>,
    pub tool_versions_json: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectDetail {
    pub summary: StudioProjectSummary,
    pub colmap_dir: String,
    pub exports_dir: String,
    pub active_geometry_run_id: Option<String>,
    pub active_mask_set_id: Option<String>,
    pub batches: Vec<AssetBatch>,
    pub recon_runs: Vec<ReconRun>,
    pub mask_sets: Vec<MaskSet>,
    pub model_versions: Vec<ModelVersion>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateProjectRequest {
    pub name: String,
    pub parent_dir: Option<String>,
    pub project_type: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportAssetsRequest {
    pub project_dir: String,
    pub source_type: String, // "video" | "images"
    pub import_mode: String, // "copy" | "move" | "reference"
    pub source_path: String,
    pub batch_name: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AssetImportPhase {
    Scanning,
    Importing,
    Saving,
    Completed,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetImportProgress {
    pub phase: AssetImportPhase,
    pub processed_files: usize,
    pub total_files: Option<usize>,
    pub current_file: Option<String>,
}

// Imports allocate batch paths before registering them. Serialize imports so two
// background workers cannot allocate the same batch or overwrite each other's files.
static ASSET_IMPORT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaQualitySummary {
    pub batch_id: String,
    pub analyzed_count: usize,
    pub blur_count: usize,
    pub duplicate_count: usize,
    pub low_texture_warning_count: usize,
    pub sharpness_threshold: f64,
}

pub fn now_iso() -> String {
    Utc::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

fn open_index_db() -> Result<Connection, String> {
    crate::scene_store::SceneStore::default().connect()
}

fn read_project_uid(project_dir: &Path) -> Option<String> {
    let db = Connection::open_with_flags(
        project_dir.join("project.db"),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    ).ok()?;
    get_project_setting(&db, "project_uid")
}

fn register_project_in_index(project_dir: &Path, name: &str) {
    let canonical = project_dir.canonicalize().unwrap_or_else(|_| project_dir.to_path_buf());
    let clean = crate::env_detector::strip_windows_verbatim_prefix(&canonical);
    let uid = read_project_uid(&clean);
    if let Ok(conn) = open_index_db() {
        let dir_str = clean.to_string_lossy().to_string();
        let dir_key = dir_str.to_lowercase();
        if let Some(ref project_uid) = uid {
            if let Ok(mut stmt) = conn.prepare("SELECT project_dir FROM projects WHERE project_uid = ?1") {
                if let Ok(rows) = stmt.query_map(params![project_uid], |row| row.get::<_, String>(0)) {
                    for old_dir in rows.flatten() {
                        let old_clean = crate::env_detector::strip_windows_verbatim_prefix(Path::new(&old_dir))
                            .to_string_lossy()
                            .to_lowercase();
                        if old_dir != dir_str && (old_clean == dir_key || !Path::new(&old_dir).is_dir()) {
                            let _ = conn.execute("DELETE FROM projects WHERE project_dir = ?1", params![old_dir]);
                        }
                    }
                }
            }
        }
        let _ = conn.execute(
            "INSERT INTO projects (project_dir, name, last_opened, project_uid) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(project_dir) DO UPDATE SET name=excluded.name, last_opened=excluded.last_opened, project_uid=COALESCE(excluded.project_uid, projects.project_uid)",
            params![dir_str, name, now_iso(), uid],
        );
    }
}

fn table_has_column(conn: &Connection, table: &str, col: &str) -> Result<bool, String> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| format!("读取表结构 {table} 失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(1))
        .map_err(|e| format!("查询表字段 {table} 失败: {e}"))?;
    for c in rows.flatten() {
        if c == col {
            return Ok(true);
        }
    }
    Ok(false)
}

fn ensure_column(conn: &Connection, table: &str, col: &str, ddl_type: &str) -> Result<(), String> {
    if !table_has_column(conn, table, col)? {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {col} {ddl_type}"),
            [],
        )
        .map_err(|e| format!("迁移表 {table} 添加字段 {col} 失败: {e}"))?;
    }
    Ok(())
}

pub fn open_project_db(project_dir: &Path) -> Result<Connection, String> {
    let db_path = project_dir.join("project.db");
    let mut conn = Connection::open(&db_path).map_err(|e| format!("打开项目数据库失败: {e}"))?;

    let ver: i32 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap_or(0);

    if ver > CURRENT_DB_SCHEMA_VERSION {
        return Err(format!(
            "项目数据库版本 (v{ver}) 高于当前应用支持的版本 (v{CURRENT_DB_SCHEMA_VERSION})，已只读拒绝写入以避免覆写较新结构"
        ));
    }

    let tx = conn
        .transaction()
        .map_err(|e| format!("开启数据库迁移事务失败: {e}"))?;

    // Baseline v1 tables
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS batches (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            import_mode TEXT NOT NULL,
            source_path TEXT NOT NULL,
            local_path TEXT NOT NULL,
            extracted_dir TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS media_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_name TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'keep',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS recon_runs (
            id TEXT PRIMARY KEY,
            stage TEXT NOT NULL,
            status TEXT NOT NULL,
            image_count INTEGER NOT NULL DEFAULT 0,
            output_dir TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_versions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            engine TEXT NOT NULL,
            run_dir TEXT NOT NULL,
            ply_path TEXT NOT NULL,
            total_steps INTEGER NOT NULL DEFAULT 0,
            final_loss REAL,
            created_at TEXT NOT NULL
        );",
    )
    .map_err(|e| format!("初始化项目数据库基础表失败: {e}"))?;

    // Migration v2: geometry runs, active run selection, media metadata, model provenance, mask sets
    if ver < 2 || !table_has_column(&tx, "recon_runs", "engine")? {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS project_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS mask_sets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                geometry_run_id TEXT,
                invert_polarity INTEGER NOT NULL DEFAULT 0,
                mask_dir TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                manifest_hash TEXT NOT NULL,
                covered_count INTEGER NOT NULL DEFAULT 0,
                total_count INTEGER NOT NULL DEFAULT 0,
                tool_info_json TEXT,
                created_at TEXT NOT NULL
            );",
        )
        .map_err(|e| format!("初始化 v2 数据库表失败: {e}"))?;

        ensure_column(&tx, "media_items", "frame_index", "INTEGER")?;
        ensure_column(&tx, "media_items", "timestamp_secs", "REAL")?;
        ensure_column(&tx, "media_items", "width", "INTEGER")?;
        ensure_column(&tx, "media_items", "height", "INTEGER")?;
        ensure_column(&tx, "media_items", "sharpness_score", "REAL")?;
        ensure_column(&tx, "media_items", "dhash", "TEXT")?;
        ensure_column(&tx, "media_items", "quality_note", "TEXT")?;

        ensure_column(&tx, "recon_runs", "engine", "TEXT NOT NULL DEFAULT 'colmap'")?;
        ensure_column(&tx, "recon_runs", "config_json", "TEXT")?;
        ensure_column(&tx, "recon_runs", "input_hash", "TEXT")?;
        ensure_column(&tx, "recon_runs", "artifact_path", "TEXT")?;
        ensure_column(&tx, "recon_runs", "quality_json", "TEXT")?;
        ensure_column(&tx, "recon_runs", "registered_images", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&tx, "recon_runs", "point_count", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&tx, "recon_runs", "is_legacy", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&tx, "recon_runs", "updated_at", "TEXT")?;

        ensure_column(&tx, "model_versions", "geometry_run_id", "TEXT")?;
        ensure_column(&tx, "model_versions", "mask_set_id", "TEXT")?;
        ensure_column(&tx, "model_versions", "dataset_summary_json", "TEXT")?;
        ensure_column(&tx, "model_versions", "tool_versions_json", "TEXT")?;

    }

    if ver < 3 {
        ensure_column(&tx, "model_versions", "model_uid", "TEXT")?;
        tx.execute_batch(
            "INSERT OR IGNORE INTO project_settings(key, value) VALUES ('project_uid', lower(hex(randomblob(16))));
             UPDATE model_versions SET model_uid = lower(hex(randomblob(16))) WHERE model_uid IS NULL;
             CREATE TRIGGER IF NOT EXISTS model_uid_after_insert AFTER INSERT ON model_versions
             WHEN NEW.model_uid IS NULL BEGIN
                 UPDATE model_versions SET model_uid = lower(hex(randomblob(16))) WHERE id = NEW.id;
             END;",
        ).map_err(|e| format!("初始化项目和模型身份失败: {e}"))?;
    }

    if ver < 4 {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS ls_versions (
                version_id TEXT PRIMARY KEY,
                version_name TEXT NOT NULL,
                geometry_run_id TEXT NOT NULL,
                mask_set_id TEXT,
                input_hash TEXT NOT NULL,
                plan_hash TEXT NOT NULL,
                calibration_fingerprint TEXT,
                frozen_dir TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                status TEXT NOT NULL,
                published_revision_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ls_parent_runs (
                run_id TEXT PRIMARY KEY,
                version_id TEXT NOT NULL,
                plan_hash TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                client_request_id TEXT,
                run_dir TEXT NOT NULL,
                status TEXT NOT NULL,
                current_block_id TEXT,
                last_event_seq INTEGER NOT NULL DEFAULT 0,
                target_iterations INTEGER NOT NULL,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_ls_parent_client_req
                ON ls_parent_runs(client_request_id) WHERE client_request_id IS NOT NULL;
            CREATE TABLE IF NOT EXISTS ls_block_states (
                run_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                order_index INTEGER NOT NULL,
                status TEXT NOT NULL,
                latest_attempt INTEGER NOT NULL DEFAULT 0,
                completed_iter INTEGER NOT NULL DEFAULT 0,
                recoverable_iter INTEGER NOT NULL DEFAULT 0,
                target_iterations INTEGER NOT NULL,
                effective_max_splats INTEGER NOT NULL,
                effective_max_resolution INTEGER NOT NULL,
                effective_sh_degree INTEGER NOT NULL,
                preview_enabled INTEGER NOT NULL DEFAULT 1,
                final_ply_path TEXT,
                final_ply_sha256 TEXT,
                final_splat_count INTEGER,
                error_stage TEXT,
                error_message TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, block_id)
            );
            CREATE TABLE IF NOT EXISTS ls_block_attempts (
                run_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                status TEXT NOT NULL,
                max_splats INTEGER NOT NULL,
                max_resolution INTEGER NOT NULL,
                sh_degree INTEGER NOT NULL,
                target_iterations INTEGER NOT NULL,
                start_iter INTEGER NOT NULL DEFAULT 0,
                completed_iter INTEGER NOT NULL DEFAULT 0,
                recoverable_iter INTEGER NOT NULL DEFAULT 0,
                source_checkpoint_id INTEGER,
                error_stage TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, block_id, attempt)
            );
            CREATE TABLE IF NOT EXISTS ls_checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                completed_iter INTEGER NOT NULL,
                rel_path TEXT NOT NULL,
                file_bytes INTEGER NOT NULL,
                splat_count INTEGER NOT NULL,
                sh_degree INTEGER NOT NULL,
                layout TEXT NOT NULL,
                local_origin_json TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                plan_hash TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                is_final INTEGER NOT NULL DEFAULT 0,
                source_checkpoint_id INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(run_id, block_id, attempt, completed_iter, rel_path)
            );
            CREATE TABLE IF NOT EXISTS ls_commit_intents (
                intent_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                completed_iter INTEGER NOT NULL,
                target_rel_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                file_bytes INTEGER NOT NULL,
                splat_count INTEGER NOT NULL,
                sh_degree INTEGER NOT NULL,
                local_origin_json TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                plan_hash TEXT NOT NULL,
                is_final INTEGER NOT NULL DEFAULT 0,
                source_checkpoint_id INTEGER,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL
            );",
        )
        .map_err(|e| format!("初始化 v4 大场景队列与恢复表失败: {e}"))?;
        let _ = tx.execute(
            "ALTER TABLE ls_block_states ADD COLUMN preview_enabled INTEGER NOT NULL DEFAULT 1",
            [],
        );
    }

    // Migration v5: capture package provenance. Ordinary batches have no rows
    // here and keep working exactly as before.
    if ver < 5 {
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS capture_imports (
                import_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                project_name TEXT NOT NULL,
                package_id TEXT NOT NULL,
                package_file_name TEXT NOT NULL,
                package_bytes INTEGER NOT NULL,
                package_created_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS capture_sessions (
                import_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                session_digest TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                frame_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                deleted_at TEXT,
                PRIMARY KEY (import_id, session_id)
            );
            CREATE INDEX IF NOT EXISTS idx_capture_sessions_source
                ON capture_sessions(project_id, session_id);
            CREATE INDEX IF NOT EXISTS idx_capture_sessions_batch ON capture_sessions(batch_id);
            CREATE TABLE IF NOT EXISTS capture_frames (
                media_id INTEGER PRIMARY KEY,
                import_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                frame_id TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                t_us INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                deleted_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_capture_frames_frame
                ON capture_frames(import_id, session_id, frame_id);",
        )
        .map_err(|e| format!("初始化 v5 采集包来源表失败: {e}"))?;
    }

    if ver < CURRENT_DB_SCHEMA_VERSION {
        tx.pragma_update(None, "user_version", CURRENT_DB_SCHEMA_VERSION)
            .map_err(|e| format!("更新数据库 schema 版本失败: {e}"))?;
    }

    tx.commit()
        .map_err(|e| format!("提交数据库迁移事务失败: {e}"))?;
    Ok(conn)
}

fn ensure_project_subdirs(project_dir: &Path) -> Result<(), String> {
    for rel in [
        "assets/videos",
        "assets/images",
        "assets/extracted",
        "reconstruction/colmap/images",
        "reconstruction/colmap/sparse",
        "reconstruction/runs",
        "masks/sets",
        "training",
        "models",
        "exports/ply",
        "exports/web",
    ] {
        std::fs::create_dir_all(project_dir.join(rel))
            .map_err(|e| format!("创建项目目录 {rel} 失败: {e}"))?;
    }
    Ok(())
}

pub fn has_colmap_result(colmap_dir: &Path) -> bool {
    colmap_dir.join("transforms.json").exists()
        || colmap_dir.join("sparse/0/cameras.bin").exists()
        || colmap_dir.join("sparse/0/cameras.txt").exists()
        || colmap_dir.join("sparse/cameras.bin").exists()
        || colmap_dir.join("sparse/cameras.txt").exists()
}

pub fn get_project_setting(conn: &Connection, key: &str) -> Option<String> {
    conn.query_row(
        "SELECT value FROM project_settings WHERE key = ?1",
        params![key],
        |r| r.get::<_, String>(0),
    )
    .ok()
    .filter(|s| !s.trim().is_empty())
}

pub fn set_project_setting(conn: &Connection, key: &str, value: Option<&str>) -> Result<(), String> {
    match value.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => {
            conn.execute(
                "INSERT INTO project_settings (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![key, v],
            )
            .map_err(|e| format!("更新项目设置 {key} 失败: {e}"))?;
        }
        None => {
            conn.execute("DELETE FROM project_settings WHERE key = ?1", params![key])
                .map_err(|e| format!("清除项目设置 {key} 失败: {e}"))?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelInitialView {
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov: f64,
    pub zoom: f64,
    pub coord_mode: String,
    pub flip_x180: bool,
}

impl ModelInitialView {
    fn validate(&self) -> Result<(), String> {
        let finite = self
            .position
            .iter()
            .chain(&self.target)
            .chain(&self.up)
            .all(|v| v.is_finite());
        let distance_sq: f64 = self
            .position
            .iter()
            .zip(&self.target)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let up_length_sq: f64 = self.up.iter().map(|v| v * v).sum();
        if !finite
            || !distance_sq.is_finite()
            || distance_sq <= 1e-12
            || !up_length_sq.is_finite()
            || up_length_sq <= 1e-12
            || !self.fov.is_finite()
            || self.fov <= 0.0
            || self.fov >= 180.0
            || !self.zoom.is_finite()
            || self.zoom <= 0.0
            || !matches!(self.coord_mode.as_str(), "y-up" | "y-down" | "z-up")
        {
            return Err("初始视角包含无效的相机参数".to_string());
        }
        Ok(())
    }
}

fn model_initial_view_key(project_dir: &Path, model_path: &Path) -> Result<String, String> {
    let project =
        std::fs::canonicalize(project_dir).map_err(|e| format!("定位项目目录失败: {e}"))?;
    let model = std::fs::canonicalize(model_path).map_err(|e| format!("定位模型文件失败: {e}"))?;
    if !model.is_file() {
        return Err("模型路径不是文件".to_string());
    }
    // Relative identifiers survive moving a project, including between platforms.
    let id = match model.strip_prefix(project) {
        Ok(relative) => format!(
            "project:{}",
            relative
                .iter()
                .map(|part| part.to_string_lossy())
                .collect::<Vec<_>>()
                .join("/")
        ),
        Err(_) => format!("external:{}", model.to_string_lossy()),
    };
    Ok(format!("model_initial_view:{id}"))
}

pub fn load_model_initial_view(
    project_dir: &Path,
    model_path: &Path,
) -> Result<Option<ModelInitialView>, String> {
    let key = model_initial_view_key(project_dir, model_path)?;
    let conn = open_project_db(project_dir)?;
    get_project_setting(&conn, &key)
        .map(|json| {
            let view: ModelInitialView =
                serde_json::from_str(&json).map_err(|e| format!("读取初始视角失败: {e}"))?;
            view.validate()?;
            Ok(view)
        })
        .transpose()
}

pub fn save_model_initial_view(
    project_dir: &Path,
    model_path: &Path,
    view: Option<ModelInitialView>,
) -> Result<(), String> {
    let json = view
        .map(|view| {
            view.validate()?;
            serde_json::to_string(&view).map_err(|e| format!("序列化初始视角失败: {e}"))
        })
        .transpose()?;
    let key = model_initial_view_key(project_dir, model_path)?;
    let conn = open_project_db(project_dir)?;
    set_project_setting(&conn, &key, json.as_deref())
}

/// Lazily register pre-existing `reconstruction/colmap` as a legacy geometry run without moving files.
/// Never auto-associates historical `model_versions` whose `geometry_run_id` is NULL.
pub fn ensure_legacy_colmap_registered(project_dir: &Path) -> Result<(), String> {
    let legacy_dir = project_dir.join("reconstruction/colmap");
    if !has_colmap_result(&legacy_dir) {
        return Ok(());
    }
    let conn = open_project_db(project_dir)?;
    let ts = now_iso();
    let legacy_str = legacy_dir.to_string_lossy().to_string();

    let img_count = std::fs::read_dir(legacy_dir.join("images"))
        .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
        .unwrap_or(0);
    let (reg, pts) = match crate::colmap_parser::load_sparse_snapshot_from_dataset_dir(&legacy_dir) {
        Ok(s) => (s.registered_images, s.point_count),
        Err(_) => (0, 0),
    };

    // Historical v1 COLMAP rows point directly to `reconstruction/colmap` with `is_legacy = 0` and NULL `artifact_path`.
    // Mark them as legacy and backfill metrics so masks/preview never append `/dataset` onto them.
    let _ = conn.execute(
        "UPDATE recon_runs
         SET is_legacy = 1,
             image_count = CASE WHEN image_count = 0 THEN ?1 ELSE image_count END,
             registered_images = CASE WHEN registered_images = 0 THEN ?2 ELSE registered_images END,
             point_count = CASE WHEN point_count = 0 THEN ?3 ELSE point_count END,
             updated_at = COALESCE(updated_at, ?4)
         WHERE artifact_path IS NULL
           AND (replace(lower(output_dir), '\\', '/') LIKE '%/reconstruction/colmap'
                OR lower(output_dir) = lower(?5))",
        params![img_count as i64, reg as i64, pts as i64, ts, legacy_str],
    );

    let existing: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM recon_runs WHERE is_legacy = 1 OR id = 'legacy_colmap'",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if existing == 0 {
        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, is_legacy, created_at, updated_at)
             VALUES ('legacy_colmap', 'colmap', 'colmap', 'completed', ?1, ?2, ?3, ?4, 1, ?5, ?5)",
            params![img_count as i64, reg as i64, pts as i64, legacy_str, ts],
        )
        .map_err(|e| format!("登记 legacy COLMAP 版本失败: {e}"))?;
    }

    if get_project_setting(&conn, "active_geometry_run_id").is_none() {
        let preferred: Option<String> = conn
            .query_row(
                "SELECT id FROM recon_runs WHERE status = 'completed' ORDER BY is_legacy ASC, created_at DESC, rowid DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .ok();
        if let Some(run_id) = preferred {
            let _ = set_project_setting(&conn, "active_geometry_run_id", Some(&run_id));
        }
    }
    Ok(())
}

/// Called once at application startup to mark stale `running` geometry runs and
/// unfinished native training runs as `interrupted` (or finish `completing` runs if PLY is valid).
pub fn mark_all_projects_interrupted_runs_on_startup() {
    let projects = list_studio_projects();
    for proj in projects {
        let p = PathBuf::from(&proj.project_dir);
        if let Ok(conn) = open_project_db(&p) {
            let _ = conn.execute(
                "UPDATE recon_runs SET status = 'interrupted', updated_at = ?1 WHERE status = 'running'",
                params![now_iso()],
            );
        }
        recover_stale_native_training_runs(&p);
        crate::large_scene::queue_store::reconcile_project_ls_runs_on_startup(&p);
    }
}

fn recover_stale_native_training_runs(project_dir: &Path) {
    let training_dir = project_dir.join("training");
    let Ok(entries) = std::fs::read_dir(&training_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let run_dir = entry.path();
        if !run_dir.is_dir() {
            continue;
        }
        let cfg_path = run_dir.join("train_config.json");
        let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
            continue;
        };
        let Ok(mut obj) = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&raw)
        else {
            continue;
        };
        if obj.get("engine").and_then(|v| v.as_str()) != Some("brush-native") {
            continue;
        }
        let status = obj.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let version_id = obj
            .get("versionId")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let model_dir = version_id
            .as_deref()
            .map(|vid| project_dir.join("models").join(vid));

        if status == "completing" {
            let ply_path = obj
                .get("plyPath")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .or_else(|| model_dir.as_ref().map(|d| d.join("point_cloud.ply")));
            let version_name = obj
                .get("versionName")
                .and_then(|v| v.as_str())
                .unwrap_or("V?");
            let total_steps = obj
                .get("totalSteps")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let geo_id = obj.get("geometryRunId").and_then(|v| v.as_str());
            let mask_id = obj.get("maskSetId").and_then(|v| v.as_str());
            let ds_json = obj.get("datasetSummaryJson").and_then(|v| v.as_str());
            let tv_json = obj.get("toolVersionsJson").and_then(|v| v.as_str());

            let recovered = match (version_id.as_deref(), ply_path.as_deref()) {
                (Some(vid), Some(ply))
                    if ply.is_file()
                        && crate::ply_processor::inspect_ply_bounds(&ply.to_string_lossy())
                            .is_ok_and(|b| b.vertex_count > 0) =>
                {
                    register_model_version(
                        project_dir,
                        vid,
                        version_name,
                        "brush-native",
                        &run_dir,
                        ply,
                        total_steps,
                        None,
                        geo_id,
                        mask_id,
                        ds_json,
                        tv_json,
                    )
                    .is_ok()
                }
                _ => false,
            };

            obj.insert(
                "status".to_string(),
                serde_json::json!(if recovered { "completed" } else { "interrupted" }),
            );
            obj.insert("recoveredAt".to_string(), serde_json::json!(now_iso()));
            let _ = crate::training::dataset::write_train_config_files(
                &run_dir,
                model_dir.as_deref(),
                &serde_json::Value::Object(obj),
            );
            continue;
        }

        if matches!(
            status,
            "prepared"
                | "preparing"
                | "loading"
                | "running"
                | "pausing"
                | "paused"
                | "cancelling"
                | "exporting"
        ) {
            obj.insert("status".to_string(), serde_json::json!("interrupted"));
            obj.insert("interruptedAt".to_string(), serde_json::json!(now_iso()));
            obj.insert(
                "message".to_string(),
                serde_json::json!("应用上次退出时原生训练未完成，已标记为中断"),
            );
            let _ = crate::training::dataset::write_train_config_files(
                &run_dir,
                model_dir.as_deref(),
                &serde_json::Value::Object(obj),
            );
        }
    }
}

fn read_or_init_project_meta(project_dir: &Path) -> ProjectMetaJson {
    let json_path = project_dir.join("project.json");
    if let Ok(raw) = std::fs::read_to_string(&json_path) {
        if let Ok(meta) = serde_json::from_str::<ProjectMetaJson>(&raw) {
            return meta;
        }
    }
    let fallback_name = project_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("scene")
        .to_string();
    let meta = ProjectMetaJson {
        name: fallback_name,
        project_type: "video_photo".to_string(),
        description: String::new(),
        created_at: now_iso(),
    };
    if let Ok(pretty) = serde_json::to_string_pretty(&meta) {
        let _ = std::fs::write(&json_path, pretty);
    }
    meta
}

pub fn create_studio_project(req: CreateProjectRequest) -> Result<ProjectDetail, String> {
    let trimmed = req.name.trim();
    validate_ascii_path(trimmed)?;
    if trimmed.contains(' ') {
        return Err("项目名称不能包含空格".to_string());
    }
    if trimmed.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|']) {
        return Err("项目名不能包含路径分隔符或特殊字符".to_string());
    }

    let paths = ensure_app_paths();
    let parent = match &req.parent_dir {
        Some(p) if !p.trim().is_empty() => {
            validate_ascii_path(p)?;
            PathBuf::from(p.trim())
        }
        _ => PathBuf::from(&paths.projects_dir),
    };
    let project_dir = parent.join(trimmed);
    ensure_project_subdirs(&project_dir)?;

    let meta = ProjectMetaJson {
        name: trimmed.to_string(),
        project_type: req
            .project_type
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("general")
            .to_string(),
        description: req.description.unwrap_or_default().trim().to_string(),
        created_at: now_iso(),
    };
    let json_str =
        serde_json::to_string_pretty(&meta).map_err(|e| format!("序列化 project.json 失败: {e}"))?;
    std::fs::write(project_dir.join("project.json"), json_str)
        .map_err(|e| format!("写入 project.json 失败: {e}"))?;

    let _ = open_project_db(&project_dir)?;
    register_project_in_index(&project_dir, &meta.name);
    get_project_detail(&project_dir.to_string_lossy())
}

pub fn open_studio_project(project_dir_str: &str) -> Result<ProjectDetail, String> {
    let project_dir = PathBuf::from(project_dir_str.trim());
    if !project_dir.is_dir() {
        return Err(format!("项目目录不存在: {}", project_dir.display()));
    }
    ensure_project_subdirs(&project_dir)?;
    let meta = read_or_init_project_meta(&project_dir);
    let _ = open_project_db(&project_dir)?;
    let _ = ensure_legacy_colmap_registered(&project_dir);
    register_project_in_index(&project_dir, &meta.name);
    get_project_detail(&project_dir.to_string_lossy())
}

pub fn inspect_project_summary(project_dir: &Path, updated_at_hint: Option<String>) -> StudioProjectSummary {
    let meta = read_or_init_project_meta(project_dir);
    let colmap_dir = project_dir.join("reconstruction/colmap");
    let models_dir = project_dir.join("models");
    let exports_dir = project_dir.join("exports");

    let mut batch_count = 0usize;
    let mut keep_image_count = 0usize;
    let mut model_count = 0usize;
    let mut latest_ply: Option<String> = None;
    let mut active_geometry_run_id: Option<String> = None;
    let mut active_mask_set_id: Option<String> = None;
    let mut completed_geo_count = 0usize;

    if let Ok(conn) = open_project_db(project_dir) {
        batch_count = conn
            .query_row("SELECT COUNT(*) FROM batches", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        keep_image_count = conn
            .query_row(
                "SELECT COUNT(*) FROM media_items WHERE status = 'keep'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize;
        model_count = conn
            .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0) as usize;
        completed_geo_count = conn
            .query_row(
                "SELECT COUNT(*) FROM recon_runs WHERE status = 'completed'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize;
        active_geometry_run_id = get_project_setting(&conn, "active_geometry_run_id");
        active_mask_set_id = get_project_setting(&conn, "active_mask_set_id");
        latest_ply = conn
            .query_row(
                "SELECT ply_path FROM model_versions ORDER BY created_at DESC, rowid DESC LIMIT 1",
                [],
                |r| r.get::<_, String>(0),
            )
            .ok()
            .filter(|p| Path::new(p).exists());
    }

    if latest_ply.is_none() {
        latest_ply = find_newest_ply(&models_dir).or_else(|| find_newest_ply(&exports_dir));
    }

    let legacy_ok = has_colmap_result(&colmap_dir);
    let has_geometry = legacy_ok || completed_geo_count > 0;

    let clean_dir = crate::env_detector::strip_windows_verbatim_prefix(project_dir);
    let clean_latest_ply = latest_ply.map(|p| {
        crate::env_detector::strip_windows_verbatim_prefix(Path::new(&p))
            .to_string_lossy()
            .to_string()
    });

    StudioProjectSummary {
        name: meta.name,
        project_dir: clean_dir.to_string_lossy().to_string(),
        project_type: meta.project_type,
        description: meta.description,
        created_at: meta.created_at.clone(),
        updated_at: updated_at_hint.unwrap_or(meta.created_at),
        batch_count,
        keep_image_count,
        has_colmap: has_geometry,
        has_geometry,
        active_geometry_run_id,
        active_mask_set_id,
        model_count,
        latest_ply: clean_latest_ply,
    }
}

pub fn list_studio_projects() -> Vec<StudioProjectSummary> {
    let paths = ensure_app_paths();
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    if let Ok(conn) = open_index_db() {
        if let Ok(mut stmt) =
            conn.prepare("SELECT project_dir, last_opened FROM projects ORDER BY last_opened DESC")
        {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            }) {
                for row in rows.flatten() {
                    let p = crate::env_detector::strip_windows_verbatim_prefix(Path::new(&row.0));
                    let key = p.to_string_lossy().to_lowercase();
                    if p.is_dir() && seen.insert(key) {
                        out.push(inspect_project_summary(&p, Some(row.1)));
                    }
                }
            }
        }
    }

    let projects_root = PathBuf::from(&paths.projects_dir);
    if let Ok(entries) = std::fs::read_dir(&projects_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let key = p.to_string_lossy().to_lowercase();
                if seen.insert(key) {
                    out.push(inspect_project_summary(&p, None));
                }
            }
        }
    }

    out
}

pub(crate) fn catalog_project_dirs() -> Vec<PathBuf> {
    let paths = ensure_app_paths();
    let mut dirs = Vec::new();
    if let Ok(db) = open_index_db() {
        if let Ok(mut stmt) = db.prepare("SELECT project_dir FROM projects ORDER BY last_opened DESC") {
            if let Ok(rows) = stmt.query_map([], |row| row.get::<_, String>(0)) {
                dirs.extend(rows.flatten().map(PathBuf::from));
            }
        }
    }
    for root in [
        PathBuf::from(&paths.projects_dir),
        crate::env_detector::resolve_install_dir().join("projects"),
    ] {
        if let Ok(entries) = std::fs::read_dir(root) {
            dirs.extend(entries.flatten().map(|entry| entry.path()));
        }
    }
    let mut seen = HashSet::new();
    dirs.into_iter().filter_map(|dir| dir.canonicalize().ok())
        .filter(|dir| dir.join("project.db").is_file() && seen.insert(dir.clone())).collect()
}

pub fn get_project_detail(project_dir_str: &str) -> Result<ProjectDetail, String> {
    let project_dir =
        crate::env_detector::strip_windows_verbatim_prefix(Path::new(project_dir_str.trim()));
    if !project_dir.is_dir() {
        return Err(format!("项目目录不存在: {}", project_dir.display()));
    }
    ensure_project_subdirs(&project_dir)?;
    deletion::recover_deletions(&project_dir)?;
    capture::recover_capture_imports(&project_dir)?;
    let _ = ensure_legacy_colmap_registered(&project_dir);
    let conn = open_project_db(&project_dir)?;

    let active_geometry_run_id = get_project_setting(&conn, "active_geometry_run_id");
    let active_mask_set_id = get_project_setting(&conn, "active_mask_set_id");

    let mut batches = Vec::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT b.id, b.name, b.source_type, b.import_mode, b.source_path, b.local_path, b.extracted_dir, b.created_at,
                        (SELECT COUNT(*) FROM media_items m WHERE m.batch_id = b.id) AS total_cnt,
                        (SELECT COUNT(*) FROM media_items m WHERE m.batch_id = b.id AND m.status = 'keep') AS keep_cnt
                 FROM batches b ORDER BY b.created_at DESC, b.rowid DESC",
            )
            .map_err(|e| format!("查询素材批次失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(AssetBatch {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    source_type: r.get(2)?,
                    import_mode: r.get(3)?,
                    source_path: r.get(4)?,
                    local_path: r.get(5)?,
                    extracted_dir: r.get(6)?,
                    created_at: r.get(7)?,
                    item_count: r.get::<_, i64>(8)? as usize,
                    keep_count: r.get::<_, i64>(9)? as usize,
                })
            })
            .map_err(|e| format!("读取素材批次失败: {e}"))?;
        for row in rows.flatten() {
            batches.push(row);
        }
    }

    let mut recon_runs = Vec::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT id, engine, stage, status, image_count, registered_images, point_count, output_dir,
                        config_json, input_hash, artifact_path, quality_json, is_legacy, created_at, updated_at
                 FROM recon_runs ORDER BY is_legacy ASC, created_at DESC, rowid DESC",
            )
            .map_err(|e| format!("查询几何重建记录失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ReconRun {
                    id: r.get(0)?,
                    engine: r.get::<_, Option<String>>(1)?.unwrap_or_else(|| "colmap".to_string()),
                    stage: r.get(2)?,
                    status: r.get(3)?,
                    image_count: r.get::<_, i64>(4)? as usize,
                    registered_images: r.get::<_, i64>(5)? as usize,
                    point_count: r.get::<_, i64>(6)? as usize,
                    output_dir: r.get(7)?,
                    config_json: r.get(8)?,
                    input_hash: r.get(9)?,
                    artifact_path: r.get(10)?,
                    quality_json: r.get(11)?,
                    is_legacy: r.get::<_, i64>(12)? != 0,
                    created_at: r.get(13)?,
                    updated_at: r.get(14)?,
                })
            })
            .map_err(|e| format!("读取几何重建记录失败: {e}"))?;
        for row in rows.flatten() {
            recon_runs.push(row);
        }
    }

    let mut mask_sets = Vec::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT id, name, source_type, geometry_run_id, invert_polarity, mask_dir, manifest_path,
                        manifest_hash, covered_count, total_count, tool_info_json, created_at
                 FROM mask_sets ORDER BY created_at DESC, rowid DESC",
            )
            .map_err(|e| format!("查询 Mask 集合失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(MaskSet {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    source_type: r.get(2)?,
                    geometry_run_id: r.get(3)?,
                    invert_polarity: r.get::<_, i64>(4)? != 0,
                    mask_dir: r.get(5)?,
                    manifest_path: r.get(6)?,
                    manifest_hash: r.get(7)?,
                    covered_count: r.get::<_, i64>(8)? as usize,
                    total_count: r.get::<_, i64>(9)? as usize,
                    tool_info_json: r.get(10)?,
                    created_at: r.get(11)?,
                })
            })
            .map_err(|e| format!("读取 Mask 集合失败: {e}"))?;
        for row in rows.flatten() {
            mask_sets.push(row);
        }
    }

    let mut model_versions = Vec::new();
    {
        let mut stmt = conn
            .prepare(
                "SELECT id, name, engine, run_dir, ply_path, total_steps, final_loss,
                        geometry_run_id, mask_set_id, dataset_summary_json, tool_versions_json, created_at
                 FROM model_versions ORDER BY created_at DESC, rowid DESC",
            )
            .map_err(|e| format!("查询模型版本失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ModelVersion {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    engine: r.get(2)?,
                    run_dir: r.get(3)?,
                    ply_path: r.get(4)?,
                    total_steps: r.get::<_, i64>(5)? as u64,
                    final_loss: r.get(6)?,
                    geometry_run_id: r.get(7)?,
                    mask_set_id: r.get(8)?,
                    dataset_summary_json: r.get(9)?,
                    tool_versions_json: r.get(10)?,
                    created_at: r.get(11)?,
                })
            })
            .map_err(|e| format!("读取模型版本失败: {e}"))?;
        for row in rows.flatten() {
            model_versions.push(row);
        }
    }

    let summary = inspect_project_summary(&project_dir, None);
    let colmap_dir = project_dir
        .join("reconstruction/colmap")
        .to_string_lossy()
        .to_string();
    let exports_dir = project_dir.join("exports").to_string_lossy().to_string();

    Ok(ProjectDetail {
        summary,
        colmap_dir,
        exports_dir,
        active_geometry_run_id,
        active_mask_set_id,
        batches,
        recon_runs,
        mask_sets,
        model_versions,
    })
}

pub fn set_active_geometry_run(project_dir: &Path, run_id: &str) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let status: String = conn
        .query_row(
            "SELECT status FROM recon_runs WHERE id = ?1",
            params![run_id],
            |r| r.get(0),
        )
        .map_err(|_| format!("未找到几何重建运行 {run_id}"))?;
    if status != "completed" {
        return Err(format!("只能将已完成的几何重建设为当前训练输入（当前状态: {status}）"));
    }
    set_project_setting(&conn, "active_geometry_run_id", Some(run_id))
}

pub fn set_active_mask_set(project_dir: &Path, mask_set_id: Option<&str>) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    if let Some(id) = mask_set_id.map(str::trim).filter(|s| !s.is_empty()) {
        let exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM mask_sets WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if exists == 0 {
            return Err(format!("未找到 Mask 集合 {id}"));
        }
        set_project_setting(&conn, "active_mask_set_id", Some(id))
    } else {
        set_project_setting(&conn, "active_mask_set_id", None)
    }
}

pub fn bind_model_geometry_run(
    project_dir: &Path,
    model_id: &str,
    geometry_run_id: &str,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    let exists: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM recon_runs WHERE id = ?1",
            params![geometry_run_id],
            |r| r.get(0),
        )
        .unwrap_or(0);
    if exists == 0 {
        return Err(format!("几何运行 {geometry_run_id} 不存在"));
    }
    let updated = conn
        .execute(
            "UPDATE model_versions SET geometry_run_id = ?1 WHERE id = ?2",
            params![geometry_run_id, model_id],
        )
        .map_err(|e| format!("关联模型几何来源失败: {e}"))?;
    if updated == 0 {
        return Err(format!("模型版本 {model_id} 不存在"));
    }
    Ok(())
}

pub fn import_project_assets(
    req: ImportAssetsRequest,
    mut on_progress: impl FnMut(AssetImportProgress),
) -> Result<AssetBatch, String> {
    let _import_guard = ASSET_IMPORT_LOCK
        .lock()
        .map_err(|e| format!("素材导入锁异常: {e}"))?;
    on_progress(AssetImportProgress {
        phase: AssetImportPhase::Scanning,
        processed_files: 0,
        total_files: None,
        current_file: None,
    });
    if !matches!(req.source_type.as_str(), "video" | "images") {
        return Err("不支持的素材类型".to_string());
    }
    if !matches!(req.import_mode.as_str(), "copy" | "move" | "reference") {
        return Err("不支持的素材导入策略".to_string());
    }
    validate_ascii_path(&req.source_path)?;
    let project_dir = PathBuf::from(req.project_dir.trim());
    if !project_dir.is_dir() {
        return Err("项目目录不存在".to_string());
    }
    ensure_project_subdirs(&project_dir)?;
    let mut conn = open_project_db(&project_dir)?;

    let batch_num: i64 = conn
        .query_row("SELECT COUNT(*) FROM batches", [], |r| r.get(0))
        .unwrap_or(0)
        + 1;
    let batch_id = format!("batch_{:03}", batch_num);
    let batch_name = req
        .batch_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("采集批次 #{:03}", batch_num));
    let created_at = now_iso();

    let src = PathBuf::from(req.source_path.trim());
    let mut item_count = 0usize;
    let mut total_files = 1usize;
    let mut media_records = Vec::new();

    let local_path = if req.source_type == "video" {
        if !src.is_file() {
            return Err(format!("视频文件不存在: {}", src.display()));
        }
        let fname = src
            .file_name()
            .ok_or_else(|| "无效的视频文件名".to_string())?;
        on_progress(AssetImportProgress {
            phase: AssetImportPhase::Importing,
            processed_files: 0,
            total_files: Some(1),
            current_file: Some(fname.to_string_lossy().to_string()),
        });
        let dest = project_dir
            .join("assets/videos")
            .join(format!("{batch_id}_{}", fname.to_string_lossy()));
        match req.import_mode.as_str() {
            "copy" => {
                std::fs::copy(&src, &dest).map_err(|e| format!("复制视频失败: {e}"))?;
                dest.to_string_lossy().to_string()
            }
            "move" => {
                if std::fs::rename(&src, &dest).is_err() {
                    std::fs::copy(&src, &dest).map_err(|e| format!("移动视频失败: {e}"))?;
                    let _ = std::fs::remove_file(&src);
                }
                dest.to_string_lossy().to_string()
            }
            _ => src.to_string_lossy().to_string(),
        }
    } else {
        if !src.is_dir() {
            return Err(format!("图片目录不存在: {}", src.display()));
        }
        let target_dir = if req.import_mode == "reference" {
            src.clone()
        } else {
            let d = project_dir.join("assets/images").join(&batch_id);
            std::fs::create_dir_all(&d).map_err(|e| format!("创建批次目录失败: {e}"))?;
            d
        };

        let mut files = Vec::new();
        {
            let entries = std::fs::read_dir(&src).map_err(|e| format!("读取图片目录失败: {e}"))?;
            for entry in entries {
                let entry = entry.map_err(|e| format!("读取图片文件信息失败: {e}"))?;
                let p = entry.path();
                if p.is_file() {
                    let is_img = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| {
                            matches!(
                                e.to_ascii_lowercase().as_str(),
                                "jpg" | "jpeg" | "png" | "webp" | "tif" | "tiff"
                            )
                        })
                        .unwrap_or(false);
                    if is_img {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        if files.is_empty() {
            return Err("所选目录中未找到支持的图片文件 (jpg/png/webp/tif)".to_string());
        }

        total_files = files.len();
        on_progress(AssetImportProgress {
            phase: AssetImportPhase::Importing,
            processed_files: 0,
            total_files: Some(total_files),
            current_file: files[0]
                .file_name()
                .map(|name| name.to_string_lossy().to_string()),
        });

        for p in files {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let final_p = match req.import_mode.as_str() {
                "copy" => {
                    let dest = target_dir.join(&fname);
                    std::fs::copy(&p, &dest).map_err(|e| format!("复制图片失败: {e}"))?;
                    dest
                }
                "move" => {
                    let dest = target_dir.join(&fname);
                    if std::fs::rename(&p, &dest).is_err() {
                        std::fs::copy(&p, &dest).map_err(|e| format!("移动图片失败: {e}"))?;
                        let _ = std::fs::remove_file(&p);
                    }
                    dest
                }
                _ => p,
            };
            let dims = image::image_dimensions(&final_p).ok();
            media_records.push((final_p, fname.clone(), dims));
            item_count += 1;
            on_progress(AssetImportProgress {
                phase: AssetImportPhase::Importing,
                processed_files: item_count,
                total_files: Some(total_files),
                current_file: Some(fname),
            });
        }

        target_dir.to_string_lossy().to_string()
    };

    on_progress(AssetImportProgress {
        phase: AssetImportPhase::Saving,
        processed_files: total_files,
        total_files: Some(total_files),
        current_file: None,
    });
    // Keep filesystem work outside the write transaction, then register the batch
    // atomically instead of forcing one disk commit for every individual image.
    let tx = conn
        .transaction()
        .map_err(|e| format!("开启素材导入事务失败: {e}"))?;
    {
        let mut insert = tx.prepare_cached(
                "INSERT INTO media_items (batch_id, file_path, file_name, status, width, height, created_at)
                 VALUES (?1, ?2, ?3, 'keep', ?4, ?5, ?6)"
        ).map_err(|e| format!("准备素材记录写入失败: {e}"))?;
        for (final_p, fname, dims) in media_records {
            insert
                .execute(params![
                    batch_id,
                    final_p.to_string_lossy().to_string(),
                    fname,
                    dims.map(|d| d.0 as i64),
                    dims.map(|d| d.1 as i64),
                    created_at
                ])
                .map_err(|e| format!("写入素材记录失败: {e}"))?;
        }
    }

    tx.execute(
        "INSERT INTO batches (id, name, source_type, import_mode, source_path, local_path, extracted_dir, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7)",
        params![
            batch_id,
            batch_name,
            req.source_type,
            req.import_mode,
            req.source_path,
            local_path,
            created_at
        ],
    )
    .map_err(|e| format!("保存素材批次失败: {e}"))?;
    tx.commit()
        .map_err(|e| format!("提交素材导入记录失败: {e}"))?;
    on_progress(AssetImportProgress {
        phase: AssetImportPhase::Completed,
        processed_files: total_files,
        total_files: Some(total_files),
        current_file: None,
    });

    Ok(AssetBatch {
        id: batch_id,
        name: batch_name,
        source_type: req.source_type,
        import_mode: req.import_mode,
        source_path: req.source_path,
        local_path,
        extracted_dir: None,
        item_count,
        keep_count: item_count,
        created_at,
    })
}

pub fn register_extracted_frames(
    project_dir: &Path,
    batch_id: &str,
    extracted_dir: &Path,
    effective_fps: Option<f64>,
) -> Result<usize, String> {
    let conn = open_project_db(project_dir)?;
    conn.execute("DELETE FROM media_items WHERE batch_id = ?1", params![batch_id])
        .map_err(|e| format!("清理旧抽帧记录失败: {e}"))?;
    conn.execute(
        "UPDATE batches SET extracted_dir = ?1 WHERE id = ?2",
        params![extracted_dir.to_string_lossy().to_string(), batch_id],
    )
    .map_err(|e| format!("更新批次抽帧目录失败: {e}"))?;

    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(extracted_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                let is_img = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png" | "webp"))
                    .unwrap_or(false);
                if is_img {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    let ts = now_iso();
    let mut count = 0usize;
    let fps = effective_fps.filter(|v| *v > 0.0);
    for (idx, p) in files.iter().enumerate() {
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("frame.jpg")
            .to_string();
        let frame_index = (idx + 1) as i64;
        let timestamp_secs = fps.map(|f| (idx as f64) / f);
        let dims = image::image_dimensions(p).ok();
        conn.execute(
            "INSERT INTO media_items (batch_id, file_path, file_name, status, frame_index, timestamp_secs, width, height, created_at)
             VALUES (?1, ?2, ?3, 'keep', ?4, ?5, ?6, ?7, ?8)",
            params![
                batch_id,
                p.to_string_lossy().to_string(),
                fname,
                frame_index,
                timestamp_secs,
                dims.map(|d| d.0 as i64),
                dims.map(|d| d.1 as i64),
                ts
            ],
        )
        .map_err(|e| format!("写入抽帧图片失败: {e}"))?;
        count += 1;
    }
    Ok(count)
}

pub fn list_batch_media(project_dir_str: &str, batch_id: &str) -> Result<Vec<MediaItem>, String> {
    let conn = open_project_db(Path::new(project_dir_str))?;
    let mut stmt = conn
        .prepare(
            "SELECT id, batch_id, file_path, file_name, status, frame_index, timestamp_secs,
                    width, height, sharpness_score, dhash, quality_note, created_at
             FROM media_items WHERE batch_id = ?1
             ORDER BY COALESCE(frame_index, 999999999) ASC, file_name ASC",
        )
        .map_err(|e| format!("查询素材图片失败: {e}"))?;
    let rows = stmt
        .query_map(params![batch_id], |r| {
            Ok(MediaItem {
                id: r.get(0)?,
                batch_id: r.get(1)?,
                file_path: r.get(2)?,
                file_name: r.get(3)?,
                status: r.get(4)?,
                frame_index: r.get(5)?,
                timestamp_secs: r.get(6)?,
                width: r.get::<_, Option<i64>>(7)?.map(|v| v as u32),
                height: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
                sharpness_score: r.get(9)?,
                dhash: r.get(10)?,
                quality_note: r.get(11)?,
                created_at: r.get(12)?,
            })
        })
        .map_err(|e| format!("读取素材图片失败: {e}"))?;
    Ok(rows.flatten().collect())
}

pub fn list_all_keep_media(project_dir: &Path) -> Result<Vec<MediaItem>, String> {
    let conn = open_project_db(project_dir)?;
    let mut stmt = conn
        .prepare(
            "SELECT id, batch_id, file_path, file_name, status, frame_index, timestamp_secs,
                    width, height, sharpness_score, dhash, quality_note, created_at
             FROM media_items WHERE status = 'keep'
             ORDER BY batch_id ASC, COALESCE(frame_index, 999999999) ASC, file_name ASC",
        )
        .map_err(|e| format!("查询保留图片失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok(MediaItem {
                id: r.get(0)?,
                batch_id: r.get(1)?,
                file_path: r.get(2)?,
                file_name: r.get(3)?,
                status: r.get(4)?,
                frame_index: r.get(5)?,
                timestamp_secs: r.get(6)?,
                width: r.get::<_, Option<i64>>(7)?.map(|v| v as u32),
                height: r.get::<_, Option<i64>>(8)?.map(|v| v as u32),
                sharpness_score: r.get(9)?,
                dhash: r.get(10)?,
                quality_note: r.get(11)?,
                created_at: r.get(12)?,
            })
        })
        .map_err(|e| format!("读取保留图片失败: {e}"))?;
    Ok(rows.flatten().collect())
}

pub fn update_media_status(project_dir_str: &str, media_id: i64, status: &str) -> Result<(), String> {
    let conn = open_project_db(Path::new(project_dir_str))?;
    conn.execute(
        "UPDATE media_items SET status = ?1 WHERE id = ?2",
        params![status, media_id],
    )
    .map_err(|e| format!("更新图片状态失败: {e}"))?;
    Ok(())
}

pub fn batch_update_media_status(
    project_dir_str: &str,
    media_ids: &[i64],
    status: &str,
) -> Result<(), String> {
    let mut conn = open_project_db(Path::new(project_dir_str))?;
    let tx = conn
        .transaction()
        .map_err(|e| format!("开启事务失败: {e}"))?;
    {
        let mut stmt = tx
            .prepare("UPDATE media_items SET status = ?1 WHERE id = ?2")
            .map_err(|e| format!("准备批量更新失败: {e}"))?;
        for id in media_ids {
            stmt.execute(params![status, id])
                .map_err(|e| format!("批量更新图片状态失败: {e}"))?;
        }
    }
    tx.commit().map_err(|e| format!("提交批量更新失败: {e}"))?;
    Ok(())
}

fn compute_sharpness_and_dhash(path: &Path) -> Option<(u32, u32, f64, u64)> {
    let img = image::open(path).ok()?;
    let w = img.width();
    let h = img.height();
    let gray = img.to_luma8();

    // Downscale to max 256px on long edge for consistent Laplacian variance across resolutions
    let scale_w = if w > 256 { 256 } else { w.max(8) };
    let scale_h = ((h as f64 * scale_w as f64) / (w.max(1) as f64)).round().max(8.0) as u32;
    let resized = image::imageops::resize(&gray, scale_w, scale_h, image::imageops::FilterType::Triangle);

    let rw = resized.width() as usize;
    let rh = resized.height() as usize;
    let raw = resized.as_raw();
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n = 0usize;
    for y in 1..rh.saturating_sub(1) {
        for x in 1..rw.saturating_sub(1) {
            let c = raw[y * rw + x] as f64;
            let lap = raw[(y - 1) * rw + x] as f64
                + raw[(y + 1) * rw + x] as f64
                + raw[y * rw + (x - 1)] as f64
                + raw[y * rw + (x + 1)] as f64
                - 4.0 * c;
            sum += lap;
            sum_sq += lap * lap;
            n += 1;
        }
    }
    let var = if n > 0 {
        let mean = sum / (n as f64);
        (sum_sq / (n as f64)) - mean * mean
    } else {
        0.0
    };

    // 9x8 dHash for near-duplicate detection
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

/// Analyze media quality (sharpness + near-duplicates) without auto-deleting low-texture frames.
/// Only updates diagnostic metadata (`sharpness_score`, `dhash`, `quality_note`) and optionally marks
/// `blur`/`duplicate` only when `apply_status_tags == true`.
pub fn analyze_batch_media_quality(
    project_dir: &Path,
    batch_id: &str,
    apply_status_tags: bool,
) -> Result<MediaQualitySummary, String> {
    let items = list_batch_media(&project_dir.to_string_lossy(), batch_id)?;
    let mut scores = Vec::new();
    let mut computed = Vec::with_capacity(items.len());

    for item in &items {
        let p = Path::new(&item.file_path);
        if let Some((w, h, sharp, dh)) = compute_sharpness_and_dhash(p) {
            scores.push(sharp);
            computed.push((item.id, Some((w, h, sharp, dh))));
        } else {
            computed.push((item.id, None));
        }
    }

    let mut sorted_scores = scores.clone();
    sorted_scores.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if sorted_scores.is_empty() {
        100.0
    } else {
        sorted_scores[sorted_scores.len() / 2]
    };
    let blur_threshold = (median * 0.35).max(12.0);

    let mut conn = open_project_db(project_dir)?;
    let tx = conn.transaction().map_err(|e| format!("开启质检事务失败: {e}"))?;
    let mut prev_keep_dhash: Option<u64> = None;
    let mut blur_count = 0usize;
    let mut duplicate_count = 0usize;
    let mut low_texture_count = 0usize;

    for (idx, (id, info_opt)) in computed.iter().enumerate() {
        if let Some((w, h, sharp, dh)) = info_opt {
            let is_blur = *sharp < blur_threshold;
            let is_dup = prev_keep_dhash
                .map(|prev| (prev ^ *dh).count_ones() <= 4)
                .unwrap_or(false);
            let is_low_tex = *sharp < 30.0 && !is_blur;

            let note = if is_dup {
                duplicate_count += 1;
                Some("近似重复帧 (建议抽稀)".to_string())
            } else if is_blur {
                blur_count += 1;
                Some("清晰度偏低/可能模糊或弱纹理，请人工复核".to_string())
            } else if is_low_tex {
                low_texture_count += 1;
                Some("弱纹理区域风险提示".to_string())
            } else {
                None
            };

            if !is_dup {
                prev_keep_dhash = Some(*dh);
            }

            let dhash_hex = format!("{:016x}", dh);
            tx.execute(
                "UPDATE media_items SET width = ?1, height = ?2, sharpness_score = ?3, dhash = ?4, quality_note = ?5 WHERE id = ?6",
                params![*w as i64, *h as i64, sharp, dhash_hex, note, id],
            )
            .map_err(|e| format!("更新图片质检指标失败: {e}"))?;

            if apply_status_tags && items[idx].status == "keep" {
                if is_dup {
                    let _ = tx.execute(
                        "UPDATE media_items SET status = 'duplicate' WHERE id = ?1",
                        params![id],
                    );
                } else if is_blur {
                    let _ = tx.execute(
                        "UPDATE media_items SET status = 'blur' WHERE id = ?1",
                        params![id],
                    );
                }
            }
        }
    }

    tx.commit().map_err(|e| format!("提交质检更新失败: {e}"))?;
    Ok(MediaQualitySummary {
        batch_id: batch_id.to_string(),
        analyzed_count: items.len(),
        blur_count,
        duplicate_count,
        low_texture_warning_count: low_texture_count,
        sharpness_threshold: blur_threshold,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeyframeCandidate {
    pub media_id: i64,
    pub batch_id: String,
    pub file_name: String,
    pub file_path: String,
    pub frame_index: Option<i64>,
    pub timestamp_secs: Option<f64>,
    pub sharpness_score: Option<f64>,
    pub low_texture_warning: bool,
    pub reason: String,
}

/// Select VGGT keyframe candidates using uniform temporal sampling per batch + sharpness/near-duplicate
/// filtering, without mutating original `media_items` keep status.
pub fn preview_vggt_keyframes(
    project_dir: &Path,
    max_frames: usize,
    selected_media_ids: Option<&[i64]>,
) -> Result<Vec<KeyframeCandidate>, String> {
    let mut keep_items = list_all_keep_media(project_dir)?;
    if let Some(ids) = selected_media_ids {
        let id_set: HashSet<i64> = ids.iter().copied().collect();
        keep_items.retain(|m| id_set.contains(&m.id));
    }
    if keep_items.is_empty() {
        return Err("没有状态为「保留」的图片可用于重建".to_string());
    }

    let budget = max_frames.max(2);
    if keep_items.len() <= budget {
        return Ok(keep_items
            .into_iter()
            .map(|m| {
                let low_tex = m.sharpness_score.map(|s| s < 30.0).unwrap_or(false);
                KeyframeCandidate {
                    media_id: m.id,
                    batch_id: m.batch_id,
                    file_name: m.file_name,
                    file_path: m.file_path,
                    frame_index: m.frame_index,
                    timestamp_secs: m.timestamp_secs,
                    sharpness_score: m.sharpness_score,
                    low_texture_warning: low_tex,
                    reason: if low_tex {
                        "全量保留（提示：局部弱纹理）".to_string()
                    } else {
                        "全量保留".to_string()
                    },
                }
            })
            .collect());
    }

    // Group by batch_id in order, allocate budget proportionally, sample uniform windows and pick sharpest non-duplicate inside each window
    let mut by_batch: Vec<(String, Vec<MediaItem>)> = Vec::new();
    for m in keep_items {
        if let Some((_, list)) = by_batch.iter_mut().find(|(b, _)| *b == m.batch_id) {
            list.push(m);
        } else {
            by_batch.push((m.batch_id.clone(), vec![m]));
        }
    }

    let total_len: usize = by_batch.iter().map(|(_, l)| l.len()).sum();
    let mut out = Vec::with_capacity(budget);
    for (_batch_id, list) in by_batch {
        let quota = ((list.len() as f64 / total_len as f64) * budget as f64)
            .round()
            .max(1.0) as usize;
        let quota = quota.min(list.len());
        let mut last_dhash: Option<u64> = None;

        for slot in 0..quota {
            let start = (slot * list.len()) / quota;
            let end = (((slot + 1) * list.len()) / quota).max(start + 1).min(list.len());
            let mut best_idx = start;
            let mut best_score = f64::NEG_INFINITY;

            for i in start..end {
                let item = &list[i];
                let sharp = item.sharpness_score.unwrap_or(50.0);
                let dh_opt = item
                    .dhash
                    .as_deref()
                    .and_then(|s| u64::from_str_radix(s, 16).ok());
                let dup_penalty = match (last_dhash, dh_opt) {
                    (Some(p), Some(cur)) if (p ^ cur).count_ones() <= 4 => 0.2,
                    _ => 1.0,
                };
                let adj = sharp * dup_penalty;
                if adj > best_score {
                    best_score = adj;
                    best_idx = i;
                }
            }

            let chosen = &list[best_idx];
            if let Some(cur) = chosen
                .dhash
                .as_deref()
                .and_then(|s| u64::from_str_radix(s, 16).ok())
            {
                last_dhash = Some(cur);
            }
            let low_tex = chosen.sharpness_score.map(|s| s < 30.0).unwrap_or(false);
            out.push(KeyframeCandidate {
                media_id: chosen.id,
                batch_id: chosen.batch_id.clone(),
                file_name: chosen.file_name.clone(),
                file_path: chosen.file_path.clone(),
                frame_index: chosen.frame_index,
                timestamp_secs: chosen.timestamp_secs,
                sharpness_score: chosen.sharpness_score,
                low_texture_warning: low_tex,
                reason: if low_tex {
                    "时序均匀采样窗口优选（低纹理风险保留）".to_string()
                } else {
                    "时序均匀采样 + 清晰度优选".to_string()
                },
            });
        }
    }

    if out.len() > budget {
        out.truncate(budget);
    }
    Ok(out)
}

/// Materialize selected/keep images into `target_images_dir` with deterministic unique filenames & stems,
/// returning a complete `InputManifest` recording every source mapping.
pub fn materialize_keep_images_to_dir(
    project_dir: &Path,
    run_id: &str,
    target_images_dir: &Path,
    selected_media_ids: Option<&[i64]>,
) -> Result<InputManifest, String> {
    if target_images_dir.exists() {
        let _ = std::fs::remove_dir_all(target_images_dir);
    }
    std::fs::create_dir_all(target_images_dir)
        .map_err(|e| format!("创建目标图像目录失败: {e}"))?;

    let mut items = list_all_keep_media(project_dir)?;
    if let Some(ids) = selected_media_ids {
        let id_set: HashSet<i64> = ids.iter().copied().collect();
        items.retain(|m| id_set.contains(&m.id));
    }

    // Filter to existing files on disk
    items.retain(|m| Path::new(&m.file_path).is_file());
    if items.is_empty() {
        return Err("没有状态为「保留」且存在的图片可用于几何重建，请先导入素材或视频抽帧".to_string());
    }

    let name_tuples: Vec<(i64, String, String)> = items
        .iter()
        .map(|m| (m.id, m.batch_id.clone(), m.file_name.clone()))
        .collect();
    let assigned = assign_unique_dataset_filenames(&name_tuples);

    let mut manifest_images = Vec::with_capacity(items.len());
    for (item, (dataset_file_name, dataset_stem)) in items.into_iter().zip(assigned.into_iter()) {
        let src = PathBuf::from(&item.file_path);
        let dest = target_images_dir.join(&dataset_file_name);
        if std::fs::hard_link(&src, &dest).is_err() {
            std::fs::copy(&src, &dest).map_err(|e| format!("物化输入图片失败: {e}"))?;
        }
        let (width, height) = image::image_dimensions(&dest)
            .map_err(|e| format!("读取图片尺寸失败 ({}): {e}", dest.display()))?;
        let file_sha = sha256_file(&dest)?;

        manifest_images.push(InputManifestImage {
            media_id: item.id,
            batch_id: item.batch_id,
            original_file_name: item.file_name,
            dataset_file_name,
            dataset_stem,
            source_path: item.file_path,
            frame_index: item.frame_index,
            timestamp_secs: item.timestamp_secs,
            width,
            height,
            sha256: file_sha,
            sharpness_score: item.sharpness_score,
            dhash: item.dhash,
        });
    }

    let mut hash_input = String::new();
    for img in &manifest_images {
        hash_input.push_str(&format!("{}:{}:{}\n", img.media_id, img.dataset_file_name, img.sha256));
    }
    let manifest_sha256 = sha256_bytes(hash_input.as_bytes());

    Ok(InputManifest {
        schema_version: 1,
        run_id: run_id.to_string(),
        created_at: now_iso(),
        image_count: manifest_images.len(),
        manifest_sha256,
        images: manifest_images,
    })
}

pub fn allocate_next_geometry_run(
    project_dir: &Path,
    engine: &str,
    config_json: Option<&str>,
    input_hash: Option<&str>,
) -> Result<(String, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let mut num: i64 = conn
        .query_row("SELECT COUNT(*) FROM recon_runs", [], |r| r.get(0))
        .unwrap_or(0)
        + 1;
    loop {
        let run_id = format!("geo_{:03}_{}", num, engine);
        let exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM recon_runs WHERE id = ?1",
                params![&run_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let run_dir = project_dir.join("reconstruction/runs").join(&run_id);
        if exists == 0 && !run_dir.exists() {
            std::fs::create_dir_all(run_dir.join("dataset/images"))
                .map_err(|e| format!("创建重建运行目录失败: {e}"))?;
            std::fs::create_dir_all(run_dir.join("dataset/sparse"))
                .map_err(|e| format!("创建重建稀疏目录失败: {e}"))?;
            std::fs::create_dir_all(run_dir.join("raw"))
                .map_err(|e| format!("创建重建原始产物目录失败: {e}"))?;
            std::fs::create_dir_all(run_dir.join("logs"))
                .map_err(|e| format!("创建重建日志目录失败: {e}"))?;

            let ts = now_iso();
            conn.execute(
                "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, config_json, input_hash, is_legacy, created_at, updated_at)
                 VALUES (?1, ?2, ?2, 'running', 0, 0, 0, ?3, ?4, ?5, 0, ?6, ?6)",
                params![
                    run_id,
                    engine,
                    run_dir.to_string_lossy().to_string(),
                    config_json,
                    input_hash,
                    ts
                ],
            )
            .map_err(|e| format!("插入几何重建运行记录失败: {e}"))?;

            return Ok((run_id, run_dir));
        }
        num += 1;
    }
}

pub fn update_geometry_run_status(
    project_dir: &Path,
    run_id: &str,
    status: &str,
    image_count: usize,
    registered_images: usize,
    point_count: usize,
    input_hash: Option<&str>,
    artifact_path: Option<&Path>,
    quality_json: Option<&str>,
) {
    if let Ok(conn) = open_project_db(project_dir) {
        let art_str = artifact_path.map(|p| p.to_string_lossy().to_string());
        let _ = conn.execute(
            "UPDATE recon_runs
             SET status = ?1, image_count = ?2, registered_images = ?3, point_count = ?4,
                 input_hash = COALESCE(?5, input_hash),
                 artifact_path = COALESCE(?6, artifact_path),
                 quality_json = COALESCE(?7, quality_json),
                 updated_at = ?8
             WHERE id = ?9",
            params![
                status,
                image_count as i64,
                registered_images as i64,
                point_count as i64,
                input_hash,
                art_str,
                quality_json,
                now_iso(),
                run_id
            ],
        );
        if status == "completed" {
            let _ = set_project_setting(&conn, "active_geometry_run_id", Some(run_id));
        }
    }
}

pub fn get_recon_run(project_dir: &Path, run_id: &str) -> Result<ReconRun, String> {
    let conn = open_project_db(project_dir)?;
    conn.query_row(
        "SELECT id, engine, stage, status, image_count, registered_images, point_count, output_dir,
                config_json, input_hash, artifact_path, quality_json, is_legacy, created_at, updated_at
         FROM recon_runs WHERE id = ?1",
        params![run_id],
        |r| {
            Ok(ReconRun {
                id: r.get(0)?,
                engine: r.get::<_, Option<String>>(1)?.unwrap_or_else(|| "colmap".to_string()),
                stage: r.get(2)?,
                status: r.get(3)?,
                image_count: r.get::<_, i64>(4)? as usize,
                registered_images: r.get::<_, i64>(5)? as usize,
                point_count: r.get::<_, i64>(6)? as usize,
                output_dir: r.get(7)?,
                config_json: r.get(8)?,
                input_hash: r.get(9)?,
                artifact_path: r.get(10)?,
                quality_json: r.get(11)?,
                is_legacy: r.get::<_, i64>(12)? != 0,
                created_at: r.get(13)?,
                updated_at: r.get(14)?,
            })
        },
    )
    .map_err(|_| format!("未找到几何重建运行 {run_id}"))
}

pub fn allocate_next_training_version(project_dir: &Path) -> Result<(String, String, PathBuf, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let cnt_models: i64 = conn
        .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
        .unwrap_or(0);
    let cnt_ls: i64 = conn
        .query_row("SELECT COUNT(*) FROM ls_versions", [], |r| r.get(0))
        .unwrap_or(0);
    let mut num: i64 = cnt_models + cnt_ls + 1;
    loop {
        let version_id = format!("version_{:03}", num);
        let run_id = format!("run_{:03}", num);
        let version_name = format!("V{}", num);
        let exists_model: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM model_versions WHERE id = ?1",
                params![&version_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let exists_ls_ver: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM ls_versions WHERE version_id = ?1",
                params![&version_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let exists_ls_run: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM ls_parent_runs WHERE run_id = ?1",
                params![&run_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let model_dir = project_dir.join("models").join(&version_id);
        let run_dir = project_dir.join("training").join(&run_id);
        if exists_model == 0
            && exists_ls_ver == 0
            && exists_ls_run == 0
            && !model_dir.exists()
            && !run_dir.exists()
        {
            std::fs::create_dir_all(&run_dir).map_err(|e| format!("创建训练目录失败: {e}"))?;
            std::fs::create_dir_all(&model_dir).map_err(|e| format!("创建模型版本目录失败: {e}"))?;
            return Ok((version_id, version_name, run_dir, model_dir));
        }
        num += 1;
    }
}

pub fn allocate_next_processed_version(
    project_dir: &Path,
    version_name_override: Option<&str>,
) -> Result<(String, String, PathBuf, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let cnt_models: i64 = conn
        .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
        .unwrap_or(0);
    let cnt_ls: i64 = conn
        .query_row("SELECT COUNT(*) FROM ls_versions", [], |r| r.get(0))
        .unwrap_or(0);
    let mut num: i64 = cnt_models + cnt_ls + 1;
    loop {
        let candidate_id = format!("version_{:03}", num);
        let exists_model: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM model_versions WHERE id = ?1",
                params![&candidate_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let exists_ls: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM ls_versions WHERE version_id = ?1",
                params![&candidate_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let model_dir = project_dir.join("models").join(&candidate_id);
        if exists_model == 0 && exists_ls == 0 && !model_dir.exists() {
            std::fs::create_dir_all(&model_dir)
                .map_err(|e| format!("创建模型版本目录失败: {e}"))?;
            let version_name = version_name_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("V{} (处理版)", num));
            let ply_path = model_dir.join("point_cloud.ply");
            return Ok((candidate_id, version_name, model_dir, ply_path));
        }
        num += 1;
    }
}

pub fn register_model_version(
    project_dir: &Path,
    version_id: &str,
    version_name: &str,
    engine: &str,
    run_dir: &Path,
    ply_path: &Path,
    total_steps: u64,
    final_loss: Option<f64>,
    geometry_run_id: Option<&str>,
    mask_set_id: Option<&str>,
    dataset_summary_json: Option<&str>,
    tool_versions_json: Option<&str>,
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    conn.execute(
        "INSERT INTO model_versions (id, name, engine, run_dir, ply_path, total_steps, final_loss, geometry_run_id, mask_set_id, dataset_summary_json, tool_versions_json, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
         ON CONFLICT(id) DO UPDATE SET
           name = excluded.name,
           engine = excluded.engine,
           run_dir = excluded.run_dir,
           ply_path = excluded.ply_path,
           total_steps = excluded.total_steps,
           final_loss = excluded.final_loss,
           geometry_run_id = COALESCE(excluded.geometry_run_id, model_versions.geometry_run_id),
           mask_set_id = COALESCE(excluded.mask_set_id, model_versions.mask_set_id),
           dataset_summary_json = COALESCE(excluded.dataset_summary_json, model_versions.dataset_summary_json),
           tool_versions_json = COALESCE(excluded.tool_versions_json, model_versions.tool_versions_json)",
        params![
            version_id,
            version_name,
            engine,
            run_dir.to_string_lossy().to_string(),
            ply_path.to_string_lossy().to_string(),
            total_steps as i64,
            final_loss,
            geometry_run_id,
            mask_set_id,
            dataset_summary_json,
            tool_versions_json,
            now_iso()
        ],
    )
    .map_err(|e| format!("注册模型版本失败: {e}"))?;
    Ok(())
}

pub fn register_mask_set_record(project_dir: &Path, mask_set: &MaskSet) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    conn.execute(
        "INSERT INTO mask_sets (id, name, source_type, geometry_run_id, invert_polarity, mask_dir, manifest_path, manifest_hash, covered_count, total_count, tool_info_json, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            mask_set.id,
            mask_set.name,
            mask_set.source_type,
            mask_set.geometry_run_id,
            if mask_set.invert_polarity { 1i64 } else { 0i64 },
            mask_set.mask_dir,
            mask_set.manifest_path,
            mask_set.manifest_hash,
            mask_set.covered_count as i64,
            mask_set.total_count as i64,
            mask_set.tool_info_json,
            mask_set.created_at
        ],
    )
    .map_err(|e| format!("注册 Mask 集合失败: {e}"))?;
    set_project_setting(&conn, "active_mask_set_id", Some(&mask_set.id))?;
    Ok(())
}

pub fn get_mask_set(project_dir: &Path, mask_set_id: &str) -> Result<MaskSet, String> {
    let conn = open_project_db(project_dir)?;
    conn.query_row(
        "SELECT id, name, source_type, geometry_run_id, invert_polarity, mask_dir, manifest_path,
                manifest_hash, covered_count, total_count, tool_info_json, created_at
         FROM mask_sets WHERE id = ?1",
        params![mask_set_id],
        |r| {
            Ok(MaskSet {
                id: r.get(0)?,
                name: r.get(1)?,
                source_type: r.get(2)?,
                geometry_run_id: r.get(3)?,
                invert_polarity: r.get::<_, i64>(4)? != 0,
                mask_dir: r.get(5)?,
                manifest_path: r.get(6)?,
                manifest_hash: r.get(7)?,
                covered_count: r.get::<_, i64>(8)? as usize,
                total_count: r.get::<_, i64>(9)? as usize,
                tool_info_json: r.get(10)?,
                created_at: r.get(11)?,
            })
        },
    )
    .map_err(|_| format!("未找到 Mask 集合 {mask_set_id}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset_import_test_dir(label: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "3dgs_import_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    fn write_import_test_images(source: &Path) {
        std::fs::create_dir_all(source).unwrap();
        for name in ["a.png", "b.png"] {
            image::RgbImage::from_pixel(3, 2, image::Rgb([20, 80, 120]))
                .save(source.join(name))
                .unwrap();
        }
        std::fs::write(source.join("ignored.txt"), b"not an image").unwrap();
    }

    #[test]
    fn asset_import_images_report_progress_and_preserve_modes() {
        let base = asset_import_test_dir("images");
        for mode in ["copy", "reference", "move"] {
            let project = base.join(format!("project_{mode}"));
            let source = base.join(format!("source_{mode}"));
            std::fs::create_dir_all(&project).unwrap();
            write_import_test_images(&source);
            let mut events = Vec::new();
            let batch = import_project_assets(
                ImportAssetsRequest {
                    project_dir: project.to_string_lossy().into_owned(),
                    source_type: "images".to_string(),
                    import_mode: mode.to_string(),
                    source_path: source.to_string_lossy().into_owned(),
                    batch_name: Some("Test images".to_string()),
                },
                |progress| {
                    if progress.phase == AssetImportPhase::Completed {
                        let conn = open_project_db(&project).unwrap();
                        let count: i64 = conn
                            .query_row("SELECT COUNT(*) FROM media_items", [], |r| r.get(0))
                            .unwrap();
                        assert_eq!(count, 2, "Completion must follow the database commit");
                    }
                    events.push(progress);
                },
            )
            .unwrap();
            assert_eq!(batch.item_count, 2);
            let items = list_batch_media(&project.to_string_lossy(), &batch.id).unwrap();
            assert_eq!(items.len(), 2);
            for item in items {
                assert_eq!((item.width, item.height), (Some(3), Some(2)));
                assert!(Path::new(&item.file_path).is_file());
                assert_eq!(source.join(&item.file_name).exists(), mode != "move");
                assert_eq!(
                    Path::new(&item.file_path).starts_with(&source),
                    mode == "reference"
                );
            }
            assert_eq!(events.first().unwrap().phase, AssetImportPhase::Scanning);
            assert_eq!(events.last().unwrap().phase, AssetImportPhase::Completed);
            let processed: Vec<_> = events
                .iter()
                .filter(|p| p.phase == AssetImportPhase::Importing)
                .map(|p| p.processed_files)
                .collect();
            assert_eq!(processed, vec![0, 1, 2]);
            assert_eq!(events.last().unwrap().total_files, Some(2));
            let json = serde_json::to_value(events.last().unwrap()).unwrap();
            assert_eq!(json["phase"], "completed");
            assert_eq!(json["processedFiles"], 2);
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn asset_import_video_reports_file_progress_without_image_records() {
        let base = asset_import_test_dir("video");
        let project = base.join("project");
        std::fs::create_dir_all(&project).unwrap();
        let source = base.join("sample.mp4");
        std::fs::write(&source, b"video fixture").unwrap();
        let mut events = Vec::new();
        let batch = import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "video".to_string(),
                import_mode: "copy".to_string(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |progress| events.push(progress),
        )
        .unwrap();
        assert_eq!(std::fs::read(batch.local_path).unwrap(), b"video fixture");
        assert!(source.is_file());
        assert_eq!(batch.item_count, 0);
        assert!(list_batch_media(&project.to_string_lossy(), &batch.id)
            .unwrap()
            .is_empty());
        assert!(events.iter().any(|p| p.phase == AssetImportPhase::Importing
            && p.current_file.as_deref() == Some("sample.mp4")
            && p.total_files == Some(1)));
        assert_eq!(events.last().unwrap().processed_files, 1);
        assert_eq!(events.last().unwrap().phase, AssetImportPhase::Completed);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn asset_import_failed_registration_rolls_back_all_records() {
        let base = asset_import_test_dir("rollback");
        let project = base.join("project");
        let source = base.join("source");
        std::fs::create_dir_all(&project).unwrap();
        write_import_test_images(&source);
        {
            let conn = open_project_db(&project).unwrap();
            conn.execute_batch(
                "CREATE TRIGGER reject_second_image BEFORE INSERT ON media_items
                    WHEN NEW.file_name = 'b.png' BEGIN SELECT RAISE(FAIL, 'test failure'); END;",
            )
            .unwrap();
        }
        let mut events = Vec::new();
        let result = import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "images".to_string(),
                import_mode: "reference".to_string(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |progress| events.push(progress),
        );
        assert!(result.is_err());
        assert!(!events
            .iter()
            .any(|p| p.phase == AssetImportPhase::Completed));
        let conn = open_project_db(&project).unwrap();
        for table in ["batches", "media_items"] {
            let count: i64 = conn
                .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
                .unwrap();
            assert_eq!(count, 0);
        }
        drop(conn);
        assert!(source.join("a.png").is_file());
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn sample_initial_view() -> ModelInitialView {
        ModelInitialView {
            position: [1.0, -1.5, 2.0],
            target: [1.0, -1.5, 3.0],
            up: [0.0, -1.0, 0.0],
            fov: 55.0,
            zoom: 1.2,
            coord_mode: "y-down".to_string(),
            flip_x180: true,
        }
    }

    #[test]
    fn model_initial_view_persists_per_model_and_survives_project_move() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_initial_view_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let project = base.join("original");
        let relative = Path::new("models").join("room.ply");
        std::fs::create_dir_all(project.join("models")).unwrap();
        let model = project.join(&relative);
        let other = project.join("models").join("other.ply");
        std::fs::write(&model, b"ply").unwrap();
        std::fs::write(&other, b"ply").unwrap();
        assert_eq!(load_model_initial_view(&project, &model).unwrap(), None);
        let view = sample_initial_view();
        save_model_initial_view(&project, &model, Some(view.clone())).unwrap();
        assert_eq!(
            load_model_initial_view(&project, &model).unwrap(),
            Some(view.clone())
        );
        assert_eq!(load_model_initial_view(&project, &other).unwrap(), None);

        let moved = base.join("moved");
        std::fs::rename(&project, &moved).unwrap();
        let moved_model = moved.join(&relative);
        assert_eq!(
            load_model_initial_view(&moved, &moved_model).unwrap(),
            Some(view)
        );
        let mut replacement = sample_initial_view();
        replacement.position = [4.0, -2.0, 1.0];
        save_model_initial_view(&moved, &moved_model, Some(replacement.clone())).unwrap();
        assert_eq!(
            load_model_initial_view(&moved, &moved_model).unwrap(),
            Some(replacement)
        );
        save_model_initial_view(&moved, &moved_model, None).unwrap();
        assert_eq!(load_model_initial_view(&moved, &moved_model).unwrap(), None);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn model_initial_view_rejects_invalid_camera_parameters() {
        let valid = sample_initial_view();
        assert!(valid.validate().is_ok());
        let mut view = valid.clone();
        view.position = view.target;
        assert!(view.validate().is_err());
        view = valid.clone();
        view.up = [0.0; 3];
        assert!(view.validate().is_err());
        view = valid.clone();
        view.position[0] = f64::NAN;
        assert!(view.validate().is_err());
        view = valid.clone();
        view.fov = 180.0;
        assert!(view.validate().is_err());
        view = valid.clone();
        view.zoom = 0.0;
        assert!(view.validate().is_err());
        view = valid;
        view.coord_mode = "unknown".to_string();
        assert!(view.validate().is_err());
    }

    #[test]
    fn test_db_migration_idempotent_and_legacy_registration() {
        let base = std::env::temp_dir().join(format!("3dgs_store_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("reconstruction/colmap/sparse/0")).unwrap();
        std::fs::create_dir_all(base.join("reconstruction/colmap/images")).unwrap();

        // Simulate legacy project.db with v1 schema only
        {
            let conn = Connection::open(base.join("project.db")).unwrap();
            conn.execute_batch(
                "CREATE TABLE batches (id TEXT PRIMARY KEY, name TEXT, source_type TEXT, import_mode TEXT, source_path TEXT, local_path TEXT, extracted_dir TEXT, created_at TEXT);
                 CREATE TABLE media_items (id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, file_path TEXT, file_name TEXT, status TEXT, created_at TEXT);
                 CREATE TABLE recon_runs (id TEXT PRIMARY KEY, stage TEXT, status TEXT, image_count INTEGER, output_dir TEXT, created_at TEXT);
                 CREATE TABLE model_versions (id TEXT PRIMARY KEY, name TEXT, engine TEXT, run_dir TEXT, ply_path TEXT, total_steps INTEGER, final_loss REAL, created_at TEXT);
                 INSERT INTO model_versions VALUES ('version_001', 'V1', 'brush', 'r1', 'p1.ply', 7000, NULL, '2026-11-30 00:00:00');",
            )
            .unwrap();
        }
        // Write minimal legacy cameras.txt so has_colmap_result is true
        std::fs::write(
            base.join("reconstruction/colmap/sparse/0/cameras.txt"),
            "1 PINHOLE 16 12 10 10 8 6\n",
        )
        .unwrap();

        // Run open_studio_project twice -> idempotent!
        let d1 = open_studio_project(&base.to_string_lossy()).unwrap();
        let d2 = open_studio_project(&base.to_string_lossy()).unwrap();
        assert_eq!(d1.recon_runs.len(), 1);
        assert_eq!(d2.recon_runs.len(), 1);
        assert_eq!(d2.recon_runs[0].id, "legacy_colmap");
        assert!(d2.recon_runs[0].is_legacy);
        assert_eq!(d2.active_geometry_run_id.as_deref(), Some("legacy_colmap"));
        // Old model version keeps NULL geometry_run_id (never guessed!)
        assert_eq!(d2.model_versions[0].geometry_run_id, None);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_native_startup_recovery_and_idempotent_registration() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_native_recovery_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&base);
        ensure_project_subdirs(&base).unwrap();

        // 1. Stale running native run -> marked interrupted
        let run1 = base.join("training/run_001");
        let mod1 = base.join("models/version_001");
        std::fs::create_dir_all(&run1).unwrap();
        std::fs::create_dir_all(&mod1).unwrap();
        std::fs::write(
            run1.join("train_config.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "engine": "brush-native",
                "versionId": "version_001",
                "versionName": "V1",
                "status": "running",
            }))
            .unwrap(),
        )
        .unwrap();

        // 2. Completing native run with valid PLY -> committed idempotently & marked completed
        let run2 = base.join("training/run_002");
        let mod2 = base.join("models/version_002");
        std::fs::create_dir_all(&run2).unwrap();
        std::fs::create_dir_all(&mod2).unwrap();
        let ply2 = mod2.join("point_cloud.ply");
        let mut ply_bytes = Vec::new();
        ply_bytes.extend_from_slice(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
        );
        ply_bytes.extend_from_slice(&0.0f32.to_le_bytes());
        ply_bytes.extend_from_slice(&1.0f32.to_le_bytes());
        ply_bytes.extend_from_slice(&2.0f32.to_le_bytes());
        std::fs::write(&ply2, &ply_bytes).unwrap();
        std::fs::write(
            run2.join("train_config.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "engine": "brush-native",
                "versionId": "version_002",
                "versionName": "V2",
                "status": "completing",
                "plyPath": ply2.to_string_lossy(),
                "totalSteps": 100,
                "geometryRunId": "geo_001_colmap"
            }))
            .unwrap(),
        )
        .unwrap();

        recover_stale_native_training_runs(&base);

        let cfg1: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(run1.join("train_config.json")).unwrap())
                .unwrap();
        assert_eq!(cfg1.get("status").and_then(|v| v.as_str()), Some("interrupted"));

        let cfg2: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(run2.join("train_config.json")).unwrap())
                .unwrap();
        assert_eq!(cfg2.get("status").and_then(|v| v.as_str()), Some("completed"));

        // Re-running registration for version_002 must stay idempotent (only 1 row)
        register_model_version(
            &base,
            "version_002",
            "V2",
            "brush-native",
            &run2,
            &ply2,
            100,
            None,
            Some("geo_001_colmap"),
            None,
            None,
            None,
        )
        .unwrap();
        let conn = open_project_db(&base).unwrap();
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM model_versions WHERE id = 'version_002'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);

        let _ = std::fs::remove_dir_all(&base);
    }
}
// Nothing calls the import until CAP-P1-03 registers its commands.
#[allow(dead_code)]
pub(crate) mod capture;
mod deletion;
pub use deletion::{delete_project_items, DeletionTarget};
