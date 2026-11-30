use crate::env_detector::{ensure_app_paths, find_newest_ply, validate_ascii_path};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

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
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReconRun {
    pub id: String,
    pub stage: String,
    pub status: String,
    pub image_count: usize,
    pub output_dir: String,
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
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectDetail {
    pub summary: StudioProjectSummary,
    pub colmap_dir: String,
    pub exports_dir: String,
    pub batches: Vec<AssetBatch>,
    pub recon_runs: Vec<ReconRun>,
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

fn now_iso() -> String {
    Utc::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

fn open_index_db() -> Result<Connection, String> {
    let paths = ensure_app_paths();
    let db_path = PathBuf::from(&paths.install_dir).join("studio_index.db");
    let conn = Connection::open(&db_path).map_err(|e| format!("打开全局项目索引失败: {e}"))?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS projects (
            project_dir TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            last_opened TEXT NOT NULL
        );",
    )
    .map_err(|e| format!("初始化全局项目表失败: {e}"))?;
    Ok(conn)
}

fn register_project_in_index(project_dir: &Path, name: &str) {
    if let Ok(conn) = open_index_db() {
        let dir_str = project_dir.to_string_lossy().to_string();
        let _ = conn.execute(
            "INSERT INTO projects (project_dir, name, last_opened) VALUES (?1, ?2, ?3)
             ON CONFLICT(project_dir) DO UPDATE SET name=excluded.name, last_opened=excluded.last_opened",
            params![dir_str, name, now_iso()],
        );
    }
}

pub fn open_project_db(project_dir: &Path) -> Result<Connection, String> {
    let db_path = project_dir.join("project.db");
    let conn = Connection::open(&db_path).map_err(|e| format!("打开项目数据库失败: {e}"))?;
    conn.execute_batch(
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
    .map_err(|e| format!("初始化项目数据库表失败: {e}"))?;
    Ok(conn)
}

fn ensure_project_subdirs(project_dir: &Path) -> Result<(), String> {
    for rel in [
        "assets/videos",
        "assets/images",
        "assets/extracted",
        "reconstruction/colmap/images",
        "reconstruction/colmap/sparse",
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

fn has_colmap_result(colmap_dir: &Path) -> bool {
    colmap_dir.join("transforms.json").exists()
        || colmap_dir.join("sparse/0/cameras.bin").exists()
        || colmap_dir.join("sparse/0/cameras.txt").exists()
        || colmap_dir.join("sparse/cameras.bin").exists()
        || colmap_dir.join("sparse/cameras.txt").exists()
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

    StudioProjectSummary {
        name: meta.name,
        project_dir: project_dir.to_string_lossy().to_string(),
        project_type: meta.project_type,
        description: meta.description,
        created_at: meta.created_at.clone(),
        updated_at: updated_at_hint.unwrap_or(meta.created_at),
        batch_count,
        keep_image_count,
        has_colmap: has_colmap_result(&colmap_dir),
        model_count,
        latest_ply,
    }
}

pub fn list_studio_projects() -> Vec<StudioProjectSummary> {
    let paths = ensure_app_paths();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();

    if let Ok(conn) = open_index_db() {
        if let Ok(mut stmt) =
            conn.prepare("SELECT project_dir, last_opened FROM projects ORDER BY last_opened DESC")
        {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            }) {
                for row in rows.flatten() {
                    let p = PathBuf::from(&row.0);
                    if p.is_dir() && seen.insert(row.0.to_lowercase()) {
                        out.push(inspect_project_summary(&p, Some(row.1)));
                    }
                }
            }
        }
    }

    // Also scan <install_dir>/projects for any existing directories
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

pub fn get_project_detail(project_dir_str: &str) -> Result<ProjectDetail, String> {
    let project_dir = PathBuf::from(project_dir_str.trim());
    if !project_dir.is_dir() {
        return Err(format!("项目目录不存在: {}", project_dir.display()));
    }
    ensure_project_subdirs(&project_dir)?;
    let conn = open_project_db(&project_dir)?;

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
            .prepare("SELECT id, stage, status, image_count, output_dir, created_at FROM recon_runs ORDER BY created_at DESC, rowid DESC")
            .map_err(|e| format!("查询重建记录失败: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ReconRun {
                    id: r.get(0)?,
                    stage: r.get(1)?,
                    status: r.get(2)?,
                    image_count: r.get::<_, i64>(3)? as usize,
                    output_dir: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })
            .map_err(|e| format!("读取重建记录失败: {e}"))?;
        for row in rows.flatten() {
            recon_runs.push(row);
        }
    }

    let mut model_versions = Vec::new();
    {
        let mut stmt = conn
            .prepare("SELECT id, name, engine, run_dir, ply_path, total_steps, final_loss, created_at FROM model_versions ORDER BY created_at DESC, rowid DESC")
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
                    created_at: r.get(7)?,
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
        batches,
        recon_runs,
        model_versions,
    })
}

pub fn import_project_assets(req: ImportAssetsRequest) -> Result<AssetBatch, String> {
    validate_ascii_path(&req.source_path)?;
    let project_dir = PathBuf::from(req.project_dir.trim());
    if !project_dir.is_dir() {
        return Err("项目目录不存在".to_string());
    }
    ensure_project_subdirs(&project_dir)?;
    let conn = open_project_db(&project_dir)?;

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

    let local_path = if req.source_type == "video" {
        if !src.is_file() {
            return Err(format!("视频文件不存在: {}", src.display()));
        }
        let fname = src
            .file_name()
            .ok_or_else(|| "无效的视频文件名".to_string())?;
        let dest = project_dir.join("assets/videos").join(format!("{batch_id}_{}", fname.to_string_lossy()));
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
        if let Ok(entries) = std::fs::read_dir(&src) {
            for entry in entries.flatten() {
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
            conn.execute(
                "INSERT INTO media_items (batch_id, file_path, file_name, status, created_at) VALUES (?1, ?2, ?3, 'keep', ?4)",
                params![batch_id, final_p.to_string_lossy().to_string(), fname, created_at],
            )
            .map_err(|e| format!("写入素材记录失败: {e}"))?;
            item_count += 1;
        }

        target_dir.to_string_lossy().to_string()
    };

    conn.execute(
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
    for p in files {
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("frame.jpg")
            .to_string();
        conn.execute(
            "INSERT INTO media_items (batch_id, file_path, file_name, status, created_at) VALUES (?1, ?2, ?3, 'keep', ?4)",
            params![batch_id, p.to_string_lossy().to_string(), fname, ts],
        )
        .map_err(|e| format!("写入抽帧图片失败: {e}"))?;
        count += 1;
    }
    Ok(count)
}

pub fn list_batch_media(project_dir_str: &str, batch_id: &str) -> Result<Vec<MediaItem>, String> {
    let conn = open_project_db(Path::new(project_dir_str))?;
    let mut stmt = conn
        .prepare("SELECT id, batch_id, file_path, file_name, status, created_at FROM media_items WHERE batch_id = ?1 ORDER BY file_name ASC")
        .map_err(|e| format!("查询素材图片失败: {e}"))?;
    let rows = stmt
        .query_map(params![batch_id], |r| {
            Ok(MediaItem {
                id: r.get(0)?,
                batch_id: r.get(1)?,
                file_path: r.get(2)?,
                file_name: r.get(3)?,
                status: r.get(4)?,
                created_at: r.get(5)?,
            })
        })
        .map_err(|e| format!("读取素材图片失败: {e}"))?;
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

pub fn collect_keep_images_for_colmap(project_dir: &Path) -> Result<(PathBuf, usize), String> {
    let colmap_images = project_dir.join("reconstruction/colmap/images");
    if colmap_images.exists() {
        let _ = std::fs::remove_dir_all(&colmap_images);
    }
    std::fs::create_dir_all(&colmap_images)
        .map_err(|e| format!("创建 COLMAP 图像目录失败: {e}"))?;

    let conn = open_project_db(project_dir)?;
    let mut stmt = conn
        .prepare("SELECT batch_id, file_path, file_name FROM media_items WHERE status = 'keep' ORDER BY batch_id ASC, file_name ASC")
        .map_err(|e| format!("查询已保留图片失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })
        .map_err(|e| format!("读取已保留图片失败: {e}"))?;

    let mut count = 0usize;
    for row in rows.flatten() {
        let src = PathBuf::from(&row.1);
        if !src.is_file() {
            continue;
        }
        let dest = colmap_images.join(format!("{}_{}", row.0, row.2));
        if std::fs::hard_link(&src, &dest).is_err() {
            std::fs::copy(&src, &dest).map_err(|e| format!("准备 COLMAP 图像失败: {e}"))?;
        }
        count += 1;
    }

    if count == 0 {
        return Err("没有状态为「保留」的图片可用于 COLMAP 重建，请先导入素材或视频抽帧".to_string());
    }
    Ok((colmap_images, count))
}

pub fn record_recon_run(
    project_dir: &Path,
    stage: &str,
    status: &str,
    image_count: usize,
    output_dir: &Path,
) {
    if let Ok(conn) = open_project_db(project_dir) {
        let num: i64 = conn
            .query_row("SELECT COUNT(*) FROM recon_runs", [], |r| r.get(0))
            .unwrap_or(0)
            + 1;
        let id = format!("recon_{:03}", num);
        let _ = conn.execute(
            "INSERT INTO recon_runs (id, stage, status, image_count, output_dir, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                id,
                stage,
                status,
                image_count as i64,
                output_dir.to_string_lossy().to_string(),
                now_iso()
            ],
        );
    }
}

pub fn allocate_next_training_version(project_dir: &Path) -> Result<(String, String, PathBuf, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let num: i64 = conn
        .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
        .unwrap_or(0)
        + 1;
    let version_id = format!("version_{:03}", num);
    let version_name = format!("V{}", num);
    let run_dir = project_dir.join("training").join(format!("run_{:03}", num));
    let model_dir = project_dir.join("models").join(&version_id);
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("创建训练目录失败: {e}"))?;
    std::fs::create_dir_all(&model_dir).map_err(|e| format!("创建模型版本目录失败: {e}"))?;
    Ok((version_id, version_name, run_dir, model_dir))
}

pub fn allocate_next_processed_version(
    project_dir: &Path,
    version_name_override: Option<&str>,
) -> Result<(String, String, PathBuf, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let mut num: i64 = conn
        .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
        .unwrap_or(0)
        + 1;
    loop {
        let candidate_id = format!("version_{:03}", num);
        let exists_db: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM model_versions WHERE id = ?1",
                params![&candidate_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let model_dir = project_dir.join("models").join(&candidate_id);
        if exists_db == 0 && !model_dir.exists() {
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
) -> Result<(), String> {
    let conn = open_project_db(project_dir)?;
    conn.execute(
        "INSERT INTO model_versions (id, name, engine, run_dir, ply_path, total_steps, final_loss, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            version_id,
            version_name,
            engine,
            run_dir.to_string_lossy().to_string(),
            ply_path.to_string_lossy().to_string(),
            total_steps as i64,
            final_loss,
            now_iso()
        ],
    )
    .map_err(|e| format!("注册模型版本失败: {e}"))?;
    Ok(())
}
