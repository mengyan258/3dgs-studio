use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const SCHEMA_VERSION: u32 = 1;
const DOCUMENT_LIMIT: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct SceneStore {
    pub root: PathBuf,
}

impl SceneStore {
    pub fn default_root() -> PathBuf {
        crate::env_detector::resolve_data_root().join("workbench")
    }
}

impl Default for SceneStore {
    fn default() -> Self {
        Self { root: Self::default_root() }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneSource {
    pub asset_id: String,
    pub revision_id: String,
    pub sha256: String,
    pub name: String,
    pub project_id: Option<String>,
    pub model_uid: Option<String>,
    pub path_hint: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct LocalCrop {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl LocalCrop {
    pub fn contains(&self, point: [f32; 3]) -> bool {
        (0..3).all(|i| (self.min[i]..=self.max[i]).contains(&point[i]))
    }

    pub fn validate(&self) -> Result<(), String> {
        if (0..3).any(|i| !self.min[i].is_finite() || !self.max[i].is_finite() || self.min[i] > self.max[i]) {
            return Err("裁剪盒需要有效且有序的最小值和最大值".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneNode {
    pub id: String,
    pub revision_id: String,
    pub name: String,
    pub position: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub scale: f32,
    pub visible: bool,
    pub locked: bool,
    pub crop_local: Option<LocalCrop>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SceneCamera {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneDocument {
    pub schema_version: u32,
    pub scene_id: String,
    pub name: String,
    pub reference_node_id: Option<String>,
    pub sources: Vec<SceneSource>,
    pub nodes: Vec<SceneNode>,
    pub camera: Option<SceneCamera>,
}

impl SceneDocument {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!("不支持场景文件版本 {}", self.schema_version));
        }
        let valid_id = |id: &str| !id.is_empty() && id.len() <= 128
            && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
        if !valid_id(&self.scene_id) || self.name.trim().is_empty() {
            return Err("场景缺少有效的 ID 或名称".into());
        }
        let mut sources = HashSet::new();
        for source in &self.sources {
            if !valid_id(&source.asset_id) || !valid_id(&source.revision_id)
                || !valid_hash(&source.sha256) || !sources.insert(source.revision_id.as_str())
            {
                return Err("场景包含无效或重复的模型修订".into());
            }
        }
        let mut nodes = HashSet::new();
        for node in &self.nodes {
            if !valid_id(&node.id) || !nodes.insert(node.id.as_str())
                || !sources.contains(node.revision_id.as_str()) || node.name.trim().is_empty()
                || node.position.iter().any(|v| !v.is_finite())
                || !node.scale.is_finite() || node.scale <= 0.0
            {
                return Err(format!("对象「{}」的标识、引用或变换无效", node.name));
            }
            unit_quaternion(node.rotation_xyzw)?;
            if let Some(crop) = node.crop_local {
                crop.validate()?;
            }
        }
        if let Some(id) = &self.reference_node_id {
            if !self.nodes.iter().any(|node| &node.id == id && node.locked) {
                return Err("参考对象必须存在且锁定".into());
            }
        }
        if let Some(camera) = &self.camera {
            if camera.position.iter().chain(&camera.target).chain(&camera.up).any(|v| !v.is_finite())
                || camera.position == camera.target || camera.up == [0.0; 3]
            {
                return Err("场景相机无效".into());
            }
        }
        Ok(())
    }
}

pub fn unit_quaternion(q: [f32; 4]) -> Result<[f32; 4], String> {
    let length = q.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    if !length.is_finite() || length <= f64::EPSILON {
        return Err("旋转四元数必须为有限非零值".into());
    }
    Ok(q.map(|v| (f64::from(v) / length) as f32))
}

pub fn digest(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn valid_hash(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneEntry {
    pub scene_id: String,
    pub name: String,
    pub path: PathBuf,
    pub updated_at: String,
    pub exists: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenedScene {
    pub document: SceneDocument,
    pub path: PathBuf,
    pub fingerprint: String,
    pub index_warning: Option<String>,
}

impl SceneStore {
    pub fn connect(&self) -> Result<Connection, String> {
        fs::create_dir_all(&self.root).map_err(file_error)?;
        let mut db = Connection::open(self.root.join("studio_index.db")).map_err(db_error)?;
        db.busy_timeout(std::time::Duration::from_secs(5)).map_err(db_error)?;
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS projects (
                project_dir TEXT PRIMARY KEY, name TEXT NOT NULL, last_opened TEXT NOT NULL,
                project_uid TEXT
            );
            CREATE TABLE IF NOT EXISTS scenes (
                scene_id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL UNIQUE,
                fingerprint TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scene_refs (
                scene_id TEXT NOT NULL, node_id TEXT NOT NULL, sha256 TEXT NOT NULL,
                revision_id TEXT NOT NULL, PRIMARY KEY (scene_id, node_id)
            );
            CREATE TABLE IF NOT EXISTS user_assets (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
                kind TEXT NOT NULL, provenance TEXT, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS asset_revisions (
                revision_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, sha256 TEXT NOT NULL,
                bytes INTEGER NOT NULL, point_count INTEGER NOT NULL, sh_degree INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS derived_inputs (
                asset_id TEXT PRIMARY KEY, scene_id TEXT, doc_fingerprint TEXT,
                provenance_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hidden_assets (
                asset_id TEXT PRIMARY KEY
            );
            CREATE TABLE IF NOT EXISTS workbench_meta (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            );",
        ).map_err(db_error)?;
        migrate_legacy_projects_index(&mut db, &crate::env_detector::resolve_install_dir().join("studio_index.db"))?;
        #[cfg(windows)]
        if let Some(app_local) = crate::tool_manager::runtime_roots().and_then(|r| r.app_local_data_dir.as_ref()) {
            let legacy_wb = app_local.join("workbench").join("studio_index.db");
            if legacy_wb != self.root.join("studio_index.db") {
                migrate_legacy_workbench_index(&mut db, &legacy_wb)?;
            }
        }
        Ok(db)
    }

    pub fn list(&self) -> Result<Vec<SceneEntry>, String> {
        let db = self.connect()?;
        let mut stmt = db.prepare(
            "SELECT scene_id, name, path, updated_at FROM scenes ORDER BY updated_at DESC, rowid DESC",
        ).map_err(db_error)?;
        let rows = stmt.query_map([], |row| {
            let path = PathBuf::from(row.get::<_, String>(2)?);
            let exists = path.is_file();
            Ok(SceneEntry { scene_id: row.get(0)?, name: row.get(1)?, path, updated_at: row.get(3)?, exists })
        }).map_err(db_error)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(db_error)
    }

    pub fn relink_scene(&self, scene_id: &str, new_path: PathBuf) -> Result<OpenedScene, String> {
        let path = fs::canonicalize(new_path)
            .map(|p| crate::env_detector::strip_windows_verbatim_prefix(&p))
            .map_err(file_error)?;
        let bytes = read_document(&path)?;
        let document: SceneDocument = serde_json::from_slice(&bytes).map_err(|e| format!("无法读取场景文档：{e}"))?;
        document.validate()?;
        if document.scene_id != scene_id {
            return Err("所选场景文件与当前记录的场景 ID 不一致，请改用「打开场景文件」".into());
        }
        let mut opened = OpenedScene { document, path, fingerprint: digest(&bytes), index_warning: None };
        opened.index_warning = self.register(&opened).err();
        Ok(opened)
    }

    pub fn open(&self, scene_id: Option<&str>, path: Option<PathBuf>) -> Result<OpenedScene, String> {
        let path = match path {
            Some(path) => path,
            None => {
                let id = scene_id.ok_or("请选择场景文件")?;
                self.connect()?.query_row("SELECT path FROM scenes WHERE scene_id = ?1", [id], |row| row.get::<_, String>(0))
                    .optional().map_err(db_error)?.map(PathBuf::from).ok_or("找不到此场景，请选择场景文件")?
            }
        };
        let path = fs::canonicalize(path)
            .map(|p| crate::env_detector::strip_windows_verbatim_prefix(&p))
            .map_err(file_error)?;
        let bytes = read_document(&path)?;
        let document: SceneDocument = serde_json::from_slice(&bytes).map_err(|e| format!("无法读取场景文档：{e}"))?;
        document.validate()?;
        if scene_id.is_some_and(|id| id != document.scene_id) {
            return Err("此文件的场景 ID 与已登记的场景不同，请通过打开文件登记".into());
        }
        let mut opened = OpenedScene { document, path, fingerprint: digest(&bytes), index_warning: None };
        opened.index_warning = self.register(&opened).err();
        Ok(opened)
    }

    pub fn save(&self, document: SceneDocument, path: &Path, expected: Option<&str>) -> Result<OpenedScene, String> {
        document.validate()?;
        let bytes = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
        if bytes.len() as u64 > DOCUMENT_LIMIT {
            return Err("场景文件超过支持的大小".into());
        }
        if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("3dgscene")) {
            return Err("场景文件的扩展名必须是 .3dgscene".into());
        }
        let parent = fs::canonicalize(parent_dir(path)?)
            .map(|p| crate::env_detector::strip_windows_verbatim_prefix(&p))
            .map_err(file_error)?;
        let path = parent.join(path.file_name().ok_or("无效的场景文件名")?);
        let mut temp = TempOutput::new(&parent)?;
        temp.file.write_all(&bytes).map_err(file_error)?;
        temp.file.sync_all().map_err(file_error)?;
        match expected {
            Some(expected) => {
                let current = digest(read_document(&path)?);
                if current != expected {
                    return Err("场景文件已由其他程序更改，请重新打开或另存为".into());
                }
                temp.replace(&path)?;
            }
            None => temp.publish_new(&path)?,
        }
        let mut opened = OpenedScene { document, path, fingerprint: digest(&bytes), index_warning: None };
        opened.index_warning = self.register(&opened).err();
        Ok(opened)
    }

    fn register(&self, scene: &OpenedScene) -> Result<(), String> {
        let mut db = self.connect()?;
        let tx = db.transaction().map_err(db_error)?;
        let id = &scene.document.scene_id;
        let path = scene.path.to_string_lossy();
        tx.execute("DELETE FROM scene_refs WHERE scene_id IN (SELECT scene_id FROM scenes WHERE path = ?1 AND scene_id != ?2)", params![path, id]).map_err(db_error)?;
        tx.execute("DELETE FROM scenes WHERE path = ?1 AND scene_id != ?2", params![path, id]).map_err(db_error)?;
        tx.execute(
            "INSERT INTO scenes VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(scene_id) DO UPDATE SET name=excluded.name, path=excluded.path, fingerprint=excluded.fingerprint, updated_at=excluded.updated_at",
            params![id, scene.document.name, path, scene.fingerprint, timestamp()],
        ).map_err(db_error)?;
        tx.execute("DELETE FROM scene_refs WHERE scene_id = ?1", [id]).map_err(db_error)?;
        for node in &scene.document.nodes {
            let source = scene.document.sources.iter().find(|s| s.revision_id == node.revision_id).ok_or("场景引用不完整")?;
            tx.execute("INSERT INTO scene_refs VALUES (?1, ?2, ?3, ?4)", params![id, node.id, source.sha256, source.revision_id]).map_err(db_error)?;
        }
        tx.commit().map_err(db_error)
    }
}

fn read_document(path: &Path) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path).map_err(file_error)?.take(DOCUMENT_LIMIT + 1).read_to_end(&mut bytes).map_err(file_error)?;
    if bytes.len() as u64 > DOCUMENT_LIMIT {
        return Err("场景文件超过支持的大小".into());
    }
    Ok(bytes)
}

pub fn parent_dir(path: &Path) -> Result<&Path, String> {
    path.parent().filter(|parent| !parent.as_os_str().is_empty()).ok_or_else(|| "请选择完整的目标路径".into())
}

pub fn timestamp() -> String {
    chrono::Utc::now().to_rfc3339()
}

pub fn db_error(error: rusqlite::Error) -> String {
    format!("工作台索引错误：{error}")
}

pub fn file_error(error: io::Error) -> String {
    format!("文件操作失败：{error}")
}

pub struct TempOutput {
    path: PathBuf,
    pub file: File,
}

impl TempOutput {
    pub fn new(dir: &Path) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!(".3dgs-{}-{seq}.tmp", std::process::id()));
            match OpenOptions::new().write(true).read(true).create_new(true).open(&path) {
                Ok(file) => return Ok(Self { path, file }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(file_error(error)),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn publish_new(&self, dest: &Path) -> Result<(), String> {
        publish_without_replacing(&self.path, dest).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                "目标文件已存在，请更换名称".into()
            } else {
                file_error(error)
            }
        })?;
        sync_parent(dest);
        Ok(())
    }

    pub fn replace(&self, dest: &Path) -> Result<(), String> {
        fs::rename(&self.path, dest).map_err(file_error)?;
        sync_parent(dest);
        Ok(())
    }
}

#[cfg(not(windows))]
fn publish_without_replacing(source: &Path, dest: &Path) -> io::Result<()> {
    fs::hard_link(source, dest)
}

#[cfg(windows)]
fn publish_without_replacing(source: &Path, dest: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;

    let wide = |path: &Path| {
        let mut value: Vec<u16> = path.as_os_str().encode_wide().collect();
        if value.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "路径包含空字符"));
        }
        value.push(0);
        Ok(value)
    };
    let source = wide(source)?;
    let dest = wide(dest)?;
    // Both paths are in the same directory. Without REPLACE_EXISTING the move
    // publishes the complete file atomically and fails if the destination exists.
    if unsafe { MoveFileExW(source.as_ptr(), dest.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn sync_parent(path: &Path) {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let _ = File::open(parent).and_then(|dir| dir.sync_all());
    }
    #[cfg(not(unix))]
    let _ = path;
}

impl Drop for TempOutput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(crate) fn migrate_legacy_projects_index(db: &mut Connection, legacy_path: &Path) -> Result<(), String> {
    let migrated: Option<String> = db
        .query_row("SELECT value FROM workbench_meta WHERE key = 'legacy_projects_migrated'", [], |row| row.get(0))
        .optional()
        .map_err(db_error)?;
    if migrated.is_some() {
        return Ok(());
    }
    if legacy_path.is_file() {
        if let Ok(legacy) = Connection::open_with_flags(legacy_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY) {
            if let Ok(mut stmt) = legacy.prepare("SELECT project_dir, name, last_opened FROM projects") {
                if let Ok(rows) = stmt.query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
                }) {
                    let entries = rows.flatten().collect::<Vec<_>>();
                    let tx = db.transaction().map_err(db_error)?;
                    for (dir, name, last_opened) in &entries {
                        tx.execute(
                            "INSERT OR IGNORE INTO projects (project_dir, name, last_opened) VALUES (?1, ?2, ?3)",
                            params![dir, name, last_opened],
                        ).map_err(db_error)?;
                    }
                    tx.execute(
                        "INSERT OR REPLACE INTO workbench_meta (key, value) VALUES ('legacy_projects_migrated', ?1)",
                        params![timestamp()],
                    ).map_err(db_error)?;
                    tx.commit().map_err(db_error)?;
                    return Ok(());
                }
            }
        }
    }
    db.execute(
        "INSERT OR IGNORE INTO workbench_meta (key, value) VALUES ('legacy_projects_migrated', ?1)",
        params![timestamp()],
    ).map_err(db_error)?;
    Ok(())
}

#[cfg(windows)]
fn migrate_legacy_workbench_index(db: &mut Connection, legacy_path: &Path) -> Result<(), String> {
    let migrated: Option<String> = db
        .query_row("SELECT value FROM workbench_meta WHERE key = 'legacy_workbench_migrated'", [], |row| row.get(0))
        .optional()
        .map_err(db_error)?;
    if migrated.is_some() {
        return Ok(());
    }
    if legacy_path.is_file() {
        if let Ok(legacy) = Connection::open_with_flags(legacy_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY) {
            let tx = db.transaction().map_err(db_error)?;
            if let Ok(mut stmt) = legacy.prepare("SELECT project_dir, name, last_opened, project_uid FROM projects") {
                if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, Option<String>>(3)?))) {
                    for (dir, name, last_opened, uid) in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO projects VALUES (?1, ?2, ?3, ?4)", params![dir, name, last_opened, uid]);
                    }
                }
            }
            if let Ok(mut stmt) = legacy.prepare("SELECT scene_id, name, path, fingerprint, updated_at FROM scenes") {
                if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, String>(4)?))) {
                    for (id, name, path, fp, ts) in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO scenes VALUES (?1, ?2, ?3, ?4, ?5)", params![id, name, path, fp, ts]);
                    }
                }
            }
            if let Ok(mut stmt) = legacy.prepare("SELECT scene_id, node_id, sha256, revision_id FROM scene_refs") {
                if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?))) {
                    for (sid, nid, sha, rid) in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO scene_refs VALUES (?1, ?2, ?3, ?4)", params![sid, nid, sha, rid]);
                    }
                }
            }
            if let Ok(mut stmt) = legacy.prepare("SELECT id, name, path, kind, provenance, updated_at FROM user_assets") {
                if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, Option<String>>(4)?, r.get::<_, String>(5)?))) {
                    for (id, name, path, kind, prov, ts) in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO user_assets VALUES (?1, ?2, ?3, ?4, ?5, ?6)", params![id, name, path, kind, prov, ts]);
                    }
                }
            }
            if let Ok(mut stmt) = legacy.prepare("SELECT revision_id, asset_id, sha256, bytes, point_count, sh_degree, created_at FROM asset_revisions") {
                if let Ok(rows) = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)?, r.get::<_, i64>(4)?, r.get::<_, i64>(5)?, r.get::<_, String>(6)?))) {
                    for (rid, aid, sha, bytes, pts, deg, ts) in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO asset_revisions VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)", params![rid, aid, sha, bytes, pts, deg, ts]);
                    }
                }
            }
            if let Ok(mut stmt) = legacy.prepare("SELECT asset_id FROM hidden_assets") {
                if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    for aid in rows.flatten() {
                        let _ = tx.execute("INSERT OR IGNORE INTO hidden_assets VALUES (?1)", params![aid]);
                    }
                }
            }
            tx.execute(
                "INSERT OR REPLACE INTO workbench_meta (key, value) VALUES ('legacy_workbench_migrated', ?1)",
                params![timestamp()],
            ).map_err(db_error)?;
            tx.commit().map_err(db_error)?;
            return Ok(());
        }
    }
    db.execute(
        "INSERT OR IGNORE INTO workbench_meta (key, value) VALUES ('legacy_workbench_migrated', ?1)",
        params![timestamp()],
    ).map_err(db_error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(label: &str) -> Self {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("studio-store-{label}-{}-{now}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn migrate_legacy_projects_index_copies_once_and_keeps_source() {
        let scratch = Scratch::new("legacy-idx");
        let legacy_path = scratch.0.join("legacy.db");
        {
            let legacy = Connection::open(&legacy_path).unwrap();
            legacy.execute_batch(
                "CREATE TABLE projects (project_dir TEXT PRIMARY KEY, name TEXT NOT NULL, last_opened TEXT NOT NULL);
                 INSERT INTO projects VALUES ('/tmp/east', 'east', '2026-12-01 10:00:00');",
            ).unwrap();
        }
        let store = SceneStore { root: scratch.0.join("workbench") };
        let mut db = store.connect().unwrap();
        db.execute("DELETE FROM workbench_meta WHERE key = 'legacy_projects_migrated'", []).unwrap();
        migrate_legacy_projects_index(&mut db, &legacy_path).unwrap();
        let count: i64 = db.query_row("SELECT COUNT(*) FROM projects WHERE name = 'east'", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 1);
        assert!(legacy_path.is_file());
        // Adding a new row to legacy DB after migration must not duplicate or re-run migration.
        {
            let legacy = Connection::open(&legacy_path).unwrap();
            legacy.execute("INSERT INTO projects VALUES ('/tmp/west', 'west', '2026-12-02 10:00:00')", []).unwrap();
        }
        migrate_legacy_projects_index(&mut db, &legacy_path).unwrap();
        let west: i64 = db.query_row("SELECT COUNT(*) FROM projects WHERE name = 'west'", [], |r| r.get(0)).unwrap();
        assert_eq!(west, 0);
    }

    #[test]
    fn relink_scene_validates_scene_id_and_updates_path() {
        let scratch = Scratch::new("relink-scene");
        let store = SceneStore { root: scratch.0.join("workbench") };
        let sha = "a".repeat(64);
        let doc = SceneDocument {
            schema_version: 1,
            scene_id: "scene-alpha".into(),
            name: "厂区".into(),
            reference_node_id: Some("n1".into()),
            sources: vec![SceneSource {
                asset_id: "a1".into(), revision_id: "r1".into(), sha256: sha, name: "东区".into(),
                project_id: None, model_uid: None, path_hint: None,
            }],
            nodes: vec![SceneNode {
                id: "n1".into(), revision_id: "r1".into(), name: "东区".into(),
                position: [0.0; 3], rotation_xyzw: [0.0, 0.0, 0.0, 1.0], scale: 1.0,
                visible: true, locked: true, crop_local: None,
            }],
            camera: None,
        };
        let old_path = scratch.0.join("old.3dgscene");
        let new_path = scratch.0.join("moved.3dgscene");
        store.save(doc.clone(), &old_path, None).unwrap();
        fs::rename(&old_path, &new_path).unwrap();
        let entries = store.list().unwrap();
        assert!(!entries[0].exists);

        let mut wrong = doc.clone();
        wrong.scene_id = "other-scene".into();
        let wrong_path = scratch.0.join("wrong.3dgscene");
        store.save(wrong, &wrong_path, None).unwrap();
        assert!(store.relink_scene("scene-alpha", wrong_path).is_err());

        let opened = store.relink_scene("scene-alpha", new_path.clone()).unwrap();
        assert_eq!(opened.document.scene_id, "scene-alpha");
        let entries = store.list().unwrap();
        assert!(entries.iter().any(|e| e.scene_id == "scene-alpha" && e.exists));
    }

    #[test]
    fn scene_document_validate_rejects_bad_inputs() {
        let mut doc = SceneDocument {
            schema_version: 1, scene_id: "s1".into(), name: "ok".into(),
            reference_node_id: Some("n1".into()),
            sources: vec![SceneSource {
                asset_id: "a1".into(), revision_id: "r1".into(), sha256: "b".repeat(64),
                name: "x".into(), project_id: None, model_uid: None, path_hint: None,
            }],
            nodes: vec![SceneNode {
                id: "n1".into(), revision_id: "r1".into(), name: "n1".into(),
                position: [0.0; 3], rotation_xyzw: [0.0, 0.0, 0.0, 1.0], scale: 1.0,
                visible: true, locked: true, crop_local: None,
            }],
            camera: None,
        };
        assert!(doc.validate().is_ok());
        doc.nodes[0].locked = false;
        assert!(doc.validate().is_err());
        doc.nodes[0].locked = true;
        doc.nodes[0].scale = 0.0;
        assert!(doc.validate().is_err());
        doc.nodes[0].scale = 1.0;
        doc.nodes[0].rotation_xyzw = [0.0, 0.0, 0.0, 0.0];
        assert!(doc.validate().is_err());
        doc.nodes[0].rotation_xyzw = [0.0, 0.0, 0.0, 1.0];
        doc.nodes[0].crop_local = Some(LocalCrop { min: [2.0, 0.0, 0.0], max: [1.0, 1.0, 1.0] });
        assert!(doc.validate().is_err());
    }
}
