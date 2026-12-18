use crate::ply_processor::{inspect_ply_bounds, PlyBounds};
use crate::project_store::{catalog_project_dirs, get_project_setting};
use crate::scene_export::{self, GaussianPly, ModelInfo};
use crate::scene_store::{db_error, digest, file_error, timestamp, valid_hash, LocalCrop, SceneSource, SceneStore, TempOutput};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelAsset {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub kind: String,
    pub project_id: Option<String>,
    pub project_dir: Option<PathBuf>,
    pub project_name: Option<String>,
    pub model_uid: Option<String>,
    pub version: Option<String>,
    pub steps: Option<u64>,
    pub updated_at: String,
    pub provenance: Option<String>,
    pub info: Option<ModelInfo>,
    pub error: Option<String>,
}

impl ModelAsset {
    fn inspect(mut self) -> Self {
        match GaussianPly::open(&self.path) {
            Ok(ply) if ply.info.point_count > 0 => self.info = Some(ply.info),
            Ok(_) => self.error = Some("模型没有顶点".into()),
            Err(error) => self.error = Some(error),
        }
        self
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewModel {
    pub path: PathBuf,
    pub full_bounds: PlyBounds,
    pub model: ModelInfo,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneReferenceInfo {
    pub scene_id: String,
    pub scene_name: String,
    pub scene_path: PathBuf,
    pub node_id: String,
    pub sha256: String,
    pub bytes: u64,
    pub pinned: bool,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AssetReferenceImpact {
    pub target_name: String,
    pub scenes: Vec<SceneReferenceInfo>,
    pub total_bytes: u64,
    pub unpinned_bytes: u64,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceUpdateInfo {
    pub revision_id: String,
    pub latest_asset_id: String,
    pub latest_name: String,
    pub latest_steps: Option<u64>,
    pub latest_point_count: usize,
    pub latest_bytes: u64,
    pub latest_updated_at: String,
}

impl SceneStore {
    pub fn list_assets(&self) -> Result<Vec<ModelAsset>, String> {
        self.list_assets_with_visibility(false)
    }

    fn list_assets_with_visibility(&self, include_hidden: bool) -> Result<Vec<ModelAsset>, String> {
        let mut assets = self.project_assets();
        let db = self.connect()?;
        let mut stmt = db.prepare("SELECT id, name, path, kind, provenance, updated_at FROM user_assets").map_err(db_error)?;
        let rows = stmt.query_map([], |row| {
            Ok(ModelAsset {
                id: row.get(0)?, name: row.get(1)?, path: PathBuf::from(row.get::<_, String>(2)?), kind: row.get(3)?,
                project_id: None, project_dir: None, project_name: None, model_uid: None,
                version: None, steps: None, updated_at: row.get(5)?, provenance: row.get(4)?, info: None, error: None,
            })
        }).map_err(db_error)?;
        for row in rows {
            assets.push(row.map_err(db_error)?);
        }
        if !include_hidden {
            let mut stmt = db.prepare("SELECT asset_id FROM hidden_assets").map_err(db_error)?;
            let ids = stmt.query_map([], |row| row.get::<_, String>(0)).map_err(db_error)?;
            let ids = ids.collect::<Result<HashSet<_>, _>>().map_err(db_error)?;
            assets.retain(|asset| !ids.contains(&asset.id));
        }
        assets.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
        Ok(assets.into_iter().map(ModelAsset::inspect).collect())
    }

    fn project_assets(&self) -> Vec<ModelAsset> {
        let mut assets = Vec::new();
        let mut project_ids = HashSet::new();
        for dir in catalog_project_dirs() {
            let Ok(db) = Connection::open_with_flags(dir.join("project.db"), OpenFlags::SQLITE_OPEN_READ_ONLY) else { continue };
            let name = fs::read(dir.join("project.json")).ok()
                .and_then(|data| serde_json::from_slice::<crate::project_store::ProjectMetaJson>(&data).ok())
                .map(|meta| meta.name)
                .unwrap_or_else(|| dir.file_name().unwrap_or_default().to_string_lossy().into_owned());
            let mut project_id = get_project_setting(&db, "project_uid")
                .unwrap_or_else(|| digest(dir.to_string_lossy().as_bytes()));
            if !project_ids.insert(project_id.clone()) {
                // Two online copies share the project database ID. Keep them separately addressable.
                project_id = digest(format!("{project_id}\0{}", dir.display()));
            }
            let mut stmt = match db.prepare("SELECT id, name, ply_path, total_steps, created_at, model_uid FROM model_versions") {
                Ok(stmt) => stmt,
                Err(_) => match db.prepare("SELECT id, name, ply_path, total_steps, created_at, NULL FROM model_versions") {
                    Ok(stmt) => stmt,
                    Err(_) => continue,
                },
            };
            let rows = stmt.query_map([], |row| {
                let version: String = row.get(0)?;
                let created: String = row.get(4)?;
                let model_uid = row.get::<_, Option<String>>(5)?
                    .unwrap_or_else(|| digest(format!("{version}\0{created}")));
                Ok(ModelAsset {
                    id: digest(format!("{project_id}\0{model_uid}")), name: row.get(1)?,
                    path: project_model_path(&dir, Path::new(&row.get::<_, String>(2)?)),
                    kind: "project".into(), project_id: Some(project_id.clone()), project_dir: Some(dir.clone()),
                    project_name: Some(name.clone()), model_uid: Some(model_uid), version: Some(version),
                    steps: Some(row.get::<_, i64>(3)?.max(0) as u64), updated_at: created, provenance: None, info: None, error: None,
                })
            });
            if let Ok(rows) = rows {
                assets.extend(rows.flatten());
            }
        }
        assets
    }

    pub fn register_asset(&self, path: &Path, provenance: Option<&str>) -> Result<ModelAsset, String> {
        let path = fs::canonicalize(path).map_err(file_error)?;
        let ply = GaussianPly::open(&path)?;
        if ply.info.point_count == 0 {
            return Err("模型没有顶点".into());
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let id = digest(path.to_string_lossy().as_bytes());
        let kind = if provenance.is_some() { "merged" } else { "external" };
        let updated_at = timestamp();
        let db = self.connect()?;
        db.execute(
            "INSERT INTO user_assets VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at,
                provenance=COALESCE(excluded.provenance, user_assets.provenance),
                kind=CASE WHEN excluded.provenance IS NULL THEN user_assets.kind ELSE excluded.kind END",
            params![id, name, path.to_string_lossy(), kind, provenance, updated_at],
        ).map_err(db_error)?;
        if let Some(prov_json) = provenance {
            let parsed = serde_json::from_str::<serde_json::Value>(prov_json).ok();
            let scene_id = parsed.as_ref().and_then(|v| v.get("sceneId")).and_then(|v| v.as_str());
            let fingerprint = parsed.as_ref().and_then(|v| v.get("fingerprint")).and_then(|v| v.as_str());
            db.execute(
                "INSERT INTO derived_inputs (asset_id, scene_id, doc_fingerprint, provenance_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(asset_id) DO UPDATE SET scene_id=excluded.scene_id,
                    doc_fingerprint=excluded.doc_fingerprint, provenance_json=excluded.provenance_json, created_at=excluded.created_at",
                params![id, scene_id, fingerprint, prov_json, updated_at],
            ).map_err(db_error)?;
        }
        db.execute("DELETE FROM hidden_assets WHERE asset_id = ?1", [&id]).map_err(db_error)?;
        let (kind, stored_provenance): (String, Option<String>) = db.query_row(
            "SELECT kind, provenance FROM user_assets WHERE id = ?1",
            [&id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).map_err(db_error)?;
        Ok(ModelAsset { id, name, path, kind, project_id: None, project_dir: None, project_name: None,
            model_uid: None, version: None, steps: None, updated_at, provenance: stored_provenance, info: Some(ply.info), error: None })
    }

    pub fn hide_asset(&self, id: &str) -> Result<(), String> {
        self.connect()?.execute("INSERT OR IGNORE INTO hidden_assets VALUES (?1)", [id]).map_err(db_error)?;
        Ok(())
    }

    pub fn relink_external_asset(&self, id: &str, path: &Path) -> Result<(), String> {
        let path = fs::canonicalize(path).map_err(file_error)?;
        if GaussianPly::open(&path)?.info.point_count == 0 {
            return Err("模型没有顶点".into());
        }
        let updated = self.connect()?.execute(
            "UPDATE user_assets SET path = ?1, updated_at = ?2 WHERE id = ?3",
            params![path.to_string_lossy(), timestamp(), id],
        ).map_err(db_error)?;
        if updated == 0 {
            return Err("此模型由训练项目管理，请重新打开项目目录".into());
        }
        Ok(())
    }

    pub fn pin_assets(&self, ids: &[String]) -> Result<Vec<SceneSource>, String> {
        let assets: HashMap<_, _> = self.list_assets()?.into_iter().map(|asset| (asset.id.clone(), asset)).collect();
        // Validate the whole selection before copying any data.
        let selected = ids.iter().map(|id| {
            let asset = assets.get(id).ok_or("所选模型已从模型库移除，请刷新后重试")?;
            if let Some(error) = &asset.error {
                return Err(format!("{}：{error}", asset.name));
            }
            Ok(asset)
        }).collect::<Result<Vec<_>, String>>()?;
        let db = self.connect()?;
        selected.into_iter().map(|asset| {
            let sha256 = self.pin_file(&asset.path, None)?;
            let info = GaussianPly::open(&self.pinned_path(&sha256)?)?.info;
            let revision_id = digest(format!("{}\0{sha256}", asset.id));
            db.execute(
                "INSERT OR IGNORE INTO asset_revisions VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![revision_id, asset.id, sha256, info.bytes, info.point_count, info.sh_degree, timestamp()],
            ).map_err(db_error)?;
            Ok(SceneSource {
                revision_id, sha256, asset_id: asset.id.clone(),
                name: asset.project_name.as_ref().map_or_else(|| asset.name.clone(), |p| format!("{p} · {}", asset.name)),
                project_id: asset.project_id.clone(), model_uid: asset.model_uid.clone(), path_hint: Some(asset.path.clone()),
            })
        }).collect()
    }

    fn pinned_path(&self, sha: &str) -> Result<PathBuf, String> {
        if !valid_hash(sha) {
            return Err("修订的 SHA-256 无效".into());
        }
        Ok(self.root.join("revisions").join(format!("{sha}.ply")))
    }

    pub fn pin_file(&self, original: &Path, expected: Option<&str>) -> Result<String, String> {
        let dir = self.root.join("revisions");
        fs::create_dir_all(&dir).map_err(file_error)?;
        let mut input = BufReader::new(File::open(original).map_err(file_error)?);
        let before = input.get_ref().metadata().map_err(file_error)?;
        let mut temp = TempOutput::new(&dir)?;
        let (hash, copied) = hash_stream(&mut input, &mut temp.file)?;
        let after = fs::metadata(original).map_err(file_error)?;
        if copied != before.len() || before.len() != after.len() || before.modified().ok() != after.modified().ok() {
            return Err(format!("{} 在复制期间已被改写，请重试", original.display()));
        }
        if expected.is_some_and(|sha| sha != hash) {
            return Err(format!("{} 的内容与原修订不同，可在场景中替换修订", original.display()));
        }
        let dest = self.pinned_path(&hash)?;
        if !dest.exists() {
            let ply = GaussianPly::open(temp.path())?;
            if ply.info.point_count == 0 {
                return Err("模型没有顶点".into());
            }
            temp.file.sync_all().map_err(file_error)?;
            if let Err(error) = temp.publish_new(&dest) {
                if !dest.exists() {
                    return Err(error);
                }
            }
        }
        if file_hash(&dest)? != hash {
            return Err(format!("保留的模型修订损坏：{}", dest.display()));
        }
        Ok(hash)
    }

    pub fn resolve_source(&self, source: &SceneSource, scene_path: Option<&Path>) -> Result<PathBuf, String> {
        let cached = self.pinned_path(&source.sha256)?;
        if cached.is_file() && file_hash(&cached)? == source.sha256 {
            return Ok(cached);
        }
        let current_project_paths = if source.model_uid.is_some() {
            self.project_assets().into_iter().filter(|asset| {
                asset.model_uid == source.model_uid && asset.project_id == source.project_id
            }).map(|asset| asset.path).collect::<Vec<_>>()
        } else {
            vec![]
        };
        let candidates = source.path_hint.iter().filter_map(|hint| {
            if hint.is_absolute() { Some(hint.clone()) } else { scene_path?.parent().map(|parent| parent.join(hint)) }
        }).chain(current_project_paths);
        for candidate in candidates.filter(|file| file.is_file()) {
            if file_hash(&candidate)? == source.sha256 {
                self.pin_file(&candidate, Some(&source.sha256))?;
                return Ok(cached);
            }
        }
        Err(format!("原修订不可用：{}。请选择相同内容的 PLY，或替换修订", source.name))
    }

    pub fn preview_model(&self, source: &SceneSource, scene_path: Option<&Path>, crop: Option<LocalCrop>) -> Result<PreviewModel, String> {
        if let Some(crop) = crop {
            crop.validate()?;
        }
        let original = self.resolve_source(source, scene_path)?;
        self.preview_file(&original, crop, Some(&source.sha256))
    }

    pub fn preview_file(&self, original: &Path, crop: Option<LocalCrop>, sha: Option<&str>) -> Result<PreviewModel, String> {
        let ply = GaussianPly::open(original)?;
        let full_bounds = inspect_ply_bounds(original.to_str().ok_or("模型路径无法用 UTF-8 表示")?)?;
        let path = if crop.is_some() || ply.needs_conversion() || (sha.is_some() && ply.info.sh_degree < 2) {
            let cache = self.root.join("scene-previews");
            fs::create_dir_all(&cache).map_err(file_error)?;
            let hash = match sha { Some(sha) => sha.to_owned(), None => file_hash(original)? };
            let key = digest(serde_json::to_vec(&(hash, crop)).map_err(|e| e.to_string())?);
            let path = cache.join(format!("{key}.ply"));
            if !path.exists() {
                if let Err(error) = scene_export::preview(ply, crop, &path) {
                    if !path.exists() {
                        return Err(error);
                    }
                }
            }
            path
        } else {
            original.to_path_buf()
        };
        let model = GaussianPly::open(&path)?.info;
        Ok(PreviewModel { path, full_bounds, model })
    }

    pub fn list_references_for_project_item(
        &self,
        project_dir: &Path,
        model_id: Option<&str>,
        run_id: Option<&str>,
    ) -> Result<AssetReferenceImpact, String> {
        let project = project_dir.canonicalize().map_err(file_error)?;
        let project_db = Connection::open_with_flags(project.join("project.db"), OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| format!("打开项目数据库失败: {e}"))?;
        let resolved_model_id = if let Some(id) = model_id {
            id.to_owned()
        } else if let Some(run) = run_id {
            let run_path = project.join("training").join(run);
            let config = crate::training::dataset::read_train_config_map(&run_path)?;
            config.get("versionId").and_then(|v| v.as_str()).unwrap_or_default().to_owned()
        } else {
            return Err("缺少模型或训练记录标识".into());
        };
        if resolved_model_id.is_empty() {
            return Ok(AssetReferenceImpact { target_name: run_id.unwrap_or("").into(), scenes: vec![], total_bytes: 0, unpinned_bytes: 0 });
        }
        let row: Option<(String, String, Option<String>)> = project_db
            .query_row(
                "SELECT name, ply_path, model_uid FROM model_versions WHERE id = ?1",
                params![resolved_model_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(db_error)?;
        let Some((name, recorded_ply, model_uid)) = row else {
            return Ok(AssetReferenceImpact { target_name: resolved_model_id, scenes: vec![], total_bytes: 0, unpinned_bytes: 0 });
        };
        let project_uid = get_project_setting(&project_db, "project_uid")
            .unwrap_or_else(|| digest(project.to_string_lossy().as_bytes()));
        let asset_id = model_uid.map(|uid| digest(format!("{project_uid}\0{uid}")));
        let ply_path = project_model_path(&project, Path::new(&recorded_ply));
        let current_sha = if ply_path.is_file() { file_hash(&ply_path).ok() } else { None };
        let current_bytes = if ply_path.is_file() { fs::metadata(&ply_path).map(|m| m.len()).unwrap_or(0) } else { 0 };
        self.query_reference_impact(&name, asset_id.as_deref(), current_sha.as_deref(), current_bytes)
    }

    pub fn list_references_for_asset(&self, asset_id: &str) -> Result<AssetReferenceImpact, String> {
        let asset = self.list_assets_with_visibility(true)?.into_iter().find(|a| a.id == asset_id)
            .ok_or("找不到指定模型资产")?;
        let current_sha = if asset.path.is_file() { file_hash(&asset.path).ok() } else { None };
        let current_bytes = asset.info.map(|i| i.bytes).unwrap_or(0);
        self.query_reference_impact(&asset.name, Some(asset_id), current_sha.as_deref(), current_bytes)
    }

    fn query_reference_impact(
        &self,
        target_name: &str,
        asset_id: Option<&str>,
        current_sha: Option<&str>,
        current_bytes: u64,
    ) -> Result<AssetReferenceImpact, String> {
        let db = self.connect()?;
        let mut stmt = db.prepare(
            "SELECT r.scene_id, s.name, s.path, r.node_id, r.sha256, COALESCE(a.bytes, 0)
             FROM scene_refs r
             JOIN scenes s ON s.scene_id = r.scene_id
             LEFT JOIN asset_revisions a ON a.revision_id = r.revision_id
             WHERE (?1 IS NOT NULL AND a.asset_id = ?1) OR (?2 IS NOT NULL AND r.sha256 = ?2)
             ORDER BY s.updated_at DESC",
        ).map_err(db_error)?;
        let rows = stmt.query_map(params![asset_id, current_sha], |row| {
            let sha: String = row.get(4)?;
            let bytes = row.get::<_, i64>(5)?.max(0) as u64;
            let bytes = if bytes > 0 { bytes } else if current_sha == Some(sha.as_str()) { current_bytes } else { 0 };
            Ok(SceneReferenceInfo {
                scene_id: row.get(0)?,
                scene_name: row.get(1)?,
                scene_path: PathBuf::from(row.get::<_, String>(2)?),
                node_id: row.get(3)?,
                sha256: sha,
                bytes,
                pinned: false,
            })
        }).map_err(db_error)?;
        let mut scenes = Vec::new();
        let mut seen_shas = HashMap::<String, (u64, bool)>::new();
        for row in rows {
            let mut item = row.map_err(db_error)?;
            let pinned = self.pinned_path(&item.sha256).map(|p| p.is_file()).unwrap_or(false);
            item.pinned = pinned;
            seen_shas.entry(item.sha256.clone()).or_insert((item.bytes, pinned));
            scenes.push(item);
        }
        let total_bytes = seen_shas.values().map(|(b, _)| *b).sum();
        let unpinned_bytes = seen_shas.values().filter(|(_, pinned)| !*pinned).map(|(b, _)| *b).sum();
        Ok(AssetReferenceImpact { target_name: target_name.to_owned(), scenes, total_bytes, unpinned_bytes })
    }

    pub fn preserve_path_if_referenced(&self, path: &Path) -> Result<Option<String>, String> {
        if !path.is_file() {
            return Ok(None);
        }
        let sha = file_hash(path)?;
        let db = self.connect()?;
        let referenced: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM scene_refs WHERE sha256 = ?1)",
            params![sha],
            |row| row.get(0),
        ).map_err(db_error)?;
        if !referenced {
            return Ok(None);
        }
        let pinned = self.pinned_path(&sha)?;
        if !pinned.is_file() {
            self.pin_file(path, Some(&sha))?;
        }
        Ok(Some(sha))
    }

    pub fn check_scene_updates(&self, sources: &[SceneSource]) -> Result<Vec<SourceUpdateInfo>, String> {
        let assets = self.list_assets_with_visibility(true)?;
        let mut updates = Vec::new();
        for source in sources {
            let matched = assets.iter().find(|asset| {
                asset.id == source.asset_id
                    || (source.project_id.is_some() && source.model_uid.is_some()
                        && asset.project_id == source.project_id && asset.model_uid == source.model_uid)
            });
            let Some(asset) = matched else { continue };
            let Some(info) = asset.info else { continue };
            let Ok(current_sha) = file_hash(&asset.path) else { continue };
            if current_sha != source.sha256 {
                updates.push(SourceUpdateInfo {
                    revision_id: source.revision_id.clone(),
                    latest_asset_id: asset.id.clone(),
                    latest_name: asset.project_name.as_ref().map_or_else(|| asset.name.clone(), |p| format!("{p} · {}", asset.name)),
                    latest_steps: asset.steps,
                    latest_point_count: info.point_count,
                    latest_bytes: info.bytes,
                    latest_updated_at: asset.updated_at.clone(),
                });
            }
        }
        Ok(updates)
    }

    pub fn model_thumbnail(&self, path: &Path) -> Result<PathBuf, String> {
        let canonical = fs::canonicalize(path).map_err(file_error)?;
        let meta = fs::metadata(&canonical).map_err(file_error)?;
        let mtime = meta.modified().ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let cache_key = digest(format!("{}\0{}\0{mtime}", canonical.display(), meta.len()));
        let dir = self.root.join("thumbnails");
        fs::create_dir_all(&dir).map_err(file_error)?;
        let out = dir.join(format!("{cache_key}.png"));
        if out.is_file() {
            return Ok(out);
        }
        render_ply_thumbnail(&canonical, &out)?;
        Ok(out)
    }
}

fn render_ply_thumbnail(ply_path: &Path, dest: &Path) -> Result<(), String> {
    const W: usize = 320;
    const H: usize = 180;
    const MAX_SAMPLES: usize = 60_000;
    let ply = GaussianPly::open(ply_path)?;
    let total = ply.info.point_count;
    if total == 0 {
        return Err("模型没有顶点".into());
    }
    let stride = (total / MAX_SAMPLES).max(1);
    let mut samples = Vec::with_capacity(total.min(MAX_SAMPLES));
    let mut idx = 0usize;
    ply.rows(|row| {
        if idx % stride == 0 {
            let x = row[ply.core[0]];
            let y = row[ply.core[1]];
            let z = row[ply.core[2]];
            let op = 1.0 / (1.0 + (-row[ply.core[10]]).exp());
            let sh = |v: f32| (0.5 + 0.28209479 * v).clamp(0.0, 1.0);
            let r = sh(row[ply.core[11]]);
            let g = sh(row[ply.core[12]]);
            let b = sh(row[ply.core[13]]);
            if op > 0.04 {
                samples.push(([x, y, z], [r, g, b], op));
            }
        }
        idx += 1;
        Ok(())
    })?;
    if samples.is_empty() {
        return Err("模型没有可见顶点".into());
    }
    let n = samples.len() as f32;
    let mut mean = [0.0f32; 3];
    for (p, _, _) in &samples {
        mean[0] += p[0]; mean[1] += p[1]; mean[2] += p[2];
    }
    mean[0] /= n; mean[1] /= n; mean[2] /= n;
    let mut dists: Vec<f32> = samples.iter().map(|(p, _, _)| {
        let dx = p[0] - mean[0];
        let dy = p[1] - mean[1];
        let dz = p[2] - mean[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }).collect();
    dists.sort_by(|a, b| a.total_cmp(b));
    let radius = dists[(dists.len() * 9 / 10).min(dists.len() - 1)].max(1e-3);

    // Isometric camera basis looking at mean from (+0.65, +0.45, +0.85)
    let yaw = 0.65f32;
    let pitch = 0.42f32;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let forward = [sy * cp, sp, cy * cp];
    let right = [cy, 0.0, -sy];
    let up = [
        forward[1] * right[2] - forward[2] * right[1],
        forward[2] * right[0] - forward[0] * right[2],
        forward[0] * right[1] - forward[1] * right[0],
    ];
    let scale = (H as f32 * 0.42) / radius;
    let mut projected: Vec<(f32, i32, i32, [f32; 3], f32)> = Vec::with_capacity(samples.len());
    for (p, rgb, op) in samples {
        let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        let depth = d[0] * forward[0] + d[1] * forward[1] + d[2] * forward[2];
        let sx = (W as f32 * 0.5) + (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) * scale;
        let sy_px = (H as f32 * 0.5) - (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) * scale;
        let px = sx.round() as i32;
        let py = sy_px.round() as i32;
        if px >= -1 && px <= W as i32 && py >= -1 && py <= H as i32 {
            projected.push((depth, px, py, rgb, op));
        }
    }
    // Paint back-to-front (smallest depth first along forward = toward camera).
    projected.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut buf = vec![[15.0f32 / 255.0, 23.0 / 255.0, 42.0 / 255.0]; W * H];
    for (_, px, py, rgb, op) in projected {
        let alpha = (op * 0.72).clamp(0.05, 0.85);
        for dy in -1..=1 {
            let yy = py + dy;
            if yy < 0 || yy >= H as i32 { continue; }
            for dx in -1..=1 {
                let xx = px + dx;
                if xx < 0 || xx >= W as i32 { continue; }
                let w = if dx == 0 && dy == 0 { alpha } else { alpha * 0.32 };
                let cell = &mut buf[yy as usize * W + xx as usize];
                cell[0] = cell[0] * (1.0 - w) + rgb[0] * w;
                cell[1] = cell[1] * (1.0 - w) + rgb[1] * w;
                cell[2] = cell[2] * (1.0 - w) + rgb[2] * w;
            }
        }
    }

    let mut img = image::RgbaImage::new(W as u32, H as u32);
    for (i, pixel) in img.pixels_mut().enumerate() {
        let c = buf[i];
        *pixel = image::Rgba([
            (c[0].clamp(0.0, 1.0) * 255.0) as u8,
            (c[1].clamp(0.0, 1.0) * 255.0) as u8,
            (c[2].clamp(0.0, 1.0) * 255.0) as u8,
            255,
        ]);
    }
    let parent = dest.parent().ok_or("无效缩略图路径")?;
    let mut temp = TempOutput::new(parent)?;
    img.write_to(&mut temp.file, image::ImageFormat::Png).map_err(|e| format!("写出缩略图失败：{e}"))?;
    temp.file.sync_all().map_err(file_error)?;
    if let Err(err) = temp.publish_new(dest) {
        if !dest.is_file() {
            return Err(err);
        }
    }
    Ok(())
}

fn project_model_path(dir: &Path, recorded: &Path) -> PathBuf {
    if !recorded.is_absolute() {
        return dir.join(recorded);
    }
    if recorded.starts_with(dir) && recorded.is_file() {
        return recorded.to_path_buf();
    }
    let components: Vec<_> = recorded.components().collect();
    if let Some(index) = components.iter().rposition(|component| component.as_os_str() == "models") {
        let relative = &components[index..];
        if relative.iter().all(|component| matches!(component, Component::Normal(_))) {
            let candidate = relative.iter().fold(dir.to_path_buf(), |base, component| base.join(component));
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    recorded.to_path_buf()
}

fn file_hash(path: &Path) -> Result<String, String> {
    let mut input = BufReader::new(File::open(path).map_err(file_error)?);
    hash_stream(&mut input, &mut std::io::sink()).map(|(hash, _)| hash)
}

fn hash_stream(input: &mut impl Read, output: &mut impl Write) -> Result<(String, u64), String> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 128 * 1024];
    let mut total = 0;
    loop {
        let read = input.read(&mut buffer).map_err(file_error)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output.write_all(&buffer[..read]).map_err(file_error)?;
        total += read as u64;
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_store::{SceneDocument, SceneNode};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new(label: &str) -> Self {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("studio-cat-{label}-{}-{now}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }

    fn write_sample_ply(path: &Path, offset: f32) {
        let mut f = File::create(path).unwrap();
        writeln!(
            f,
            "ply\nformat ascii 1.0\nelement vertex 3\n\
             property float x\nproperty float y\nproperty float z\n\
             property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
             property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
             property float opacity\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nend_header"
        ).unwrap();
        for p in [[0.0 + offset, 0.0, 0.0], [1.0 + offset, 0.5, -0.5], [-0.5 + offset, 1.0, 0.5]] {
            writeln!(f, "{} {} {} -2 -2 -2 1 0 0 0 3 0.2 0.4 0.6", p[0], p[1], p[2]).unwrap();
        }
    }

    #[test]
    fn preserve_path_if_referenced_and_impact_reporting() {
        let scratch = Scratch::new("preserve");
        let ply = scratch.0.join("model.ply");
        let unreferenced = scratch.0.join("unused.ply");
        write_sample_ply(&ply, 0.0);
        write_sample_ply(&unreferenced, 10.0);
        let store = SceneStore { root: scratch.0.join("workbench") };
        let asset = store.register_asset(&ply, Some(r#"{"sceneId":"s0","sources":[{"name":"a"}]}"#)).unwrap();
        assert!(asset.provenance.is_some());

        // Unreferenced file must not be copied.
        assert!(store.preserve_path_if_referenced(&unreferenced).unwrap().is_none());

        let sha = file_hash(&ply).unwrap();
        let source = SceneSource {
            asset_id: asset.id.clone(),
            revision_id: "rev-1".into(),
            sha256: sha.clone(),
            name: "测试模型".into(),
            project_id: None,
            model_uid: None,
            path_hint: Some(ply.clone()),
        };
        let doc = SceneDocument {
            schema_version: 1, scene_id: "scene-ref".into(), name: "测试场景".into(), reference_node_id: None,
            sources: vec![source],
            nodes: vec![SceneNode {
                id: "n1".into(), revision_id: "rev-1".into(), name: "节点1".into(),
                position: [0.0; 3], rotation_xyzw: [0.0, 0.0, 0.0, 1.0], scale: 1.0,
                visible: true, locked: false, crop_local: None,
            }],
            camera: None,
        };
        store.save(doc, &scratch.0.join("test.3dgscene"), None).unwrap();

        let impact = store.list_references_for_asset(&asset.id).unwrap();
        assert_eq!(impact.scenes.len(), 1);
        assert_eq!(impact.scenes[0].scene_name, "测试场景");
        assert!(!impact.scenes[0].pinned);
        assert!(impact.unpinned_bytes > 0);

        // Preserving copies the referenced bytes into workbench/revisions/<sha>.ply.
        let preserved = store.preserve_path_if_referenced(&ply).unwrap();
        assert_eq!(preserved.as_deref(), Some(sha.as_str()));
        let impact_after = store.list_references_for_asset(&asset.id).unwrap();
        assert!(impact_after.scenes[0].pinned);
        assert_eq!(impact_after.unpinned_bytes, 0);
    }

    #[test]
    fn model_thumbnail_generates_and_caches_png() {
        let scratch = Scratch::new("thumb");
        let ply = scratch.0.join("thumb.ply");
        write_sample_ply(&ply, 0.0);
        let store = SceneStore { root: scratch.0.join("workbench") };
        let thumb1 = store.model_thumbnail(&ply).unwrap();
        assert!(thumb1.is_file());
        let bytes = fs::read(&thumb1).unwrap();
        assert!(bytes.starts_with(&[137, 80, 78, 71])); // PNG magic
        let thumb2 = store.model_thumbnail(&ply).unwrap();
        assert_eq!(thumb1, thumb2);
    }
}
