use super::*;
use rusqlite::OptionalExtension;
use std::collections::HashSet;

#[derive(Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum DeletionTarget {
    Media { media_ids: Vec<i64> },
    Batch { batch_id: String },
    Model { model_id: String },
    Training { run_id: String },
    Geometry { run_id: String },
}

// Staged paths are relative to the project so recovery also works after a move.
fn checked_path(project: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
    {
        return Err("删除路径无效".into());
    }
    let path = project.join(relative);
    if path.exists() {
        let resolved = path.canonicalize().map_err(|error| error.to_string())?;
        if !resolved.starts_with(project) || resolved == project {
            return Err("删除路径超出项目目录".into());
        }
    }
    Ok(path)
}

fn recover_locked(project: &Path, conn: &rusqlite::Connection) -> Result<(), String> {
    let root = project.join(".deletions");
    if !root.exists() {
        return Ok(());
    }
    if std::fs::symlink_metadata(&root)
        .map_err(|error| error.to_string())?
        .file_type()
        .is_symlink()
    {
        return Err("删除暂存目录不能是符号链接".into());
    }
    for entry in std::fs::read_dir(&root).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        if !entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            return Err("删除暂存目录包含无效条目".into());
        }
        let stage = entry.path();
        let manifest = stage.join("paths.json");
        let key = format!("deletion:{}", entry.file_name().to_string_lossy());
        let committed = get_project_setting(conn, &key).is_some();
        if manifest.exists() && !committed {
            let paths: Vec<PathBuf> = serde_json::from_slice(
                &std::fs::read(&manifest).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            for (index, relative) in paths.iter().enumerate() {
                let original = checked_path(project, relative)?;
                let staged = stage.join(index.to_string());
                if staged.exists() {
                    if original.exists() {
                        return Err("删除回滚遇到同名文件，请先检查项目目录".into());
                    }
                    std::fs::rename(staged, original).map_err(|error| error.to_string())?;
                }
            }
        }
        // Resolve and bound the recursive cleanup target before removing it.
        let resolved = stage.canonicalize().map_err(|error| error.to_string())?;
        if !resolved.starts_with(project) || resolved == project {
            return Err("删除暂存路径超出项目".into());
        }
        if let Err(error) = std::fs::remove_dir_all(resolved) {
            if committed {
                eprintln!(
                    "Deleted files await cleanup in {}: {error}",
                    stage.display()
                );
                continue;
            }
            return Err(error.to_string());
        }
        conn.execute("DELETE FROM project_settings WHERE key = ?1", params![key])
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

pub(super) fn recover_deletions(project: &Path) -> Result<(), String> {
    let _guard = ASSET_IMPORT_LOCK
        .lock()
        .map_err(|error| error.to_string())?;
    let project = project.canonicalize().map_err(|error| error.to_string())?;
    recover_locked(&project, &open_project_db(&project)?)
}

pub fn delete_project_items(project: &Path, target: DeletionTarget) -> Result<(), String> {
    let _guard = ASSET_IMPORT_LOCK
        .lock()
        .map_err(|error| error.to_string())?;
    let project = project.canonicalize().map_err(|error| error.to_string())?;
    let mut conn = open_project_db(&project)?;
    recover_locked(&project, &conn)?;
    let (target, fallback_run) = match target {
        DeletionTarget::Training { run_id } => {
            let number = run_id.strip_prefix("run_").ok_or("训练版本名称无效")?;
            if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("训练版本名称无效".into());
            }
            let run = checked_path(&project, &Path::new("training").join(run_id))?;
            let config = crate::training::dataset::read_train_config_map(&run)?;
            let model_id = config
                .get("versionId")
                .and_then(serde_json::Value::as_str)
                .ok_or("训练配置缺少模型版本")?
                .to_owned();
            (DeletionTarget::Model { model_id }, Some(run))
        }
        target => (target, None),
    };
    let tx = conn.transaction().map_err(|error| error.to_string())?;
    let mut candidates = Vec::new();
    match target {
        DeletionTarget::Model { model_id } => {
            let model = project.join("models").join(&model_id);
            if model_id.is_empty()
                || Path::new(&model_id).components().count() != 1
                || !model_id.starts_with("version_")
                || !model_id[8..].bytes().all(|byte| byte.is_ascii_digit())
            {
                return Err("模型版本名称无效".into());
            }
            let run: Option<String> = tx
                .query_row(
                    "SELECT run_dir FROM model_versions WHERE id = ?1",
                    params![model_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|error| error.to_string())?;
            let run = run
                .or_else(|| fallback_run.map(|path| path.to_string_lossy().into_owned()))
                .ok_or("模型版本不存在")?;
            tx.execute(
                "DELETE FROM model_versions WHERE id = ?1",
                params![model_id],
            )
            .map_err(|error| error.to_string())?;
            tx.execute(
                "DELETE FROM project_settings WHERE key = ?1",
                params![format!("model_initial_view:{model_id}")],
            )
            .map_err(|error| error.to_string())?;
            candidates.push(model.clone());
            let _ = crate::scene_store::SceneStore::default()
                .preserve_path_if_referenced(&model.join("point_cloud.ply"))?;
            let users: i64 = tx
                .query_row(
                    "SELECT COUNT(*) FROM model_versions WHERE run_dir = ?1",
                    params![run],
                    |row| row.get(0),
                )
                .map_err(|error| error.to_string())?;
            if users == 0 {
                let run = PathBuf::from(run);
                // Processed models can reference geometry runs. Only own training runs are removed.
                if let Ok(resolved) = run.canonicalize() {
                    if resolved.parent() == Some(project.join("training").as_path()) {
                        candidates.push(resolved);
                    }
                }
            }
        }
        DeletionTarget::Geometry { run_id } => {
            if run_id.trim().is_empty()
                || Path::new(&run_id).components().count() != 1
            {
                return Err("几何版本名称无效".into());
            }
            let row: Option<(String, String, i64)> = tx
                .query_row(
                    "SELECT status, output_dir, is_legacy FROM recon_runs WHERE id = ?1",
                    params![run_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()
                .map_err(|error| error.to_string())?;
            let (status, output_dir, is_legacy) = row.ok_or("几何版本不存在")?;
            if status == "running" {
                return Err("几何版本正在运行中，无法删除".into());
            }
            let recon_root = project.join("reconstruction");
            let runs_root = recon_root.join("runs");
            let legacy_root = recon_root.join("colmap");
            let raw_out = PathBuf::from(&output_dir);
            if raw_out.exists() {
                let resolved = raw_out.canonicalize().map_err(|error| error.to_string())?;
                let in_runs = runs_root
                    .canonicalize()
                    .ok()
                    .is_some_and(|rr| resolved.parent() == Some(rr.as_path()));
                let is_legacy_dir = (is_legacy != 0 || run_id == "legacy_colmap")
                    && legacy_root.canonicalize().ok().is_some_and(|lr| resolved == lr);
                if in_runs || is_legacy_dir {
                    candidates.push(resolved);
                } else {
                    return Err("几何版本目录不在受管路径内，已拒绝删除".into());
                }
            }
            tx.execute("DELETE FROM recon_runs WHERE id = ?1", params![run_id])
                .map_err(|error| error.to_string())?;

            // If deleting the active geometry run, switch to the newest remaining completed run (or clear).
            let current_active: Option<String> = tx
                .query_row(
                    "SELECT value FROM project_settings WHERE key = 'active_geometry_run_id'",
                    [],
                    |r| r.get(0),
                )
                .optional()
                .map_err(|error| error.to_string())?;
            if current_active.as_deref() == Some(run_id.as_str()) {
                let next_active: Option<String> = tx
                    .query_row(
                        "SELECT id FROM recon_runs WHERE status = 'completed' ORDER BY created_at DESC, rowid DESC LIMIT 1",
                        [],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(|error| error.to_string())?;
                if let Some(next_id) = next_active {
                    tx.execute(
                        "INSERT INTO project_settings (key, value) VALUES ('active_geometry_run_id', ?1)
                         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        params![next_id],
                    )
                    .map_err(|error| error.to_string())?;
                } else {
                    tx.execute(
                        "DELETE FROM project_settings WHERE key = 'active_geometry_run_id'",
                        [],
                    )
                    .map_err(|error| error.to_string())?;
                }
            }
        }
        target => {
            let (ids, batch) = match target {
                DeletionTarget::Media { media_ids } => (media_ids, None),
                DeletionTarget::Batch { batch_id } => {
                    let mut statement = tx
                        .prepare("SELECT id FROM media_items WHERE batch_id = ?1")
                        .map_err(|error| error.to_string())?;
                    let ids = statement
                        .query_map(params![batch_id], |row| row.get(0))
                        .map_err(|error| error.to_string())?
                        .collect::<Result<Vec<i64>, _>>()
                        .map_err(|error| error.to_string())?;
                    (ids, Some(batch_id))
                }
                _ => unreachable!(),
            };
            let deleted_at = now_iso();
            for id in ids.into_iter().collect::<HashSet<_>>() {
                let (path, mode): (String, String) = tx.query_row(
                    "SELECT m.file_path, b.import_mode FROM media_items m JOIN batches b ON b.id = m.batch_id WHERE m.id = ?1",
                    params![id], |row| Ok((row.get(0)?, row.get(1)?))).map_err(|error| error.to_string())?;
                tx.execute("DELETE FROM media_items WHERE id = ?1", params![id])
                    .map_err(|error| error.to_string())?;
                // Capture provenance stays as history, so importing the same
                // package again cannot bring the photo back silently.
                tx.execute(
                    "UPDATE capture_frames SET deleted_at = ?2 WHERE media_id = ?1 AND deleted_at IS NULL",
                    params![id, deleted_at],
                )
                .map_err(|error| error.to_string())?;
                let remaining: i64 = tx
                    .query_row(
                        "SELECT COUNT(*) FROM media_items WHERE file_path = ?1",
                        params![path],
                        |row| row.get(0),
                    )
                    .map_err(|error| error.to_string())?;
                let path = PathBuf::from(path);
                // Extracted video frames are project-owned even for referenced videos.
                if remaining == 0
                    && (mode != "reference" || path.starts_with(project.join("assets/extracted")))
                {
                    if path.exists() && !path.is_file() {
                        return Err("素材记录指向目录，删除已取消".into());
                    }
                    candidates.push(path);
                }
            }
            if let Some(batch) = batch {
                let (path, mode): (String, String) = tx
                    .query_row(
                        "SELECT local_path, import_mode FROM batches WHERE id = ?1",
                        params![batch],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .map_err(|error| error.to_string())?;
                let path = PathBuf::from(path);
                // Images have been handled individually. Remove the owned source video as well.
                if mode != "reference" && path.is_file() {
                    candidates.push(path);
                }
                tx.execute("DELETE FROM batches WHERE id = ?1", params![batch])
                    .map_err(|error| error.to_string())?;
                tx.execute(
                    "UPDATE capture_sessions SET deleted_at = ?2 WHERE batch_id = ?1 AND deleted_at IS NULL",
                    params![batch, deleted_at],
                )
                .map_err(|error| error.to_string())?;
            }
        }
    }
    let mut paths = Vec::new();
    for path in candidates {
        if !path.exists() {
            continue;
        }
        let absolute = path.canonicalize().map_err(|error| error.to_string())?;
        let relative = absolute
            .strip_prefix(&project)
            .map_err(|_| "文件不在项目内，删除已取消")?;
        if !matches!(
            relative.iter().next().and_then(|part| part.to_str()),
            Some("assets" | "models" | "training" | "reconstruction")
        ) {
            return Err("只能删除项目的素材、模型、训练和几何重建文件".into());
        }
        if relative.iter().next().and_then(|part| part.to_str()) == Some("reconstruction") {
            let comps: Vec<&str> = relative.iter().filter_map(|c| c.to_str()).collect();
            let valid_geo = matches!(comps.as_slice(), ["reconstruction", "colmap"])
                || matches!(comps.as_slice(), ["reconstruction", "runs", _]);
            if !valid_geo {
                return Err("只能删除单个受管几何版本目录".into());
            }
        }
        checked_path(&project, relative)?;
        paths.push(relative.to_path_buf());
    }
    paths.sort();
    paths.dedup();
    let id = format!(
        "{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos()
    );
    let root = project.join(".deletions");
    std::fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    // Reject a redirected staging root before moving any files.
    if root.canonicalize().map_err(|error| error.to_string())? != root {
        return Err("删除暂存目录路径无效".into());
    }
    let stage = root.join(&id);
    std::fs::create_dir(&stage).map_err(|error| error.to_string())?;
    let result = (|| {
        std::fs::write(
            stage.join("paths.tmp"),
            serde_json::to_vec(&paths).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        std::fs::rename(stage.join("paths.tmp"), stage.join("paths.json"))
            .map_err(|error| error.to_string())?;
        for (index, relative) in paths.iter().enumerate() {
            std::fs::rename(
                checked_path(&project, relative)?,
                stage.join(index.to_string()),
            )
            .map_err(|error| error.to_string())?;
        }
        tx.execute(
            "INSERT INTO project_settings (key, value) VALUES (?1, 'committed')",
            params![format!("deletion:{id}")],
        )
        .map_err(|error| error.to_string())?;
        tx.commit().map_err(|error| error.to_string())
    })();
    let cleanup = recover_locked(&project, &conn);
    result?;
    cleanup
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "studio_delete_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&root).unwrap();
            Self(root.canonicalize().unwrap())
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let temp = std::env::temp_dir().canonicalize().unwrap();
            assert!(self.0.starts_with(&temp) && self.0 != temp);
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn media_and_batch_deletion_preserve_references_and_frozen_inputs() {
        let fixture = Fixture::new();
        for mode in ["copy", "reference"] {
            let project = fixture.0.join(mode);
            let source = fixture.0.join(format!("{mode}_source"));
            std::fs::create_dir_all(&project).unwrap();
            std::fs::create_dir_all(&source).unwrap();
            for name in ["a.png", "b.png"] {
                image::RgbImage::new(2, 2).save(source.join(name)).unwrap();
            }
            let batch = import_project_assets(
                ImportAssetsRequest {
                    project_dir: project.to_string_lossy().into_owned(),
                    source_type: "images".into(),
                    import_mode: mode.into(),
                    source_path: source.to_string_lossy().into_owned(),
                    batch_name: None,
                },
                |_| {},
            )
            .unwrap();
            let frozen = project.join("models/version_001/input-dataset");
            std::fs::create_dir_all(&frozen).unwrap();
            std::fs::copy(source.join("a.png"), frozen.join("a.png")).unwrap();
            let items = list_batch_media(&project.to_string_lossy(), &batch.id).unwrap();
            delete_project_items(
                &project,
                DeletionTarget::Media {
                    media_ids: vec![items[0].id],
                },
            )
            .unwrap();
            assert_eq!(
                list_batch_media(&project.to_string_lossy(), &batch.id)
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(Path::new(&items[0].file_path).exists(), mode == "reference");
            delete_project_items(
                &project,
                DeletionTarget::Batch {
                    batch_id: batch.id.clone(),
                },
            )
            .unwrap();
            assert!(list_batch_media(&project.to_string_lossy(), &batch.id)
                .unwrap()
                .is_empty());
            assert!(source.join("a.png").is_file());
            assert!(source.join("b.png").is_file());
            assert!(frozen.join("a.png").is_file());
        }
    }

    #[test]
    fn training_version_without_model_registration_can_be_deleted() {
        let fixture = Fixture::new();
        let run = fixture.0.join("training/run_001");
        let model = fixture.0.join("models/version_001");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(
            run.join("train_config.json"),
            br#"{"versionId":"version_001"}"#,
        )
        .unwrap();
        delete_project_items(
            &fixture.0,
            DeletionTarget::Training {
                run_id: "run_001".into(),
            },
        )
        .unwrap();
        assert!(!run.exists());
        assert!(!model.exists());
    }

    #[test]
    fn model_deletion_cleans_its_files_and_preserves_geometry() {
        let fixture = Fixture::new();
        let project = &fixture.0;
        let model = project.join("models/version_001");
        let run = project.join("training/run_001");
        let geometry = project.join("reconstruction/runs/geo_001");
        for path in [&model, &run, &geometry] {
            std::fs::create_dir_all(path).unwrap();
        }
        let ply = model.join("point_cloud.ply");
        std::fs::write(&ply, b"model").unwrap();
        register_model_version(
            project,
            "version_001",
            "V1",
            "brush-native",
            &run,
            &ply,
            100,
            None,
            Some("geo_001"),
            None,
            None,
            None,
        )
        .unwrap();
        delete_project_items(
            project,
            DeletionTarget::Model {
                model_id: "version_001".into(),
            },
        )
        .unwrap();
        assert!(!model.exists());
        assert!(!run.exists());
        assert!(geometry.is_dir());
        let count: i64 = open_project_db(project)
            .unwrap()
            .query_row("SELECT COUNT(*) FROM model_versions", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn interrupted_deletion_rolls_back_or_finishes_after_database_commit() {
        let fixture = Fixture::new();
        let project = &fixture.0;
        let conn = open_project_db(project).unwrap();
        for committed in [false, true] {
            let original = project.join("assets/images/a.png");
            std::fs::create_dir_all(original.parent().unwrap()).unwrap();
            std::fs::write(&original, b"image").unwrap();
            let stage = project.join(".deletions/test");
            std::fs::create_dir_all(&stage).unwrap();
            std::fs::write(stage.join("paths.json"), br#"["assets/images/a.png"]"#).unwrap();
            std::fs::rename(&original, stage.join("0")).unwrap();
            if committed {
                conn.execute("INSERT INTO project_settings (key, value) VALUES ('deletion:test', 'committed')", []).unwrap();
            }
            recover_locked(project, &conn).unwrap();
            assert_eq!(original.exists(), !committed);
            assert!(!stage.exists());
        }
        assert!(checked_path(project, Path::new("../outside")).is_err());
    }

    #[test]
    fn delete_geometry_run_switches_active_and_rejects_running() {
        let fixture = Fixture::new();
        let project = &fixture.0;
        let conn = open_project_db(project).unwrap();

        let run1_dir = project.join("reconstruction/runs/geo_001_colmap");
        let run2_dir = project.join("reconstruction/runs/geo_002_vggt");
        let running_dir = project.join("reconstruction/runs/geo_003_colmap");
        std::fs::create_dir_all(&run1_dir).unwrap();
        std::fs::create_dir_all(&run2_dir).unwrap();
        std::fs::create_dir_all(&running_dir).unwrap();

        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
             VALUES ('geo_001_colmap', 'colmap', 'colmap', 'completed', 10, ?1, 0, '2026-01-01T00:00:00Z')",
            params![run1_dir.to_string_lossy().to_string()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
             VALUES ('geo_002_vggt', 'vggt', 'vggt', 'completed', 10, ?1, 0, '2026-01-02T00:00:00Z')",
            params![run2_dir.to_string_lossy().to_string()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
             VALUES ('geo_003_colmap', 'colmap', 'colmap', 'running', 10, ?1, 0, '2026-01-03T00:00:00Z')",
            params![running_dir.to_string_lossy().to_string()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO project_settings (key, value) VALUES ('active_geometry_run_id', 'geo_002_vggt')",
            [],
        )
        .unwrap();

        // Running geometry run must be rejected.
        assert!(delete_project_items(
            project,
            DeletionTarget::Geometry {
                run_id: "geo_003_colmap".into(),
            },
        )
        .is_err());
        assert!(running_dir.is_dir());

        // Deleting active completed run removes its directory and switches active to geo_001_colmap.
        delete_project_items(
            project,
            DeletionTarget::Geometry {
                run_id: "geo_002_vggt".into(),
            },
        )
        .unwrap();
        assert!(!run2_dir.exists());
        assert!(run1_dir.is_dir());
        let active = get_project_setting(&conn, "active_geometry_run_id");
        assert_eq!(active.as_deref(), Some("geo_001_colmap"));
    }
}
