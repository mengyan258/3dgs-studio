use super::artifact::{resolve_safe_relative_path, resolve_sparse_model_files, InputManifest};
use super::resolve_geometry_run_dataset_dir;
use crate::colmap_parser::read_registered_images;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryImageRegistration {
    pub media_id: i64,
    pub batch_id: String,
    pub original_file_name: String,
    pub dataset_file_name: String,
    pub preview_path: String,
    pub status: String,
    pub model_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryRegistrationReport {
    pub run_id: String,
    pub main_model_id: String,
    pub total_images: usize,
    pub registered_count: usize,
    pub other_model_count: usize,
    pub unregistered_count: usize,
    pub not_extracted_count: usize,
    pub can_continue: bool,
    pub continuation_hint: Option<String>,
    pub warnings: Vec<String>,
    pub images: Vec<GeometryImageRegistration>,
}

pub fn load_input_manifest(run_root: &Path) -> Result<InputManifest, String> {
    let raw = std::fs::read(run_root.join("input-manifest.json"))
        .map_err(|e| format!("此版本缺少可读取的输入清单，无法关联注册状态或增量续建: {e}"))?;
    let manifest: InputManifest =
        serde_json::from_slice(&raw).map_err(|e| format!("读取几何输入清单失败: {e}"))?;
    let mut ids = HashSet::new();
    let mut names = HashSet::new();
    if manifest.images.len() != manifest.image_count
        || manifest.images.iter().any(|image| {
            image.media_id <= 0
                || !ids.insert(image.media_id)
                || !names.insert(image.dataset_file_name.clone())
        })
    {
        return Err("几何输入清单中包含重复图片或数量不一致".to_string());
    }
    Ok(manifest)
}

pub fn ensure_database_quiescent(path: &Path) -> Result<(), String> {
    let mut wal = path.as_os_str().to_os_string();
    wal.push("-wal");
    if std::fs::metadata(Path::new(&wal))
        .map(|m| m.len() > 0)
        .unwrap_or(false)
    {
        return Err("几何数据库仍有未合并的写入，请先完成或关闭对应的 COLMAP 任务".to_string());
    }
    Ok(())
}

// These databases belong to completed, immutable geometry runs. Immutable mode
// avoids SQLite creating shared-memory or lock files in the source run directory.
pub fn open_geometry_database(path: &Path) -> Result<Connection, String> {
    if !path.is_file() {
        return Err("此几何版本未保留 COLMAP 特征数据库，无法增量续建".to_string());
    }
    ensure_database_quiescent(path)?;
    let absolute = std::path::absolute(path).map_err(|e| format!("定位几何数据库失败: {e}"))?;
    let text = absolute
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/");
    let text = if text.starts_with("//") {
        format!("//{text}")
    } else {
        text
    };
    let encoded: String = text
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || b"-._~/:".contains(&byte) {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect();
    Connection::open_with_flags(
        format!("file:{encoded}?mode=ro&immutable=1"),
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
    .map_err(|e| format!("打开几何数据库失败: {e}"))
}

pub fn cached_feature_names(conn: &Connection) -> Result<HashSet<String>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT i.name FROM images i
        JOIN keypoints k ON k.image_id = i.image_id
        JOIN descriptors d ON d.image_id = i.image_id",
        )
        .map_err(|e| format!("读取已有特征失败: {e}"))?;
    let rows = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(|e| format!("查询已有特征失败: {e}"))?;
    rows.collect::<Result<HashSet<_>, _>>()
        .map_err(|e| format!("解析已有特征失败: {e}"))
}

pub fn load_registration_report(
    project_dir: &Path,
    run_id: &str,
) -> Result<GeometryRegistrationReport, String> {
    let (run, dataset) = resolve_geometry_run_dataset_dir(project_dir, Some(run_id))?;
    if run.engine != "colmap" {
        return Err("注册状态与增量续建仅适用于 COLMAP 几何版本".to_string());
    }
    let run_root = Path::new(&run.output_dir);
    let manifest = load_input_manifest(run_root)?;
    let (main_dir, _) = resolve_sparse_model_files(&dataset)?;
    let main_id = main_dir
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    let main_names: HashSet<_> = read_registered_images(&main_dir)?
        .into_iter()
        .map(|c| c.name)
        .collect();
    let sparse_root = dataset.join("sparse");
    let mut membership: HashMap<String, Vec<String>> = HashMap::new();
    let mut warnings = Vec::new();
    for entry in std::fs::read_dir(&sparse_root).map_err(|e| format!("读取子模型目录失败: {e}"))?
    {
        let path = entry.map_err(|e| format!("读取子模型失败: {e}"))?.path();
        if !path.is_dir()
            || !path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .chars()
                .all(|c| c.is_ascii_digit())
        {
            continue;
        }
        let id = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        match read_registered_images(&path) {
            Ok(cameras) => {
                for camera in cameras {
                    membership.entry(camera.name).or_default().push(id.clone());
                }
            }
            Err(error) => warnings.push(format!("子模型 {id} 无法读取: {error}")),
        }
    }
    let database_path = run_root.join("raw").join("database.db");
    let cached =
        open_geometry_database(&database_path).and_then(|conn| cached_feature_names(&conn));
    let (feature_names, continuation_hint) = match cached {
        Ok(names) => (Some(names), None),
        Err(error) => {
            warnings.push(error.clone());
            (None, Some(error))
        }
    };
    let can_continue = feature_names.is_some() && main_names.len() >= 2;
    let continuation_hint = continuation_hint.or_else(|| {
        (main_names.len() < 2).then(|| "基础版本的主模型不足两张已注册图片，请新建重建".to_string())
    });
    let mut report = GeometryRegistrationReport {
        run_id: run.id,
        main_model_id: main_id.clone(),
        total_images: manifest.image_count,
        registered_count: 0,
        other_model_count: 0,
        unregistered_count: 0,
        not_extracted_count: 0,
        can_continue,
        continuation_hint,
        warnings,
        images: Vec::with_capacity(manifest.image_count),
    };
    for image in manifest.images {
        let mut model_ids = membership
            .remove(&image.dataset_file_name)
            .unwrap_or_default();
        model_ids.sort();
        let status = if main_names.contains(&image.dataset_file_name) {
            report.registered_count += 1;
            if !model_ids.contains(&main_id) {
                model_ids.push(main_id.clone());
            }
            "registered"
        } else if !model_ids.is_empty() {
            report.other_model_count += 1;
            "other_model"
        } else if feature_names
            .as_ref()
            .is_some_and(|names| !names.contains(&image.dataset_file_name))
        {
            report.not_extracted_count += 1;
            "not_extracted"
        } else {
            report.unregistered_count += 1;
            "unregistered"
        };
        let preview =
            resolve_safe_relative_path(&dataset.join("images"), &image.dataset_file_name)?;
        report.images.push(GeometryImageRegistration {
            media_id: image.media_id,
            batch_id: image.batch_id,
            original_file_name: image.original_file_name,
            dataset_file_name: image.dataset_file_name,
            preview_path: preview.to_string_lossy().to_string(),
            status: status.to_string(),
            model_ids,
        });
    }
    Ok(report)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::project_store::{
        allocate_next_geometry_run, import_project_assets, list_all_keep_media,
        materialize_keep_images_to_dir, update_geometry_run_status, ImportAssetsRequest,
    };
    use std::path::PathBuf;

    pub struct Fixture {
        pub root: PathBuf,
        pub project: PathBuf,
        pub run_id: String,
        pub run_dir: PathBuf,
        pub manifest: InputManifest,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    pub fn fixture() -> Fixture {
        let root = std::env::temp_dir().join(format!(
            "3dgs_registration_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let project = root.join("project");
        let source = root.join("source");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&source).unwrap();
        for n in 0..6 {
            image::RgbImage::from_pixel(8, 6, image::Rgb([n, 80, 120]))
                .save(source.join(format!("image{n}.png")))
                .unwrap();
        }
        import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "images".into(),
                import_mode: "copy".into(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        let (run_id, run_dir) = allocate_next_geometry_run(&project, "colmap", None, None).unwrap();
        let manifest = materialize_keep_images_to_dir(
            &project,
            &run_id,
            &run_dir.join("dataset/images"),
            None,
        )
        .unwrap();
        std::fs::write(
            run_dir.join("input-manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        for (model, indices) in [("0", vec![0, 1, 2]), ("1", vec![3])] {
            let dir = run_dir.join("dataset/sparse").join(model);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("cameras.txt"), "1 PINHOLE 8 6 10 10 4 3\n").unwrap();
            let lines: String = indices
                .iter()
                .map(|&n| {
                    format!(
                        "{} 1 0 0 0 0 0 0 1 {}\n0 0 -1\n",
                        n + 1,
                        manifest.images[n].dataset_file_name
                    )
                })
                .collect();
            std::fs::write(dir.join("images.txt"), lines).unwrap();
            std::fs::write(dir.join("points3D.txt"), "1 0 0 2 255 255 255 0\n").unwrap();
        }
        let db = Connection::open(run_dir.join("raw/database.db")).unwrap();
        db.execute_batch(
            "CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT UNIQUE);
            CREATE TABLE keypoints (image_id INTEGER PRIMARY KEY);
            CREATE TABLE descriptors (image_id INTEGER PRIMARY KEY);",
        )
        .unwrap();
        for (index, image) in manifest.images.iter().enumerate() {
            let id = (index + 1) as i64;
            db.execute(
                "INSERT INTO images VALUES (?1, ?2)",
                rusqlite::params![id, image.dataset_file_name],
            )
            .unwrap();
            if index < 5 {
                db.execute("INSERT INTO keypoints VALUES (?1)", [id])
                    .unwrap();
                db.execute("INSERT INTO descriptors VALUES (?1)", [id])
                    .unwrap();
            }
        }
        drop(db);
        update_geometry_run_status(&project, &run_id, "completed", 6, 3, 1, None, None, None);
        assert_eq!(list_all_keep_media(&project).unwrap().len(), 6);
        Fixture {
            root,
            project,
            run_id,
            run_dir,
            manifest,
        }
    }

    #[test]
    fn registration_report_distinguishes_main_submodel_failed_and_missing_features() {
        let fixture = fixture();
        let report = load_registration_report(&fixture.project, &fixture.run_id).unwrap();
        assert_eq!(
            (
                report.total_images,
                report.registered_count,
                report.other_model_count,
                report.unregistered_count,
                report.not_extracted_count
            ),
            (6, 3, 1, 1, 1)
        );
        assert!(report.can_continue);
        for (image, original) in report.images.iter().zip(&fixture.manifest.images) {
            assert_eq!(image.media_id, original.media_id);
            assert_eq!(image.batch_id, original.batch_id);
        }
        assert_eq!(report.images[3].model_ids, ["1"]);
        std::fs::remove_file(fixture.run_dir.join("raw/database.db")).unwrap();
        let report = load_registration_report(&fixture.project, &fixture.run_id).unwrap();
        assert!(!report.can_continue);
        assert_eq!(report.registered_count, 3);
        assert!(report.continuation_hint.is_some());
    }

    #[test]
    fn immutable_database_supports_unicode_spaces_and_rejects_pending_wal() {
        let fixture = fixture();
        let path = fixture.root.join("特征 # 100%.db");
        std::fs::copy(fixture.run_dir.join("raw/database.db"), &path).unwrap();
        let db = open_geometry_database(&path).unwrap();
        assert_eq!(cached_feature_names(&db).unwrap().len(), 5);
        drop(db);
        let mut wal = path.as_os_str().to_os_string();
        wal.push("-wal");
        std::fs::write(Path::new(&wal), b"pending write").unwrap();
        assert!(open_geometry_database(&path).is_err());
    }

    #[test]
    fn registration_reader_preserves_text_cameras_with_empty_observations() {
        let fixture = fixture();
        let model = fixture.root.join("empty-observations");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(
            model.join("images.txt"),
            "# COLMAP images\n1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 0 0 0 1 b.png\n\n",
        )
        .unwrap();
        assert_eq!(read_registered_images(&model).unwrap().len(), 2);
    }
}
