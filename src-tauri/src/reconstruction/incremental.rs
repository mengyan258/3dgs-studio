use super::artifact::{
    assign_unique_dataset_filenames, resolve_safe_relative_path, resolve_sparse_model_files,
    sha256_bytes, InputManifest,
};
use super::registration::{
    cached_feature_names, ensure_database_quiescent, load_input_manifest, open_geometry_database,
};
use super::resolve_geometry_run_dataset_dir;
use crate::colmap_parser::read_registered_images;
use crate::env_detector::sha256_file;
use crate::project_store::{list_all_keep_media, now_iso};
use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub struct IncrementalPlan {
    pub manifest: InputManifest,
    pub feature_names: Vec<String>,
    pub reused_feature_count: usize,
    pub feature_list: PathBuf,
    pub image_list: PathBuf,
    pub match_list: PathBuf,
    pub pair_count: usize,
    pub seed_dir: PathBuf,
    pub pruned_seed_dir: PathBuf,
    pub excluded_seed_list: Option<PathBuf>,
}

pub fn validate_base_run(project_dir: &Path, base_id: &str) -> Result<(), String> {
    let (run, dataset) = resolve_geometry_run_dataset_dir(project_dir, Some(base_id))?;
    if run.engine != "colmap" {
        return Err("仅支持从已完成的 COLMAP 版本增量续建".to_string());
    }
    load_input_manifest(Path::new(&run.output_dir))?;
    let (sparse, _) = resolve_sparse_model_files(&dataset)?;
    if read_registered_images(&sparse)?.len() < 2 {
        return Err("基础版本的主模型不足两张已注册图片，请新建重建".to_string());
    }
    let conn = open_geometry_database(&Path::new(&run.output_dir).join("raw/database.db"))?;
    cached_feature_names(&conn)?;
    Ok(())
}

pub fn write_new_image_pairs(
    images: &[String],
    new_images: &[String],
    destination: &Path,
) -> Result<usize, String> {
    let new_set: HashSet<_> = new_images.iter().collect();
    let mut writer = BufWriter::new(
        std::fs::File::create(destination).map_err(|e| format!("创建增量匹配列表失败: {e}"))?,
    );
    let mut count = 0;
    for new_name in new_images {
        for other in images {
            if new_name == other || (new_set.contains(other) && new_name > other) {
                continue;
            }
            if new_name.chars().any(char::is_whitespace) || other.chars().any(char::is_whitespace) {
                return Err(
                    "输入图片名含有空白字符，无法生成可靠的增量匹配列表，请先重命名并重新导入"
                        .to_string(),
                );
            }
            writeln!(writer, "{new_name} {other}")
                .map_err(|e| format!("写入增量匹配列表失败: {e}"))?;
            count += 1;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("保存增量匹配列表失败: {e}"))?;
    Ok(count)
}

pub fn prepare_incremental_run(
    project_dir: &Path,
    run_id: &str,
    run_dir: &Path,
    base_id: &str,
    selected_ids: Option<&[i64]>,
) -> Result<IncrementalPlan, String> {
    validate_base_run(project_dir, base_id)?;
    let (base, base_dataset) = resolve_geometry_run_dataset_dir(project_dir, Some(base_id))?;
    let base_root = Path::new(&base.output_dir);
    let previous = load_input_manifest(base_root)?;
    let old_images: HashMap<_, _> = previous
        .images
        .iter()
        .map(|image| (image.media_id, image))
        .collect();
    let (base_sparse, _) = resolve_sparse_model_files(&base_dataset)?;
    let seed_images = read_registered_images(&base_sparse)?;
    let mut items = list_all_keep_media(project_dir)?;
    if let Some(ids) = selected_ids {
        let selected: HashSet<_> = ids.iter().copied().collect();
        items.retain(|image| selected.contains(&image.id));
    }
    if items.is_empty() {
        return Err("没有保留的素材，无法继续重建".to_string());
    }
    let retained_ids: HashSet<_> = items.iter().map(|image| image.id).collect();
    let retained_old_names: HashSet<_> = previous
        .images
        .iter()
        .filter(|image| retained_ids.contains(&image.media_id))
        .map(|image| image.dataset_file_name.clone())
        .collect();
    let excluded_seed_names: Vec<_> = seed_images
        .iter()
        .filter(|image| !retained_old_names.contains(&image.name))
        .map(|image| image.name.clone())
        .collect();
    if seed_images.len() - excluded_seed_names.len() < 2 {
        return Err("排除后基础主模型不足两张已注册照片，请恢复部分照片或使用新建重建".to_string());
    }
    let raw = run_dir.join("raw");
    let images_dir = run_dir.join("dataset/images");
    std::fs::create_dir_all(&raw).map_err(|e| format!("创建增量工作目录失败: {e}"))?;
    std::fs::create_dir_all(&images_dir).map_err(|e| format!("创建增量图像目录失败: {e}"))?;
    let source_db = base_root.join("raw/database.db");
    ensure_database_quiescent(&source_db)?;
    let metadata =
        std::fs::metadata(&source_db).map_err(|e| format!("读取基础数据库信息失败: {e}"))?;
    let modified = metadata
        .modified()
        .map_err(|e| format!("读取数据库修改时间失败: {e}"))?;
    let target_db = raw.join("database.db");
    std::fs::copy(&source_db, &target_db).map_err(|e| format!("复制基础特征数据库失败: {e}"))?;
    let after = std::fs::metadata(&source_db).map_err(|e| format!("复核基础数据库失败: {e}"))?;
    ensure_database_quiescent(&source_db)?;
    if after.len() != metadata.len() || after.modified().ok() != Some(modified) {
        return Err("基础数据库在复制过程中发生变化，请稍后重试".to_string());
    }
    let conn = open_geometry_database(&target_db)?;
    let check: String = conn
        .query_row("PRAGMA quick_check", [], |row| row.get(0))
        .map_err(|e| format!("校验数据库快照失败: {e}"))?;
    if check != "ok" {
        return Err(format!("基础数据库快照损坏: {check}"));
    }
    let cached = cached_feature_names(&conn)?;
    let mut statement = conn
        .prepare("SELECT name FROM images")
        .map_err(|e| format!("读取旧图像名称失败: {e}"))?;
    let mut used_names: HashSet<String> = statement
        .query_map([], |row| row.get::<_, String>(0))
        .map_err(|e| format!("查询旧图像名称失败: {e}"))?
        .map(|name| name.map(|name| name.to_ascii_lowercase()))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("解析旧图像名称失败: {e}"))?;
    drop(statement);
    drop(conn);

    // Old image names and IDs must match the copied database and seed model exactly.
    // Reserve names even for excluded old inputs to avoid reusing their database keys.
    used_names.extend(
        previous
            .images
            .iter()
            .map(|image| image.dataset_file_name.to_ascii_lowercase()),
    );
    let mut manifest_images = Vec::with_capacity(items.len());
    for item in items {
        if let Some(old) = old_images.get(&item.id) {
            let source =
                resolve_safe_relative_path(&base_dataset.join("images"), &old.dataset_file_name)?;
            let target = resolve_safe_relative_path(&images_dir, &old.dataset_file_name)?;
            std::fs::copy(&source, &target)
                .map_err(|e| format!("复制基础版本图片 {} 失败: {e}", old.original_file_name))?;
            if sha256_file(&target)? != old.sha256 {
                return Err(format!(
                    "基础版本图片 {} 已发生变化，不能复用旧特征，请新建重建",
                    old.original_file_name
                ));
            }
            manifest_images.push((*old).clone());
        } else {
            let assigned = assign_unique_dataset_filenames(&[(
                item.id,
                item.batch_id.clone(),
                item.file_name.clone(),
            )]);
            let (mut name, mut stem) = assigned.into_iter().next().unwrap();
            let extension = Path::new(&name)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("jpg")
                .to_string();
            let original_stem = stem.clone();
            let mut attempt = 0;
            while !used_names.insert(name.to_ascii_lowercase()) {
                attempt += 1;
                stem = format!("{original_stem}_m{}_{}", item.id, attempt);
                name = format!("{stem}.{extension}");
            }
            let target = resolve_safe_relative_path(&images_dir, &name)?;
            std::fs::copy(&item.file_path, &target)
                .map_err(|e| format!("复制补拍图片 {} 失败: {e}", item.file_name))?;
            let (width, height) = image::image_dimensions(&target)
                .map_err(|e| format!("读取补拍图片尺寸失败: {e}"))?;
            let sha256 = sha256_file(&target)?;
            manifest_images.push(super::artifact::InputManifestImage {
                media_id: item.id,
                batch_id: item.batch_id,
                original_file_name: item.file_name,
                dataset_file_name: name,
                dataset_stem: stem,
                source_path: item.file_path,
                frame_index: item.frame_index,
                timestamp_secs: item.timestamp_secs,
                width,
                height,
                sha256,
                sharpness_score: item.sharpness_score,
                dhash: item.dhash,
            });
        }
    }
    let hash_input: String = manifest_images
        .iter()
        .map(|image| {
            format!(
                "{}:{}:{}\n",
                image.media_id, image.dataset_file_name, image.sha256
            )
        })
        .collect();
    let manifest = InputManifest {
        schema_version: 1,
        run_id: run_id.to_string(),
        created_at: now_iso(),
        image_count: manifest_images.len(),
        manifest_sha256: sha256_bytes(hash_input.as_bytes()),
        images: manifest_images,
    };
    let names: Vec<_> = manifest
        .images
        .iter()
        .map(|image| image.dataset_file_name.clone())
        .collect();
    let feature_names: Vec<_> = names
        .iter()
        .filter(|name| !cached.contains(*name))
        .cloned()
        .collect();
    let feature_list = raw.join("new-images.txt");
    let image_list = raw.join("selected-images.txt");
    std::fs::write(&feature_list, feature_names.join("\n"))
        .map_err(|e| format!("保存新增图像列表失败: {e}"))?;
    std::fs::write(&image_list, names.join("\n"))
        .map_err(|e| format!("保存保留图像列表失败: {e}"))?;
    let match_list = raw.join("new-image-pairs.txt");
    let pair_count = write_new_image_pairs(&names, &feature_names, &match_list)?;
    let seed_dir = raw.join("seed-model");
    std::fs::create_dir_all(&seed_dir).map_err(|e| format!("创建起始模型目录失败: {e}"))?;
    for file in [
        "cameras.bin",
        "images.bin",
        "points3D.bin",
        "rigs.bin",
        "frames.bin",
        "cameras.txt",
        "images.txt",
        "points3D.txt",
        "rigs.txt",
        "frames.txt",
    ] {
        let source = base_sparse.join(file);
        if source.is_file() {
            std::fs::copy(source, seed_dir.join(file))
                .map_err(|e| format!("复制起始模型失败: {e}"))?;
        }
    }
    let excluded_seed_list = if excluded_seed_names.is_empty() {
        None
    } else {
        let path = raw.join("excluded-seed-images.txt");
        std::fs::write(&path, excluded_seed_names.join("\n"))
            .map_err(|e| format!("保存排除相机列表失败: {e}"))?;
        Some(path)
    };
    let pruned_seed_dir = raw.join("seed-filtered");
    if excluded_seed_list.is_some() {
        std::fs::create_dir_all(&pruned_seed_dir)
            .map_err(|e| format!("创建筛选起始模型目录失败: {e}"))?;
    }
    Ok(IncrementalPlan {
        reused_feature_count: names.len() - feature_names.len(),
        manifest,
        feature_names,
        feature_list,
        image_list,
        match_list,
        pair_count,
        seed_dir,
        pruned_seed_dir,
        excluded_seed_list,
    })
}

#[cfg(test)]
mod tests {
    use super::super::registration::tests::fixture;
    use super::*;
    use crate::project_store::{
        allocate_next_geometry_run, batch_update_media_status, import_project_assets,
        update_geometry_run_status, ImportAssetsRequest,
    };

    #[test]
    fn continuation_reuses_names_filters_seed_and_matches_only_uncached_images() {
        let fixture = fixture();
        let original_db = std::fs::read(fixture.run_dir.join("raw/database.db")).unwrap();
        let original_seed =
            std::fs::read(fixture.run_dir.join("dataset/sparse/0/images.txt")).unwrap();
        batch_update_media_status(
            &fixture.project.to_string_lossy(),
            &[fixture.manifest.images[2].media_id],
            "excluded",
        )
        .unwrap();
        let source = fixture.root.join("reshoot");
        std::fs::create_dir_all(&source).unwrap();
        image::RgbImage::from_pixel(8, 6, image::Rgb([90, 80, 120]))
            .save(source.join("new.png"))
            .unwrap();
        import_project_assets(
            ImportAssetsRequest {
                project_dir: fixture.project.to_string_lossy().into_owned(),
                source_type: "images".into(),
                import_mode: "copy".into(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        let (id, dir) = allocate_next_geometry_run(&fixture.project, "colmap", None, None).unwrap();
        let plan =
            prepare_incremental_run(&fixture.project, &id, &dir, &fixture.run_id, None).unwrap();
        assert_eq!(plan.manifest.image_count, 6);
        assert_eq!(plan.reused_feature_count, 4);
        assert_eq!(plan.feature_names.len(), 2); // One missing old extraction plus the reshoot.
        assert_eq!(plan.pair_count, 9); // 2*4 new-old plus one new-new, no old-old.
        assert_eq!(
            std::fs::read_to_string(plan.excluded_seed_list.unwrap()).unwrap(),
            fixture.manifest.images[2].dataset_file_name
        );
        for old in &fixture.manifest.images {
            if let Some(kept) = plan
                .manifest
                .images
                .iter()
                .find(|image| image.media_id == old.media_id)
            {
                assert_eq!(kept.dataset_file_name, old.dataset_file_name);
                assert_eq!(kept.sha256, old.sha256);
            }
        }
        assert_eq!(
            std::fs::read(fixture.run_dir.join("raw/database.db")).unwrap(),
            original_db
        );
        assert_eq!(
            std::fs::read(fixture.run_dir.join("dataset/sparse/0/images.txt")).unwrap(),
            original_seed
        );
        let conn = open_geometry_database(&dir.join("raw/database.db")).unwrap();
        assert_eq!(cached_feature_names(&conn).unwrap().len(), 5);
    }

    #[test]
    fn continuation_rejects_modified_frozen_images_and_insufficient_seed() {
        let fixture = fixture();
        let (id, dir) = allocate_next_geometry_run(&fixture.project, "colmap", None, None).unwrap();
        std::fs::write(
            fixture
                .run_dir
                .join("dataset/images")
                .join(&fixture.manifest.images[0].dataset_file_name),
            b"changed",
        )
        .unwrap();
        assert!(
            prepare_incremental_run(&fixture.project, &id, &dir, &fixture.run_id, None)
                .err()
                .unwrap()
                .contains("已发生变化")
        );
        batch_update_media_status(
            &fixture.project.to_string_lossy(),
            &[
                fixture.manifest.images[0].media_id,
                fixture.manifest.images[1].media_id,
            ],
            "excluded",
        )
        .unwrap();
        assert!(
            prepare_incremental_run(&fixture.project, &id, &dir, &fixture.run_id, None)
                .err()
                .unwrap()
                .contains("不足两张")
        );
    }

    #[test]
    fn continuation_skips_cached_work_and_reserves_names_from_earlier_generations() {
        let fixture = fixture();
        let database = fixture.run_dir.join("raw/database.db");
        let conn = rusqlite::Connection::open(&database).unwrap();
        conn.execute("INSERT INTO keypoints VALUES (6)", [])
            .unwrap();
        conn.execute("INSERT INTO descriptors VALUES (6)", [])
            .unwrap();
        drop(conn);
        let (id, dir) = allocate_next_geometry_run(&fixture.project, "colmap", None, None).unwrap();
        let plan =
            prepare_incremental_run(&fixture.project, &id, &dir, &fixture.run_id, None).unwrap();
        assert!(plan.feature_names.is_empty());
        assert_eq!(plan.pair_count, 0);
        let source = fixture.root.join("another-batch");
        std::fs::create_dir_all(&source).unwrap();
        image::RgbImage::new(8, 6)
            .save(source.join("new.png"))
            .unwrap();
        let batch = import_project_assets(
            ImportAssetsRequest {
                project_dir: fixture.project.to_string_lossy().into_owned(),
                source_type: "images".into(),
                import_mode: "copy".into(),
                source_path: source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        let new_item = list_all_keep_media(&fixture.project)
            .unwrap()
            .into_iter()
            .find(|item| item.batch_id == batch.id)
            .unwrap();
        let reserved_name = assign_unique_dataset_filenames(&[(
            new_item.id,
            new_item.batch_id,
            new_item.file_name,
        )])[0]
            .0
            .clone();
        let conn = rusqlite::Connection::open(&database).unwrap();
        conn.execute("INSERT INTO images VALUES (100, ?1)", [&reserved_name])
            .unwrap();
        conn.execute("INSERT INTO keypoints VALUES (100)", [])
            .unwrap();
        conn.execute("INSERT INTO descriptors VALUES (100)", [])
            .unwrap();
        drop(conn);
        let (id, dir) = allocate_next_geometry_run(&fixture.project, "colmap", None, None).unwrap();
        let plan =
            prepare_incremental_run(&fixture.project, &id, &dir, &fixture.run_id, None).unwrap();
        assert_eq!(plan.feature_names.len(), 1);
        assert_ne!(
            plan.feature_names[0], reserved_name,
            "new photo must never inherit an ancestor's cached features"
        );
        assert_eq!(plan.pair_count, 6);
    }

    // Run explicitly with a local completed COLMAP fixture and bundled executable.
    // All mutations take place in the temporary copy, including native COLMAP writes.
    #[test]
    #[ignore = "requires STUDIO_COLMAP_EXECUTABLE and STUDIO_COLMAP_FIXTURE_RUN"]
    fn native_colmap_continuation_registers_added_photo_and_removes_excluded_camera() {
        let executable = std::env::var_os("STUDIO_COLMAP_EXECUTABLE").expect("COLMAP executable");
        let source_run = PathBuf::from(
            std::env::var_os("STUDIO_COLMAP_FIXTURE_RUN").expect("completed fixture run"),
        );
        let source_manifest = load_input_manifest(&source_run).unwrap();
        let source_dataset = source_run.join("dataset");
        let (source_sparse, _) = resolve_sparse_model_files(&source_dataset).unwrap();
        let registered = read_registered_images(&source_sparse).unwrap();
        assert!(registered.len() >= 13);
        let source_db = source_run.join("raw/database.db");
        let original_hash = sha256_file(&source_db).unwrap();
        let fixture = fixture();
        let images_source = fixture.root.join("native-source");
        std::fs::create_dir_all(&images_source).unwrap();
        let selected: HashSet<_> = registered
            .iter()
            .take(12)
            .map(|image| image.name.as_str())
            .collect();
        for name in &selected {
            std::fs::copy(
                source_dataset.join("images").join(name),
                images_source.join(name),
            )
            .unwrap();
        }
        let project = fixture.root.join("native-project");
        std::fs::create_dir_all(&project).unwrap();
        import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "images".into(),
                import_mode: "copy".into(),
                source_path: images_source.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        let items = list_all_keep_media(&project).unwrap();
        let (base_id, base_dir) =
            allocate_next_geometry_run(&project, "colmap", None, None).unwrap();
        let mut manifest = source_manifest.clone();
        manifest.run_id = base_id.clone();
        manifest.images.clear();
        for item in &items {
            let mut image = source_manifest
                .images
                .iter()
                .find(|image| image.dataset_file_name == item.file_name)
                .unwrap()
                .clone();
            image.media_id = item.id;
            image.batch_id = item.batch_id.clone();
            image.source_path = item.file_path.clone();
            std::fs::copy(
                &item.file_path,
                base_dir
                    .join("dataset/images")
                    .join(&image.dataset_file_name),
            )
            .unwrap();
            manifest.images.push(image);
        }
        manifest.image_count = manifest.images.len();
        std::fs::write(
            base_dir.join("input-manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        ensure_database_quiescent(&source_db).unwrap();
        std::fs::copy(&source_db, base_dir.join("raw/database.db")).unwrap();
        let removed: Vec<_> = registered
            .iter()
            .filter(|image| !selected.contains(image.name.as_str()))
            .map(|image| image.name.clone())
            .collect();
        let remove_list = fixture.root.join("thin-seed.txt");
        std::fs::write(&remove_list, removed.join("\n")).unwrap();
        let seed = base_dir.join("dataset/sparse/0");
        std::fs::create_dir_all(&seed).unwrap();
        let run_command = |args: Vec<String>| {
            eprintln!("Native COLMAP: {}", args[0]);
            let mut command = std::process::Command::new(&executable);
            command.args(args).stdin(std::process::Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x0800_0000);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "COLMAP failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };
        let path = |path: &Path| path.to_string_lossy().into_owned();
        run_command(vec![
            "image_deleter".into(),
            "--input_path".into(),
            path(&source_sparse),
            "--output_path".into(),
            path(&seed),
            "--image_names_path".into(),
            path(&remove_list),
        ]);
        update_geometry_run_status(&project, &base_id, "completed", 12, 12, 0, None, None, None);
        batch_update_media_status(&project.to_string_lossy(), &[items[0].id], "excluded").unwrap();
        let reshoot = fixture.root.join("native-reshoot");
        std::fs::create_dir_all(&reshoot).unwrap();
        std::fs::copy(
            source_dataset.join("images").join(&registered[12].name),
            reshoot.join("added.jpg"),
        )
        .unwrap();
        import_project_assets(
            ImportAssetsRequest {
                project_dir: project.to_string_lossy().into_owned(),
                source_type: "images".into(),
                import_mode: "copy".into(),
                source_path: reshoot.to_string_lossy().into_owned(),
                batch_name: None,
            },
            |_| {},
        )
        .unwrap();
        let (id, dir) = allocate_next_geometry_run(&project, "colmap", None, None).unwrap();
        let plan = prepare_incremental_run(&project, &id, &dir, &base_id, None).unwrap();
        assert_eq!(
            (
                plan.reused_feature_count,
                plan.feature_names.len(),
                plan.pair_count
            ),
            (11, 1, 11)
        );
        let db = dir.join("raw/database.db");
        let images = dir.join("dataset/images");
        run_command(vec![
            "feature_extractor".into(),
            "--database_path".into(),
            path(&db),
            "--image_path".into(),
            path(&images),
            "--image_list_path".into(),
            path(&plan.feature_list),
            "--ImageReader.single_camera".into(),
            "0".into(),
            "--ImageReader.camera_model".into(),
            "OPENCV".into(),
            "--FeatureExtraction.use_gpu".into(),
            "0".into(),
        ]);
        run_command(vec![
            "matches_importer".into(),
            "--database_path".into(),
            path(&db),
            "--match_type".into(),
            "pairs".into(),
            "--match_list_path".into(),
            path(&plan.match_list),
            "--FeatureMatching.use_gpu".into(),
            "0".into(),
        ]);
        run_command(vec![
            "image_deleter".into(),
            "--input_path".into(),
            path(&plan.seed_dir),
            "--output_path".into(),
            path(&plan.pruned_seed_dir),
            "--image_names_path".into(),
            path(plan.excluded_seed_list.as_ref().unwrap()),
        ]);
        run_command(vec![
            "mapper".into(),
            "--database_path".into(),
            path(&db),
            "--image_path".into(),
            path(&images),
            "--input_path".into(),
            path(&plan.pruned_seed_dir),
            "--output_path".into(),
            path(&dir.join("dataset/sparse")),
            "--Mapper.image_list_path".into(),
            path(&plan.image_list),
        ]);
        let (model, _) = resolve_sparse_model_files(&dir.join("dataset")).unwrap();
        let result = read_registered_images(&model).unwrap();
        assert!(
            result
                .iter()
                .any(|image| image.name == plan.feature_names[0]),
            "added photo must register"
        );
        assert!(
            !result.iter().any(|image| image.name == items[0].file_name),
            "excluded camera must stay removed"
        );
        assert!(
            result.iter().all(|image| plan
                .manifest
                .images
                .iter()
                .any(|input| input.dataset_file_name == image.name)),
            "cached excluded images must not leak into mapper"
        );
        assert_eq!(sha256_file(&source_db).unwrap(), original_hash);
        eprintln!(
            "Native continuation verified: {} registered / {} inputs; source database unchanged",
            result.len(),
            plan.manifest.image_count
        );
    }
}
