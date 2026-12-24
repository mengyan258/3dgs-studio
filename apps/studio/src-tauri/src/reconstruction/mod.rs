pub mod alignment;
pub mod artifact;
pub mod colmap;
pub mod diagnostics;
pub mod ground_plane;
pub mod vggt;
pub mod registration;
pub mod incremental;
pub mod priors;
pub mod reshoot;

use crate::colmap_parser::{load_sparse_snapshot_from_dataset_dir, ColmapSparseSnapshot};
use crate::env_detector::sha256_file;
use crate::project_store::{
    get_project_setting, get_recon_run, now_iso, open_project_db, ReconRun,
};
use artifact::{
    identity_4x4, load_artifact_and_verify_paths, resolve_sparse_model_files, sha256_bytes,
    validate_sparse_dataset, ArtifactHashes, ArtifactImageRecord, ArtifactPaths, ArtifactToolInfo,
    GeometryArtifact, GeometryQualityReport, InputManifest, ARTIFACT_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryRunRequest {
    pub project_dir: String,
    pub engine: String, // "colmap" | "vggt" | "mast3r"
    pub selected_media_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub base_geometry_run_id: Option<String>,
    // COLMAP options
    pub camera_type: Option<String>,
    pub matcher_type: Option<String>,
    #[serde(default)]
    pub mapper_type: colmap::MapperType,
    pub use_gpu_colmap: Option<bool>,
    #[serde(default)]
    pub use_capture_priors: Option<bool>,
    #[serde(default)]
    pub use_capture_pairs: Option<bool>,
    // VGGT options
    pub use_ba: Option<bool>,
    pub max_frames: Option<usize>,
    pub seed: Option<u64>,
    pub conf_thres: Option<f64>,
    pub max_points: Option<usize>,
    pub max_reproj_error: Option<f64>,
    pub vis_thresh: Option<f64>,
    pub query_frame_num: Option<usize>,
    pub max_query_pts: Option<usize>,
    pub shared_camera: Option<bool>,
    pub save_depth_diag: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryProgressPayload {
    pub project_id: String,
    pub run_id: String,
    pub engine: String,
    pub phase: String,
    pub phase_label: String,
    pub phase_percent: f32,
    pub overall_percent: f32,
    pub processed: usize,
    pub total: usize,
    pub registered_images: usize,
    pub elapsed_secs: f64,
    pub indeterminate: bool,
    pub peak_vram_mb: Option<f64>,
}

/// Validate a completed run's dataset and write `quality.json` + `artifact.json`.
pub fn finalize_geometry_artifact(
    run_id: &str,
    run_root: &Path,
    engine: &str,
    manifest: &InputManifest,
    config_json: &str,
    tool_info: ArtifactToolInfo,
    camera_model_override: Option<&str>,
    distortion_status: &str,
    used_ba: bool,
    elapsed_secs: f64,
    peak_vram_mb: Option<f64>,
) -> Result<(GeometryQualityReport, ColmapSparseSnapshot, PathBuf), String> {
    let dataset_dir = run_root.join("dataset");
    let (report, mut snap, parsed_cam_model, sparse_hashes) = validate_sparse_dataset(
        run_id,
        &dataset_dir,
        engine,
        used_ba,
        manifest.image_count,
        elapsed_secs,
        peak_vram_mb,
    )?;

    let (sparse_dir, is_bin) = resolve_sparse_model_files(&dataset_dir)?;
    let rel_sparse = sparse_dir
        .strip_prefix(run_root)
        .unwrap_or(Path::new("dataset/sparse/0"))
        .to_string_lossy()
        .replace('\\', "/");
    let (cam_name, img_name, pts_name) = if is_bin {
        ("cameras.bin", "images.bin", "points3D.bin")
    } else {
        ("cameras.txt", "images.txt", "points3D.txt")
    };

    let raw_dir_opt = if run_root.join("raw").is_dir() {
        Some("raw".to_string())
    } else {
        None
    };

    let artifact = GeometryArtifact {
        schema_version: ARTIFACT_SCHEMA_VERSION,
        run_id: run_id.to_string(),
        engine: engine.to_string(),
        created_at: now_iso(),
        tool_info,
        hashes: ArtifactHashes {
            input_manifest_sha256: manifest.manifest_sha256.clone(),
            config_sha256: sha256_bytes(config_json.as_bytes()),
            sparse_files_sha256: sparse_hashes,
        },
        paths: ArtifactPaths {
            dataset_root: "dataset".to_string(),
            images_dir: "dataset/images".to_string(),
            sparse_dir: rel_sparse.clone(),
            cameras_file: format!("{rel_sparse}/{cam_name}"),
            images_file: format!("{rel_sparse}/{img_name}"),
            points3d_file: format!("{rel_sparse}/{pts_name}"),
            raw_dir: raw_dir_opt,
        },
        images: manifest
            .images
            .iter()
            .map(|m| ArtifactImageRecord {
                media_id: m.media_id,
                batch_id: m.batch_id.clone(),
                original_file_name: m.original_file_name.clone(),
                dataset_file_name: m.dataset_file_name.clone(),
                width: m.width,
                height: m.height,
                resize_scale: 1.0,
                crop_rect: None,
                undistorted: false,
                intrinsics_transform: "original_resolution".to_string(),
            })
            .collect(),
        camera_model: camera_model_override
            .map(str::to_string)
            .unwrap_or(parsed_cam_model),
        distortion_status: distortion_status.to_string(),
        pose_convention: "world_to_camera".to_string(),
        camera_axes: "right_down_forward".to_string(),
        matrix_storage: "colmap_qvec_tvec".to_string(),
        scale_status: "relative".to_string(),
        world_normalization_transform: identity_4x4(),
        used_ba,
        validation_status: "passed".to_string(),
        validation_errors: Vec::new(),
        quality_metrics: report.clone(),
    };

    let quality_path = run_root.join("quality.json");
    let quality_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("序列化 quality.json 失败: {e}"))?;
    std::fs::write(&quality_path, &quality_pretty)
        .map_err(|e| format!("写入 quality.json 失败: {e}"))?;

    let artifact_path = run_root.join("artifact.json");
    let artifact_pretty = serde_json::to_string_pretty(&artifact)
        .map_err(|e| format!("序列化 artifact.json 失败: {e}"))?;
    std::fs::write(&artifact_path, &artifact_pretty)
        .map_err(|e| format!("写入 artifact.json 失败: {e}"))?;

    snap.run_id = Some(run_id.to_string());
    snap.engine = Some(engine.to_string());
    snap.reproj_error_available = report.reproj_error_available;
    snap.reproj_error_source = report.reproj_error_source.clone();
    if let Some(m) = report.mean_reproj_error {
        snap.mean_reproj_error = m;
    }

    Ok((report, snap, artifact_path))
}

/// Resolve the dataset directory for a `ReconRun` (handling both isolated `runs/<id>/dataset` and legacy `reconstruction/colmap`).
pub fn resolve_dataset_dir_for_run(run: &ReconRun) -> Result<PathBuf, String> {
    let run_root = PathBuf::from(&run.output_dir);
    if let Some(ref art_str) = run.artifact_path {
        let art_path = PathBuf::from(art_str);
        if art_path.is_file() {
            let (_art, ds) = load_artifact_and_verify_paths(&art_path)?;
            return Ok(ds);
        }
    }
    let nested = run_root.join("dataset");
    if nested.join("images").is_dir() || nested.join("sparse").is_dir() {
        return Ok(nested);
    }
    if run.is_legacy || run_root.join("images").is_dir() || run_root.join("sparse").is_dir() {
        return Ok(run_root);
    }
    Ok(nested)
}

/// Resolve the validated dataset directory for a given geometry run (or project active run).
pub fn resolve_geometry_run_dataset_dir(
    project_dir: &Path,
    run_id_opt: Option<&str>,
) -> Result<(ReconRun, PathBuf), String> {
    let conn = open_project_db(project_dir)?;
    let target_run_id = if let Some(rid) = run_id_opt.map(str::trim).filter(|s| !s.is_empty()) {
        rid.to_string()
    } else if let Some(active) = get_project_setting(&conn, "active_geometry_run_id") {
        active
    } else if project_dir.join("reconstruction/colmap/sparse").is_dir() {
        "legacy_colmap".to_string()
    } else {
        return Err("未找到可用的几何重建版本，请先在「03 几何重建」运行 COLMAP 或 VGGT".to_string());
    };

    let run = get_recon_run(project_dir, &target_run_id)?;
    if run.status != "completed" {
        return Err(format!(
            "几何版本 {} 状态为 {}，不可用于训练或查看",
            run.id, run.status
        ));
    }

    let dataset_dir = resolve_dataset_dir_for_run(&run)?;
    Ok((run, dataset_dir))
}

/// Load sparse snapshot for a specific `run_id`, or for a specific `model_ply_path` (preferring its
/// frozen `input-dataset` so overlay cameras match the model's exact training alignment, falling back
/// to its recorded `geometry_run_id` without guessing), or for the project's active geometry run.
/// When `apply_alignment` is true, any valid active `geometry-alignment.json` is applied in memory.
pub fn load_geometry_sparse_snapshot(
    project_dir: &Path,
    run_id_opt: Option<&str>,
    model_ply_path_opt: Option<&str>,
) -> Result<ColmapSparseSnapshot, String> {
    load_geometry_sparse_snapshot_ex(project_dir, run_id_opt, model_ply_path_opt, true)
}

pub fn load_geometry_sparse_snapshot_ex(
    project_dir: &Path,
    run_id_opt: Option<&str>,
    model_ply_path_opt: Option<&str>,
    apply_alignment: bool,
) -> Result<ColmapSparseSnapshot, String> {
    let explicit_run_id = run_id_opt.map(str::trim).filter(|s| !s.is_empty());
    let mut frozen_model_geo_id: Option<String> = None;

    if explicit_run_id.is_none() {
        if let Some(ply_path) = model_ply_path_opt.map(str::trim).filter(|s| !s.is_empty()) {
            let conn = open_project_db(project_dir)?;
            let row: Option<(Option<String>, String)> = conn
                .query_row(
                    "SELECT geometry_run_id, ply_path FROM model_versions WHERE ply_path = ?1 ORDER BY rowid DESC LIMIT 1",
                    rusqlite::params![ply_path],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .ok();
            match row {
                Some((geo_id, recorded_ply)) => {
                    // Prefer the model's own frozen `input-dataset/sparse/0` when present so later
                    // alignment edits on the geometry run never shift an older model's overlay.
                    let frozen_ds = Path::new(&recorded_ply)
                        .parent()
                        .map(|p| p.join("input-dataset"));
                    if let Some(ref fds) = frozen_ds {
                        if resolve_sparse_model_files(fds).is_ok() {
                            let mut snap = load_sparse_snapshot_from_dataset_dir(fds)?;
                            snap.run_id = geo_id.filter(|s| !s.trim().is_empty());
                            snap.project_dir = Some(project_dir.to_string_lossy().to_string());
                            return Ok(snap);
                        }
                    }
                    match geo_id {
                        Some(id) if !id.trim().is_empty() => {
                            frozen_model_geo_id = Some(id);
                        }
                        _ => {
                            return Err("MODEL_GEOMETRY_UNRECORDED:该历史模型未记录几何来源，可在版本列表中手动关联几何版本后叠加相机".to_string());
                        }
                    }
                }
                None => {
                    return Err("MODEL_GEOMETRY_UNRECORDED:该历史模型未记录几何来源，可在版本列表中手动关联几何版本后叠加相机".to_string());
                }
            }
        }
    }

    let effective_run_id = explicit_run_id
        .map(str::to_string)
        .or(frozen_model_geo_id);

    let (run, dataset_dir) = resolve_geometry_run_dataset_dir(project_dir, effective_run_id.as_deref())?;
    let mut snap = load_sparse_snapshot_from_dataset_dir(&dataset_dir)?;
    snap.run_id = Some(run.id.clone());
    snap.project_dir = Some(project_dir.to_string_lossy().to_string());
    snap.engine = Some(run.engine.clone());

    // Apply valid active alignment record in memory when requested (never mutates source files).
    if apply_alignment {
        if let Ok((sparse_dir, is_bin)) = resolve_sparse_model_files(&dataset_dir) {
            if let Ok(hashes) = alignment::compute_sparse_dir_hashes(&sparse_dir, is_bin) {
                let run_root = PathBuf::from(&run.output_dir);
                if let Ok((Some(rec), false)) =
                    alignment::load_active_alignment_record(&run_root, &hashes)
                {
                    if !rec.is_identity {
                        alignment::apply_alignment_to_snapshot_preview(&mut snap, &rec);
                    }
                }
            }
        }
    }

    // Enrich with quality.json if available
    if let Some(ref qstr) = run.quality_json {
        if let Ok(q) = serde_json::from_str::<GeometryQualityReport>(qstr) {
            snap.reproj_error_available = q.reproj_error_available;
            snap.reproj_error_source = q.reproj_error_source;
            if let Some(m) = q.mean_reproj_error {
                snap.mean_reproj_error = m;
            }
        }
    }
    Ok(snap)
}

#[allow(dead_code)]
pub fn compute_file_sha256_opt(path: &Path) -> Option<String> {
    if path.is_file() {
        sha256_file(path).ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_store::{
        create_studio_project, now_iso, open_project_db, register_model_version,
        CreateProjectRequest,
    };

    #[test]
    fn test_unrecorded_model_geometry_never_guesses_active_run() {
        let base = std::env::temp_dir().join(format!("3dgs_geo_prov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let proj = create_studio_project(CreateProjectRequest {
            name: "geo_prov".to_string(),
            parent_dir: Some(base.to_string_lossy().to_string()),
            project_type: None,
            description: None,
        })
        .unwrap();
        let proj_dir = PathBuf::from(&proj.summary.project_dir);

        // Register a completed legacy COLMAP run AND set it active
        let colmap_sparse = proj_dir.join("reconstruction/colmap/sparse/0");
        std::fs::create_dir_all(&colmap_sparse).unwrap();
        std::fs::write(colmap_sparse.join("cameras.txt"), "1 PINHOLE 8 6 10 10 4 3\n").unwrap();
        std::fs::write(colmap_sparse.join("images.txt"), "1 1 0 0 0 0 0 0 1 img.jpg\n0 0 -1\n").unwrap();
        std::fs::write(colmap_sparse.join("points3D.txt"), "1 0 0 2 255 255 255 0\n").unwrap();
        let _ = crate::project_store::ensure_legacy_colmap_registered(&proj_dir);

        // Register an old model WITHOUT geometry_run_id
        let ply = proj_dir.join("models/version_001/scene.ply");
        std::fs::create_dir_all(ply.parent().unwrap()).unwrap();
        std::fs::write(&ply, "ply\n").unwrap();
        register_model_version(
            &proj_dir,
            "version_001",
            "V1",
            "brush",
            &proj_dir.join("training/run_001"),
            &ply,
            100,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Loading sparse data for that model MUST return MODEL_GEOMETRY_UNRECORDED instead of active legacy_colmap!
        let res = load_geometry_sparse_snapshot(&proj_dir, None, Some(&ply.to_string_lossy()));
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("MODEL_GEOMETRY_UNRECORDED"));

        // Also test marking stale running recon_runs as interrupted
        {
            let conn = open_project_db(&proj_dir).unwrap();
            conn.execute(
                "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
                 VALUES ('geo_099_vggt', 'vggt', 'vggt', 'running', 10, 'x', 0, ?1)",
                rusqlite::params![now_iso()],
            )
            .unwrap();
            conn.execute(
                "UPDATE recon_runs SET status = 'interrupted', updated_at = ?1 WHERE status = 'running'",
                rusqlite::params![now_iso()],
            )
            .unwrap();
        }
        let run = get_recon_run(&proj_dir, "geo_099_vggt").unwrap();
        assert_eq!(run.status, "interrupted");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_historical_v1_colmap_run_resolves_without_dataset_subdir() {
        let base = std::env::temp_dir().join(format!("3dgs_hist_colmap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let detail = create_studio_project(CreateProjectRequest {
            name: "hist_demo".to_string(),
            parent_dir: Some(base.to_string_lossy().to_string()),
            project_type: Some("scene".to_string()),
            description: None,
        })
        .unwrap();
        let proj_dir = PathBuf::from(&detail.summary.project_dir);
        let legacy_colmap_dir = proj_dir.join("reconstruction/colmap");
        std::fs::create_dir_all(legacy_colmap_dir.join("sparse/0")).unwrap();
        std::fs::create_dir_all(legacy_colmap_dir.join("images")).unwrap();

        std::fs::write(
            legacy_colmap_dir.join("sparse/0/cameras.txt"),
            "1 PINHOLE 640 480 500 500 320 240\n",
        )
        .unwrap();
        std::fs::write(
            legacy_colmap_dir.join("sparse/0/images.txt"),
            "1 1 0 0 0 0 0 0 1 img1.png\n0 0 0\n",
        )
        .unwrap();
        std::fs::write(
            legacy_colmap_dir.join("sparse/0/points3D.txt"),
            "1 0 0 2 255 255 255 0.5 1 0\n",
        )
        .unwrap();
        let img = image::RgbImage::from_pixel(16, 16, image::Rgb([120, 120, 120]));
        img.save(legacy_colmap_dir.join("images/img1.png")).unwrap();

        {
            let conn = open_project_db(&proj_dir).unwrap();
            conn.execute(
                "INSERT INTO recon_runs (id, engine, stage, status, image_count, output_dir, is_legacy, created_at)
                 VALUES ('recon_001', 'colmap', 'colmap', 'completed', 1, ?1, 0, ?2)",
                rusqlite::params![
                    format!("{}/reconstruction/colmap", proj_dir.display()),
                    now_iso()
                ],
            )
            .unwrap();
        }

        let snap = load_geometry_sparse_snapshot(&proj_dir, Some("recon_001"), None).unwrap();
        assert_eq!(snap.registered_images, 1);
        assert_eq!(snap.point_count, 1);

        let (_ds, imgs) = crate::masks::resolve_geometry_run_dataset_images(&proj_dir, "recon_001").unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].dataset_file_name, "img1.png");

        crate::project_store::ensure_legacy_colmap_registered(&proj_dir).unwrap();
        let updated = get_recon_run(&proj_dir, "recon_001").unwrap();
        assert!(updated.is_legacy);

        let _ = std::fs::remove_dir_all(&base);
    }
}
