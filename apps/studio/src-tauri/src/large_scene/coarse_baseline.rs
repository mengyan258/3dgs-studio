//! LS-P0-05: Isolated ordinary training baseline and low-cost global coarse model
//! preparation, Brush loader consistency verification, and separate F3 trial execution.

use std::path::Path;
#[cfg(any(feature = "brush-native", test))]
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::colmap_observations::ColmapObservationModel;
use super::dataset_materializer::{
    materialize_colmap_subset, DatasetRole, MaterializeSubsetRequest, MaterializedDatasetManifest,
};
use super::dataset_split::GlobalDatasetSplit;
#[cfg(feature = "brush-native")]
use super::geometry_frame::camera_center_world;

/// Configuration for the ordinary full-scene baseline run and global coarse model run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaselineAndCoarseConfig {
    pub baseline_max_resolution: u32,
    pub baseline_max_splats: u32,
    pub baseline_sh_degree: u32,
    pub baseline_iterations: u32,
    pub coarse_max_resolution: u32,
    pub coarse_max_splats: u32,
    pub coarse_sh_degree: u32,
    pub coarse_iterations: u32,
    pub coarse_max_seed_points: usize,
}

impl Default for BaselineAndCoarseConfig {
    fn default() -> Self {
        Self {
            baseline_max_resolution: 1280,
            baseline_max_splats: 1_500_000,
            baseline_sh_degree: 2,
            baseline_iterations: 3000,
            coarse_max_resolution: 768,
            coarse_max_splats: 200_000,
            coarse_sh_degree: 1,
            coarse_iterations: 1500,
            coarse_max_seed_points: 200_000,
        }
    }
}

/// Prepared isolated datasets for baseline, coarse model, and standalone evaluation.
#[derive(Debug, Clone)]
pub struct PreparedBaselineAndCoarse {
    pub baseline_manifest: MaterializedDatasetManifest,
    pub coarse_manifest: MaterializedDatasetManifest,
    pub eval_manifest: Option<MaterializedDatasetManifest>,
}

/// Prepare disposable frozen copies for baseline (train-only), coarse model (train-only
/// with stratified seed subsampling), and optional standalone eval set.
pub fn prepare_baseline_and_coarse_datasets(
    model: &ColmapObservationModel,
    split: &GlobalDatasetSplit,
    src_images_dir: &Path,
    src_masks_dir: Option<&Path>,
    work_root: &Path,
    cfg: &BaselineAndCoarseConfig,
) -> Result<PreparedBaselineAndCoarse, String> {
    let baseline_dir = work_root.join("baseline-train-dataset");
    let coarse_dir = work_root.join("coarse-train-dataset");

    let baseline_manifest = materialize_colmap_subset(&MaterializeSubsetRequest {
        role: DatasetRole::Baseline,
        input_hash: &split.input_hash,
        model,
        selected_image_ids: &split.train_image_ids,
        src_images_dir,
        src_masks_dir,
        target_dir: &baseline_dir,
        local_origin: None,
        max_seed_points: None,
        point_bounds: None,
    })?;

    let coarse_manifest = materialize_colmap_subset(&MaterializeSubsetRequest {
        role: DatasetRole::CoarseModel,
        input_hash: &split.input_hash,
        model,
        selected_image_ids: &split.train_image_ids,
        src_images_dir,
        src_masks_dir,
        target_dir: &coarse_dir,
        local_origin: None,
        max_seed_points: Some(cfg.coarse_max_seed_points),
        point_bounds: None,
    })?;

    let eval_manifest = if !split.eval_image_ids.is_empty() {
        let eval_dir = work_root.join("eval-reference-dataset");
        Some(materialize_colmap_subset(&MaterializeSubsetRequest {
            role: DatasetRole::StandaloneEval,
            input_hash: &split.input_hash,
            model,
            selected_image_ids: &split.eval_image_ids,
            src_images_dir,
            src_masks_dir,
            target_dir: &eval_dir,
            local_origin: None,
            max_seed_points: None,
            point_bounds: None,
        })?)
    } else {
        None
    };

    Ok(PreparedBaselineAndCoarse {
        baseline_manifest,
        coarse_manifest,
        eval_manifest,
    })
}

/// Verification report confirming Brush's loader ingested exact training views with zero eval leakage.
#[cfg(feature = "brush-native")]
#[derive(Debug, Clone, PartialEq)]
pub struct LoaderVerificationReport {
    pub loaded_train_views: usize,
    pub loaded_eval_views: usize,
    pub matched_image_ids: Vec<u32>,
    pub all_masked_alpha_mode: bool,
    pub warnings: Vec<String>,
}

/// Verify via `brush_engine::probe_dataset_views` that Brush loads ONLY `manifest.selected_image_ids`
/// with `eval_split_every = None` (zero secondary eval splitting and zero eval-image leakage).
#[cfg(feature = "brush-native")]
pub async fn verify_brush_loader_matches_manifest(
    model: &ColmapObservationModel,
    manifest: &MaterializedDatasetManifest,
    excluded_eval_ids: &[u32],
    max_resolution: u32,
) -> Result<LoaderVerificationReport, String> {
    let probe = brush_engine::probe_dataset_views(
        Path::new(&manifest.dataset_dir),
        max_resolution,
        None, // LS disables Brush's secondary eval_split_every splitting.
        None,
    )
    .await
    .map_err(|e| format!("Brush 数据加载探测失败: {e}"))?;

    if !probe.eval_views.is_empty() {
        return Err(format!(
            "加载器发生了非预期二次划分: eval_views={}（预期为 0）",
            probe.eval_views.len()
        ));
    }
    if probe.train_views.len() != manifest.selected_image_ids.len() {
        return Err(format!(
            "加载器训练视角数 ({}) 与清单 ({}) 不一致",
            probe.train_views.len(),
            manifest.selected_image_ids.len()
        ));
    }

    let origin = manifest.local_origin;
    let expected_centers: Vec<(u32, [f64; 3])> = manifest
        .selected_image_ids
        .iter()
        .filter_map(|id| {
            model
                .images
                .iter()
                .find(|i| i.image_id == *id)
                .and_then(|img| {
                    camera_center_world(img.qvec, img.tvec)
                        .ok()
                        .map(|c| (*id, [c[0] - origin[0], c[1] - origin[1], c[2] - origin[2]]))
                })
        })
        .collect();
    let excluded_centers: Vec<(u32, [f64; 3])> = excluded_eval_ids
        .iter()
        .filter_map(|id| {
            model
                .images
                .iter()
                .find(|i| i.image_id == *id)
                .and_then(|img| {
                    camera_center_world(img.qvec, img.tvec)
                        .ok()
                        .map(|c| (*id, [c[0] - origin[0], c[1] - origin[1], c[2] - origin[2]]))
                })
        })
        .collect();

    let mut matched_image_ids = Vec::with_capacity(probe.train_views.len());
    let mut used = vec![false; expected_centers.len()];

    for loaded in &probe.train_views {
        // Ensure loaded view does not match an excluded eval camera unless a training view shares exact coords.
        let mut best_idx = None;
        let mut best_dist = f64::INFINITY;
        for (idx, (_, ec)) in expected_centers.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let d = ((loaded.position[0] as f64 - ec[0]).powi(2)
                + (loaded.position[1] as f64 - ec[1]).powi(2)
                + (loaded.position[2] as f64 - ec[2]).powi(2))
            .sqrt();
            if d < best_dist {
                best_dist = d;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx.ok_or_else(|| "无法匹配加载器视角到清单图像".to_string())?;
        if best_dist > 1e-4 {
            // Check whether it accidentally matched an excluded eval view.
            let hit_excluded = excluded_centers.iter().find(|(_, ec)| {
                ((loaded.position[0] as f64 - ec[0]).powi(2)
                    + (loaded.position[1] as f64 - ec[1]).powi(2)
                    + (loaded.position[2] as f64 - ec[2]).powi(2))
                .sqrt()
                    <= 1e-4
            });
            return Err(format!(
                "加载器视角位置 {:?} 与清单偏差过大 (dist={best_dist:.6}, hit_excluded={:?})",
                loaded.position, hit_excluded
            ));
        }
        used[idx] = true;
        matched_image_ids.push(expected_centers[idx].0);
    }
    matched_image_ids.sort_unstable();

    let all_masked_alpha_mode = probe.train_views.iter().all(|v| v.alpha_mode == "Masked");
    if manifest.has_masks && !all_masked_alpha_mode {
        return Err("清单启用了 Mask，但 Brush 加载器未将全部视图设为 Masked 模式".to_string());
    }

    Ok(LoaderVerificationReport {
        loaded_train_views: probe.train_views.len(),
        loaded_eval_views: probe.eval_views.len(),
        matched_image_ids,
        all_masked_alpha_mode,
        warnings: probe.warnings,
    })
}

/// Separate metrics recorded for each F3 baseline or coarse model run.
#[cfg(feature = "brush-native")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IsolatedRunMetrics {
    pub role: DatasetRole,
    pub session_id: String,
    pub train_views: u32,
    pub eval_views: u32,
    pub final_iter: u32,
    pub final_splat_count: u32,
    pub elapsed_ms: u64,
    pub output_ply_path: PathBuf,
    pub ply_size_bytes: u64,
    pub device_name: Option<String>,
}

#[cfg(feature = "brush-native")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BaselineAndCoarseRunReport {
    pub baseline: IsolatedRunMetrics,
    pub coarse: IsolatedRunMetrics,
}

#[cfg(feature = "brush-native")]
async fn run_isolated_brush_session(
    role: DatasetRole,
    session_id: &str,
    dataset_dir: &Path,
    checkpoint_dir: &Path,
    output_ply_path: &Path,
    max_iterations: u32,
    max_resolution: u32,
    max_splats: u32,
    sh_degree: u32,
) -> Result<IsolatedRunMetrics, String> {
    use brush_engine::{BrushEngine, EngineEvent, EngineStatus, PreviewUpdateRequest, TrainRequest};

    let (engine, mut rx) = BrushEngine::with_channel();
    let req = TrainRequest {
        session_id: session_id.to_string(),
        dataset_dir: dataset_dir.to_path_buf(),
        checkpoint_dir: checkpoint_dir.to_path_buf(),
        output_ply_path: output_ply_path.to_path_buf(),
        max_iterations,
        max_resolution,
        max_splats,
        sh_degree,
        eval_every: max_iterations.saturating_add(1),
        eval_split_every: None,
        seed: Some(42),
        extra_args: String::new(),
        resume_config: None,
        start_iter: 0,
        eval_dataset_dir: None,
        sample_memory_every: None,
        preserve_checkpoints: false,
        checkpoint_interval: None,
    };

    engine.start(req).map_err(|e| format!("启动会话失败: {e}"))?;
    let _ = engine.set_preview_config(&PreviewUpdateRequest {
        session_id: session_id.to_string(),
        enabled: Some(false),
        max_points: None,
        max_hz: None,
        max_bytes: None,
        sh_degree: None,
    });

    let mut final_state = None;
    while let Some(ev) = rx.recv().await {
        if let EngineEvent::StateChanged { state } = ev {
            if state.session_id == session_id && state.status.is_terminal() {
                final_state = Some(state);
                break;
            }
        }
    }

    let state = final_state.ok_or_else(|| "原生训练事件流意外结束".to_string())?;
    if state.status != EngineStatus::Completed {
        return Err(format!("试验会话 {session_id} 未完成 ({:?}): {}", state.status, state.message));
    }
    let ply_size_bytes = std::fs::metadata(output_ply_path)
        .map_err(|e| format!("读取输出 PLY 失败: {e}"))?
        .len();

    Ok(IsolatedRunMetrics {
        role,
        session_id: session_id.to_string(),
        train_views: state.metrics.train_views.unwrap_or(0),
        eval_views: state.metrics.eval_views.unwrap_or(0),
        final_iter: state.metrics.iter,
        final_splat_count: state.metrics.splat_count,
        elapsed_ms: state.metrics.elapsed_ms,
        output_ply_path: output_ply_path.to_path_buf(),
        ply_size_bytes,
        device_name: state.device.and_then(|d| d.adapter_name),
    })
}

/// Execute ordinary baseline and low-cost global coarse model as two separate metered runs.
#[cfg(feature = "brush-native")]
pub async fn run_baseline_and_coarse_trials(
    prepared: &PreparedBaselineAndCoarse,
    work_root: &Path,
    cfg: &BaselineAndCoarseConfig,
) -> Result<BaselineAndCoarseRunReport, String> {
    let baseline = run_isolated_brush_session(
        DatasetRole::Baseline,
        "ls_p0_baseline",
        Path::new(&prepared.baseline_manifest.dataset_dir),
        &work_root.join("baseline-checkpoints"),
        &work_root.join("baseline.ply"),
        cfg.baseline_iterations,
        cfg.baseline_max_resolution,
        cfg.baseline_max_splats,
        cfg.baseline_sh_degree,
    )
    .await?;

    let coarse = run_isolated_brush_session(
        DatasetRole::CoarseModel,
        "ls_p0_coarse",
        Path::new(&prepared.coarse_manifest.dataset_dir),
        &work_root.join("coarse-checkpoints"),
        &work_root.join("coarse.ply"),
        cfg.coarse_iterations,
        cfg.coarse_max_resolution,
        cfg.coarse_max_splats,
        cfg.coarse_sh_degree,
    )
    .await?;

    Ok(BaselineAndCoarseRunReport { baseline, coarse })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::large_scene::colmap_observations::{
        parse_colmap_model_dir, ColmapFormatPreference,
    };
    use crate::large_scene::dataset_split::{
        build_global_dataset_split, SplitImageMeta, SplitStrategy,
    };
    use crate::large_scene::geometry_frame::SpatialFrame;
    use image::{GrayImage, ImageBuffer, Luma, RgbImage};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("3dgs_ls_p0_05_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_rgb_png(path: &Path, w: u32, h: u32, rgb: [u8; 3]) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let mut img = RgbImage::new(w, h);
        for px in img.pixels_mut() {
            *px = image::Rgb(rgb);
        }
        img.save(path).unwrap();
    }

    fn write_mask_png(path: &Path, w: u32, h: u32, keep_left_half: bool) {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let img: GrayImage = ImageBuffer::from_fn(w, h, |x, _| {
            if !keep_left_half || x < w / 2 {
                Luma([255])
            } else {
                Luma([0])
            }
        });
        img.save(path).unwrap();
    }

    fn build_synthetic_f3_fixture(root: &Path, with_masks: bool) -> (ColmapObservationModel, GlobalDatasetSplit, PathBuf, Option<PathBuf>) {
        let sparse_dir = root.join("src_sparse");
        let images_dir = root.join("src_images");
        std::fs::create_dir_all(&sparse_dir).unwrap();
        std::fs::create_dir_all(&images_dir).unwrap();

        let masks_dir = if with_masks {
            let m = root.join("src_masks");
            std::fs::create_dir_all(&m).unwrap();
            Some(m)
        } else {
            None
        };

        std::fs::write(sparse_dir.join("cameras.txt"), "7 PINHOLE 64 48 40 40 32 24\n").unwrap();
        // 4 images: 11, 42, 63 for train; 87 for eval (strictly excluded from training loaders).
        std::fs::write(
            sparse_dir.join("images.txt"),
            concat!(
                "11 1 0 0 0 0.5 0 0 7 left.png\n27 24 101\n",
                "42 1 0 0 0 -0.5 0 0 7 right.png\n17 24 101\n",
                "63 1 0 0 0 0.2 0 0 7 midleft.png\n24 24 101\n",
                "87 1 0 0 0 0 0 0 7 center_eval.png\n22 24 101\n",
            ),
        )
        .unwrap();

        // 12 sparse points spanning [-1, 1] x [-0.5, 0.5] x [3, 5] to test stratified subsampling.
        let mut pts_txt = String::from("101 -1 0 4 255 0 0 0 11 0 42 0 63 0 87 0\n");
        for idx in 1..12u64 {
            let x = -1.0 + (idx as f64) * 0.18;
            let y = if idx % 2 == 0 { 0.3 } else { -0.3 };
            let z = 3.5 + (idx as f64) * 0.1;
            pts_txt.push_str(&format!("{} {x:.3} {y:.3} {z:.3} 100 180 220 0\n", 101 + idx));
        }
        std::fs::write(sparse_dir.join("points3D.txt"), pts_txt).unwrap();

        let specs = [
            (11u32, "left.png", [220, 80, 80]),
            (42u32, "right.png", [80, 220, 80]),
            (63u32, "midleft.png", [80, 80, 220]),
            (87u32, "center_eval.png", [220, 220, 80]),
        ];
        let mut metas = Vec::new();
        for (idx, (id, name, rgb)) in specs.iter().enumerate() {
            write_rgb_png(&images_dir.join(name), 64, 48, *rgb);
            if let Some(mdir) = &masks_dir {
                let stem = Path::new(name).file_stem().unwrap().to_str().unwrap();
                write_mask_png(&mdir.join(format!("{stem}.png")), 64, 48, *id == 11);
            }
            metas.push(SplitImageMeta {
                image_id: *id,
                name: (*name).to_string(),
                batch_id: "b1".into(),
                frame_index: Some(idx as i64),
                timestamp_secs: None,
                image_sha256: format!("img_{id}"),
                mask_sha256: if with_masks { Some(format!("msk_{id}")) } else { None },
            });
        }

        let model = parse_colmap_model_dir(&sparse_dir, ColmapFormatPreference::Text).unwrap();
        let split = build_global_dataset_split(
            "geom_f3",
            with_masks.then_some("mask_1"),
            &model,
            &metas,
            &SpatialFrame::default(),
            SplitStrategy::Explicit {
                train_image_ids: vec![11, 42, 63],
                eval_image_ids: vec![87],
            },
        )
        .unwrap();

        (model, split, images_dir, masks_dir)
    }

    #[cfg(feature = "brush-native")]
    #[tokio::test]
    async fn ls_p0_05_brush_loader_loads_exact_train_views_with_zero_eval_leakage_and_masks() {
        let root = temp_dir("loader_verify");
        let (model, split, images_dir, masks_dir) = build_synthetic_f3_fixture(&root, true);
        let cfg = BaselineAndCoarseConfig {
            coarse_max_seed_points: 6,
            ..BaselineAndCoarseConfig::default()
        };

        let prep = prepare_baseline_and_coarse_datasets(
            &model,
            &split,
            &images_dir,
            masks_dir.as_deref(),
            &root.join("trials"),
            &cfg,
        )
        .unwrap();

        // Baseline keeps all 12 points; coarse model stratifies down to 6 seed points.
        assert_eq!(prep.baseline_manifest.point_count, 12);
        assert_eq!(prep.coarse_manifest.point_count, 6);
        assert_eq!(prep.baseline_manifest.selected_image_ids, vec![11, 42, 63]);
        assert_eq!(prep.coarse_manifest.selected_image_ids, vec![11, 42, 63]);
        assert!(prep.baseline_manifest.has_masks);

        // Verify Brush's real loader loads ONLY [11, 42, 63] with eval_views == 0 and Masked mode.
        let report_base = verify_brush_loader_matches_manifest(
            &model,
            &prep.baseline_manifest,
            &split.eval_image_ids,
            cfg.baseline_max_resolution,
        )
        .await
        .unwrap();
        assert_eq!(report_base.loaded_train_views, 3);
        assert_eq!(report_base.loaded_eval_views, 0);
        assert_eq!(report_base.matched_image_ids, vec![11, 42, 63]);
        assert!(report_base.all_masked_alpha_mode);

        let report_coarse = verify_brush_loader_matches_manifest(
            &model,
            &prep.coarse_manifest,
            &split.eval_image_ids,
            cfg.coarse_max_resolution,
        )
        .await
        .unwrap();
        assert_eq!(report_coarse.loaded_train_views, 3);
        assert_eq!(report_coarse.loaded_eval_views, 0);
        assert_eq!(report_coarse.matched_image_ids, vec![11, 42, 63]);

        // Demonstrate that enabling eval_split_every causes Brush to split training views into eval!
        let secondary_probe = brush_engine::probe_dataset_views(
            Path::new(&prep.coarse_manifest.dataset_dir),
            cfg.coarse_max_resolution,
            Some(2),
            None,
        )
        .await
        .unwrap();
        assert!(!secondary_probe.eval_views.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "brush-native")]
    #[tokio::test]
    #[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
    async fn ls_p0_05_f3_separate_baseline_and_coarse_gpu_trials() {
        let root = temp_dir("gpu_f3");
        let (model, split, images_dir, _masks_dir) = build_synthetic_f3_fixture(&root, false);
        let cfg = BaselineAndCoarseConfig {
            baseline_max_resolution: 64,
            baseline_max_splats: 500,
            baseline_sh_degree: 2,
            baseline_iterations: 40,
            coarse_max_resolution: 48,
            coarse_max_splats: 200,
            coarse_sh_degree: 1,
            coarse_iterations: 30,
            coarse_max_seed_points: 6,
        };

        let prep = prepare_baseline_and_coarse_datasets(
            &model,
            &split,
            &images_dir,
            None,
            &root.join("trials"),
            &cfg,
        )
        .unwrap();

        let report = run_baseline_and_coarse_trials(&prep, &root.join("runs"), &cfg)
            .await
            .unwrap();

        assert_eq!(report.baseline.train_views, 3);
        assert_eq!(report.baseline.eval_views, 0);
        assert_eq!(report.baseline.final_iter, 40);
        assert!(report.baseline.ply_size_bytes > 0);

        assert_eq!(report.coarse.train_views, 3);
        assert_eq!(report.coarse.eval_views, 0);
        assert_eq!(report.coarse.final_iter, 30);
        assert!(report.coarse.ply_size_bytes > 0);
        assert!(report.coarse.final_splat_count <= cfg.coarse_max_splats);

        let _ = std::fs::remove_dir_all(&root);
    }
}
