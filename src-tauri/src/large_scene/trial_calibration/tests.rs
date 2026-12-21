use super::*;

#[test]
fn ls_p0_08_budget_calibration_and_low_confidence_gaps() {
    let gpu_missing = GpuProbeInfo {
        nvidia_smi_ok: false,
        gpu_name: None,
        driver_version: None,
        vram_total_mb: None,
        vram_free_mb: None,
        platform_supported_for_vggt: false,
    };
    let hw_cubecl_only = build_hardware_budget_summary(
        &gpu_missing,
        Some("Apple M2".to_string()),
        Some("Metal".to_string()),
        None,
        None,
    );
    assert_eq!(hw_cubecl_only.budget_source, "cubecl-only");
    assert!(hw_cubecl_only.usable_vram_budget_bytes.is_none());

    let hw_user = build_hardware_budget_summary(&gpu_missing, None, None, None, Some(8192));
    assert_eq!(hw_user.budget_source, "user-budget");
    let margin: u64 = hw_user
        .reserved_margin_bytes
        .as_deref()
        .unwrap()
        .parse()
        .unwrap();
    // max(1 GiB, 20% of 8 GiB) = 1.6 GiB
    assert!(margin > 1024 * 1024 * 1024);

    let gpu_8g = GpuProbeInfo {
        nvidia_smi_ok: true,
        gpu_name: Some("RTX 4060".to_string()),
        driver_version: Some("560.0".to_string()),
        vram_total_mb: Some(8192.0),
        vram_free_mb: Some(7168.0),
        platform_supported_for_vggt: true,
    };
    let hw_nv = build_hardware_budget_summary(&gpu_8g, None, None, None, None);
    assert_eq!(hw_nv.budget_source, "nvidia-smi");
    let usable: u64 = hw_nv
        .usable_vram_budget_bytes
        .as_deref()
        .unwrap()
        .parse()
        .unwrap();

    // Low-coverage trial (tested 100k vs target 1.2M) must be tagged `calibrated-low`.
    let (est_low, _, conf_low, notes_low) = estimate_calibrated_peak_vram(
        100_000,
        Some(450 * 1024 * 1024),
        None,
        1_200_000,
        2,
        Some(usable),
        true,
    );
    assert!(est_low.is_some());
    assert_eq!(conf_low, "calibrated-low");
    assert!(notes_low.contains("100000"));

    // High-coverage trial (tested 900k vs target 1.2M) is `calibrated-high`.
    let (_, _, conf_high, _) = estimate_calibrated_peak_vram(
        900_000,
        Some(2_200 * 1024 * 1024),
        None,
        1_200_000,
        2,
        Some(usable),
        true,
    );
    assert_eq!(conf_high, "calibrated-high");
}

#[cfg(feature = "brush-native")]
#[tokio::test]
#[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
async fn ls_p0_08_f3_two_block_sequential_gpu_trials_and_calibration() {
    use crate::project_store::{create_studio_project, open_project_db, CreateProjectRequest};
    use image::{ImageBuffer, Rgb};
    use std::sync::Arc;

    let n = TRIAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("3dgs_ls_p0_08_gpu_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let detail = create_studio_project(CreateProjectRequest {
        name: "ls_p0_08_gpu_f3".to_string(),
        parent_dir: Some(root.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: Some(String::new()),
    })
    .unwrap();
    let proj_dir = PathBuf::from(&detail.summary.project_dir);

    let geo_id = "colmap_f3";
    let ds_dir = proj_dir.join("reconstruction").join(geo_id).join("dataset");
    let images_dir = ds_dir.join("images");
    let sparse_dir = ds_dir.join("sparse").join("0");
    std::fs::create_dir_all(&images_dir).unwrap();
    std::fs::create_dir_all(&sparse_dir).unwrap();

    std::fs::write(
        sparse_dir.join("cameras.txt"),
        "7 PINHOLE 64 48 40 40 32 24\n",
    )
    .unwrap();
    // 5 training views + 1 eval view observing a grid of 3D points across X=[-1.2, 1.2], Y=[-0.6, 0.6], Z=3.8
    let mut pts_txt = String::new();
    let mut img_obs: Vec<Vec<(f64, f64, u64)>> = vec![Vec::new(); 6];
    let cam_txs = [0.8, 0.35, 0.0, -0.35, -0.8, 0.05];
    let mut pid = 100u64;
    for gx in 0..7 {
        for gy in 0..5 {
            pid += 1;
            let wx = -1.2 + (gx as f64) * 0.4;
            let wy = -0.6 + (gy as f64) * 0.3;
            let wz = 3.8;
            let r = ((gx * 35 + 40) % 255) as u8;
            let g = ((gy * 50 + 50) % 255) as u8;
            let b = (((gx + gy) * 25 + 60) % 255) as u8;
            let mut track_str = String::new();
            for (ci, &tx) in cam_txs.iter().enumerate() {
                let u = 40.0 * ((wx + tx) / wz) + 32.0;
                let v = 40.0 * (wy / wz) + 24.0;
                if (0.0..64.0).contains(&u) && (0.0..48.0).contains(&v) {
                    let feat_idx = img_obs[ci].len();
                    img_obs[ci].push((u, v, pid));
                    let img_id = [11u32, 22, 33, 42, 63, 87][ci];
                    track_str.push_str(&format!(" {img_id} {feat_idx}"));
                }
            }
            pts_txt.push_str(&format!(
                "{pid} {wx:.3} {wy:.3} {wz:.3} {r} {g} {b} 0{track_str}\n"
            ));
        }
    }
    std::fs::write(sparse_dir.join("points3D.txt"), pts_txt).unwrap();

    let img_defs = [
        (11u32, "cam0_left.png", 0.8),
        (22u32, "cam1_midl.png", 0.35),
        (33u32, "cam2_center.png", 0.0),
        (42u32, "cam3_midr.png", -0.35),
        (63u32, "cam4_right.png", -0.8),
        (87u32, "eval_center.png", 0.05),
    ];
    let mut imgs_txt = String::new();
    for (ci, (id, name, tx)) in img_defs.iter().enumerate() {
        imgs_txt.push_str(&format!("{id} 1 0 0 0 {tx} 0 0 7 {name}\n"));
        let obs_line: Vec<String> = img_obs[ci]
            .iter()
            .map(|(u, v, p)| format!("{u:.2} {v:.2} {p}"))
            .collect();
        imgs_txt.push_str(&format!("{}\n", obs_line.join(" ")));

        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(64, 48, |x, y| {
            Rgb([
                ((x * 3 + ci as u32 * 25 + 40) % 255) as u8,
                ((y * 4 + ci as u32 * 15 + 50) % 255) as u8,
                (((x + y) * 2 + 60) % 255) as u8,
            ])
        });
        img.save(images_dir.join(name)).unwrap();
    }
    std::fs::write(sparse_dir.join("images.txt"), imgs_txt).unwrap();

    let conn = open_project_db(&proj_dir).unwrap();
    conn.execute(
        "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, is_legacy, created_at)
         VALUES (?1, 'colmap', 'done', 'completed', 6, 6, 35, ?2, 0, '2026-12-20T00:00:00Z')",
        rusqlite::params![geo_id, proj_dir.join("reconstruction").join(geo_id).to_string_lossy().to_string()],
    )
    .unwrap();
    conn.execute(
        "INSERT OR REPLACE INTO project_settings (key, value) VALUES ('active_geometry_run_id', ?1)",
        rusqlite::params![geo_id],
    )
    .unwrap();
    drop(conn);

    let (engine, rx) = brush_engine::BrushEngine::with_channel();
    let rx_shared = Arc::new(tokio::sync::Mutex::new(rx));
    let runner: IsolatedSessionRunner<'_> = Box::new(move |req| {
        let eng = engine.clone();
        let rx_m = rx_shared.clone();
        Box::pin(async move {
            let sid = req.session_id.clone();
            eng.start(req).map_err(|e| e.to_string())?;
            let _ = eng.set_preview_config(&brush_engine::PreviewUpdateRequest {
                session_id: sid.clone(),
                enabled: Some(false),
                max_points: None,
                max_hz: None,
                max_bytes: None,
                sh_degree: None,
            });
            let mut rx_guard = rx_m.lock().await;
            while let Some(ev) = rx_guard.recv().await {
                if let brush_engine::EngineEvent::StateChanged { state } = ev {
                    if state.session_id == sid && state.status.is_terminal() {
                        return Ok(state);
                    }
                }
            }
            Err("事件流意外终止".to_string())
        })
    });

    let trial_req = LargeSceneTrialRequest {
        analysis_request: LargeSceneAnalysisRequest {
            request_id: "f3_gpu".to_string(),
            project_dir: proj_dir.to_string_lossy().to_string(),
            geometry_run_id: Some(geo_id.to_string()),
            mask_set_id: None,
            use_masks: false,
            target_blocks: 2,
            overlap_ratio: 0.15,
            max_splats_per_block: 500,
            max_resolution: 64,
            sh_degree: 2,
            eval_split_every: 4,
            seed: 42,
            forced_split: Some(super::super::analysis_preview::ForcedSplitDto {
                axis: 0,
                coord: 0.0,
                overlap_distance: Some(0.45),
            }),
            coarse_ply_path: None,
            generate_preview_masks: true,
        },
        run_baseline: true,
        baseline_iterations: 60,
        coarse_iterations: 80,
        coarse_max_resolution: 64,
        coarse_max_splats: 400,
        coarse_sh_degree: 1,
        coarse_max_seed_points: 35,
        block_trial_iterations: 100,
        block_refine_every: 25,
        block_trial_max_resolution: Some(64),
        block_trial_max_splats: Some(500),
        block_trial_sh_degree: Some(2),
        user_vram_budget_mb: Some(8192),
        sample_memory_every: 25,
    };

    let report = run_large_scene_trials_and_calibration(&trial_req, runner)
        .await
        .unwrap();
    eprintln!(
        "LS-P0-08 GPU F3 report: runs={}, gaps={:?}, budget={:?}",
        report.runs.len(),
        report.sampling_gaps,
        report.budget_table
    );
    assert_eq!(report.runs.len(), 4); // baseline + coarse + block 0 + block 1
    assert_eq!(report.budget_table.len(), 2);
    assert!(Path::new(&report.report_path).is_file());
    let req = &trial_req.analysis_request;
    let restored = super::super::trial_confirmation::restore_latest_trial(req).unwrap();
    assert_eq!(restored.trial_id, report.trial_id);
    assert_eq!(restored.calibrated_analysis.plan_hash, report.plan_diff.calibrated_plan_hash);
    let mut changed = req.clone();
    changed.max_resolution += 64;
    assert!(super::super::trial_confirmation::restore_latest_trial(&changed).is_err());

    let ctx = load_large_scene_context(req).unwrap();
    let cfg = build_partition_config(req);
    let mut candidate = build_candidate_partition_plan(&ctx.model, &ctx.split, &cfg, None).unwrap();
    let mut start = super::super::queue_store::LsStartQueueRequest {
        client_request_id: "f3-confirmation".into(),
        analysis_request: req.clone(),
        expected_input_hash: report.input_hash.clone(),
        expected_plan_hash: report.plan_diff.calibrated_plan_hash.clone(),
        target_iterations_per_block: 200,
        calibration_trial_id: Some(report.trial_id.clone()),
        checkpoint_interval: None,
    };
    let confirmed =
        super::super::trial_confirmation::confirm_trial(&proj_dir, &start, &cfg, &mut candidate)
            .unwrap();
    assert!(confirmed.unwrap().is_file());
    assert_eq!(candidate.plan_hash, report.plan_diff.calibrated_plan_hash);
    let mut candidate = build_candidate_partition_plan(&ctx.model, &ctx.split, &cfg, None).unwrap();
    start.expected_plan_hash = candidate.plan_hash.clone();
    assert!(super::super::trial_confirmation::confirm_trial(
        &proj_dir,
        &start,
        &cfg,
        &mut candidate
    )
    .is_err());
    for b_run in report.runs.iter().filter(|r| r.role == "block") {
        eprintln!(
            "  block={} train_views={} loader_eval={} standalone_eval={} refine_rounds={} psnr={:?} cubecl_peak={:?} readback={}ms write={}ms",
            b_run.block_id.as_deref().unwrap_or("-"),
            b_run.train_views,
            b_run.loader_eval_views,
            b_run.standalone_eval_views,
            b_run.refine_rounds,
            b_run.eval_psnr,
            b_run.cubecl_peak_reserved_bytes,
            b_run.gpu_readback_ms,
            b_run.cpu_encode_write_ms
        );
        assert_eq!(b_run.loader_eval_views, 0);
        assert!(b_run.standalone_eval_views >= 1);
        assert!(b_run.eval_psnr.is_some());
        assert!(b_run.cubecl_peak_reserved_bytes.is_some());
        assert!(
            b_run.refine_rounds >= 2,
            "expected >= 2 refine rounds, got {}",
            b_run.refine_rounds
        );
    }

    // Verify formal model_versions still untouched (0 versions).
    let conn = open_project_db(&proj_dir).unwrap();
    let count: i64 = conn
        .query_row("SELECT COUNT(*) FROM model_versions", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);

    let _ = std::fs::remove_dir_all(&root);
}
