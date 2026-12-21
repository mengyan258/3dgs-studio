use super::*;
use crate::large_scene::queue_store::tests::write_dummy_bin_ply;
use crate::large_scene::queue_store::{verify_ls_ply_file, LsConfirmedBlockSpec, LsPersistedPlan};
use crate::project_store::{create_studio_project, CreateProjectRequest};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("3dgs_ls_p1_orch_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn seed_two_block_project(tag: &str) -> (PathBuf, PathBuf, PathBuf, LsPersistedPlan) {
    let root = temp_dir(tag);
    let ws = create_studio_project(CreateProjectRequest {
        name: format!("p1_orch_{tag}"),
        parent_dir: Some(root.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: Some(String::new()),
    })
    .unwrap();
    let proj = PathBuf::from(&ws.summary.project_dir);
    let run_dir = proj.join("training").join("run_001");
    for bid in ["0", "1"] {
        std::fs::create_dir_all(run_dir.join("blocks").join(bid).join("train-dataset")).unwrap();
    }
    let plan = LsPersistedPlan {
        schema_version: 1,
        algorithm_version: "ls_p0_v1".to_string(),
        geometry_run_id: "g1".to_string(),
        mask_set_id: None,
        input_hash: "in_hash_1".to_string(),
        plan_hash: "pl_hash_1".to_string(),
        calibration_fingerprint: None,
        eval_split_every: 8,
        seed: 42,
        target_iterations: 200,
        eval_image_ids: vec![],
        blocks: vec![
            LsConfirmedBlockSpec {
                block_id: "0".to_string(),
                order_index: 0,
                core_min: [-1.0, -1.0, -1.0],
                core_max: [0.0, 1.0, 1.0],
                core_closed_max: [false, true, true],
                expanded_min: [-1.0, -1.0, -1.0],
                expanded_max: [0.2, 1.0, 1.0],
                local_origin: [-0.5, 0.0, 0.0],
                retained_image_ids: vec![1],
                max_splats: 5000,
                max_resolution: 1024,
                sh_degree: 2,
            },
            LsConfirmedBlockSpec {
                block_id: "1".to_string(),
                order_index: 1,
                core_min: [0.0, -1.0, -1.0],
                core_max: [1.0, 1.0, 1.0],
                core_closed_max: [true, true, true],
                expanded_min: [-0.2, -1.0, -1.0],
                expanded_max: [1.0, 1.0, 1.0],
                local_origin: [0.5, 0.0, 0.0],
                retained_image_ids: vec![2],
                max_splats: 5000,
                max_resolution: 1024,
                sh_degree: 2,
            },
        ],
    };
    let plan_json = serde_json::to_string_pretty(&plan).unwrap();
    let conn = open_project_db(&proj).unwrap();
    conn.execute(
        "INSERT INTO ls_versions (version_id, version_name, geometry_run_id, input_hash, plan_hash, frozen_dir, plan_json, status, created_at, updated_at)
         VALUES ('version_001', 'V1', 'g1', 'in_hash_1', 'pl_hash_1', 'models/version_001/input-dataset', ?1, 'confirmed', 'now', 'now')",
        params![&plan_json],
    ).unwrap();
    conn.execute(
        "INSERT INTO ls_parent_runs (run_id, version_id, plan_hash, input_hash, run_dir, status, last_event_seq, target_iterations, created_at, updated_at)
         VALUES ('run_001', 'version_001', 'pl_hash_1', 'in_hash_1', ?1, 'failed', 5, 200, 'now', 'now')",
        params![run_dir.to_string_lossy().to_string()],
    ).unwrap();
    conn.execute(
        "INSERT INTO ls_block_states (run_id, block_id, order_index, status, latest_attempt, completed_iter, recoverable_iter, target_iterations, effective_max_splats, effective_max_resolution, effective_sh_degree, updated_at)
         VALUES ('run_001', '0', 0, 'completed', 1, 200, 200, 200, 5000, 1024, 2, 'now')",
        [],
    ).unwrap();
    conn.execute(
        "INSERT INTO ls_block_states (run_id, block_id, order_index, status, latest_attempt, completed_iter, recoverable_iter, target_iterations, effective_max_splats, effective_max_resolution, effective_sh_degree, error_stage, error_message, updated_at)
         VALUES ('run_001', '1', 1, 'failed', 1, 140, 100, 200, 5000, 1024, 2, 'gpu_memory', 'CUDA out of memory', 'now')",
        [],
    ).unwrap();
    conn.execute(
        "INSERT INTO ls_block_attempts (run_id, block_id, attempt, session_id, status, max_splats, max_resolution, sh_degree, target_iterations, start_iter, completed_iter, recoverable_iter, error_stage, error_message, created_at, updated_at)
         VALUES ('run_001', '1', 1, 'ls_run_001_b1_a1', 'failed', 5000, 1024, 2, 200, 0, 140, 100, 'gpu_memory', 'CUDA out of memory', 'now', 'now')",
        [],
    ).unwrap();
    drop(conn);

    // Finalize block 0 PLY cleanly.
    let src_a = run_dir.join("blocks/0/tmp_final_0.ply");
    write_dummy_bin_ply(&src_a, 120, 2);
    let rec_a = commit_ls_checkpoint_with_intent(
        &proj,
        "run_001",
        "0",
        1,
        200,
        &src_a,
        "final_block_0.ply",
        [-0.5, 0.0, 0.0],
        "in_hash_1",
        "pl_hash_1",
        true,
        None,
    )
    .unwrap();

    // Commit block 1 checkpoint at step 100 with 80 splats.
    let src_b = run_dir.join("blocks/1/tmp_100.ply");
    write_dummy_bin_ply(&src_b, 80, 2);
    let _rec_b = commit_ls_checkpoint_with_intent(
        &proj,
        "run_001",
        "1",
        1,
        100,
        &src_b,
        "attempts/attempt_1/ckpt_000100.ply",
        [0.5, 0.0, 0.0],
        "in_hash_1",
        "pl_hash_1",
        false,
        None,
    )
    .unwrap();

    let _ = rec_a;
    (root, proj, run_dir, plan)
}

#[tokio::test]
async fn ls_p1_02_f4_4_stale_event_fence_rejected_and_slot_guard_releases() {
    assert!(should_accept_fenced_event(
        "ls_r1_b0_a2",
        2,
        "ls_r1_b0_a2",
        2
    ));
    assert!(!should_accept_fenced_event(
        "ls_r1_b0_a2",
        2,
        "ls_r1_b0_a1",
        1
    ));
    assert!(!should_accept_fenced_event(
        "ls_r1_b0_a2",
        2,
        "ls_r1_b0_a2",
        1
    ));
    assert!(!should_accept_fenced_event("", 1, "ls_r1_b0_a1", 1));

    let mgr = LsQueueManager::default();
    let pm = ProcessManager::default();
    pm.reserve_external_slot("ls_queue", Some("proj".into()), Some("run_1".into()), None)
        .await
        .unwrap();
    let mut guard = {
        *mgr.active.lock().unwrap() = Some(ActiveQueueControl {
            project_dir: PathBuf::from("proj"),
            run_id: "run_1".into(),
            slot_token: "run_1".into(),
            stop_requested: Arc::new(AtomicBool::new(false)),
            current_block_id: Some("0".into()),
            current_attempt: 2,
            current_session_id: Some("ls_r1_b0_a2".into()),
            next_event_seq: 1,
            last_progress_emit: None,
        });
        let coord = NativeTrainingCoordinator::new();
        // Stale attempt 1 must be rejected!
        let err = mgr
            .pause_queue(None, &coord, Path::new("proj"), "run_1", Some(1))
            .unwrap_err();
        assert!(err.contains("陈旧尝试"));

        QueueSlotGuard {
            manager: mgr.clone(),
            pm: pm.clone(),
            slot_run_id: "run_1".into(),
            released: false,
        }
    };
    guard.release_now().await;
    assert!(!mgr.has_active_queue());
    // Slot should now be free again.
    pm.reserve_external_slot("ls_queue", Some("proj".into()), Some("run_2".into()), None)
        .await
        .unwrap();
    pm.release_slot_if_matching("ls_queue", Some("run_2")).await;
}

#[tokio::test]
async fn ls_p1_04_f5_1_and_f4_1_oom_degradation_rules_and_block_a_immutability() {
    let (root, proj, _run_dir, plan) = seed_two_block_project("f5_1");

    // F5-1: Cannot resume failed gpu_memory block with identical config (forbids infinite OOM retry).
    let uncalibrated = validate_resume_preconditions(&proj, &plan, "run_001").unwrap_err();
    assert!(uncalibrated.contains("禁止同参数自动重试"));

    // F5-1: Cannot set max_splats < checkpoint splat_count (80).
    let illegal_splats = apply_resume_overrides(
        &proj,
        &plan,
        "run_001",
        &[LsResumeBlockOverride {
            block_id: "1".into(),
            action_kind: "tighten_splats_no_preview".into(),
            max_splats: Some(40),
            max_resolution: None,
            preview_enabled: Some(false),
        }],
    )
    .await
    .unwrap_err();
    assert!(illegal_splats.contains("禁止将高斯上限"));

    // Legal degradation: lower_resolution to 768 and preview_enabled=false, max_splats=80 (>= ckpt 80).
    apply_resume_overrides(
        &proj,
        &plan,
        "run_001",
        &[LsResumeBlockOverride {
            block_id: "1".into(),
            action_kind: "lower_resolution".into(),
            max_splats: Some(80),
            max_resolution: Some(768),
            preview_enabled: Some(false),
        }],
    )
    .await
    .unwrap();
    validate_resume_preconditions(&proj, &plan, "run_001").unwrap();

    // Next runnable block must be ONLY block 1 (never completed block 0!).
    let next = query_next_runnable_block(&proj, "run_001").unwrap();
    assert_eq!(next.block_id, "1");
    assert_eq!(next.effective_max_resolution, 768);
    assert_eq!(next.effective_max_splats, 80);
    assert!(!next.preview_enabled);

    let (start_iter, ckpt, _b_root, train_ds, _) =
        prepare_block_attempt_inputs(&proj, "run_001", "1", 80, 768).unwrap();
    assert_eq!(start_iter, 100);
    assert_eq!(ckpt.unwrap().splat_count, 80);
    assert!(train_ds.join("init.ply").is_file());

    // Block 0 remains completed & immutable.
    let snap = load_ls_queue_snapshot(&proj, "run_001").unwrap();
    assert_eq!(snap.blocks[0].status, "completed");
    assert_eq!(snap.blocks[0].latest_attempt, 1);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn ls_p1_03_f5_3_pending_intent_recovery_when_db_commit_missing() {
    let (root, proj, run_dir, plan) = seed_two_block_project("f5_3");
    // Simulate a crash AFTER publishing staging PLY -> target_rel_path, BEFORE DB commit!
    let target_abs = run_dir.join("blocks/1/attempts/attempt_1/ckpt_000150.ply");
    write_dummy_bin_ply(&target_abs, 95, 2);
    let info = verify_ls_ply_file(&target_abs).unwrap();

    let conn = open_project_db(&proj).unwrap();
    conn.execute(
        "INSERT INTO ls_commit_intents (
            intent_id, run_id, block_id, attempt, completed_iter, target_rel_path,
            sha256, file_bytes, splat_count, sh_degree, local_origin_json,
            input_hash, plan_hash, is_final, source_checkpoint_id, state, created_at
         ) VALUES (
            'intent_f5_3', 'run_001', '1', 1, 150, 'attempts/attempt_1/ckpt_000150.ply',
            ?1, ?2, ?3, 2, '[0.5,0.0,0.0]', 'in_hash_1', 'pl_hash_1', 0, NULL, 'pending', 'now'
         )",
        params![
            &info.sha256,
            info.file_bytes as i64,
            info.splat_count as i64
        ],
    )
    .unwrap();
    drop(conn);

    reconcile_ls_run(&proj, "run_001", false).unwrap();
    let ckpt = find_latest_valid_block_checkpoint(
        &proj,
        "run_001",
        "1",
        &plan.input_hash,
        &plan.plan_hash,
    )
    .unwrap();
    assert_eq!(ckpt.completed_iter, 150);
    assert_eq!(ckpt.sha256, info.sha256);

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(feature = "brush-native")]
#[tokio::test]
#[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
async fn ls_p1_06_f4_two_block_gpu_interrupt_and_resume_only_failed_block() {
    use crate::large_scene::analysis_preview::analyze_large_scene_project;

    let root = temp_dir("gpu_f4");
    let (proj_dir, analysis_req) = build_queue_fixture(&root, "ls_p1_06_gpu_f4", 7, 5);
    let analysis = analyze_large_scene_project(&analysis_req).unwrap();

    let pm = ProcessManager::default();
    let coord = NativeTrainingCoordinator::new();
    coord.start_headless_event_loop_for_test();
    let mgr = LsQueueManager::default();

    let snap0 = mgr
        .start_new_queue(
            None,
            &pm,
            coord.clone(),
            LsStartQueueRequest {
                client_request_id: "client_p1_f4_1".to_string(),
                analysis_request: analysis_req.clone(),
                expected_input_hash: analysis.input_hash.clone(),
                expected_plan_hash: analysis.plan_hash.clone(),
                target_iterations_per_block: 90,
                calibration_trial_id: None,
                checkpoint_interval: Some(30),
            },
        )
        .await
        .unwrap();
    let run_id = snap0.run_id.clone();

    // Wait until block 0 completes AND block 1 saves at least checkpoint step 30, then stop cleanly.
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut stopped = false;
    while Instant::now() < deadline {
        let cur = load_ls_queue_snapshot(&proj_dir, &run_id).unwrap();
        if cur.blocks.len() == 2
            && cur.blocks[0].status == "completed"
            && cur.blocks[1].recoverable_iter >= 30
            && cur.blocks[1].status == "running"
        {
            mgr.stop_and_save_queue(None, &coord, &proj_dir, &run_id, None)
                .await
                .unwrap();
            stopped = true;
            break;
        }
        if matches!(cur.status.as_str(), "completed" | "failed") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    assert!(
        stopped,
        "Block 0 did not finish + Block 1 checkpoint before deadline"
    );

    while mgr.has_active_queue() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(!mgr.has_active_queue());

    let paused_snap = load_ls_queue_snapshot(&proj_dir, &run_id).unwrap();
    assert_eq!(paused_snap.blocks[0].status, "completed");
    let block0_sha_before = paused_snap.blocks[0].final_ply_sha256.clone().unwrap();
    let block1_rec = paused_snap.blocks[1].recoverable_iter;
    assert!(block1_rec >= 30 && block1_rec < 90);

    // Simulate restart: reconcile + resume with a fresh LsQueueManager & ProcessManager.
    reconcile_ls_run(&proj_dir, &run_id, false).unwrap();
    let mgr2 = LsQueueManager::default();
    let pm2 = ProcessManager::default();
    mgr2.resume_queue(
        None,
        &pm2,
        coord.clone(),
        LsResumeQueueRequest {
            project_dir: proj_dir.to_string_lossy().to_string(),
            run_id: run_id.clone(),
            overrides: vec![],
            expected_plan_hash: Some(analysis.plan_hash.clone()),
            expected_input_hash: Some(analysis.input_hash.clone()),
            checkpoint_interval: Some(30),
        },
    )
    .await
    .unwrap();

    let resume_deadline = Instant::now() + Duration::from_secs(120);
    while mgr2.has_active_queue() && Instant::now() < resume_deadline {
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    assert!(
        !mgr2.has_active_queue(),
        "Resumed queue did not finish before deadline"
    );
    let final_snap = load_ls_queue_snapshot(&proj_dir, &run_id).unwrap();
    assert_eq!(final_snap.status, "completed");
    assert_eq!(final_snap.blocks[0].latest_attempt, 1);
    assert_eq!(
        final_snap.blocks[0].final_ply_sha256.as_deref(),
        Some(block0_sha_before.as_str())
    );
    assert_eq!(final_snap.blocks[1].latest_attempt, 2);
    assert_eq!(final_snap.blocks[1].status, "completed");
    assert!(final_snap.blocks[1].final_ply_sha256.is_some());

    let delivery = super::super::delivery::build_delivery(&proj_dir, &run_id, || Ok(())).unwrap();
    let exported = root.join("merged.ply");
    super::super::delivery::export_delivery(
        &proj_dir,
        &delivery.report.revision_id,
        &exported,
        false,
        || Ok(()),
    )
    .unwrap();
    assert!(super::super::delivery::export_delivery(
        &proj_dir,
        &delivery.report.revision_id,
        &exported,
        false,
        || Ok(())
    )
    .is_err());
    assert_eq!(
        crate::scene_export::GaussianPly::open(&exported)
            .unwrap()
            .info
            .point_count
            .to_string(),
        delivery.report.fused_points
    );
    let pack =
        super::super::pack_build::build_pack(&proj_dir, &delivery.report.revision_id, || Ok(()))
            .unwrap();
    let pages = super::super::pack::pack_root(&proj_dir);
    let transferred = super::super::pack_transfer::transfer_pack(
        &pages.join(&pack.revision_id),
        &root.join("portable"),
        || Ok(()),
    )
    .unwrap();
    let imported =
        super::super::pack_transfer::import_pack(&root.join("new-project"), &transferred.1, || {
            Ok(())
        })
        .unwrap();
    assert_eq!(imported.revision_id, pack.revision_id);
    let before =
        super::super::pack::read_page(&proj_dir, &pack.revision_id, pack.manifest.root).unwrap();

    let new_run = super::super::queue_revision::prepare_retrain(
        &proj_dir,
        &run_id,
        &final_snap.blocks[1].block_id,
        || Ok(()),
    )
    .unwrap();
    assert_ne!(new_run.run_id, run_id);
    assert_eq!(
        new_run.blocks[0].final_ply_sha256.as_deref(),
        Some(block0_sha_before.as_str())
    );
    assert_eq!(new_run.blocks[1].status, "pending");
    assert_eq!(new_run.blocks[1].recoverable_iter, 0);
    mgr2.resume_queue(
        None,
        &pm2,
        coord,
        LsResumeQueueRequest {
            project_dir: proj_dir.to_string_lossy().to_string(),
            run_id: new_run.run_id.clone(),
            overrides: vec![],
            expected_plan_hash: Some(new_run.plan_hash),
            expected_input_hash: Some(new_run.input_hash),
            checkpoint_interval: Some(30),
        },
    )
    .await
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(120);
    while mgr2.has_active_queue() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    let retrained = load_ls_queue_snapshot(&proj_dir, &new_run.run_id).unwrap();
    assert_eq!(retrained.status, "completed");
    assert_eq!(
        retrained.blocks[0].latest_attempt,
        new_run.blocks[0].latest_attempt
    );
    assert_eq!(retrained.blocks[1].latest_attempt, 1);
    assert_eq!(
        retrained.blocks[0].final_ply_sha256.as_deref(),
        Some(block0_sha_before.as_str())
    );
    assert_eq!(
        super::super::pack::read_page(&proj_dir, &pack.revision_id, pack.manifest.root).unwrap(),
        before
    );

    // Slot must be released after completion.
    pm2.reserve_external_slot("ls_queue", Some("check".into()), Some("check".into()), None)
        .await
        .unwrap();
    pm2.release_slot_if_matching("ls_queue", Some("check"))
        .await;

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(feature = "brush-native")]
#[tokio::test]
#[ignore = "Requires a live GPU adapter (run explicitly with -- --ignored)"]
async fn ls_p4_f8_gpu_four_and_sixteen_block_queue() {
    use crate::large_scene::analysis_preview::analyze_large_scene_project;

    let root = temp_dir("gpu_f8");
    let (proj_dir, mut request) = build_queue_fixture(&root, "ls_p4_gpu_f8", 21, 21);
    request.forced_split = None;
    request.overlap_ratio = 0.42;
    let mgr = LsQueueManager::default();
    let pm = ProcessManager::default();
    let coordinator = NativeTrainingCoordinator::new();
    coordinator.start_headless_event_loop_for_test();

    for block_count in [4, 16] {
        request.target_blocks = block_count;
        request.request_id = format!("f8_{block_count}");
        let analysis = analyze_large_scene_project(&request).unwrap();
        assert_eq!(analysis.blocks.len(), block_count);
        assert!(analysis.auto_confirm_allowed, "{:?}", analysis.warnings);
        let start = Instant::now();
        let snap = mgr
            .start_new_queue(
                None,
                &pm,
                coordinator.clone(),
                LsStartQueueRequest {
                    client_request_id: request.request_id.clone(),
                    analysis_request: request.clone(),
                    expected_input_hash: analysis.input_hash,
                    expected_plan_hash: analysis.plan_hash,
                    target_iterations_per_block: 110,
                    calibration_trial_id: None,
                    checkpoint_interval: None,
                },
            )
            .await
            .unwrap();
        let deadline = start + Duration::from_secs(300);
        while mgr.has_active_queue() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(160)).await;
        }
        assert!(!mgr.has_active_queue());
        reconcile_ls_run(&proj_dir, &snap.run_id, false).unwrap();
        let final_state = load_ls_queue_snapshot(&proj_dir, &snap.run_id).unwrap();
        assert_eq!(
            final_state.completed_blocks, block_count,
            "{:?}",
            final_state.blocks
        );
        let mut memory = Vec::new();
        for block in final_state.blocks {
            assert_eq!(block.latest_attempt, 1);
            let run_dir = proj_dir.join("training").join(&snap.run_id);
            let path = block_root_dir_for_run(&run_dir, &block.block_id)
                .join("attempts")
                .join("attempt_1")
                .join("telemetry.json");
            let stats: brush_engine::events::SessionTelemetry =
                serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
            memory.push(stats.cubecl_peak_reserved_bytes);
        }
        let delivery =
            super::super::delivery::build_delivery(&proj_dir, &snap.run_id, || Ok(())).unwrap();
        eprintln!(
            "F8 blocks={block_count} elapsed_ms={} finest={} peak_reserved_bytes={memory:?}",
            start.elapsed().as_millis(),
            delivery.report.fused_points
        );
        let pack = super::super::pack_build::build_pack(
            &proj_dir,
            &delivery.report.revision_id,
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            pack.manifest.finest_point_count,
            delivery.report.fused_points
        );
    }
    let _ = std::fs::remove_dir_all(root);
}

#[cfg(feature = "brush-native")]
fn build_queue_fixture(
    root: &Path,
    name: &str,
    nx: u32,
    ny: u32,
) -> (
    PathBuf,
    crate::large_scene::analysis_preview::LargeSceneAnalysisRequest,
) {
    use crate::large_scene::analysis_preview::{ForcedSplitDto, LargeSceneAnalysisRequest};
    use image::{ImageBuffer, Rgb};
    let detail = create_studio_project(CreateProjectRequest {
        name: name.to_owned(),
        parent_dir: Some(root.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: Some(String::new()),
    })
    .unwrap();
    let proj_dir = PathBuf::from(&detail.summary.project_dir);

    let geo_id = "colmap_p1_f4";
    let ds_dir = proj_dir.join("reconstruction").join(geo_id).join("dataset");
    let images_dir = ds_dir.join("images");
    let sparse_dir = ds_dir.join("sparse").join("0");
    let (width, height, focal, y_extent) = if nx > 7 {
        (128, 96, 108.0, 1.15)
    } else {
        (64, 48, 40.0, 0.6)
    };
    let cx = f64::from(width) / 2.0;
    let cy = f64::from(height) / 2.0;
    std::fs::create_dir_all(&images_dir).unwrap();
    std::fs::create_dir_all(&sparse_dir).unwrap();
    std::fs::write(
        sparse_dir.join("cameras.txt"),
        format!("7 PINHOLE {width} {height} {focal} {focal} {cx} {cy}\n"),
    )
    .unwrap();

    let mut pts_txt = String::new();
    let mut img_obs: Vec<Vec<(f64, f64, u64)>> = vec![Vec::new(); 6];
    let cam_txs = [0.8, 0.35, 0.0, -0.35, -0.8, 0.05];
    let mut pid = 100u64;
    for gx in 0..nx {
        for gy in 0..ny {
            pid += 1;
            let wx = -1.2 + (gx as f64) * (2.4 / f64::from(nx - 1));
            let wy = -y_extent + f64::from(gy) * (2.0 * y_extent / f64::from(ny - 1));
            let wz = 3.8;
            let r = ((gx * 35 + 40) % 255) as u8;
            let g = ((gy * 50 + 50) % 255) as u8;
            let b = (((gx + gy) * 25 + 60) % 255) as u8;
            let mut track_str = String::new();
            for (ci, &tx) in cam_txs.iter().enumerate() {
                let u = focal * ((wx + tx) / wz) + cx;
                let v = focal * (wy / wz) + cy;
                if (0.0..f64::from(width)).contains(&u) && (0.0..f64::from(height)).contains(&v) {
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
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(width, height, |x, y| {
            Rgb([
                ((x * 3 + ci as u32 * 25 + 40) % 255) as u8,
                ((y * 4 + ci as u32 * 15 + 50) % 255) as u8,
                (((x + y) * 2 + 60) % 255) as u8,
            ])
        });
        img.save(images_dir.join(name)).unwrap();
    }
    std::fs::write(sparse_dir.join("images.txt"), imgs_txt).unwrap();

    {
        let conn = open_project_db(&proj_dir).unwrap();
        conn.execute(
            "INSERT INTO recon_runs (id, engine, stage, status, image_count, registered_images, point_count, output_dir, is_legacy, created_at)
             VALUES (?1, 'colmap', 'done', 'completed', 6, 6, ?3, ?2, 0, '2026-12-20T00:00:00Z')",
            params![geo_id, proj_dir.join("reconstruction").join(geo_id).to_string_lossy().to_string(), nx * ny],
        ).unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO project_settings (key, value) VALUES ('active_geometry_run_id', ?1)",
            params![geo_id],
        ).unwrap();
    }

    let analysis_req = LargeSceneAnalysisRequest {
        request_id: "p1_gpu_f4_req".to_string(),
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
        forced_split: Some(ForcedSplitDto {
            axis: 0,
            coord: 0.0,
            overlap_distance: Some(0.45),
        }),
        coarse_ply_path: None,
        generate_preview_masks: false,
    };
    (proj_dir, analysis_req)
}
