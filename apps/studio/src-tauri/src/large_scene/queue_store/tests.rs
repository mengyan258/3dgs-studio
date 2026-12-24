use super::*;
use crate::project_store::{
    create_studio_project, CreateProjectRequest, CURRENT_DB_SCHEMA_VERSION,
};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("3dgs_ls_p1_store_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn write_dummy_bin_ply(path: &Path, num_splats: u32, sh_degree: u32) {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).unwrap();
    }
    let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {num_splats}\n");
    for prop in [
        "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ] {
        header.push_str(&format!("property float {prop}\n"));
    }
    let f_rest = match sh_degree {
        0 => 0,
        1 => 9,
        2 => 24,
        _ => 45,
    };
    for i in 0..f_rest {
        header.push_str(&format!("property float f_rest_{i}\n"));
    }
    header.push_str("end_header\n");
    let floats_per_vertex = 14 + f_rest;
    let mut bytes = header.into_bytes();
    bytes.resize(
        bytes.len() + (num_splats as usize) * floats_per_vertex * 4,
        0u8,
    );
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn ls_p1_01_db_migration_idempotent_and_version_allocator_shared() {
    let root = temp_dir("mig");
    let detail = create_studio_project(CreateProjectRequest {
        name: "p1_mig_test".to_string(),
        parent_dir: Some(root.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: None,
    })
    .unwrap();
    let proj = PathBuf::from(&detail.summary.project_dir);

    // Open twice -> idempotent, zero duplicate errors
    let conn1 = open_project_db(&proj).unwrap();
    let ver: i32 = conn1
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ver, CURRENT_DB_SCHEMA_VERSION);
    drop(conn1);
    let conn2 = open_project_db(&proj).unwrap();
    let (v1, _, _, _) = allocate_next_training_version(&proj).unwrap();
    assert_eq!(v1, "version_001");
    conn2.execute(
        "INSERT INTO ls_versions (version_id, version_name, geometry_run_id, input_hash, plan_hash, frozen_dir, plan_json, status, created_at, updated_at)
         VALUES ('version_001', 'V1', 'colmap_001', 'in1', 'pl1', 'models/version_001/input-dataset', '{}', 'confirmed', 'now', 'now')",
        [],
    ).unwrap();
    let (v2, _, _, _) = allocate_next_training_version(&proj).unwrap();
    assert_eq!(v2, "version_002");

    // Higher DB schema version must be refused without overwriting
    conn2.pragma_update(None, "user_version", 99).unwrap();
    drop(conn2);
    assert!(open_project_db(&proj).is_err());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn ls_p1_03_f4_2_and_f5_2_truncated_fallback_orphan_quarantine_and_mismatch_reject() {
    let root = temp_dir("f4_2");
    let detail = create_studio_project(CreateProjectRequest {
        name: "p1_f4_2".to_string(),
        parent_dir: Some(root.to_string_lossy().to_string()),
        project_type: Some("photo_only".to_string()),
        description: None,
    })
    .unwrap();
    let proj = PathBuf::from(&detail.summary.project_dir);
    let run_dir = proj.join("training").join("run_001");
    let model_dir = proj.join("models").join("version_001");
    std::fs::create_dir_all(run_dir.join("blocks/0/attempts/attempt_1")).unwrap();
    std::fs::create_dir_all(run_dir.join("blocks/1/attempts/attempt_1")).unwrap();
    std::fs::create_dir_all(model_dir.join("input-dataset")).unwrap();

    let plan = LsPersistedPlan {
        schema_version: 1,
        algorithm_version: "v1".to_string(),
        geometry_run_id: "g1".to_string(),
        mask_set_id: None,
        input_hash: "input_abc".to_string(),
        plan_hash: "plan_xyz".to_string(),
        calibration_fingerprint: None,
        eval_split_every: 4,
        seed: 42,
        target_iterations: 1000,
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
                max_resolution: 640,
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
                max_resolution: 640,
                sh_degree: 2,
            },
        ],
    };
    let plan_json = serde_json::to_string_pretty(&plan).unwrap();
    let conn = open_project_db(&proj).unwrap();
    conn.execute(
        "INSERT INTO ls_versions (version_id, version_name, geometry_run_id, input_hash, plan_hash, frozen_dir, plan_json, status, created_at, updated_at)
         VALUES ('version_001', 'V1', 'g1', 'input_abc', 'plan_xyz', 'models/version_001/input-dataset', ?1, 'running', 'now', 'now')",
        params![&plan_json],
    ).unwrap();
    conn.execute(
        "INSERT INTO ls_parent_runs (run_id, version_id, plan_hash, input_hash, run_dir, status, last_event_seq, target_iterations, created_at, updated_at)
         VALUES ('run_001', 'version_001', 'plan_xyz', 'input_abc', ?1, 'running', 1, 1000, 'now', 'now')",
        params![run_dir.to_string_lossy().to_string()],
    ).unwrap();
    for (idx, bid) in ["0", "1"].iter().enumerate() {
        conn.execute(
            "INSERT INTO ls_block_states (run_id, block_id, order_index, status, latest_attempt, completed_iter, recoverable_iter, target_iterations, effective_max_splats, effective_max_resolution, effective_sh_degree, updated_at)
             VALUES ('run_001', ?1, ?2, 'running', 1, 200, 0, 1000, 5000, 640, 2, 'now')",
            params![bid, idx as i64],
        ).unwrap();
        conn.execute(
            "INSERT INTO ls_block_attempts (run_id, block_id, attempt, session_id, status, max_splats, max_resolution, sh_degree, target_iterations, start_iter, completed_iter, recoverable_iter, created_at, updated_at)
             VALUES ('run_001', ?1, 1, 'sess_1', 'running', 5000, 640, 2, 1000, 0, 200, 0, 'now', 'now')",
            params![bid],
        ).unwrap();
    }
    drop(conn);

    // Block 0: commit step 100 (intact) and step 200 (then truncate step 200!).
    let src100 = run_dir.join("blocks/0/tmp_100.ply");
    write_dummy_bin_ply(&src100, 50, 2);
    let c100 = commit_ls_checkpoint_with_intent(
        &proj,
        "run_001",
        "0",
        1,
        100,
        &src100,
        "attempts/attempt_1/ckpt_100.ply",
        [-0.5, 0.0, 0.0],
        "input_abc",
        "plan_xyz",
        false,
        None,
    )
    .unwrap();

    // Simulate a 2nd checkpoint at step 200 where step 100 is preserved as source of attempt 2, or check truncation fallback:
    let src200 = run_dir.join("blocks/0/tmp_200.ply");
    write_dummy_bin_ply(&src200, 80, 2);
    // Mark c100 as source_checkpoint_id on attempt 2 so c100 is retained, then add c200 on attempt 2 and truncate it!
    {
        let conn = open_project_db(&proj).unwrap();
        conn.execute(
            "INSERT INTO ls_block_attempts (run_id, block_id, attempt, session_id, status, max_splats, max_resolution, sh_degree, target_iterations, start_iter, completed_iter, recoverable_iter, source_checkpoint_id, created_at, updated_at)
             VALUES ('run_001', '0', 2, 'sess_2', 'running', 5000, 640, 2, 1000, 100, 200, 100, ?1, 'now', 'now')",
            params![c100.id],
        ).unwrap();
    }
    let c200 = commit_ls_checkpoint_with_intent(
        &proj,
        "run_001",
        "0",
        2,
        200,
        &src200,
        "attempts/attempt_2/ckpt_200.ply",
        [-0.5, 0.0, 0.0],
        "input_abc",
        "plan_xyz",
        false,
        Some(c100.id),
    )
    .unwrap();
    // Truncate c200 file on disk + drop an untracked orphan PLY + drop a .tmp_ file
    let mut bytes200 = std::fs::read(&c200.abs_path).unwrap();
    bytes200.truncate(bytes200.len() - 16);
    std::fs::write(&c200.abs_path, bytes200).unwrap();
    std::fs::write(run_dir.join("blocks/0/orphan_untracked.ply"), b"ply\n").unwrap();
    std::fs::write(run_dir.join("blocks/0/.tmp_abandoned.ply"), b"ply\n").unwrap();

    // Reconcile twice (must be idempotent):
    // - Block 0 must fall back to intact c100 (step 100), quarantine orphan_untracked.ply, remove .tmp_abandoned.ply
    // - Block 1 has no valid checkpoint -> recoverable_iter == 0
    let q1 = reconcile_ls_run(&proj, "run_001", true).unwrap();
    assert_eq!(q1.len(), 1);
    assert!(!run_dir.join("blocks/0/.tmp_abandoned.ply").exists());
    assert!(run_dir
        .join("blocks/0/quarantine/orphan_untracked.ply")
        .is_file());
    let q2 = reconcile_ls_run(&proj, "run_001", true).unwrap();
    assert_eq!(q2.len(), 0);

    let snap = load_ls_queue_snapshot(&proj, "run_001").unwrap();
    assert_eq!(snap.status, "interrupted");
    assert_eq!(snap.blocks[0].recoverable_iter, 100);
    assert_eq!(snap.blocks[1].recoverable_iter, 0);

    // F5-2: mismatched planHash or inputHash rejects checkpoint
    assert!(
        find_latest_valid_block_checkpoint(&proj, "run_001", "0", "wrong_input", "plan_xyz")
            .is_none()
    );
    assert!(
        find_latest_valid_block_checkpoint(&proj, "run_001", "0", "input_abc", "wrong_plan")
            .is_none()
    );

    // F5-1: illegal max_splats < checkpoint splat_count (50) is rejected
    assert!(prepare_block_attempt_inputs(&proj, "run_001", "0", 10, 640).is_err());

    let _ = std::fs::remove_dir_all(&root);
}
