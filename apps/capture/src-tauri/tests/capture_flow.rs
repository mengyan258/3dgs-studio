use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use capture_app_lib::exporter::{estimate_export, export_sessions_v1};
use capture_app_lib::quality::analyze_session_quality;
use capture_app_lib::store::{CaptureStore, FrameState};
use capture_format::{read_package, Limits};
use image::{ImageBuffer, Rgb};
use rusqlite::params;

fn temp_dir(label: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "3dgs_capture_app_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_sharp_jpeg(seed: u8) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(256, 256, |x, y| {
        let ramp = ((x * 220) / 256) as u8;
        let checker = ((x / 8) + (y / 8)) % 2 == 0;
        if checker {
            Rgb([ramp, seed, 240])
        } else {
            Rgb([20, ((y * 180) / 256) as u8, ((x + y + seed as u32) % 256) as u8])
        }
    });
    let mut out = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut out),
        image::ImageFormat::Jpeg,
    )
    .unwrap();
    out
}

fn make_flat_blur_jpeg() -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_fn(256, 256, |_, _| Rgb([128, 128, 128]));
    let mut out = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut out),
        image::ImageFormat::Jpeg,
    )
    .unwrap();
    out
}

#[test]
fn doorway_needs_an_unbroken_chain_of_selected_photos() {
    use capture_app_lib::routes::{
        build_route_template, build_leave_area_checklist, RouteItemStatus, SceneKind,
    };

    let root = temp_dir("doorway");
    let store = CaptureStore::open(root.join("data")).unwrap();
    let pid = store.create_project("门口").unwrap().project_id;
    let sid = store.create_session(&pid, None, "capture").unwrap().session_id;
    let mut plan = build_route_template(&pid, SceneKind::Indoor, None);
    let doorway = "in_doorway_link";
    plan.steps.iter_mut().find(|s| s.step_id == doorway).unwrap().status =
        RouteItemStatus::CapturedPendingVerify;
    let needs_reshoot = || {
        build_leave_area_checklist(&store, &plan).unwrap().items.iter().any(|item| {
            item.step_id.as_deref() == Some(doorway)
                && item.category == "weak_connection"
                && item.blocking
        })
    };
    let mut ids = Vec::<String>::new();
    for i in 1..=3 {
        let frame = store.save_frame(&pid, &sid, &make_sharp_jpeg(i * 60), u64::from(i) * 500_000).unwrap();
        let geometry = serde_json::from_value(serde_json::json!({
            "width":256, "height":256, "rotationDegrees":0, "timestampNs":u64::from(i) * 500_000_000,
            "metadata":{
                "route":{"scene":"indoor","stepId":doorway},
                "quality":{"sharpness":51.0,"highlightRatio":0.01,"shadowRatio":0.02,
                    "referenceFrameId":ids.last(),"matchedFeatures":12,"sharedFeatureRatio":0.7,
                    "parallaxResidualPx":2.4}
            }
        })).unwrap();
        store.record_frame_geometry(&sid, &frame.frame_id, &geometry).unwrap();
        ids.push(frame.frame_id);
        assert_eq!(needs_reshoot(), i < 3);
    }
    store.set_frame_selected(&sid, &ids[1], false).unwrap();
    assert!(needs_reshoot());
    store.set_frame_selected(&sid, &ids[1], true).unwrap();
    assert!(!needs_reshoot());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn keyframe_geometry_travels_with_the_exported_image() {
    let root = temp_dir("geometry");
    let store = CaptureStore::open(root.join("data")).unwrap();
    let project = store.create_project("几何测试").unwrap();
    let session = store.create_session(&project.project_id, None, "capture").unwrap();
    let frame = store.save_frame(
        &project.project_id, &session.session_id, &make_sharp_jpeg(10), 1_000_000,
    ).unwrap();
    let geometry = capture_format::FrameGeometry {
        metadata: None,
        timestamp_ns: 1_000_000_000,
        width: 256,
        height: 256,
        rotation_degrees: 0,
        intrinsics_fx_fy_cx_cy: Some([220.0, 222.0, 127.0, 127.0]),
        arcore_pose: Some(capture_format::ArCorePose {
            tracking_segment: 1,
            translation_m: [0.1, 0.0, 0.3],
            quaternion_wxyz: [1.0, 0.0, 0.0, 0.0],
        }),
    };
    store.record_frame_geometry(&session.session_id, &frame.frame_id, &geometry).unwrap();
    let output = root.join("scan.gsCapture");
    export_sessions_v1(
        &store, &project.project_id, &[session.session_id.clone()], &output, &Limits::DEFAULT,
        &|| false,
    ).unwrap();
    let package = read_package(&mut File::open(output).unwrap(), &Limits::DEFAULT).unwrap();
    let frame = &package.session(&session.session_id).unwrap().frames[0];
    assert_eq!(frame.t_us, 0);
    assert_eq!(frame.geometry.as_ref(), Some(&geometry));
    assert_eq!(frame.focal_length_px, Some(221.0));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn sensor_keyframes_roundtrip_reselection_lan_and_photo_only() {
    use capture_app_lib::{commands::CaptureBackend, lan::LanSenderJob};
    let root = temp_dir("sensors");
    let backend = CaptureBackend::open(root.join("data")).unwrap();
    let store = backend.store();
    let pid = store.create_project("传感器").unwrap().project_id;
    let sid = store.create_session(&pid, None, "capture").unwrap().session_id;
    backend.dispatch("capture_reset_guidance", serde_json::json!({"sessionId":sid})).unwrap();
    let mut bytes = vec![0u8; 40];
    bytes[0] = 5;
    bytes[20] = 6;
    bytes.extend([0xe8, 3, 0, 0, 255, 0]); // 1000 mm, invalid, confidence
    let geometry: capture_format::FrameGeometry = serde_json::from_value(serde_json::json!({
        "width":256, "height":256, "rotationDegrees":0, "timestampNs":10,
        "metadata":{
            "exposureNs":1000000, "iso":100, "cameraRealtime":true,
            "route":{"scene":"free","stepId":"door"},
            "gravityCamera":[0,1,0],"rotationXyzw":[0,0,0,1],"angularSpeedRadS":0.2,
            "estimatedIntrinsics":true,
            "samples":{"accelCount":1,"gyroCount":1,"imuTruncated":false,
                "depth":{"width":2,"height":1,"timestampNs":9,"uv":[0,0,1,0,0,1,1,1]}}
        }
    })).unwrap();
    let jpeg = root.join("camera.jpg");
    let packet = root.join("camera.bin");
    fs::write(&jpeg, make_sharp_jpeg(7)).unwrap();
    fs::write(&packet, &bytes).unwrap();
    let staged = backend.stage_photo_file(&pid, &sid, &jpeg, 100).unwrap();
    store.record_staged_capture(&staged, &geometry, &packet).unwrap();
    let (saved, _) = backend.commit_staged_photo(&staged).unwrap();
    store.mark_link(&sid, &saved.frame_id).unwrap();
    let ids = std::slice::from_ref(&sid);
    let estimate = estimate_export(store, &pid, ids, &Limits::DEFAULT).unwrap();
    assert_eq!((estimate.imu_frames, estimate.depth_frames), (1, 1));
    let sender = LanSenderJob::default();
    let lan = sender.prepare_package(store, &Limits::DEFAULT, &root, &pid, ids, |_| {}).unwrap();
    let pkg = read_package(&mut File::open(lan.package_path).unwrap(), &Limits::DEFAULT).unwrap();
    assert_eq!(pkg.stats.image_count, 1);
    assert_eq!(pkg.stats.entry_count, 4);
    let f = &pkg.session(&sid).unwrap().frames[0];
    let m = f.geometry.as_ref().unwrap().metadata.as_ref().unwrap();
    assert_eq!(m.iso, Some(100));
    assert_eq!(m.gravity_camera, Some([0., 1., 0.]));
    assert_eq!(m.rotation_xyzw, Some([0., 0., 0., 1.]));
    assert_eq!(m.estimated_intrinsics, Some(true));
    assert_eq!(m.angular_speed_rad_s, Some(0.2));
    assert_eq!(m.route.as_ref().unwrap().scene, "free");
    assert!(m.route.as_ref().unwrap().is_link);
    assert!(m.quality.as_ref().unwrap().sharpness > 0.0);
    assert_eq!(pkg.file(&f.sensor_path(&sid).unwrap()).unwrap().size, bytes.len() as u64);
    let stripped = root.join("photos.gsCapture");
    capture_app_lib::exporter::export_with_progress_and_delivery(
        store, &pid, ids, &stripped, true, &Limits::DEFAULT, &|| false, &|_| {}, |_| Ok(()),
    ).unwrap();
    let photos = read_package(&mut File::open(stripped).unwrap(), &Limits::DEFAULT).unwrap();
    assert_eq!(photos.stats.entry_count, 3);
    assert!(photos.manifest.required_features.is_empty());
    assert!(photos.manifest.sessions[0].frames[0].geometry.is_none());
    assert_ne!(photos.manifest.sessions[0].session_id, sid);
    let branch = store.branch_reselection_session(&pid, &sid, &[saved.frame_id]).unwrap();
    let full = root.join("copy.gsCapture");
    export_sessions_v1(store, &pid, &[branch.session_id], &full, &Limits::DEFAULT, &|| false).unwrap();
    let copy = read_package(&mut File::open(full).unwrap(), &Limits::DEFAULT).unwrap();
    assert_eq!(copy.stats.entry_count, 4);
    let m = copy.manifest.sessions[0].frames[0].geometry.as_ref().unwrap().metadata.as_ref().unwrap();
    assert_eq!(m.route.as_ref().unwrap().source_session_id.as_ref(), Some(&sid));
    let _ = fs::remove_dir_all(root);
}

#[test]
fn c09_two_projects_isolated_crash_recovery_reshoot_and_cache_clear() {
    let root = temp_dir("c09");
    let store = CaptureStore::open(root.join("data")).unwrap();

    // Two isolated projects created offline.
    let p1 = store.create_project("项目甲").unwrap();
    let p2 = store.create_project("项目乙").unwrap();
    assert_ne!(p1.project_id, p2.project_id);

    let s1 = store.create_session(&p1.project_id, None, "capture").unwrap();
    let s2 = store.create_session(&p2.project_id, None, "capture").unwrap();
    let f1 = store
        .save_frame(&p1.project_id, &s1.session_id, &make_sharp_jpeg(10), 0)
        .unwrap();
    let _f2 = store
        .save_frame(&p1.project_id, &s1.session_id, &make_sharp_jpeg(80), 400_000)
        .unwrap();
    let _p2f1 = store
        .save_frame(&p2.project_id, &s2.session_id, &make_sharp_jpeg(150), 0)
        .unwrap();

    // Simulate killed process leaving:
    // (a) a truncated temp file for a pending frame;
    // (b) a complete valid JPEG temp file for another pending frame.
    let sess_images = store
        .root()
        .join("projects")
        .join(&p1.project_id)
        .join("sessions")
        .join(&s1.session_id)
        .join("images");
    let corrupt_tmp = sess_images.join("000003.jpg.tmp");
    File::create(&corrupt_tmp).unwrap().write_all(b"partial-jpg").unwrap();
    let good_tmp = sess_images.join("000004.jpg.tmp");
    File::create(&good_tmp)
        .unwrap()
        .write_all(&make_sharp_jpeg(210))
        .unwrap();
    {
        let conn = rusqlite::Connection::open(store.db_path()).unwrap();
        let rel3 = format!(
            "projects/{}/sessions/{}/images/000003.jpg",
            p1.project_id, s1.session_id
        );
        let rel4 = format!(
            "projects/{}/sessions/{}/images/000004.jpg",
            p1.project_id, s1.session_id
        );
        conn.execute(
            "INSERT INTO frames (frame_id, session_id, project_id, rel_path, sha256, byte_len, width, height, t_us, state, selected, created_at)
             VALUES ('000003', ?1, ?2, ?3, '', 0, 0, 0, 800000, 'pending', 1, '2026-12-22T06:00:00Z')",
            params![s1.session_id, p1.project_id, rel3],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO frames (frame_id, session_id, project_id, rel_path, sha256, byte_len, width, height, t_us, state, selected, created_at)
             VALUES ('000004', ?1, ?2, ?3, '', 0, 0, 0, 1200000, 'pending', 1, '2026-12-22T06:00:01Z')",
            params![s1.session_id, p1.project_id, rel4],
        )
        .unwrap();
    }

    // Reopen and recover.
    let reopened = CaptureStore::open(root.join("data")).unwrap();
    let report = reopened.recover().unwrap();
    assert_eq!(report.recovered_frames, 1);
    assert_eq!(report.quarantined_files, 1);
    assert_eq!(report.missing_frames, 0);

    let frames_p1 = reopened.list_frames(&s1.session_id).unwrap();
    assert_eq!(
        frames_p1.iter().filter(|f| f.state == FrameState::Committed).count(),
        3
    );
    assert_eq!(
        frames_p1.iter().filter(|f| f.state == FrameState::Quarantined).count(),
        1
    );
    // Project 2 completely isolated.
    assert_eq!(reopened.list_frames(&s2.session_id).unwrap().len(), 1);

    // Reshoot creates a new session.
    let reshoot = reopened
        .create_session(&p1.project_id, Some(&s1.session_id), "reshoot")
        .unwrap();
    assert_ne!(reshoot.session_id, s1.session_id);
    assert_eq!(reshoot.parent_session_id.as_deref(), Some(s1.session_id.as_str()));

    // Clearing thumbnail cache (including write-through thumbnails generated on save)
    // never deletes original images.
    let initial_freed = reopened.clear_thumbnail_cache().unwrap();
    assert!(initial_freed > 0);
    let thumb_dir = reopened.thumb_cache_dir().join(&p1.project_id);
    fs::create_dir_all(&thumb_dir).unwrap();
    File::create(thumb_dir.join("000001.jpg")).unwrap().write_all(b"thumb").unwrap();
    let freed = reopened.clear_thumbnail_cache().unwrap();
    assert_eq!(freed, 5);
    assert!(reopened.abs_path(&f1.rel_path).is_file());

    // Delete impact reports accurate counts.
    let impact = reopened.project_delete_impact(&p1.project_id).unwrap();
    assert_eq!(impact.session_count, 2);
    assert_eq!(impact.frame_count, 3);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn c09_quality_hints_are_recoverable_and_originals_stay_immutable() {
    let root = temp_dir("quality");
    let store = CaptureStore::open(root.join("data")).unwrap();
    let p = store.create_project("质检项目").unwrap();
    let s = store.create_session(&p.project_id, None, "capture").unwrap();

    let sharp = store
        .save_frame(&p.project_id, &s.session_id, &make_sharp_jpeg(40), 0)
        .unwrap();
    let flat = store
        .save_frame(&p.project_id, &s.session_id, &make_flat_blur_jpeg(), 300_000)
        .unwrap();
    let dup = store
        .save_frame(&p.project_id, &s.session_id, &make_sharp_jpeg(40), 600_000)
        .unwrap();

    let summary = analyze_session_quality(&store, &s.session_id).unwrap();
    assert_eq!(summary.analyzed_count, 3);
    assert!(summary.blur_hint_count >= 1);

    // Originals are never modified or deleted; user can exclude & restore freely.
    assert_eq!(store.sha256_of_frame_file(&sharp).unwrap(), sharp.sha256);
    assert_eq!(store.sha256_of_frame_file(&flat).unwrap(), flat.sha256);
    assert_eq!(store.sha256_of_frame_file(&dup).unwrap(), dup.sha256);

    store.set_frame_selected(&s.session_id, &flat.frame_id, false).unwrap();
    store.set_frame_selected(&s.session_id, &flat.frame_id, true).unwrap();
    let frames = store.list_frames(&s.session_id).unwrap();
    assert!(frames.iter().all(|f| f.selected));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn c10_export_v1_roundtrip_cancel_and_reselection_branching() {
    let root = temp_dir("export");
    let store = CaptureStore::open(root.join("data")).unwrap();
    let p = store.create_project("导出中文项目").unwrap();
    let s1 = store.create_session(&p.project_id, None, "capture").unwrap();
    let s2 = store.create_session(&p.project_id, Some(&s1.session_id), "reshoot").unwrap();

    store
        .save_frame(&p.project_id, &s1.session_id, &make_sharp_jpeg(30), 0)
        .unwrap();
    store
        .save_frame(&p.project_id, &s1.session_id, &make_sharp_jpeg(90), 500_000)
        .unwrap();
    store
        .save_frame(&p.project_id, &s2.session_id, &make_sharp_jpeg(160), 0)
        .unwrap();

    let session_ids = vec![s1.session_id.clone(), s2.session_id.clone()];
    let est = estimate_export(&store, &p.project_id, &session_ids, &Limits::DEFAULT).unwrap();
    assert_eq!(est.frame_count, 3);
    assert!(!est.exceeds_limits);

    // Cancelled export writes nothing.
    let out_path = root.join("中文导出.gsCapture");
    let cancel_err = export_sessions_v1(
        &store,
        &p.project_id,
        &session_ids,
        &out_path,
        &Limits::DEFAULT,
        &|| true,
    )
    .unwrap_err();
    assert!(cancel_err.contains("EXPORT_CANCELLED"));
    assert!(!out_path.exists());

    // Full export succeeds and desktop reader verifies it cleanly.
    let outcome = export_sessions_v1(
        &store,
        &p.project_id,
        &session_ids,
        &out_path,
        &Limits::DEFAULT,
        &|| false,
    )
    .unwrap();
    assert_eq!(outcome.frame_count, 3);
    assert_eq!(outcome.session_count, 2);

    let mut f = File::open(&out_path).unwrap();
    let pkg = read_package(&mut f, &Limits::DEFAULT).unwrap();
    assert_eq!(pkg.manifest.project_id, p.project_id);
    assert_eq!(pkg.manifest.project_name, "导出中文项目");
    assert_eq!(pkg.manifest.sessions.len(), 2);

    // Verify no absolute host path leaked into manifest.
    let manifest_text = format!("{:?}", pkg.manifest);
    assert!(!manifest_text.contains(&root.to_string_lossy().to_string()));

    // Re-selection branches a new session without mutating the exported one.
    let branched = store
        .branch_reselection_session(&p.project_id, &s1.session_id, &["000001".to_string()])
        .unwrap();
    assert_ne!(branched.session_id, s1.session_id);
    assert_eq!(branched.kind, "reselection");
    assert_eq!(branched.committed_frame_count, 1);
    assert_eq!(store.list_frames(&s1.session_id).unwrap().len(), 2);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn p2_rename_corrupt_quality_preview_and_lan_sender_resume() {
    use capture_app_lib::lan::{ensure_sender_id, parse_pairing_json, LanSendRequest, LanSenderJob};
    use capture_lan::{accept_one_transfer, open_receiver};
    use std::thread;

    let root = temp_dir("p2_extra");
    let store = CaptureStore::open(root.join("data")).unwrap();
    let p = store.create_project("原始名称").unwrap();
    let original_id = p.project_id.clone();

    // Project rename preserves stable project_id.
    store.rename_project(&original_id, "重命名项目").unwrap();
    let renamed = store.list_projects().unwrap();
    assert_eq!(renamed.len(), 1);
    assert_eq!(renamed[0].project_id, original_id);
    assert_eq!(renamed[0].name, "重命名项目");

    let s = store.create_session(&original_id, None, "capture").unwrap();
    let f1 = store
        .save_frame(&original_id, &s.session_id, &make_sharp_jpeg(25), 0)
        .unwrap();
    let f2 = store
        .save_frame(&original_id, &s.session_id, &make_sharp_jpeg(110), 400_000)
        .unwrap();

    // High-res lightbox preview decodes cleanly.
    let preview = store.preview_image(&s.session_id, &f1.frame_id).unwrap();
    assert!(image::load_from_memory(&preview).is_ok());

    // Corrupt a committed file on disk after save; quality analysis flags it without crashing.
    fs::write(store.abs_path(&f2.rel_path), b"corrupted-bytes").unwrap();
    let summary = analyze_session_quality(&store, &s.session_id).unwrap();
    assert_eq!(summary.analyzed_count, 2);
    assert_eq!(summary.corrupt_count, 1);
    let f2_after = store
        .list_frames(&s.session_id)
        .unwrap()
        .into_iter()
        .find(|f| f.frame_id == f2.frame_id)
        .unwrap();
    assert!(f2_after.quality_note.as_deref().unwrap_or("").contains("损坏"));

    // Exclude corrupt frame, then verify LAN sender prepare -> interrupt -> resume.
    store.set_frame_selected(&s.session_id, &f2.frame_id, false).unwrap();
    let sender_id = ensure_sender_id(&store).unwrap();
    assert_eq!(ensure_sender_id(&store).unwrap(), sender_id);

    let recv_dir = root.join("recv");
    let (listener, handle) = open_receiver("127.0.0.1:0", "Desktop-P2", &recv_dir, 60).unwrap();
    let qr_json = handle
        .offer
        .clone()
        .with_receiver_host("127.0.0.1")
        .to_qr_json()
        .unwrap();
    let parsed_offer = parse_pairing_json(&qr_json).unwrap();
    assert_eq!(parsed_offer.receiver_host.as_deref(), Some("127.0.0.1"));

    let job = LanSenderJob::default();
    let staging_dir = root.join("staging");
    let prepared = job
        .prepare_package(
            &store,
            &Limits::DEFAULT,
            &staging_dir,
            &original_id,
            std::slice::from_ref(&s.session_id),
            |_| {},
        )
        .unwrap();
    // Re-preparing identical selection reuses the exact same package_id for resume.
    let prepared_again = job
        .prepare_package(
            &store,
            &Limits::DEFAULT,
            &staging_dir,
            &original_id,
            std::slice::from_ref(&s.session_id),
            |_| {},
        )
        .unwrap();
    assert_eq!(prepared.package_id, prepared_again.package_id);

    let req = LanSendRequest {
        project_id: original_id.clone(),
        session_ids: vec![s.session_id.clone()],
        receiver_host: "127.0.0.1".to_string(),
        receiver_port: parsed_offer.port,
        short_code: parsed_offer.short_code.clone(),
        session_token: parsed_offer.session_token.clone(),
        receiver_name: Some(parsed_offer.receiver_name.clone()),
        expires_at_unix: Some(parsed_offer.expires_at_unix),
        sender_name: Some("Test Phone".to_string()),
    };

    // Attempt 1: interrupted after 512 bytes.
    let job1 = job.clone();
    let prep1 = prepared.clone();
    let sid1 = sender_id.clone();
    let req1 = req.clone();
    let tx1 = thread::spawn(move || job1.transmit_prepared(&prep1, &sid1, &req1, Some(512), |_| {}));
    assert!(accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(())).is_err());
    let res1 = tx1.join().unwrap();
    assert_eq!(res1.status, "cancelled");
    assert!(res1.resume_available);
    assert!(prepared.package_path.is_file());

    // Attempt 2: resumes from 512 bytes to completion and clears staging file.
    let job2 = job.clone();
    let prep2 = prepared.clone();
    let sid2 = sender_id.clone();
    let req2 = req.clone();
    let tx2 = thread::spawn(move || {
        let mut resumed_from = 0u64;
        let res = job2.transmit_prepared(&prep2, &sid2, &req2, None, |p| {
            if p.resumed_from_bytes > 0 {
                resumed_from = p.resumed_from_bytes;
            }
        });
        (res, resumed_from)
    });
    let got = accept_one_transfer(&listener, &handle, &recv_dir, &Limits::DEFAULT, |_| Ok(())).unwrap();
    assert_eq!(got.verified_package.manifest.package_id, prepared.package_id);
    assert_eq!(got.verified_package.manifest.project_name, "重命名项目");
    let (res2, resumed_from) = tx2.join().unwrap();
    assert_eq!(res2.status, "succeeded");
    assert!(!res2.resume_available);
    assert_eq!(resumed_from, 512);
    // LAN send never locks local session as exported_at.
    assert!(store.list_sessions(&original_id).unwrap()[0].exported_at.is_none());
    assert!(!prepared.package_path.exists());

    let _ = fs::remove_dir_all(&root);
}
