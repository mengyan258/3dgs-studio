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

    // Clearing thumbnail cache never deletes original images.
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
