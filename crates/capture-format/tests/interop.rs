//! C03 · F2 is written, copied and read back; optional data is skipped and
//! incompatible packages are refused before anything could be written.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Cursor};

use capture_format::{
    is_package_file_name, read_directory, read_package, read_package_observed, write_package,
    Error, Extractor, FileKind, Limits, Manifest, Package, ReadObserver, Stats, WriteOptions,
};
use common::*;

fn f2() -> (Manifest, BTreeMap<String, Vec<u8>>) {
    (f2_manifest(), f2_images())
}

fn read(bytes: &[u8]) -> Package {
    read_package(Cursor::new(bytes), &Limits::default()).expect("valid package")
}

/// The example printed on the format page, unchanged.
const SPEC_EXAMPLE: &str = r#"{
  "schemaVersion": 1,
  "packageId": "pkg_483a",
  "projectId": "proj_c901",
  "projectName": "花园",
  "createdAt": "2026-12-21T09:00:00Z",
  "requiredFeatures": [],
  "sessions": [
    {
      "sessionId": "s01",
      "frames": [
        { "frameId": "000001", "path": "images/s01/000001.jpg", "tUs": 0 },
        { "frameId": "000002", "path": "images/s01/000002.jpg", "tUs": 380000 }
      ]
    },
    {
      "sessionId": "s02",
      "frames": [
        { "frameId": "000001", "path": "images/s02/000001.jpg", "tUs": 0 }
      ]
    }
  ]
}"#;

#[test]
fn c03_example_from_the_format_page_parses_and_validates() {
    let manifest: Manifest = serde_json::from_str(SPEC_EXAMPLE).expect("spec example parses");
    manifest.validate().expect("spec example is valid v1");
    assert_eq!(manifest.sessions[1].frames[0].path, "images/s02/000001.jpg");
    assert_eq!(manifest.sessions[0].frames[1].t_us, 380_000);
    assert_eq!(manifest.file_count(), 5);
    let again: Manifest =
        serde_json::from_str(&serde_json::to_string(&manifest).expect("serialise")).expect("parse");
    assert_eq!(again, manifest);
}

#[test]
fn c03_two_sessions_three_images_survive_write_copy_and_read() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);

    // A Chinese external name with an upper-case extension must not matter.
    let dir = TempDir::new("c03");
    let file = dir.path().join("花园 01.GSCAPTURE");
    fs::write(&file, &bytes).expect("copy package");
    let package = read_package(fs::File::open(file).expect("open"), &Limits::default())
        .expect("valid package");

    assert_eq!(package.manifest, manifest);
    assert_eq!(package.manifest.project_name, "花园");

    let image_paths: Vec<&str> = package
        .files
        .iter()
        .filter(|info| info.kind == FileKind::Image)
        .map(|info| info.path.as_str())
        .collect();
    assert_eq!(
        image_paths,
        [
            "images/s01/000001.jpg",
            "images/s01/000002.jpg",
            "images/s02/000001.jpg"
        ]
    );
    let kinds: Vec<FileKind> = package.files.iter().map(|info| info.kind).collect();
    assert_eq!(
        kinds,
        [
            FileKind::Manifest,
            FileKind::Image,
            FileKind::Image,
            FileKind::Image,
            FileKind::Checksums
        ]
    );

    // Every frame maps to exactly one image of its own session.
    for session in &package.manifest.sessions {
        for frame in &session.frames {
            let image = package
                .frame_image(&session.session_id, &frame.frame_id)
                .expect("frame has its image");
            assert_eq!(image.path, frame.path);
        }
    }
    let first = package.frame_image("s01", "000001").expect("s01 frame");
    let second = package.frame_image("s02", "000001").expect("s02 frame");
    assert_ne!(
        first.sha256, second.sha256,
        "same frame ID, different content"
    );
    let (a, b) = (first.image.expect("jpeg"), second.image.expect("jpeg"));
    assert_eq!((a.width, a.height), (64, 48));
    assert_eq!((b.width, b.height), (48, 64));
    assert_eq!((a.orientation, a.has_gps), (None, false));

    // Every file is byte-identical to its source, and time order is kept.
    for (path, source) in &images {
        assert_eq!(
            package.file(path).expect("file").sha256,
            sha256_hex(source),
            "{path}"
        );
    }
    let s01 = package.session("s01").expect("session");
    assert_eq!(
        s01.frames
            .iter()
            .map(|frame| frame.t_us)
            .collect::<Vec<_>>(),
        [0, 380_000]
    );
    assert!(s01
        .frames
        .windows(2)
        .all(|pair| pair[0].t_us <= pair[1].t_us));

    let file_bytes: u64 = package.files.iter().map(|info| info.size).sum();
    assert_eq!(
        package.stats,
        Stats {
            package_bytes: bytes.len() as u64,
            entry_count: 5,
            file_bytes,
            image_count: 3,
            session_count: 2,
        }
    );
}

#[test]
fn c03_unknown_optional_fields_are_skipped() {
    let (manifest, images) = f2();
    let mut files = entries_of(&write_bytes(&manifest, &images));
    let mut value: serde_json::Value =
        serde_json::from_slice(&files["manifest.json"]).expect("manifest json");
    value["cameraHint"] = serde_json::json!({ "lens": "wide" });
    value["sessions"][0]["weather"] = serde_json::json!("sunny");
    value["sessions"][0]["frames"][0]["note"] = serde_json::json!("golden hour");
    files.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec_pretty(&value).expect("manifest json"),
    );
    refresh_checksum(&mut files, "manifest.json");

    let package = read(&raw_zip_files(&files));
    assert_eq!(package.manifest, manifest);
}

#[test]
fn c03_unknown_major_version_is_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    for version in [0u32, 2, 99] {
        let mut value: serde_json::Value =
            serde_json::from_slice(&files["manifest.json"]).expect("manifest json");
        value["schemaVersion"] = serde_json::json!(version);
        let mut files = files.clone();
        files.insert(
            "manifest.json".to_owned(),
            serde_json::to_vec_pretty(&value).expect("manifest json"),
        );
        refresh_checksum(&mut files, "manifest.json");
        let err = read_package(Cursor::new(raw_zip_files(&files)), &Limits::default())
            .expect_err("incompatible package");
        assert!(
            matches!(&err, Error::UnsupportedSchemaVersion { found, supported: 1 } if *found == version),
            "{err}"
        );
    }
}

#[test]
fn c03_unknown_required_feature_is_refused() {
    let (manifest, images) = f2();
    let mut files = entries_of(&write_bytes(&manifest, &images));
    let mut value: serde_json::Value =
        serde_json::from_slice(&files["manifest.json"]).expect("manifest json");
    value["requiredFeatures"] = serde_json::json!(["depth", "poses"]);
    files.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec_pretty(&value).expect("manifest json"),
    );
    refresh_checksum(&mut files, "manifest.json");
    let err = read_package(Cursor::new(raw_zip_files(&files)), &Limits::default())
        .expect_err("incompatible package");
    assert!(
        matches!(&err, Error::MissingRequiredFeatures { features } if features == &["depth".to_owned(), "poses".to_owned()]),
        "{err}"
    );
}

#[test]
fn c03_extract_copies_every_file_and_the_directory_form_reads_back() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);
    let package = read(&bytes);
    let dir = TempDir::new("c03-extract");
    let dest = dir.path().join("staging");
    fs::create_dir(&dest).expect("staging dir");

    package
        .extract_to(Cursor::new(&bytes), &dest)
        .expect("extract");

    let mut expected: Vec<String> = package.files.iter().map(|info| info.path.clone()).collect();
    expected.sort();
    assert_eq!(relative_files(&dest), expected);
    for info in &package.files {
        let copied = fs::read(dest.join(&info.path)).expect("copied file");
        assert_eq!(sha256_hex(&copied), info.sha256, "{}", info.path);
    }

    let from_directory = read_directory(&dest, &Limits::default()).expect("directory form");
    assert_eq!(from_directory.manifest, package.manifest);
    assert_eq!(from_directory.files, package.files);
    assert_eq!(from_directory.stats.entry_count, 5);
    assert_eq!(
        from_directory.stats.package_bytes, package.stats.file_bytes,
        "directory form reports the sum of its files"
    );

    // Extraction only ever targets a new, empty directory.
    let err = package
        .extract_to(Cursor::new(&bytes), &dest)
        .expect_err("not empty");
    assert!(matches!(err, Error::TargetNotEmpty { .. }), "{err}");
    let missing = dir.path().join("absent");
    let err = package
        .extract_to(Cursor::new(&bytes), &missing)
        .expect_err("not a directory");
    assert!(matches!(err, Error::NotADirectory { .. }), "{err}");
}

#[test]
fn c03_repeated_writes_of_the_same_input_are_identical() {
    let (manifest, images) = f2();
    let first = write_bytes(&manifest, &images);
    let second = write_bytes(&manifest, &images);
    assert_eq!(first, second);
    assert_eq!(sha256_hex(&first), sha256_hex(&second));
}

#[test]
fn c03_session_digest_tracks_content_not_package_identity() {
    let (manifest, images) = f2();
    let full = read(&write_bytes(&manifest, &images));
    let s01 = full.session_digest("s01").expect("s01");
    let s02 = full.session_digest("s02").expect("s02");
    assert_ne!(s01, s02);

    // Only s01 exported: the digest is the same as in the full package.
    let mut only_s01 = f2_manifest();
    only_s01.sessions.truncate(1);
    let package = read(&write_bytes(&only_s01, &images));
    assert_eq!(package.session_digest("s01").as_deref(), Some(s01.as_str()));
    assert_eq!(package.session_digest("s02"), None);

    // New package ID and export time: same sessions, same digests.
    let mut reexported = f2_manifest();
    reexported.package_id = "pkg_0d2e51bb".to_owned();
    reexported.created_at = "2027-01-02T18:30:00Z".to_owned();
    let package = read(&write_bytes(&reexported, &images));
    assert_eq!(package.session_digest("s01").as_deref(), Some(s01.as_str()));
    assert_eq!(package.session_digest("s02").as_deref(), Some(s02.as_str()));

    // Same session ID, one frame re-captured: a conflict, not a duplicate.
    let mut recaptured = images.clone();
    recaptured.insert(
        "images/s01/000002.jpg".to_owned(),
        solid_jpeg(64, 48, [200, 200, 40]),
    );
    let package = read(&write_bytes(&manifest, &recaptured));
    assert_ne!(package.session_digest("s01").as_deref(), Some(s01.as_str()));
    assert_eq!(package.session_digest("s02").as_deref(), Some(s02.as_str()));

    // A changed timestamp is a content change as well.
    let mut retimed = f2_manifest();
    retimed.sessions[0].frames[1].t_us = 400_000;
    let package = read(&write_bytes(&retimed, &images));
    assert_ne!(package.session_digest("s01").as_deref(), Some(s01.as_str()));

    // Project B reusing session ID `s01` is a different source.
    let mut project_b = f2_manifest();
    project_b.project_id = "proj_b7d2".to_owned();
    let package = read(&write_bytes(&project_b, &images));
    assert_ne!(package.session_digest("s01").as_deref(), Some(s01.as_str()));
}

#[test]
fn c03_file_name_detection_ignores_extension_case_only() {
    assert!(is_package_file_name("Garden.gsCapture"));
    assert!(is_package_file_name("花园 01.GSCAPTURE"));
    assert!(is_package_file_name("x.gscapture"));
    assert!(!is_package_file_name("Garden.zip"));
    assert!(!is_package_file_name(".gsCapture"));
    assert!(!is_package_file_name("gsCapture"));
    assert!(!is_package_file_name("a.gsCapture.zip"));
}

#[test]
fn c03_writer_takes_payloads_from_a_directory() {
    let (manifest, images) = f2();
    let dir = TempDir::new("c03-source");
    let root = dir.path().join("payload");
    for (path, bytes) in &images {
        let full = root.join(path);
        fs::create_dir_all(full.parent().expect("parent")).expect("dirs");
        fs::write(full, bytes).expect("payload");
    }
    let mut cursor = Cursor::new(Vec::new());
    write_package(
        &mut cursor,
        &manifest,
        &mut root.as_path(),
        &Limits::default(),
        WriteOptions::default(),
    )
    .expect("write from directory");
    let package = read(cursor.get_ref());
    assert_eq!(package.manifest, manifest);
    assert_eq!(package.stats.image_count, 3);
}

#[test]
fn c03_observer_sees_every_file_and_can_stop_the_read() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);

    #[derive(Default)]
    struct Seen {
        paths: Vec<String>,
        stop_before: Option<String>,
    }
    impl ReadObserver for Seen {
        fn progress(&mut self, done: usize, total: usize, path: &str) {
            assert_eq!(done, self.paths.len(), "one report per file, in read order");
            assert_eq!(total, 5);
            self.paths.push(path.to_owned());
        }
        fn is_cancelled(&self) -> bool {
            self.paths.last() == self.stop_before.as_ref()
        }
    }

    let mut seen = Seen::default();
    read_package_observed(Cursor::new(&bytes), &Limits::default(), &mut seen)
        .expect("valid package");
    assert_eq!(
        seen.paths,
        [
            "manifest.json",
            "images/s01/000001.jpg",
            "images/s01/000002.jpg",
            "images/s02/000001.jpg",
            "checksums.json",
        ]
    );

    let mut stopped = Seen {
        stop_before: Some("images/s02/000001.jpg".to_owned()),
        ..Default::default()
    };
    let err = read_package_observed(Cursor::new(&bytes), &Limits::default(), &mut stopped)
        .expect_err("cancelled");
    assert!(matches!(err, Error::Cancelled), "{err}");
    assert_eq!(stopped.paths.len(), 4);
}

#[test]
fn c03_extractor_copies_chosen_files_and_refuses_changed_bytes() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);
    let package = read(&bytes);
    let dir = TempDir::new("c03-extractor");
    let picked = dir.path().join("picked");
    let batch = picked.join("batch_001");
    let one = package.frame_image("s01", "000001").expect("frame");

    let mut extractor = Extractor::new(&package, Cursor::new(&bytes)).expect("open stream");
    extractor
        .copy_to(&one.path, &batch.join("000001.jpg"))
        .expect("copy");
    assert_eq!(relative_files(&picked), ["batch_001/000001.jpg"]);
    let copied = fs::read(batch.join("000001.jpg")).expect("copied file");
    assert_eq!(sha256_hex(&copied), one.sha256);

    // An existing file is never replaced.
    let err = extractor
        .copy_to(&one.path, &batch.join("000001.jpg"))
        .expect_err("exists");
    assert!(
        matches!(err, Error::Io(ref e) if e.kind() == io::ErrorKind::AlreadyExists),
        "{err}"
    );
    assert_eq!(fs::read(batch.join("000001.jpg")).unwrap(), copied);

    // Only validated package files can be copied.
    let err = extractor
        .copy_to("images/s01/999999.jpg", &batch.join("x.jpg"))
        .expect_err("not part of the package");
    assert!(matches!(err, Error::MissingEntry { .. }), "{err}");
    assert!(!batch.join("x.jpg").exists());

    // The stream holds other bytes than the ones that were validated.
    let mut swapped = images.clone();
    swapped.insert(
        "images/s01/000002.jpg".to_owned(),
        solid_jpeg(64, 48, [10, 200, 200]),
    );
    let mut extractor =
        Extractor::new(&package, Cursor::new(write_bytes(&manifest, &swapped))).expect("open");
    let two = package.frame_image("s01", "000002").expect("frame");
    let target = batch.join("000002.jpg");
    let err = extractor.copy_to(&two.path, &target).expect_err("changed");
    assert!(
        matches!(
            err,
            Error::SizeMismatch { .. } | Error::ChecksumMismatch { .. }
        ),
        "{err}"
    );
    assert!(!target.exists(), "a refused copy leaves no file behind");
    assert_eq!(relative_files(&picked), ["batch_001/000001.jpg"]);
}
