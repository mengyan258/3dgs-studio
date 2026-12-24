//! C04 · Every F3 fault package is refused with a specific reason before
//! anything could be written, and the writer and reader share one set of limits.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;

use capture_format::{
    read_directory, read_package, write_package, Error, Frame, LimitKind, Limits, Manifest,
    PayloadSource, Session, WriteOptions,
};
use common::*;

fn f2() -> (Manifest, BTreeMap<String, Vec<u8>>) {
    (f2_manifest(), f2_images())
}

fn reject(bytes: &[u8]) -> Error {
    read_package(Cursor::new(bytes), &Limits::default()).expect_err("package must be refused")
}

/// Rebuilds the F2 package with an edited manifest and returns the read error.
fn reject_manifest(edit: impl FnOnce(&mut serde_json::Value)) -> Error {
    let (manifest, images) = f2();
    let mut files = entries_of(&write_bytes(&manifest, &images));
    let mut value: serde_json::Value =
        serde_json::from_slice(&files["manifest.json"]).expect("manifest json");
    edit(&mut value);
    files.insert(
        "manifest.json".to_owned(),
        serde_json::to_vec_pretty(&value).expect("manifest json"),
    );
    refresh_checksum(&mut files, "manifest.json");
    reject(&raw_zip_files(&files))
}

fn contains(haystack: &[u8], signature: &[u8]) -> bool {
    haystack
        .windows(signature.len())
        .any(|window| window == signature)
}

#[test]
fn c04_hostile_entry_names_are_refused() {
    let cases: [(&str, &str); 7] = [
        ("../evil.jpg", "dot segment"),
        ("../../etc/passwd", "dot segment"),
        ("/tmp/evil.jpg", "absolute path"),
        ("C:/evil.jpg", "drive or stream separator"),
        ("images\\s01\\000001.jpg", "backslash separator"),
        ("images//000001.jpg", "empty segment"),
        ("images/./000001.jpg", "dot segment"),
    ];
    for (name, reason) in cases {
        let (manifest, images) = f2();
        let mut files = entries_of(&write_bytes(&manifest, &images));
        let data = files.remove("images/s01/000001.jpg").expect("frame");
        files.insert(name.to_owned(), data);
        let err = reject(&raw_zip_files(&files));
        assert!(
            matches!(&err, Error::InvalidEntryPath { reason: found, .. } if *found == reason),
            "{name}: {err}"
        );
    }
}

#[test]
fn c04_links_and_special_files_are_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    let mut entries = to_raw(&files);
    entries.retain(|entry| entry.name != "images/s01/000001.jpg");
    let mut links = entries.clone();
    links.push(RawEntry {
        name: "images/s01/000001.jpg".to_owned(),
        data: b"images/s02/000001.jpg".to_vec(),
        unix_mode: Some(0o120777),
        directory: false,
    });
    let err = reject(&raw_zip(&links));
    assert!(
        matches!(&err, Error::UnsupportedEntryKind { path, kind: "symbolic link" } if path == "images/s01/000001.jpg"),
        "{err}"
    );

    let mut devices = entries;
    devices.push(RawEntry {
        name: "images/s01/000001.jpg".to_owned(),
        data: Vec::new(),
        unix_mode: Some(0o010600),
        directory: false,
    });
    let err = reject(&raw_zip(&devices));
    assert!(
        matches!(
            &err,
            Error::UnsupportedEntryKind {
                kind: "special file",
                ..
            }
        ),
        "{err}"
    );
}

#[test]
fn c04_duplicate_and_case_conflicting_entries_are_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    // Hand-built records allow a true repeat of the same name.
    let crafted = craft(&[
        Crafted {
            name: "manifest.json",
            data: &files["manifest.json"],
            method: 0,
            flags: 0,
            external_attributes: 0,
        },
        Crafted {
            name: "manifest.json",
            data: &files["manifest.json"],
            method: 0,
            flags: 0,
            external_attributes: 0,
        },
    ]);
    let err = reject(&crafted);
    assert!(
        matches!(err, Error::DuplicateEntry { ref path } if path == "manifest.json"),
        "{err}"
    );

    let mut conflicted = files;
    let twin = conflicted["images/s01/000001.jpg"].clone();
    conflicted.insert("images/S01/000001.jpg".to_owned(), twin);
    let err = reject(&raw_zip_files(&conflicted));
    assert!(
        matches!(&err, Error::CaseConflict { ref path, ref conflicts_with }
            if path == "images/s01/000001.jpg" && conflicts_with == "images/S01/000001.jpg"),
        "{err}"
    );
}

#[test]
fn c04_undeclared_and_missing_files_are_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    for extra in ["images/s01/extra.jpg", "notes.txt", "images/s01/000003.jpg"] {
        let mut with_extra = files.clone();
        with_extra.insert(extra.to_owned(), b"stray".to_vec());
        let err = reject(&raw_zip_files(&with_extra));
        assert!(
            matches!(&err, Error::UndeclaredEntry { ref path } if path == extra),
            "{extra}: {err}"
        );
    }
    let mut missing = files.clone();
    missing.remove("images/s02/000001.jpg").expect("frame");
    let err = reject(&raw_zip_files(&missing));
    assert!(
        matches!(err, Error::MissingEntry { ref path } if path == "images/s02/000001.jpg"),
        "{err}"
    );
    missing.remove("checksums.json").expect("checksums");
    let err = reject(&raw_zip_files(&missing));
    assert!(
        matches!(err, Error::MissingEntry { ref path } if path == "checksums.json"),
        "{err}"
    );

    // Directory entries are tolerated only as ancestors of declared files.
    let mut entries = to_raw(&files);
    entries.push(directory("images/"));
    entries.push(directory("images/s01/"));
    read_package(Cursor::new(raw_zip(&entries)), &Limits::default())
        .expect("ancestor directory entries are harmless");
    entries.push(directory("docs/"));
    let err = reject(&raw_zip(&entries));
    assert!(
        matches!(err, Error::UndeclaredEntry { ref path } if path == "docs/"),
        "{err}"
    );
}

#[test]
fn c04_checksum_faults_are_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    let checksums = || -> BTreeMap<String, String> {
        serde_json::from_slice(&files["checksums.json"]).expect("checksums json")
    };
    let rebuild = |checksums: &BTreeMap<String, String>| -> Vec<u8> {
        let mut files = files.clone();
        files.insert(
            "checksums.json".to_owned(),
            serde_json::to_vec_pretty(checksums).expect("checksums json"),
        );
        raw_zip_files(&files)
    };

    // Bytes changed while the stored checksum stayed the same.
    let mut tampered = files.clone();
    tampered.insert(
        "images/s01/000002.jpg".to_owned(),
        solid_jpeg(64, 48, [120, 120, 120]),
    );
    let err = reject(&raw_zip_files(&tampered));
    assert!(
        matches!(&err, Error::ChecksumMismatch { path, .. } if path == "images/s01/000002.jpg"),
        "{err}"
    );

    let mut missing = checksums();
    missing.remove("images/s01/000001.jpg").expect("entry");
    let err = reject(&rebuild(&missing));
    assert!(
        matches!(err, Error::ChecksumMissingFor { ref path } if path == "images/s01/000001.jpg"),
        "{err}"
    );

    let mut extra = checksums();
    extra.insert("extra.bin".to_owned(), "0".repeat(64));
    let err = reject(&rebuild(&extra));
    assert!(
        matches!(err, Error::ChecksumUndeclared { ref path } if path == "extra.bin"),
        "{err}"
    );

    let mut itself = checksums();
    itself.insert("checksums.json".to_owned(), "0".repeat(64));
    let err = reject(&rebuild(&itself));
    assert!(matches!(err, Error::ChecksumsCoverItself), "{err}");

    let mut short = checksums();
    short.insert("images/s01/000001.jpg".to_owned(), "abc".to_owned());
    let err = reject(&rebuild(&short));
    assert!(
        matches!(err, Error::ChecksumValueInvalid { ref path } if path == "images/s01/000001.jpg"),
        "{err}"
    );

    let digest = &checksums()["manifest.json"];
    let repeated =
        format!("{{\n  \"manifest.json\": \"{digest}\",\n  \"manifest.json\": \"{digest}\"\n}}");
    let err = reject(&rebuild_from_text(&files, repeated));
    assert!(
        matches!(err, Error::Json { ref path, ref reason } if path == "checksums.json" && reason.contains("repeated key")),
        "{err}"
    );

    let err = reject(&rebuild_from_text(&files, "[]".to_owned()));
    assert!(matches!(err, Error::ChecksumsNotAnObject), "{err}");
}

fn rebuild_from_text(files: &BTreeMap<String, Vec<u8>>, checksums: String) -> Vec<u8> {
    let mut files = files.clone();
    files.insert("checksums.json".to_owned(), checksums.into_bytes());
    raw_zip_files(&files)
}

type ImageFault = (&'static str, Vec<u8>, fn(&Error) -> bool);

#[test]
fn c04_image_faults_are_refused() {
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    let good = images["images/s01/000001.jpg"].clone();
    let cases: Vec<ImageFault> = vec![
        (
            "truncated file",
            good[..good.len() - 30].to_vec(),
            |err| matches!(err, Error::InvalidImage { ref reason, .. } if reason.contains("before the image is complete")),
        ),
        (
            "plain text",
            b"not an image at all".to_vec(),
            |err| matches!(err, Error::InvalidImage { ref reason, .. } if reason == "not a JPEG"),
        ),
        (
            "PNG renamed to .jpg",
            b"\x89PNG\r\n\x1a\nfake".to_vec(),
            |err| matches!(err, Error::InvalidImage { ref reason, .. } if reason == "not a JPEG"),
        ),
        (
            "EXIF orientation 6",
            with_exif_orientation(&good, 6),
            |err| matches!(err, Error::ImageOrientation { orientation: 6, .. }),
        ),
    ];
    for (label, data, accept) in cases {
        let mut files = files.clone();
        files.insert("images/s01/000001.jpg".to_owned(), data);
        refresh_checksum(&mut files, "images/s01/000001.jpg");
        let err = read_package(Cursor::new(raw_zip_files(&files)), &Limits::default())
            .expect_err(&format!("{label}: package must be refused"));
        assert!(
            accept(&err)
                && matches!(&err, Error::InvalidImage { path, .. } | Error::ImageOrientation { path, .. } if path == "images/s01/000001.jpg"),
            "{label}: {err}"
        );
    }

    // A scan cut short but still ending in EOI is a valid JPEG to every
    // decoder; the stored SHA-256 is what catches such damage.
    let mut cut_scan = files.clone();
    let mut damaged = good.clone();
    let end = damaged.len();
    damaged.drain(end - 60..end - 2);
    cut_scan.insert("images/s01/000001.jpg".to_owned(), damaged);
    let err = reject(&raw_zip_files(&cut_scan));
    assert!(
        matches!(&err, Error::ChecksumMismatch { path, .. } if path == "images/s01/000001.jpg"),
        "{err}"
    );

    // Orientation 1 is what v1 promises.
    let mut upright = files.clone();
    upright.insert(
        "images/s01/000001.jpg".to_owned(),
        with_exif_orientation(&good, 1),
    );
    refresh_checksum(&mut upright, "images/s01/000001.jpg");
    let package = read_package(Cursor::new(raw_zip_files(&upright)), &Limits::default())
        .expect("upright EXIF is accepted");
    assert_eq!(
        package
            .frame_image("s01", "000001")
            .expect("frame")
            .image
            .expect("jpeg")
            .orientation,
        Some(1)
    );
}

type ManifestFault = (&'static str, fn(&mut serde_json::Value), fn(&Error) -> bool);

#[test]
fn c04_manifest_faults_are_refused() {
    let cases: Vec<ManifestFault> = vec![
        (
            "missing field",
            |v| {
                v.as_object_mut().expect("object").remove("createdAt");
            },
            |err| matches!(err, Error::Manifest(_)),
        ),
        (
            "wrong type",
            |v| v["sessions"][0]["frames"][0]["tUs"] = serde_json::json!("0"),
            |err| matches!(err, Error::Manifest(_)),
        ),
        (
            "negative time",
            |v| v["sessions"][0]["frames"][0]["tUs"] = serde_json::json!(-1),
            |err| matches!(err, Error::Manifest(_)),
        ),
        (
            "fractional time",
            |v| v["sessions"][0]["frames"][0]["tUs"] = serde_json::json!(1.5),
            |err| matches!(err, Error::Manifest(_)),
        ),
        (
            "id with space",
            |v| v["projectId"] = serde_json::json!("proj 901"),
            |err| {
                matches!(
                    err,
                    Error::InvalidId {
                        field: "projectId",
                        ..
                    }
                )
            },
        ),
        (
            "empty id",
            |v| v["packageId"] = serde_json::json!(""),
            |err| {
                matches!(
                    err,
                    Error::InvalidId {
                        field: "packageId",
                        ..
                    }
                )
            },
        ),
        (
            "id with path separator",
            |v| v["sessions"][0]["sessionId"] = serde_json::json!("s/01"),
            |err| {
                matches!(
                    err,
                    Error::InvalidId {
                        field: "sessionId",
                        ..
                    }
                )
            },
        ),
        (
            "long id",
            |v| v["packageId"] = serde_json::json!("p".repeat(129)),
            |err| {
                matches!(
                    err,
                    Error::InvalidId {
                        field: "packageId",
                        ..
                    }
                )
            },
        ),
        (
            "path does not follow ids",
            |v| v["sessions"][0]["frames"][0]["path"] = serde_json::json!("images/s01/000002.jpg"),
            |err| matches!(err, Error::FramePathMismatch { .. }),
        ),
        (
            "time goes backwards",
            |v| {
                v["sessions"][0]["frames"][0]["tUs"] = serde_json::json!(20);
                v["sessions"][0]["frames"][1]["tUs"] = serde_json::json!(10);
            },
            |err| matches!(err, Error::TimeStampOutOfOrder { .. }),
        ),
        (
            "no sessions",
            |v| v["sessions"] = serde_json::json!([]),
            |err| matches!(err, Error::EmptySessions),
        ),
        (
            "session without frames",
            |v| v["sessions"][0]["frames"] = serde_json::json!([]),
            |err| matches!(err, Error::EmptyFrames { .. }),
        ),
        (
            "session id twice",
            |v| v["sessions"][1]["sessionId"] = serde_json::json!("S01"),
            |err| matches!(err, Error::DuplicateSessionId { .. }),
        ),
        (
            "frame id twice",
            |v| v["sessions"][0]["frames"][1]["frameId"] = serde_json::json!("000001"),
            |err| matches!(err, Error::DuplicateFrameId { .. }),
        ),
        (
            "local time zone",
            |v| v["createdAt"] = serde_json::json!("2026-12-21T17:00:00+08:00"),
            |err| matches!(err, Error::InvalidCreatedAt { .. }),
        ),
        (
            "impossible date",
            |v| v["createdAt"] = serde_json::json!("2026-13-21T09:00:00Z"),
            |err| matches!(err, Error::InvalidCreatedAt { .. }),
        ),
        (
            "empty feature name",
            |v| v["requiredFeatures"] = serde_json::json!([" "]),
            |err| matches!(err, Error::InvalidRequiredFeature { .. }),
        ),
    ];
    for (label, edit, accept) in cases {
        let err = reject_manifest(edit);
        assert!(accept(&err), "{label}: {err}");
    }

    // Raw text faults: repeated key, trailing content, invalid UTF-8.
    let (manifest, images) = f2();
    let files = entries_of(&write_bytes(&manifest, &images));
    let text = String::from_utf8(files["manifest.json"].clone()).expect("utf-8");
    let repeated = text.replace(
        "\"schemaVersion\": 1",
        "\"schemaVersion\": 1,\n  \"schemaVersion\": 1",
    );
    for (label, bytes) in [
        ("repeated key", repeated.into_bytes()),
        ("trailing content", format!("{text}\n{{}}").into_bytes()),
        ("invalid UTF-8", vec![0xFF, 0xFE, 0x7B, 0x7D]),
    ] {
        let mut files = files.clone();
        files.insert("manifest.json".to_owned(), bytes);
        let err = reject(&raw_zip_files(&files));
        assert!(
            matches!(&err, Error::Json { ref path, .. } if path == "manifest.json"),
            "{label}: {err}"
        );
    }
}

#[test]
fn c04_truncated_foreign_encrypted_and_compressed_packages_are_refused() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);
    for cut in [0usize, 22, 100, bytes.len() / 2, bytes.len() - 1] {
        let err = reject(&bytes[..cut]);
        let expected = if cut == 0 {
            matches!(err, Error::Archive(_) | Error::TruncatedPackage)
        } else {
            matches!(err, Error::TruncatedPackage)
        };
        assert!(expected, "cut at {cut}: {err}");
    }
    for foreign in [&b""[..], b"plain text", b"\x50\x4b\x03\x04short"] {
        let err = reject(foreign);
        assert!(
            matches!(err, Error::Archive(_) | Error::TruncatedPackage),
            "{err}"
        );
    }

    let files = entries_of(&bytes);
    let crafted = |flags: u16, method: u16| {
        let mut records = Vec::new();
        for (name, data) in &files {
            records.push(Crafted {
                name,
                data,
                method,
                flags,
                external_attributes: 0,
            });
        }
        craft(&records)
    };
    let err = reject(&crafted(0x0001, 0));
    assert!(
        matches!(err, Error::EncryptedEntry { ref path } if path == "checksums.json" || path == "manifest.json"),
        "{err}"
    );
    for method in [8u16, 12, 93, 99] {
        let err = reject(&crafted(0, method));
        assert!(
            matches!(err, Error::UnsupportedCompression { .. }),
            "method {method}: {err}"
        );
    }
}

#[test]
fn c04_limits_are_enforced_on_actual_sizes() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);
    let files = entries_of(&bytes);
    let total: u64 = files.values().map(Vec::len).sum::<usize>() as u64;
    let largest_image = images.values().map(Vec::len).max().expect("images") as u64;
    let largest_json = files["manifest.json"]
        .len()
        .max(files["checksums.json"].len()) as u64;
    let exact = Limits {
        max_package_bytes: bytes.len() as u64,
        max_entries: 5,
        max_entry_bytes: largest_image,
        max_total_bytes: total,
        max_json_bytes: largest_json,
        max_decoded_pixels: 64 * 48,
        max_path_bytes: 21,
    };
    read_package(Cursor::new(&bytes), &exact).expect("limits equal to the actual sizes are met");

    let tight = |edit: &dyn Fn(&mut Limits)| {
        let mut limits = exact;
        edit(&mut limits);
        limits
    };
    let cases: Vec<(LimitKind, Limits)> = vec![
        (
            LimitKind::PackageBytes,
            tight(&|l| l.max_package_bytes -= 1),
        ),
        (LimitKind::Entries, tight(&|l| l.max_entries = 4)),
        (LimitKind::EntryBytes, tight(&|l| l.max_entry_bytes -= 1)),
        (LimitKind::TotalBytes, tight(&|l| l.max_total_bytes -= 1)),
        (LimitKind::JsonBytes, tight(&|l| l.max_json_bytes -= 1)),
        (
            LimitKind::DecodedPixels,
            tight(&|l| l.max_decoded_pixels -= 1),
        ),
        (LimitKind::PathBytes, tight(&|l| l.max_path_bytes = 20)),
    ];
    for (kind, limits) in cases {
        let err = read_package(Cursor::new(&bytes), &limits).expect_err("tight limit refuses");
        assert!(
            matches!(&err, Error::LimitExceeded { kind: found, .. } if *found == kind),
            "{kind:?}: {err}"
        );
    }
}

#[test]
fn c04_writer_refuses_what_its_reader_would_refuse() {
    let (manifest, images) = f2();
    let reference = write_bytes(&manifest, &images);
    let files = entries_of(&reference);
    let exact = Limits {
        max_package_bytes: reference.len() as u64,
        max_entries: 5,
        max_entry_bytes: images.values().map(Vec::len).max().expect("images") as u64,
        max_total_bytes: files.values().map(Vec::len).sum::<usize>() as u64,
        max_json_bytes: files["manifest.json"]
            .len()
            .max(files["checksums.json"].len()) as u64,
        max_decoded_pixels: 64 * 48,
        ..Limits::default()
    };
    let mut out = Vec::new();
    write_package(
        &mut Cursor::new(&mut out),
        &manifest,
        &mut images.clone(),
        &exact,
        WriteOptions::default(),
    )
    .expect("writer meets limits equal to the actual sizes");
    assert_eq!(
        out, reference,
        "tight-but-sufficient limits do not change the bytes"
    );

    let tight = |edit: &dyn Fn(&mut Limits)| {
        let mut limits = exact;
        edit(&mut limits);
        limits
    };
    let cases: Vec<(LimitKind, Limits)> = vec![
        (
            LimitKind::PackageBytes,
            tight(&|l| l.max_package_bytes -= 1),
        ),
        (LimitKind::Entries, tight(&|l| l.max_entries = 4)),
        (LimitKind::EntryBytes, tight(&|l| l.max_entry_bytes -= 1)),
        (LimitKind::TotalBytes, tight(&|l| l.max_total_bytes -= 1)),
        (LimitKind::JsonBytes, tight(&|l| l.max_json_bytes -= 1)),
        (
            LimitKind::DecodedPixels,
            tight(&|l| l.max_decoded_pixels -= 1),
        ),
        (LimitKind::PathBytes, tight(&|l| l.max_path_bytes = 20)),
    ];
    for (kind, limits) in cases {
        let mut out = Vec::new();
        let err = write_package(
            &mut Cursor::new(&mut out),
            &manifest,
            &mut images.clone(),
            &limits,
            WriteOptions::default(),
        )
        .expect_err("writer refuses");
        assert!(
            matches!(err, Error::LimitExceeded { kind: found, .. } if found == kind),
            "{kind:?}: {err}"
        );
    }
}

#[test]
fn c04_writer_refuses_bad_payloads_and_manifests() {
    let (manifest, images) = f2();
    fn write<S: PayloadSource>(manifest: &Manifest, source: &mut S) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        write_package(
            &mut Cursor::new(&mut out),
            manifest,
            source,
            &Limits::default(),
            WriteOptions::default(),
        )
        .map(|_| out)
    }

    let mut missing = images.clone();
    missing.remove("images/s02/000001.jpg").expect("frame");
    assert!(matches!(
        write(&manifest, &mut missing),
        Err(Error::PayloadMissing { .. })
    ));

    let mut rotated = images.clone();
    rotated.insert(
        "images/s01/000001.jpg".to_owned(),
        with_exif_orientation(&images["images/s01/000001.jpg"], 8),
    );
    assert!(matches!(
        write(&manifest, &mut rotated),
        Err(Error::ImageOrientation { orientation: 8, .. })
    ));

    let mut text = images.clone();
    text.insert("images/s01/000001.jpg".to_owned(), b"not a jpeg".to_vec());
    assert!(matches!(
        write(&manifest, &mut text),
        Err(Error::InvalidImage { .. })
    ));

    let mut broken = manifest.clone();
    broken.sessions[0].frames[0].t_us = 7;
    broken.sessions[0].frames[1].t_us = 5;
    assert!(matches!(
        write(&broken, &mut images.clone()),
        Err(Error::TimeStampOutOfOrder { .. })
    ));
    let mut broken = manifest.clone();
    broken.schema_version = 2;
    assert!(matches!(
        write(&broken, &mut images.clone()),
        Err(Error::UnsupportedSchemaVersion { found: 2, .. })
    ));
    let mut broken = manifest.clone();
    broken.required_features = vec!["depth".to_owned()];
    assert!(matches!(
        write(&broken, &mut images.clone()),
        Err(Error::MissingRequiredFeatures { .. })
    ));
}

#[test]
fn c04_written_images_carry_no_metadata_but_keep_their_pixels() {
    let (manifest, images) = f2();
    let mut tagged = images.clone();
    tagged.insert(
        "images/s01/000001.jpg".to_owned(),
        with_exif_orientation(&images["images/s01/000001.jpg"], 1),
    );
    let package = read_package(
        Cursor::new(write_bytes(&manifest, &tagged)),
        &Limits::default(),
    )
    .expect("written package");
    let written = package.frame_image("s01", "000001").expect("frame");
    assert_eq!(
        written.image.expect("jpeg").orientation,
        None,
        "EXIF removed"
    );
    assert_eq!(
        written.sha256,
        sha256_hex(&images["images/s01/000001.jpg"]),
        "pixels untouched"
    );
}

#[test]
fn c04_zip64_archive_variant_is_read() {
    let (manifest, images) = f2();
    let classic = write_bytes(&manifest, &images);
    let zip64 = write_bytes_with(
        &manifest,
        &images,
        &Limits::default(),
        WriteOptions {
            force_zip64_archive: true,
        },
    );
    assert!(
        !contains(&classic, b"PK\x06\x06"),
        "classic layout by default"
    );
    assert!(
        contains(&zip64, b"PK\x06\x06"),
        "ZIP64 end of central directory"
    );
    assert_ne!(classic, zip64);
    assert_eq!(
        read_package(Cursor::new(&zip64), &Limits::default())
            .expect("zip64")
            .files,
        read_package(Cursor::new(&classic), &Limits::default())
            .expect("classic")
            .files
    );
}

#[test]
fn c04_failed_extraction_leaves_no_files() {
    let (manifest, images) = f2();
    let bytes = write_bytes(&manifest, &images);
    let package = read_package(Cursor::new(&bytes), &Limits::default()).expect("valid package");
    let stored = entries_of(&bytes);
    let target = &stored["images/s02/000001.jpg"];
    let at = find(&bytes, target);
    let mut damaged = bytes.clone();
    damaged[at + target.len() / 2] ^= 0xFF;

    let dir = TempDir::new("c04-extract");
    let dest = dir.path().join("staging");
    fs::create_dir(&dest).expect("staging dir");
    let err = package
        .extract_to(Cursor::new(damaged), &dest)
        .expect_err("damaged stream");
    assert!(matches!(err, Error::Archive(_)), "{err}");
    assert!(relative_files(&dest).is_empty(), "nothing is left behind");
}

#[test]
fn c04_directory_form_refuses_undeclared_files() {
    let (manifest, images) = f2();
    let dir = TempDir::new("c04-dir");
    let root = dir.path().join("package");
    fs::create_dir(&root).expect("root");
    let bytes = write_bytes(&manifest, &images);
    read_package(Cursor::new(&bytes), &Limits::default())
        .expect("valid package")
        .extract_to(Cursor::new(&bytes), &root)
        .expect("unpack");
    fs::write(root.join("images/s01/stray.jpg"), b"x").expect("stray");
    let err = read_directory(&root, &Limits::default()).expect_err("undeclared");
    assert!(
        matches!(err, Error::UndeclaredEntry { ref path } if path == "images/s01/stray.jpg"),
        "{err}"
    );

    let absent = dir.path().join("absent");
    let err = read_directory(&absent, &Limits::default()).expect_err("absent");
    assert!(matches!(err, Error::Io(_)), "{err}");
}

#[cfg(unix)]
#[test]
fn c04_directory_form_refuses_symbolic_links() {
    let (manifest, images) = f2();
    let dir = TempDir::new("c04-link");
    let root = dir.path().join("package");
    fs::create_dir(&root).expect("root");
    let bytes = write_bytes(&manifest, &images);
    read_package(Cursor::new(&bytes), &Limits::default())
        .expect("valid package")
        .extract_to(Cursor::new(&bytes), &root)
        .expect("unpack");
    fs::remove_file(root.join("images/s02/000001.jpg")).expect("remove");
    std::os::unix::fs::symlink(
        root.join("images/s01/000001.jpg"),
        root.join("images/s02/000001.jpg"),
    )
    .expect("symlink");
    let err = read_directory(&root, &Limits::default()).expect_err("link");
    assert!(
        matches!(
            err,
            Error::UnsupportedEntryKind {
                kind: "symbolic link",
                ..
            }
        ),
        "{err}"
    );
}

fn many_frames(count: usize) -> (Manifest, BTreeMap<String, Vec<u8>>) {
    let tiny = solid_jpeg(8, 8, [90, 120, 150]);
    let frames: Vec<Frame> = (0..count)
        .map(|index| Frame {
            frame_id: format!("f{index:06}"),
            path: format!("images/s/f{index:06}.jpg"),
            t_us: index as u64 * 33_000,
            focal_length_px: None,
            geometry: None,
        })
        .collect();
    let manifest = Manifest {
        schema_version: 1,
        package_id: "pkg_many".to_owned(),
        project_id: "proj_many".to_owned(),
        project_name: "很多帧".to_owned(),
        created_at: "2026-12-21T09:00:00Z".to_owned(),
        required_features: Vec::new(),
        sessions: vec![Session {
            session_id: "s".to_owned(),
            frames,
        }],
    };
    let images = manifest
        .frame_paths()
        .map(|path| (path.to_owned(), tiny.clone()))
        .collect();
    (manifest, images)
}

#[test]
fn c04_default_entry_limit_admits_9998_frames_and_refuses_9999() {
    let (manifest, images) = many_frames(9_998);
    let bytes = write_bytes(&manifest, &images);
    let package = read_package(Cursor::new(&bytes), &Limits::default()).expect("at the limit");
    assert_eq!(package.stats.entry_count, 10_000);
    assert_eq!(package.stats.image_count, 9_998);

    let (manifest, images) = many_frames(9_999);
    let mut out = Vec::new();
    let err = write_package(
        &mut Cursor::new(&mut out),
        &manifest,
        &mut images.clone(),
        &Limits::default(),
        WriteOptions::default(),
    )
    .expect_err("over the limit");
    assert!(
        matches!(
            err,
            Error::LimitExceeded {
                kind: LimitKind::Entries,
                ..
            }
        ),
        "{err}"
    );

    let raised = Limits {
        max_entries: 10_001,
        ..Limits::default()
    };
    let bytes = write_bytes_with(&manifest, &images, &raised, WriteOptions::default());
    assert!(matches!(
        read_package(Cursor::new(&bytes), &Limits::default()),
        Err(Error::LimitExceeded {
            kind: LimitKind::Entries,
            ..
        })
    ));
    assert_eq!(
        read_package(Cursor::new(&bytes), &raised)
            .expect("raised limit")
            .stats
            .entry_count,
        10_001
    );
}

/// Slow boundary: more entries than the classic ZIP directory can count, so the
/// ZIP64 directory record is exercised. The default limits stay far below it.
/// Run with `cargo test --release -- --ignored`.
#[test]
#[ignore = "writes and validates 65,536 entries; run explicitly"]
fn zip64_entry_count_boundary_is_beyond_the_default_limits() {
    let count = 65_536;
    let (manifest, images) = many_frames(count);
    let raised = Limits {
        max_entries: count + 2,
        ..Limits::default()
    };
    let bytes = write_bytes_with(&manifest, &images, &raised, WriteOptions::default());
    assert!(contains(&bytes, b"PK\x06\x06"), "ZIP64 directory record");
    assert!(matches!(
        read_package(Cursor::new(&bytes), &Limits::default()),
        Err(Error::LimitExceeded {
            kind: LimitKind::Entries,
            ..
        })
    ));
    let package = read_package(Cursor::new(&bytes), &raised).expect("raised limit");
    assert_eq!(package.stats.entry_count, count + 2);
}
