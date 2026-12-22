//! Writes the acceptance samples to a directory of your choice.
//!
//! ```sh
//! cargo run --manifest-path crates/capture-format/Cargo.toml --example make_samples -- <directory>
//! ```
//!
//! `F2-basic.gsCapture` is the valid two-session package. Each `F3-*` file is
//! damaged in exactly one way, so the desktop import can be exercised without
//! a phone. Nothing here depends on user photos; the three JPEGs are
//! synthesised. `SHA256SUMS.txt` lists every file written.

#[path = "../tests/common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use capture_format::{read_package, Error, Limits};
use common::*;

fn main() {
    let output = std::env::args()
        .nth(1)
        .expect("usage: make_samples <output directory>");
    let output = Path::new(&output);
    fs::create_dir_all(output).expect("create output directory");

    let (manifest, images) = (f2_manifest(), f2_images());
    let valid = write_bytes(&manifest, &images);
    let files = entries_of(&valid);
    let frame = "images/s01/000001.jpg";
    let good = &images[frame];

    let with_manifest = |edit: &dyn Fn(&mut serde_json::Value)| -> Vec<u8> {
        let mut files = files.clone();
        let mut value: serde_json::Value =
            serde_json::from_slice(&files["manifest.json"]).expect("manifest json");
        edit(&mut value);
        files.insert(
            "manifest.json".to_owned(),
            serde_json::to_vec_pretty(&value).expect("manifest json"),
        );
        refresh_checksum(&mut files, "manifest.json");
        raw_zip_files(&files)
    };
    let with_frame = |data: Vec<u8>, repair_checksum: bool| -> Vec<u8> {
        let mut files = files.clone();
        files.insert(frame.to_owned(), data);
        if repair_checksum {
            refresh_checksum(&mut files, frame);
        }
        raw_zip_files(&files)
    };

    let samples: Vec<(&str, Vec<u8>)> = vec![
        ("F2-basic.gsCapture", valid.clone()),
        (
            "F3-schema-2.gsCapture",
            with_manifest(&|value| value["schemaVersion"] = serde_json::json!(2)),
        ),
        (
            "F3-feature-depth.gsCapture",
            with_manifest(&|value| value["requiredFeatures"] = serde_json::json!(["depth"])),
        ),
        (
            "F3-path-escape.gsCapture",
            rename(&files, frame, "../evil.jpg"),
        ),
        (
            "F3-undeclared-file.gsCapture",
            add(&files, "images/s01/stray.jpg", b"stray".to_vec()),
        ),
        (
            "F3-missing-file.gsCapture",
            remove(&files, "images/s02/000001.jpg"),
        ),
        (
            "F3-hash-mismatch.gsCapture",
            with_frame(solid_jpeg(64, 48, [120, 120, 120]), false),
        ),
        (
            "F3-corrupt-jpeg.gsCapture",
            with_frame(b"not a jpeg".to_vec(), true),
        ),
        (
            "F3-truncated-jpeg.gsCapture",
            with_frame(good[..good.len() - 30].to_vec(), true),
        ),
        (
            "F3-exif-rotated.gsCapture",
            with_frame(with_exif_orientation(good, 6), true),
        ),
        (
            "F3-truncated-package.gsCapture",
            valid[..valid.len() / 2].to_vec(),
        ),
        (
            "F3-duplicate-entry.gsCapture",
            craft(&[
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
            ]),
        ),
        (
            "F3-case-conflict.gsCapture",
            add(&files, "images/S01/000001.jpg", images[frame].clone()),
        ),
        (
            "F3-deflated-entry.gsCapture",
            craft(&[
                Crafted {
                    name: "checksums.json",
                    data: &files["checksums.json"],
                    method: 8,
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
            ]),
        ),
    ];

    let mut sums = String::new();
    for (name, bytes) in &samples {
        fs::write(output.join(name), bytes).expect("write sample");
        sums.push_str(&format!("{}  {name}\n", sha256_hex(bytes)));
    }
    fs::write(output.join("SHA256SUMS.txt"), sums).expect("write sums");

    let width = samples
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .expect("samples");
    for (name, bytes) in &samples {
        let outcome = read_package(Cursor::new(bytes), &Limits::default());
        let verdict = match outcome {
            Ok(package) => format!(
                "accepted: {} images, {} sessions",
                package.stats.image_count, package.stats.session_count
            ),
            Err(Error::UnsupportedSchemaVersion { .. } | Error::MissingRequiredFeatures { .. }) => {
                "refused: needs a newer app".to_owned()
            }
            Err(err) => format!("refused: {err}"),
        };
        println!("{name:<width$}  {:>7} bytes  {}", bytes.len(), verdict);
    }
    println!(
        "{} files written to {}",
        samples.len() + 1,
        output.display()
    );
}

fn rename(files: &BTreeMap<String, Vec<u8>>, from: &str, to: &str) -> Vec<u8> {
    let mut files = files.clone();
    let data = files.remove(from).expect("entry");
    files.insert(to.to_owned(), data);
    raw_zip_files(&files)
}

fn add(files: &BTreeMap<String, Vec<u8>>, name: &str, data: Vec<u8>) -> Vec<u8> {
    let mut files = files.clone();
    files.insert(name.to_owned(), data);
    raw_zip_files(&files)
}

fn remove(files: &BTreeMap<String, Vec<u8>>, name: &str) -> Vec<u8> {
    let mut files = files.clone();
    files.remove(name).expect("entry");
    raw_zip_files(&files)
}
