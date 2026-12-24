#![allow(dead_code)]

//! Test inputs from the acceptance page: F2 (three synthetic JPEGs in two
//! sessions) and the helpers used to derive the F3 fault packages from it.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use capture_format::{write_package, Frame, Limits, Manifest, Session, WriteOptions};
use image::{ImageBuffer, Rgb};
use sha2::{Digest, Sha256};

/// A plain colour JPEG of known size.
pub fn solid_jpeg(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let image = ImageBuffer::from_pixel(width, height, Rgb(rgb));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92)
        .encode_image(&image)
        .expect("encode test JPEG");
    out
}

/// F2: project A, session `s01` with two frames and `s02` with one. The frame ID
/// `000001` appears in both sessions.
pub fn f2_images() -> BTreeMap<String, Vec<u8>> {
    [
        ("images/s01/000001.jpg", (64, 48, [220, 40, 40])),
        ("images/s01/000002.jpg", (64, 48, [40, 200, 60])),
        ("images/s02/000001.jpg", (48, 64, [40, 80, 220])),
    ]
    .into_iter()
    .map(|(path, (width, height, rgb))| (path.to_owned(), solid_jpeg(width, height, rgb)))
    .collect()
}

pub fn session(id: &str, frames: &[(&str, u64)]) -> Session {
    Session {
        session_id: id.to_owned(),
        frames: frames
            .iter()
            .map(|(frame_id, t_us)| Frame {
                frame_id: (*frame_id).to_owned(),
                path: format!("images/{id}/{frame_id}.jpg"),
                t_us: *t_us,
                focal_length_px: None,
                geometry: None,
            })
            .collect(),
    }
}

/// The manifest matching [`f2_images`], with a Chinese display name.
pub fn f2_manifest() -> Manifest {
    Manifest {
        schema_version: 1,
        package_id: "pkg_7f3a9c2e".to_owned(),
        project_id: "proj_c901".to_owned(),
        project_name: "花园".to_owned(),
        created_at: "2026-12-21T09:00:00Z".to_owned(),
        required_features: Vec::new(),
        sessions: vec![
            session("s01", &[("000001", 0), ("000002", 380_000)]),
            session("s02", &[("000001", 0)]),
        ],
    }
}

pub fn write_bytes(manifest: &Manifest, images: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    write_bytes_with(
        manifest,
        images,
        &Limits::default(),
        WriteOptions::default(),
    )
}

pub fn write_bytes_with(
    manifest: &Manifest,
    images: &BTreeMap<String, Vec<u8>>,
    limits: &Limits,
    options: WriteOptions,
) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    write_package(&mut cursor, manifest, &mut images.clone(), limits, options)
        .expect("write test package");
    cursor.into_inner()
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A private directory below the system temp dir, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "capture-format-{tag}-{}-{nanos}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Every file below `root`, as sorted `/`-separated relative paths.
pub fn relative_files(root: &Path) -> Vec<String> {
    fn visit(root: &Path, dir: &Path, out: &mut Vec<String>) {
        for entry in fs::read_dir(dir).expect("read dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                visit(root, &path, out);
            } else {
                out.push(
                    path.strip_prefix(root)
                        .expect("below root")
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }
    let mut out = Vec::new();
    visit(root, root, &mut out);
    out.sort();
    out
}

#[derive(Clone)]
pub struct RawEntry {
    pub name: String,
    pub data: Vec<u8>,
    pub unix_mode: Option<u32>,
    pub directory: bool,
}

pub fn file(name: &str, data: impl Into<Vec<u8>>) -> RawEntry {
    RawEntry {
        name: name.to_owned(),
        data: data.into(),
        unix_mode: None,
        directory: false,
    }
}

pub fn directory(name: &str) -> RawEntry {
    RawEntry {
        name: name.to_owned(),
        data: Vec::new(),
        unix_mode: None,
        directory: true,
    }
}

/// Builds a structurally valid ZIP with the given entries, the way an archive
/// tool unrelated to this library would.
pub fn raw_zip(entries: &[RawEntry]) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for entry in entries {
        let mut options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .large_file(true);
        if let Some(mode) = entry.unix_mode {
            options = options
                .system(zip::System::Unix)
                .external_attributes(mode << 16);
        }
        if entry.directory {
            zip.add_directory(&entry.name, options)
                .expect("add directory");
        } else {
            zip.start_file(&entry.name, options).expect("start file");
            zip.write_all(&entry.data).expect("write entry");
        }
    }
    zip.finish().expect("finish zip").into_inner()
}

/// Packs a path → bytes map in sorted order.
pub fn raw_zip_files(files: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    raw_zip(
        &files
            .iter()
            .map(|(name, data)| file(name, data.clone()))
            .collect::<Vec<_>>(),
    )
}

pub struct Crafted<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub method: u16,
    pub flags: u16,
    pub external_attributes: u32,
}

/// Writes ZIP records by hand so that flags, methods and repeated names can be
/// set freely. All entries are stored with correct sizes and CRC values.
pub fn craft(entries: &[Crafted]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for entry in entries {
        let offset = out.len() as u32;
        let size = entry.data.len() as u32;
        let crc = crc32(entry.data);
        let name = entry.name.as_bytes();
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&entry.flags.to_le_bytes());
        out.extend_from_slice(&entry.method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(entry.data);

        central.extend_from_slice(b"PK\x01\x02");
        central.extend_from_slice(&((3 << 8) | 20u16).to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&entry.flags.to_le_bytes());
        central.extend_from_slice(&entry.method.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&entry.external_attributes.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name);
    }
    let directory_offset = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&directory_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Reads every entry of a valid package back into a map.
pub fn entries_of(bytes: &[u8]) -> BTreeMap<String, Vec<u8>> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes.to_vec())).expect("open zip");
    let mut out = BTreeMap::new();
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).expect("entry");
        let mut data = Vec::new();
        entry.read_to_end(&mut data).expect("read entry");
        out.insert(entry.name().expect("entry name").into_owned(), data);
    }
    out
}

pub fn to_raw(files: &BTreeMap<String, Vec<u8>>) -> Vec<RawEntry> {
    files
        .iter()
        .map(|(name, data)| file(name, data.clone()))
        .collect()
}

/// Recomputes the stored checksum of one file after its bytes were edited.
pub fn refresh_checksum(files: &mut BTreeMap<String, Vec<u8>>, path: &str) {
    let digest = sha256_hex(&files[path]);
    let mut checksums: BTreeMap<String, String> =
        serde_json::from_slice(&files["checksums.json"]).expect("checksums json");
    checksums.insert(path.to_owned(), digest);
    files.insert(
        "checksums.json".to_owned(),
        serde_json::to_vec_pretty(&checksums).expect("checksums json"),
    );
}

/// Inserts an EXIF APP1 segment carrying the given orientation after SOI.
pub fn with_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x0112u16.to_le_bytes());
    tiff.extend_from_slice(&3u16.to_le_bytes());
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&orientation.to_le_bytes());
    tiff.extend_from_slice(&0u16.to_le_bytes());
    tiff.extend_from_slice(&0u32.to_le_bytes());
    let mut segment = Vec::new();
    segment.extend_from_slice(b"Exif\0\0");
    segment.extend_from_slice(&tiff);
    let mut out = Vec::with_capacity(jpeg.len() + segment.len() + 4);
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((segment.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&segment);
    out.extend_from_slice(&jpeg[2..]);
    out
}

pub fn find(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("subslice present")
}
