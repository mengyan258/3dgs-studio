use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::Path;

use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, DateTime, ZipWriter};

use crate::error::Error;
use crate::hash::to_hex;
use crate::jpeg;
use crate::limits::{LimitKind, Limits};
use crate::manifest::{self, Manifest};
use crate::read::{CHECKSUMS_PATH, MANIFEST_PATH};

/// Recommended file extension. Detection ignores case.
pub const PACKAGE_EXTENSION: &str = "gsCapture";

/// Whether a user-chosen file name looks like a capture package. Only the
/// extension is inspected; the content still has to be validated.
pub fn is_package_file_name(name: &str) -> bool {
    match name.len().checked_sub(PACKAGE_EXTENSION.len() + 1) {
        Some(stem) if stem > 0 => {
            name.as_bytes()[stem] == b'.'
                && name[stem + 1..].eq_ignore_ascii_case(PACKAGE_EXTENSION)
        }
        _ => false,
    }
}

/// Supplies JPEGs and any declared per-frame sensor packets.
pub trait PayloadSource {
    /// Opens the payload for a manifest path. Return
    /// [`io::ErrorKind::NotFound`] when there is none.
    fn open(&mut self, path: &str) -> io::Result<Box<dyn Read + '_>>;
}

macro_rules! map_source {
    ($($map:ty),* $(,)?) => {$(
        impl PayloadSource for $map {
            fn open(&mut self, path: &str) -> io::Result<Box<dyn Read + '_>> {
                match self.get(path) {
                    Some(bytes) => Ok(Box::new(bytes.as_slice())),
                    None => Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("no payload for `{path}`"),
                    )),
                }
            }
        }
    )*};
}

map_source!(BTreeMap<String, Vec<u8>>, HashMap<String, Vec<u8>>);

impl PayloadSource for &Path {
    fn open(&mut self, path: &str) -> io::Result<Box<dyn Read + '_>> {
        Ok(Box::new(File::open(self.join(path))?))
    }
}

/// Variants of the written container.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WriteOptions {
    /// Always emit the ZIP64 end-of-central-directory records. Packages within
    /// the default [`Limits`] do not need them, so this is off by default.
    pub force_zip64_archive: bool,
}

/// Outcome of [`write_package`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteReport {
    /// Size of the finished package.
    pub bytes_written: u64,
    /// The `checksums.json` mapping that was written.
    pub checksums: BTreeMap<String, String>,
}

/// Writes a complete package to `dst`.
///
/// The manifest is validated first, then every image is read, checked to be an
/// upright, decodable JPEG and stored without EXIF, XMP, IPTC or comment
/// segments. Images are stored uncompressed. The same [`Limits`] the reader
/// applies are enforced here, so the result is always readable.
///
/// Write to a temporary location and discard it on [`Error`]; the bytes already
/// written are not a valid package. On the same platform the output is
/// byte-for-byte reproducible for the same input.
pub fn write_package<W, S>(
    dst: &mut W,
    manifest: &Manifest,
    source: &mut S,
    limits: &Limits,
    options: WriteOptions,
) -> Result<WriteReport, Error>
where
    W: Write + Seek,
    S: PayloadSource,
{
    manifest.validate()?;
    manifest::check_required_features(&manifest.required_features)?;
    if manifest.file_count() > limits.max_entries {
        return Err(exceeded(
            LimitKind::Entries,
            limits.max_entries as u64,
            manifest.file_count() as u64,
        ));
    }

    // A fixed timestamp keeps the output reproducible; Stored avoids
    // compressing JPEGs twice.
    let entry_options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .large_file(true)
        .last_modified_time(DateTime::default())
        .unix_permissions(0o644);
    let mut zip = ZipWriter::new(&mut *dst);
    if options.force_zip64_archive {
        zip.set_raw_zip64_extensible_data_sector(Box::new([0u8; 4]));
    }

    let mut checksums: BTreeMap<String, String> = BTreeMap::new();
    let mut total = 0u64;

    // Preserve the original v1 serialization for basic packages. Compact
    // sensor metadata to stay within the existing JSON limit on long scans.
    let enriched = manifest.sessions.iter().flat_map(|s| &s.frames)
        .any(|f| f.geometry.as_ref().is_some_and(|g| g.metadata.is_some()));
    let manifest_bytes = if enriched {
        serde_json::to_vec(manifest)
    } else {
        serde_json::to_vec_pretty(manifest)
    }.map_err(|err| Error::Manifest(err.to_string()))?;
    account_json(&manifest_bytes, &mut total, limits)?;
    write_entry(&mut zip, MANIFEST_PATH, &manifest_bytes, entry_options)?;
    checksums.insert(
        MANIFEST_PATH.to_owned(),
        to_hex(&Sha256::digest(&manifest_bytes)),
    );

    for session in &manifest.sessions {
        for frame in &session.frames {
            if frame.path.len() > limits.max_path_bytes {
                return Err(exceeded(
                    LimitKind::PathBytes,
                    limits.max_path_bytes as u64,
                    frame.path.len() as u64,
                ));
            }
            let reader = source.open(&frame.path).map_err(|err| {
                if err.kind() == io::ErrorKind::NotFound {
                    Error::PayloadMissing {
                        path: frame.path.clone(),
                    }
                } else {
                    Error::Io(err)
                }
            })?;
            let mut data = Vec::new();
            reader
                .take(limits.max_entry_bytes.saturating_add(1))
                .read_to_end(&mut data)?;
            if data.len() as u64 > limits.max_entry_bytes {
                return Err(exceeded(
                    LimitKind::EntryBytes,
                    limits.max_entry_bytes,
                    data.len() as u64,
                ));
            }
            let info = jpeg::inspect(&data).map_err(|err| err.into_error(&frame.path, limits))?;
            if let Some(orientation) = info.orientation {
                if orientation != 1 {
                    return Err(Error::ImageOrientation {
                        path: frame.path.clone(),
                        orientation,
                    });
                }
            }
            jpeg::verify_decodable(&data, &info, limits)
                .map_err(|err| err.into_error(&frame.path, limits))?;
            let clean =
                jpeg::strip_metadata(&data).map_err(|err| err.into_error(&frame.path, limits))?;
            account(&clean, &mut total, limits)?;
            write_entry(&mut zip, &frame.path, &clean, entry_options)?;
            checksums.insert(frame.path.clone(), to_hex(&Sha256::digest(&clean)));
            if let Some(layout) = frame.samples() {
                let path = frame.sensor_path(&session.session_id).unwrap();
                let size = layout.byte_len().expect("validated sensor layout") as u64;
                if path.len() > limits.max_path_bytes {
                    return Err(exceeded(LimitKind::PathBytes, limits.max_path_bytes as u64, path.len() as u64));
                }
                if size > limits.max_entry_bytes {
                    return Err(exceeded(LimitKind::EntryBytes, limits.max_entry_bytes, size));
                }
                let mut packet = Vec::new();
                source.open(&path)?.take(size + 1).read_to_end(&mut packet)?;
                layout.validate_bytes(&packet)?;
                account(&packet, &mut total, limits)?;
                write_entry(&mut zip, &path, &packet, entry_options)?;
                checksums.insert(path, to_hex(&Sha256::digest(&packet)));
            }
        }
    }

    let checksum_bytes =
        serde_json::to_vec_pretty(&checksums).map_err(|err| Error::Manifest(err.to_string()))?;
    account_json(&checksum_bytes, &mut total, limits)?;
    write_entry(&mut zip, CHECKSUMS_PATH, &checksum_bytes, entry_options)?;

    zip.finish().map_err(zip_err)?;
    let bytes_written = dst.stream_position()?;
    if bytes_written > limits.max_package_bytes {
        return Err(exceeded(
            LimitKind::PackageBytes,
            limits.max_package_bytes,
            bytes_written,
        ));
    }
    Ok(WriteReport {
        bytes_written,
        checksums,
    })
}

fn write_entry<W: Write + Seek>(
    zip: &mut ZipWriter<&mut W>,
    name: &str,
    data: &[u8],
    options: SimpleFileOptions,
) -> Result<(), Error> {
    zip.start_file(name, options).map_err(zip_err)?;
    zip.write_all(data)?;
    Ok(())
}

/// Adds a file to the running totals and enforces the JSON and size limits.
fn account(bytes: &[u8], total: &mut u64, limits: &Limits) -> Result<(), Error> {
    *total += bytes.len() as u64;
    if *total > limits.max_total_bytes {
        return Err(exceeded(
            LimitKind::TotalBytes,
            limits.max_total_bytes,
            *total,
        ));
    }
    if *total > limits.max_package_bytes {
        return Err(exceeded(
            LimitKind::PackageBytes,
            limits.max_package_bytes,
            *total,
        ));
    }
    Ok(())
}

/// Enforces the JSON size limit separately, since both JSON files are bounded
/// on their own as well.
fn account_json(bytes: &[u8], total: &mut u64, limits: &Limits) -> Result<(), Error> {
    if bytes.len() as u64 > limits.max_json_bytes {
        return Err(exceeded(
            LimitKind::JsonBytes,
            limits.max_json_bytes,
            bytes.len() as u64,
        ));
    }
    account(bytes, total, limits)
}

fn zip_err(err: zip::result::ZipError) -> Error {
    Error::Io(err.into())
}

fn exceeded(kind: LimitKind, limit: u64, actual: u64) -> Error {
    Error::LimitExceeded {
        kind,
        limit,
        actual,
    }
}
