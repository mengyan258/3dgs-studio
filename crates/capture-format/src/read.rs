use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use zip::read::ZipFile;
use zip::{CompressionMethod, ZipArchive};

use crate::error::Error;
use crate::hash::to_hex;
use crate::jpeg::{self, ImageInfo};
use crate::limits::{LimitKind, Limits};
use crate::manifest::{self, Manifest, Session};

/// Package path of the manifest.
pub const MANIFEST_PATH: &str = "manifest.json";
/// Package path of the checksum list.
pub const CHECKSUMS_PATH: &str = "checksums.json";
/// Optional features this reader understands. Basic v1 has none.
pub const SUPPORTED_FEATURES: &[&str] = &[crate::SENSOR_FEATURE];
const READ_BUFFER: usize = 64 * 1024;

/// Role of a file inside the package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    /// `manifest.json`.
    Manifest,
    /// `checksums.json`.
    Checksums,
    /// One frame image.
    Image,
    Sensors,
}

/// One validated file of a package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInfo {
    /// Package-relative path with `/` separators.
    pub path: String,
    /// Role of the file.
    pub kind: FileKind,
    /// Size in bytes.
    pub size: u64,
    /// Lowercase SHA-256 of the file bytes.
    pub sha256: String,
    /// JPEG details, for images only.
    pub image: Option<ImageInfo>,
}

/// Sizes of a validated package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Bytes of the package file. For the directory form, the sum of file sizes.
    pub package_bytes: u64,
    /// Regular files, including both JSON files.
    pub entry_count: usize,
    /// Uncompressed bytes of all regular files.
    pub file_bytes: u64,
    /// Number of frames.
    pub image_count: usize,
    /// Number of sessions.
    pub session_count: usize,
}

/// A package that passed every check.
///
/// It proves the bytes that were read were intact. Nothing has been written.
#[derive(Debug, Clone)]
pub struct Package {
    /// The parsed manifest.
    pub manifest: Manifest,
    /// Validated files: manifest first, then frames in manifest order, then checksums.
    pub files: Vec<FileInfo>,
    /// Sizes.
    pub stats: Stats,
}

/// Progress and cancellation for a long read.
///
/// Reading a large package decodes every image and can take a while. The
/// observer is told about each regular file before it is read; returning `true`
/// from [`ReadObserver::is_cancelled`] stops the read with [`Error::Cancelled`].
/// Nothing has been written in either case.
pub trait ReadObserver {
    /// One file is about to be read. `done` counts the files before it.
    fn progress(&mut self, done: usize, total: usize, path: &str) {
        let _ = (done, total, path);
    }
    /// Whether the read should stop.
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// An observer that never interrupts.
pub struct NoObserve;
impl ReadObserver for NoObserve {}

/// Validates a capture package held by a seekable stream.
///
/// Every limit is checked against the bytes actually read. An incompatible or
/// damaged package is reported as [`Error`] before any file is written
/// anywhere.
pub fn read_package<R: Read + Seek>(src: R, limits: &Limits) -> Result<Package, Error> {
    read_package_observed(src, limits, &mut NoObserve)
}

/// [`read_package`] with progress and cancellation.
pub fn read_package_observed<R: Read + Seek, O: ReadObserver>(
    mut src: R,
    limits: &Limits,
    observer: &mut O,
) -> Result<Package, Error> {
    let package_bytes = stream_length(&mut src)?;
    if package_bytes > limits.max_package_bytes {
        return Err(exceeded(
            LimitKind::PackageBytes,
            limits.max_package_bytes,
            package_bytes,
        ));
    }
    let mut signature = [0u8; 2];
    let read = src.read(&mut signature).unwrap_or(0);
    src.seek(SeekFrom::Start(0))?;
    let looks_like_zip = read == 2 && signature == *b"PK";
    let directory = |detail: &str| {
        if looks_like_zip {
            Error::TruncatedPackage
        } else {
            Error::Archive(format!("central directory: {detail}"))
        }
    };
    let entries = scan_central_directory(&mut src, package_bytes, limits, &directory)?;
    check_name_conflicts(entries.iter().map(|entry| entry.name.as_str()))?;
    src.seek(SeekFrom::Start(0))?;
    let mut archive = ZipArchive::new(src).map_err(|err| {
        if looks_like_zip {
            Error::TruncatedPackage
        } else {
            Error::Archive(err.to_string())
        }
    })?;
    archive.validate_header_consistency().map_err(|_| {
        Error::Archive("local headers disagree with the central directory".to_owned())
    })?;
    let mut source = ZipSource::collect(archive, package_bytes, limits, &entries)?;
    verify(&mut source, limits, observer)
}

/// Validates a capture package that has already been unpacked into `root`.
///
/// Applies the same rules as [`read_package`]. Symbolic links and special
/// files anywhere below `root` are refused.
pub fn read_directory(root: &Path, limits: &Limits) -> Result<Package, Error> {
    let mut source = DirectorySource::collect(root, limits)?;
    verify(&mut source, limits, &mut NoObserve)
}

/// Copies single validated files out of a package stream.
///
/// Built from a [`Package`] read from the same bytes. Each copy is hashed again
/// and must match the digest found while the package was validated, so a file
/// that changed in between is refused. Paths come from the validated manifest
/// and nothing is overwritten.
pub struct Extractor<'a, R: Read + Seek> {
    package: &'a Package,
    archive: ZipArchive<R>,
}

impl<'a, R: Read + Seek> Extractor<'a, R> {
    /// Opens `src`, the stream a validated package was read from.
    pub fn new(package: &'a Package, src: R) -> Result<Self, Error> {
        let archive = ZipArchive::new(src).map_err(|err| Error::Archive(err.to_string()))?;
        Ok(Self { package, archive })
    }

    /// Copies the validated file `path` to `dest`, which must not exist yet.
    pub fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), Error> {
        let info = self.package.file(path).ok_or_else(|| Error::MissingEntry {
            path: path.to_owned(),
        })?;
        copy_entry(&mut self.archive, info, dest)
    }
}

impl Package {
    /// A file by package path.
    pub fn file(&self, path: &str) -> Option<&FileInfo> {
        self.files.iter().find(|info| info.path == path)
    }

    /// A session by ID.
    pub fn session(&self, session_id: &str) -> Option<&Session> {
        self.manifest
            .sessions
            .iter()
            .find(|session| session.session_id == session_id)
    }

    /// The validated image of one frame.
    pub fn frame_image(&self, session_id: &str, frame_id: &str) -> Option<&FileInfo> {
        self.file(&format!("images/{session_id}/{frame_id}.jpg"))
    }

    /// Digest of one session's content: the ordered frames with their
    /// timestamps, image digests and pixel sizes.
    ///
    /// Two packages hold the same session when their digests match, whatever
    /// the package ID or export time. Content that differs under the same
    /// session ID produces different digests and must be treated as a conflict.
    pub fn session_digest(&self, session_id: &str) -> Option<String> {
        let session = self.session(session_id)?;
        let mut hasher = Sha256::new();
        hasher.update(b"capture-format session v1\n");
        hasher.update(self.manifest.project_id.as_bytes());
        hasher.update(b"\n");
        hasher.update(session_id.as_bytes());
        hasher.update(b"\n");
        for frame in &session.frames {
            let info = self.frame_image(session_id, &frame.frame_id)?;
            let image = info.image?;
            hasher.update(format!(
                "{}\t{}\t{}\t{}x{}\n",
                frame.frame_id, frame.t_us, info.sha256, image.width, image.height
            ));
            if let Some(focal) = frame.focal_length_px {
                hasher.update(format!("focal:{focal:.3}\n"));
            }
            if let Some(geometry) = &frame.geometry {
                if let Some(path) = frame.sensor_path(session_id) {
                    hasher.update(b"sensors:");
                    hasher.update(self.file(&path)?.sha256.as_bytes());
                }
                hasher.update(b"geometry:");
                hasher.update(serde_json::to_vec(geometry).ok()?);
                hasher.update(b"\n");
            }
        }
        Some(to_hex(&hasher.finalize()))
    }

    /// Copies the validated files from the package stream into `dest`.
    ///
    /// `dest` must already exist and be empty. Paths come from the validated
    /// manifest, never from unchecked entry names, and nothing is overwritten.
    /// Every file is hashed again while copying; on any failure the files this
    /// call created are removed again.
    pub fn extract_to<R: Read + Seek>(&self, src: R, dest: &Path) -> Result<(), Error> {
        match fs::symlink_metadata(dest) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(Error::NotADirectory {
                    path: display(dest),
                })
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Error::NotADirectory {
                    path: display(dest),
                })
            }
            Err(err) => return Err(Error::Io(err)),
        }
        if fs::read_dir(dest)?.next().is_some() {
            return Err(Error::TargetNotEmpty {
                path: display(dest),
            });
        }
        let mut archive = ZipArchive::new(src).map_err(|err| Error::Archive(err.to_string()))?;
        let mut written: Vec<PathBuf> = Vec::new();
        for info in &self.files {
            let mut target = dest.to_path_buf();
            for segment in info.path.split('/') {
                target.push(segment);
            }
            if let Err(err) = copy_entry(&mut archive, info, &target) {
                for path in written.drain(..).rev() {
                    let _ = fs::remove_file(path);
                }
                return Err(err);
            }
            written.push(target);
        }
        Ok(())
    }
}

/// Copies one validated entry to `target` and hashes the bytes on the way.
/// `target` must not exist yet; nothing is ever overwritten and a failed copy
/// leaves no file behind.
fn copy_entry<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    info: &FileInfo,
    target: &Path,
) -> Result<(), Error> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(target)?;
    let copied = (|| {
        let mut entry = archive
            .by_name(&info.path)
            .map_err(|err| Error::Archive(format!("cannot open `{}`: {err}", info.path)))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; READ_BUFFER];
        let mut count = 0u64;
        loop {
            let read = entry
                .read(&mut buffer)
                .map_err(|err| Error::Archive(format!("cannot read `{}`: {err}", info.path)))?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
            out.write_all(&buffer[..read])?;
            count += read as u64;
        }
        if count != info.size {
            return Err(Error::SizeMismatch {
                path: info.path.clone(),
                declared: info.size,
                actual: count,
            });
        }
        let actual = to_hex(&hasher.finalize());
        if actual != info.sha256 {
            return Err(Error::ChecksumMismatch {
                path: info.path.clone(),
                expected: info.sha256.clone(),
                actual,
            });
        }
        Ok(())
    })();
    if copied.is_err() {
        drop(out);
        let _ = fs::remove_file(target);
    }
    copied
}

/// Anything that can list files and hand out readers for them.
trait EntrySource {
    type Reader<'a>: Read + 'a
    where
        Self: 'a;

    fn files(&self) -> &[(String, u64)];
    fn dirs(&self) -> &[String];
    fn source_bytes(&self) -> u64;
    fn open(&mut self, path: &str) -> io::Result<Self::Reader<'_>>;
}

struct ZipSource<R> {
    archive: ZipArchive<R>,
    files: Vec<(String, u64)>,
    dirs: Vec<String>,
    package_bytes: u64,
}

impl<R: Read + Seek> ZipSource<R> {
    fn collect(
        archive: ZipArchive<R>,
        package_bytes: u64,
        limits: &Limits,
        entries: &[DirectoryEntry],
    ) -> Result<Self, Error> {
        let mut source = Self {
            archive,
            files: Vec::new(),
            dirs: Vec::new(),
            package_bytes,
        };
        let mut total = 0u64;
        for (index, entry) in entries.iter().enumerate() {
            let file = source
                .archive
                .by_index_raw(index)
                .map_err(|err| Error::Archive(err.to_string()))?;
            let raw = file.name_raw();
            let name = match std::str::from_utf8(raw) {
                Ok(name) => name,
                Err(_) => {
                    return Err(Error::InvalidEntryPath {
                        path: String::from_utf8_lossy(raw).into_owned(),
                        reason: "not UTF-8",
                    })
                }
            };
            let path = || name.to_owned();
            if file.is_symlink() {
                return Err(Error::UnsupportedEntryKind {
                    path: path(),
                    kind: "symbolic link",
                });
            }
            if file.is_dir() {
                let clean = name.strip_suffix('/').unwrap_or(name);
                validate_relative_path(clean, limits.max_path_bytes)?;
                source.dirs.push(clean.to_owned());
                continue;
            }
            validate_relative_path(name, limits.max_path_bytes)?;
            if let Some(mode) = file.unix_mode() {
                if mode & 0o170000 != 0o100000 {
                    return Err(Error::UnsupportedEntryKind {
                        path: path(),
                        kind: "special file",
                    });
                }
            }
            if file.encrypted() {
                return Err(Error::EncryptedEntry { path: path() });
            }
            // Stored is the only method v1 uses; the code comes from the raw
            // directory because this build has no decoder for other methods.
            let method = entry.method;
            if method != 0 {
                return Err(Error::UnsupportedCompression {
                    path: path(),
                    method: format!("{} ({method})", CompressionMethod::name_from_u16(method)),
                });
            }
            let size = file.size();
            if size != file.compressed_size() {
                return Err(Error::InconsistentSizes { path: path() });
            }
            if size > limits.max_entry_bytes {
                return Err(exceeded(
                    LimitKind::EntryBytes,
                    limits.max_entry_bytes,
                    size,
                ));
            }
            total += size;
            if total > limits.max_total_bytes {
                return Err(exceeded(
                    LimitKind::TotalBytes,
                    limits.max_total_bytes,
                    total,
                ));
            }
            source.files.push((name.to_owned(), size));
        }
        Ok(source)
    }
}

impl<R: Read + Seek> EntrySource for ZipSource<R> {
    type Reader<'a>
        = ZipFile<'a, R>
    where
        Self: 'a;

    fn files(&self) -> &[(String, u64)] {
        &self.files
    }

    fn dirs(&self) -> &[String] {
        &self.dirs
    }

    fn source_bytes(&self) -> u64 {
        self.package_bytes
    }

    fn open(&mut self, path: &str) -> io::Result<ZipFile<'_, R>> {
        self.archive.by_name(path).map_err(io::Error::other)
    }
}

struct DirectorySource {
    root: PathBuf,
    files: Vec<(String, u64)>,
    dirs: Vec<String>,
}

impl DirectorySource {
    fn collect(root: &Path, limits: &Limits) -> Result<Self, Error> {
        if !fs::symlink_metadata(root)?.is_dir() {
            return Err(Error::NotADirectory {
                path: display(root),
            });
        }
        let mut source = Self {
            root: root.to_path_buf(),
            files: Vec::new(),
            dirs: Vec::new(),
        };
        source.walk(root, "", limits)?;
        check_name_conflicts(
            source
                .files
                .iter()
                .map(|(name, _)| name.as_str())
                .chain(source.dirs.iter().map(String::as_str)),
        )?;
        Ok(source)
    }

    fn walk(&mut self, dir: &Path, prefix: &str, limits: &Limits) -> Result<(), Error> {
        let mut children: Vec<String> = fs::read_dir(dir)?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<io::Result<_>>()?;
        children.sort();
        for name in children {
            let path = dir.join(&name);
            let relative = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            let file_type = fs::symlink_metadata(&path)?.file_type();
            if file_type.is_symlink() {
                return Err(Error::UnsupportedEntryKind {
                    path: relative,
                    kind: "symbolic link",
                });
            }
            if file_type.is_dir() {
                validate_relative_path(&relative, limits.max_path_bytes)?;
                self.dirs.push(relative.clone());
                self.walk(&path, &relative, limits)?;
                continue;
            }
            if !file_type.is_file() {
                return Err(Error::UnsupportedEntryKind {
                    path: relative,
                    kind: "special file",
                });
            }
            validate_relative_path(&relative, limits.max_path_bytes)?;
            let size = fs::symlink_metadata(&path)?.len();
            if size > limits.max_entry_bytes {
                return Err(exceeded(
                    LimitKind::EntryBytes,
                    limits.max_entry_bytes,
                    size,
                ));
            }
            if self.files.len() + 1 > limits.max_entries {
                return Err(exceeded(
                    LimitKind::Entries,
                    limits.max_entries as u64,
                    (self.files.len() + 1) as u64,
                ));
            }
            self.files.push((relative, size));
        }
        Ok(())
    }
}

impl EntrySource for DirectorySource {
    type Reader<'a>
        = io::BufReader<fs::File>
    where
        Self: 'a;

    fn files(&self) -> &[(String, u64)] {
        &self.files
    }

    fn dirs(&self) -> &[String] {
        &self.dirs
    }

    fn source_bytes(&self) -> u64 {
        self.files.iter().map(|(_, size)| size).sum()
    }

    fn open(&mut self, path: &str) -> io::Result<io::BufReader<fs::File>> {
        let full = self.root.join(path);
        if !fs::symlink_metadata(&full)?.file_type().is_file() {
            return Err(io::Error::other(format!("`{path}` is not a regular file")));
        }
        Ok(io::BufReader::new(fs::File::open(full)?))
    }
}

/// Runs the format checks on any source. The source has already refused
/// hostile entry names, links, encryption and compression.
fn verify<S: EntrySource>(
    source: &mut S,
    limits: &Limits,
    observer: &mut impl ReadObserver,
) -> Result<Package, Error> {
    let files: Vec<(String, u64)> = source.files().to_vec();
    let dirs: Vec<String> = source.dirs().to_vec();
    let size_of: HashMap<&str, u64> = files
        .iter()
        .map(|(name, size)| (name.as_str(), *size))
        .collect();
    let size_of = |path: &str| size_of.get(path).copied();
    size_of(MANIFEST_PATH).ok_or_else(|| missing(MANIFEST_PATH))?;
    size_of(CHECKSUMS_PATH).ok_or_else(|| missing(CHECKSUMS_PATH))?;

    let manifest = parse_manifest(&read_text(source, MANIFEST_PATH, limits)?)?;
    // `validate` reports an unknown schema version before anything else, then
    // the feature check tells an outdated reader from a malformed manifest.
    manifest.validate()?;
    manifest::check_required_features(&manifest.required_features)?;
    let sensors: BTreeMap<_, _> = manifest.sessions.iter().flat_map(|session| {
        session.frames.iter().filter_map(|f| Some((f.sensor_path(&session.session_id)?, f.samples()?)))
    }).collect();
    let declared: Vec<&str> = manifest.frame_paths().chain(sensors.keys().map(String::as_str)).collect();
    let declared_set: HashSet<&str> = declared.iter().copied().collect();
    let geometry_dimensions: HashMap<&str, (u32, u32)> = manifest.sessions.iter()
        .flat_map(|session| &session.frames)
        .filter_map(|frame| frame.geometry.as_ref().map(|geometry| {
            let dimensions = match geometry.rotation_degrees {
                90 | 270 => (geometry.height, geometry.width),
                _ => (geometry.width, geometry.height),
            };
            (frame.path.as_str(), dimensions)
        })).collect();

    let checksums = parse_checksums(&read_text(source, CHECKSUMS_PATH, limits)?)?;
    if checksums.contains_key(CHECKSUMS_PATH) {
        return Err(Error::ChecksumsCoverItself);
    }
    for key in checksums.keys() {
        if key != MANIFEST_PATH && !declared_set.contains(key.as_str()) {
            return Err(Error::ChecksumUndeclared { path: key.clone() });
        }
    }
    for path in std::iter::once(MANIFEST_PATH).chain(declared.iter().copied()) {
        if !checksums.contains_key(path) {
            return Err(Error::ChecksumMissingFor {
                path: path.to_owned(),
            });
        }
    }

    for (name, _) in &files {
        if name != MANIFEST_PATH && name != CHECKSUMS_PATH && !declared_set.contains(name.as_str())
        {
            return Err(Error::UndeclaredEntry { path: name.clone() });
        }
    }
    for path in &declared {
        if size_of(path).is_none() {
            return Err(missing(path));
        }
    }
    for dir in &dirs {
        let prefix = format!("{dir}/");
        if !declared.iter().any(|path| path.starts_with(&prefix)) {
            return Err(Error::UndeclaredEntry { path: prefix });
        }
    }

    let mut infos: Vec<FileInfo> = Vec::with_capacity(files.len());
    let mut file_bytes = 0u64;
    let order: Vec<(&str, FileKind)> = std::iter::once((MANIFEST_PATH, FileKind::Manifest))
        .chain(manifest.frame_paths().map(|path| (path, FileKind::Image)))
        .chain(sensors.keys().map(|path| (path.as_str(), FileKind::Sensors)))
        .chain(std::iter::once((CHECKSUMS_PATH, FileKind::Checksums)))
        .collect();
    for (done, (path, kind)) in order.iter().copied().enumerate() {
        observer.progress(done, order.len(), path);
        if observer.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let declared_size = size_of(path).expect("checked above");
        if kind == FileKind::Sensors && sensors[path].byte_len().map(|n| n as u64) != Some(declared_size) {
            return Err(Error::Manifest(format!("invalid sensor length: {path}")));
        }
        let (size, digest, data) =
            hash_entry(source, path, declared_size, matches!(kind, FileKind::Image | FileKind::Sensors))?;
        file_bytes += size;
        // `checksums.json` is the only file without a checksum of its own.
        if let Some(expected) = checksums.get(path) {
            if digest != *expected {
                return Err(Error::ChecksumMismatch {
                    path: path.to_owned(),
                    expected: expected.clone(),
                    actual: digest,
                });
            }
        }
        let image = match kind {
            FileKind::Sensors => {
                sensors[path].validate_bytes(data.as_deref().expect("kept for sensors"))?;
                None
            }
            FileKind::Image => {
                let data = data.expect("kept for images");
                let info = jpeg::inspect(&data).map_err(|err| err.into_error(path, limits))?;
                if let Some(orientation) = info.orientation {
                    if orientation != 1 {
                        return Err(Error::ImageOrientation {
                            path: path.to_owned(),
                            orientation,
                        });
                    }
                }
                if geometry_dimensions.get(path).is_some_and(|dims| *dims != (info.width, info.height)) {
                    return Err(Error::Manifest(format!("frame geometry disagrees with image dimensions: {path}")));
                }
                jpeg::verify_decodable(&data, &info, limits)
                    .map_err(|err| err.into_error(path, limits))?;
                Some(info)
            }
            _ => None,
        };
        infos.push(FileInfo {
            path: path.to_owned(),
            kind,
            size,
            sha256: digest,
            image,
        });
    }
    let image_count = declared.len() - sensors.len();
    let session_count = manifest.sessions.len();
    Ok(Package {
        manifest,
        files: infos,
        stats: Stats {
            package_bytes: source.source_bytes(),
            entry_count: files.len(),
            file_bytes,
            image_count,
            session_count,
        },
    })
}

fn missing(path: &str) -> Error {
    Error::MissingEntry {
        path: path.to_owned(),
    }
}

/// Rejects repeated names and names that differ only by ASCII case.
fn check_name_conflicts<'a>(names: impl Iterator<Item = &'a str>) -> Result<(), Error> {
    let mut first_seen: HashMap<String, &str> = HashMap::new();
    for name in names {
        let key = name.to_ascii_lowercase();
        if let Some(first) = first_seen.get(&key) {
            return Err(if *first == name {
                Error::DuplicateEntry {
                    path: name.to_owned(),
                }
            } else {
                Error::CaseConflict {
                    path: name.to_owned(),
                    conflicts_with: (*first).to_owned(),
                }
            });
        }
        first_seen.insert(key, name);
    }
    Ok(())
}

/// One record of the ZIP central directory, read without interpretation.
struct DirectoryEntry {
    name: String,
    /// ZIP compression method code. 0 is Stored.
    method: u16,
}

/// Reads the ZIP central directory directly and returns every record in
/// directory order.
///
/// The `zip` reader keys entries by name, so a repeated name would silently
/// vanish from its view. The raw directory still lists every record, which is
/// also where the entry count is checked before anything is parsed.
fn scan_central_directory<R: Read + Seek>(
    src: &mut R,
    package_bytes: u64,
    limits: &Limits,
    damaged: &dyn Fn(&str) -> Error,
) -> Result<Vec<DirectoryEntry>, Error> {
    const MAX_DIRECTORY_BYTES: u64 = 64 << 20;
    if package_bytes < 22 {
        return Err(damaged("end record not found"));
    }
    let tail_len = package_bytes.min(22 + 65_535);
    src.seek(SeekFrom::Start(package_bytes - tail_len))?;
    let mut tail = vec![0u8; tail_len as usize];
    src.read_exact(&mut tail)?;
    let le16 = |at: usize| u16::from_le_bytes([tail[at], tail[at + 1]]);
    let le32 = |at: usize| u32::from_le_bytes([tail[at], tail[at + 1], tail[at + 2], tail[at + 3]]);
    let mut end = None;
    for at in (0..=tail.len() - 22).rev() {
        let comment = usize::from(le16(at + 20));
        if tail[at..at + 4] == [0x50, 0x4b, 0x05, 0x06] && at + 22 + comment == tail.len() {
            end = Some(at);
            break;
        }
    }
    let end = end.ok_or_else(|| damaged("end record not found"))?;
    let mut count = u64::from(le16(end + 10));
    let mut size = u64::from(le32(end + 12));
    let mut offset = u64::from(le32(end + 16));
    if count == 0xFFFF || size == 0xFFFF_FFFF || offset == 0xFFFF_FFFF {
        let locator = end
            .checked_sub(20)
            .ok_or_else(|| damaged("ZIP64 locator not found"))?;
        if tail[locator..locator + 4] != [0x50, 0x4b, 0x06, 0x07] {
            return Err(damaged("ZIP64 locator not found"));
        }
        let mut record = [0u8; 56];
        let le64 = |bytes: &[u8]| {
            let mut buffer = [0u8; 8];
            buffer.copy_from_slice(bytes);
            u64::from_le_bytes(buffer)
        };
        src.seek(SeekFrom::Start(le64(&tail[locator + 8..locator + 16])))?;
        src.read_exact(&mut record)?;
        if record[0..4] != [0x50, 0x4b, 0x06, 0x06] {
            return Err(damaged("ZIP64 end record not found"));
        }
        count = le64(&record[32..40]);
        size = le64(&record[40..48]);
        offset = le64(&record[48..56]);
    }
    if count > limits.max_entries as u64 {
        return Err(exceeded(
            LimitKind::Entries,
            limits.max_entries as u64,
            count,
        ));
    }
    if size > MAX_DIRECTORY_BYTES {
        return Err(damaged("larger than 64 MiB"));
    }
    let mut data = vec![0u8; size as usize];
    src.seek(SeekFrom::Start(offset))?;
    src.read_exact(&mut data)?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut at = 0usize;
    for _ in 0..count {
        let header = data
            .get(at..at + 46)
            .ok_or_else(|| damaged("shorter than announced"))?;
        if header[0..4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err(damaged("entry header missing"));
        }
        let name_len = usize::from(u16::from_le_bytes([header[28], header[29]]));
        let extra_len = usize::from(u16::from_le_bytes([header[30], header[31]]));
        let comment_len = usize::from(u16::from_le_bytes([header[32], header[33]]));
        let start = at + 46;
        let stop = start + name_len + extra_len + comment_len;
        if stop > data.len() {
            return Err(damaged("entry longer than the directory"));
        }
        entries.push(DirectoryEntry {
            name: String::from_utf8_lossy(&data[start..start + name_len]).into_owned(),
            method: u16::from_le_bytes([header[10], header[11]]),
        });
        at = stop;
    }
    Ok(entries)
}

fn read_text<S: EntrySource>(source: &mut S, path: &str, limits: &Limits) -> Result<String, Error> {
    let mut reader = source
        .open(path)
        .map_err(|err| Error::Archive(format!("cannot open `{path}`: {err}")))?;
    let mut text = String::new();
    (&mut reader)
        .take(limits.max_json_bytes.saturating_add(1))
        .read_to_string(&mut text)
        .map_err(|err| Error::Json {
            path: path.to_owned(),
            reason: err.to_string(),
        })?;
    if text.len() as u64 > limits.max_json_bytes {
        return Err(exceeded(
            LimitKind::JsonBytes,
            limits.max_json_bytes,
            text.len() as u64,
        ));
    }
    Ok(text)
}

fn hash_entry<S: EntrySource>(
    source: &mut S,
    path: &str,
    declared: u64,
    keep: bool,
) -> Result<(u64, String, Option<Vec<u8>>), Error> {
    let mut reader = source
        .open(path)
        .map_err(|err| Error::Archive(format!("cannot open `{path}`: {err}")))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; READ_BUFFER];
    let mut data = keep.then(Vec::new);
    let mut count = 0u64;
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|err| Error::Archive(format!("cannot read `{path}`: {err}")))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        if let Some(data) = data.as_mut() {
            data.extend_from_slice(&buffer[..read]);
        }
        count += read as u64;
        if count > declared {
            break;
        }
    }
    if count != declared {
        return Err(Error::SizeMismatch {
            path: path.to_owned(),
            declared,
            actual: count,
        });
    }
    Ok((count, to_hex(&hasher.finalize()), data))
}

fn parse_manifest(text: &str) -> Result<Manifest, Error> {
    let value = crate::json::parse_unique(text).map_err(|err| Error::Json {
        path: MANIFEST_PATH.to_owned(),
        reason: err.to_string(),
    })?;
    serde_json::from_value(value).map_err(|err| Error::Manifest(err.to_string()))
}

fn parse_checksums(text: &str) -> Result<BTreeMap<String, String>, Error> {
    let value = crate::json::parse_unique(text).map_err(|err| Error::Json {
        path: CHECKSUMS_PATH.to_owned(),
        reason: err.to_string(),
    })?;
    let serde_json::Value::Object(map) = value else {
        return Err(Error::ChecksumsNotAnObject);
    };
    let mut checksums = BTreeMap::new();
    for (path, value) in map {
        let serde_json::Value::String(digest) = value else {
            return Err(Error::ChecksumValueInvalid { path });
        };
        let digest = digest.to_ascii_lowercase();
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::ChecksumValueInvalid { path });
        }
        checksums.insert(path, digest);
    }
    Ok(checksums)
}

fn validate_relative_path(path: &str, max_bytes: usize) -> Result<(), Error> {
    if path.len() > max_bytes {
        return Err(exceeded(
            LimitKind::PathBytes,
            max_bytes as u64,
            path.len() as u64,
        ));
    }
    let invalid = |reason: &'static str| Error::InvalidEntryPath {
        path: path.to_owned(),
        reason,
    };
    if path.is_empty() {
        return Err(invalid("empty path"));
    }
    if path.starts_with('/') {
        return Err(invalid("absolute path"));
    }
    if path.ends_with('/') {
        return Err(invalid("trailing slash"));
    }
    if path.contains('\\') {
        return Err(invalid("backslash separator"));
    }
    if path.contains(':') {
        return Err(invalid("drive or stream separator"));
    }
    if path.chars().any(char::is_control) {
        return Err(invalid("control character"));
    }
    for segment in path.split('/') {
        if segment.is_empty() {
            return Err(invalid("empty segment"));
        }
        if segment == "." || segment == ".." {
            return Err(invalid("dot segment"));
        }
    }
    Ok(())
}

fn stream_length<S: Seek>(stream: &mut S) -> Result<u64, Error> {
    let end = stream.seek(SeekFrom::End(0))?;
    stream.seek(SeekFrom::Start(0))?;
    Ok(end)
}

fn exceeded(kind: LimitKind, limit: u64, actual: u64) -> Error {
    Error::LimitExceeded {
        kind,
        limit,
        actual,
    }
}

fn display(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}
