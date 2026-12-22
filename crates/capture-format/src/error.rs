use std::fmt;

use crate::limits::LimitKind;

/// Every way a capture package can be refused, or an I/O step can fail.
///
/// The variants identify the cause so callers can tell "the app must be
/// upgraded", "the package is damaged", "the package is hostile" and "this
/// device cannot handle the size" apart without matching on message text.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A read, write or directory operation failed.
    Io(std::io::Error),
    /// The stream is not a usable ZIP container, or an entry could not be read.
    Archive(String),
    /// The stream starts like a ZIP container but ends before its directory.
    TruncatedPackage,
    /// An entry name is absolute, escapes the package or is not a plain path.
    InvalidEntryPath {
        /// Entry name as found in the package.
        path: String,
        /// Short reason such as `absolute path`, `dot segment` or `backslash separator`.
        reason: &'static str,
    },
    /// The entry is a symbolic link or another special file.
    UnsupportedEntryKind {
        /// Entry name as found in the package.
        path: String,
        /// `symbolic link` or `special file`.
        kind: &'static str,
    },
    /// The entry is encrypted. v1 packages are never encrypted.
    EncryptedEntry {
        /// Entry name as found in the package.
        path: String,
    },
    /// v1 stores every file uncompressed (Stored).
    UnsupportedCompression {
        /// Entry name as found in the package.
        path: String,
        /// Name reported by the ZIP reader.
        method: String,
    },
    /// A stored entry declares different compressed and uncompressed sizes.
    InconsistentSizes {
        /// Entry name as found in the package.
        path: String,
    },
    /// Two entries have the same name.
    DuplicateEntry {
        /// The repeated entry name.
        path: String,
    },
    /// Two entries differ only by ASCII case and would collide on
    /// case-insensitive file systems.
    CaseConflict {
        /// The later entry name.
        path: String,
        /// The earlier entry it collides with.
        conflicts_with: String,
    },
    /// The package holds a file the manifest does not declare.
    UndeclaredEntry {
        /// Entry name as found in the package.
        path: String,
    },
    /// The manifest declares a file the package does not hold.
    MissingEntry {
        /// Declared path.
        path: String,
    },
    /// A file is shorter or longer than its declared size.
    SizeMismatch {
        /// Declared path.
        path: String,
        /// Size announced by the container or directory.
        declared: u64,
        /// Bytes actually read.
        actual: u64,
    },
    /// A JSON file could not be parsed, including repeated object keys.
    Json {
        /// Package path of the JSON file.
        path: String,
        /// Parser message.
        reason: String,
    },
    /// The manifest does not follow the v1 structure (missing or mistyped fields).
    Manifest(String),
    /// `schemaVersion` is not 1. Ask the user to upgrade instead of reading.
    UnsupportedSchemaVersion {
        /// Version found in the manifest.
        found: u32,
        /// Version this library reads.
        supported: u32,
    },
    /// The manifest needs capabilities this reader does not have.
    MissingRequiredFeatures {
        /// Required feature names, none of which is supported.
        features: Vec<String>,
    },
    /// An identifier is empty, too long or uses characters outside `[A-Za-z0-9_-]`.
    InvalidId {
        /// Manifest field holding the identifier.
        field: &'static str,
        /// Offending value.
        value: String,
    },
    /// `projectName` is longer than allowed.
    ProjectNameTooLong {
        /// Length in bytes.
        bytes: usize,
        /// Maximum length in bytes.
        max: usize,
    },
    /// `createdAt` is not a UTC RFC 3339 timestamp.
    InvalidCreatedAt {
        /// Short reason such as `zone must be UTC`.
        reason: &'static str,
    },
    /// A `requiredFeatures` entry is empty or too long.
    InvalidRequiredFeature {
        /// Offending feature name.
        feature: String,
    },
    /// `sessions` is empty.
    EmptySessions,
    /// A session has no frames.
    EmptyFrames {
        /// Session holding no frames.
        session_id: String,
    },
    /// Two sessions share an ID, ignoring ASCII case.
    DuplicateSessionId {
        /// The repeated ID.
        session_id: String,
    },
    /// Two frames of one session share an ID, ignoring ASCII case.
    DuplicateFrameId {
        /// Session holding the frames.
        session_id: String,
        /// The repeated ID.
        frame_id: String,
    },
    /// `path` is not `images/<sessionId>/<frameId>.jpg`.
    FramePathMismatch {
        /// Session of the frame.
        session_id: String,
        /// Frame whose path is wrong.
        frame_id: String,
        /// Path found in the manifest.
        path: String,
        /// Path required by the format.
        expected: String,
    },
    /// `tUs` decreases within a session.
    TimeStampOutOfOrder {
        /// Session of the frame.
        session_id: String,
        /// Frame whose timestamp is too small.
        frame_id: String,
        /// Timestamp of the previous frame.
        previous_us: u64,
        /// Timestamp of this frame.
        found_us: u64,
    },
    /// `checksums.json` is not a JSON object.
    ChecksumsNotAnObject,
    /// A checksum value is not a 64-digit hex string.
    ChecksumValueInvalid {
        /// Key holding the bad value.
        path: String,
    },
    /// `checksums.json` lists itself.
    ChecksumsCoverItself,
    /// A declared file has no checksum.
    ChecksumMissingFor {
        /// Declared path without a checksum.
        path: String,
    },
    /// `checksums.json` lists a file the manifest does not declare.
    ChecksumUndeclared {
        /// Undeclared key.
        path: String,
    },
    /// A file's bytes do not match its SHA-256.
    ChecksumMismatch {
        /// Declared path.
        path: String,
        /// Value from `checksums.json`.
        expected: String,
        /// Value computed from the bytes.
        actual: String,
    },
    /// An image is not a complete, decodable JPEG.
    InvalidImage {
        /// Declared path.
        path: String,
        /// Short description of what is wrong.
        reason: String,
    },
    /// The EXIF orientation is present and not 1, so pixels and file disagree.
    ImageOrientation {
        /// Declared path.
        path: String,
        /// Orientation value found.
        orientation: u16,
    },
    /// A limit from [`Limits`](crate::Limits) was exceeded.
    LimitExceeded {
        /// Which limit.
        kind: LimitKind,
        /// Configured maximum.
        limit: u64,
        /// Value found.
        actual: u64,
    },
    /// The writer has no payload for a declared frame.
    PayloadMissing {
        /// Declared path.
        path: String,
    },
    /// A path expected to be a directory is something else.
    NotADirectory {
        /// Path supplied by the caller.
        path: String,
    },
    /// The extraction target already holds files.
    TargetNotEmpty {
        /// Path supplied by the caller.
        path: String,
    },
    /// The observer asked to stop before the package was fully read.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(err) => write!(f, "I/O error: {err}"),
            Error::Archive(detail) => write!(f, "not a readable ZIP package: {detail}"),
            Error::TruncatedPackage => write!(f, "package is truncated"),
            Error::InvalidEntryPath { path, reason } => {
                write!(f, "entry `{path}` has an invalid path: {reason}")
            }
            Error::UnsupportedEntryKind { path, kind } => {
                write!(f, "entry `{path}` is a {kind}")
            }
            Error::EncryptedEntry { path } => write!(f, "entry `{path}` is encrypted"),
            Error::UnsupportedCompression { path, method } => {
                write!(f, "entry `{path}` uses compression {method}; v1 requires Stored")
            }
            Error::InconsistentSizes { path } => {
                write!(f, "entry `{path}` declares different compressed and uncompressed sizes")
            }
            Error::DuplicateEntry { path } => write!(f, "entry `{path}` appears twice"),
            Error::CaseConflict { path, conflicts_with } => {
                write!(f, "entry `{path}` differs from `{conflicts_with}` only by case")
            }
            Error::UndeclaredEntry { path } => {
                write!(f, "package holds `{path}`, which the manifest does not declare")
            }
            Error::MissingEntry { path } => write!(f, "package is missing declared file `{path}`"),
            Error::SizeMismatch { path, declared, actual } => {
                write!(f, "`{path}` declares {declared} bytes but holds {actual}")
            }
            Error::Json { path, reason } => write!(f, "`{path}` is not valid JSON: {reason}"),
            Error::Manifest(reason) => write!(f, "manifest does not follow v1: {reason}"),
            Error::UnsupportedSchemaVersion { found, supported } => write!(
                f,
                "package uses format version {found}; this build reads version {supported}"
            ),
            Error::MissingRequiredFeatures { features } => write!(
                f,
                "package requires unsupported features: {}",
                features.join(", ")
            ),
            Error::InvalidId { field, value } => {
                write!(f, "`{field}` is not a valid identifier: `{value}`")
            }
            Error::ProjectNameTooLong { bytes, max } => {
                write!(f, "`projectName` is {bytes} bytes; at most {max} are allowed")
            }
            Error::InvalidCreatedAt { reason } => write!(f, "`createdAt` is invalid: {reason}"),
            Error::InvalidRequiredFeature { feature } => {
                write!(f, "`requiredFeatures` holds an invalid name: `{feature}`")
            }
            Error::EmptySessions => write!(f, "`sessions` must hold at least one session"),
            Error::EmptyFrames { session_id } => {
                write!(f, "session `{session_id}` has no frames")
            }
            Error::DuplicateSessionId { session_id } => {
                write!(f, "session ID `{session_id}` is used twice")
            }
            Error::DuplicateFrameId { session_id, frame_id } => write!(
                f,
                "frame ID `{frame_id}` is used twice in session `{session_id}`"
            ),
            Error::FramePathMismatch { session_id, frame_id, path, expected } => write!(
                f,
                "frame `{frame_id}` of session `{session_id}` has path `{path}`; expected `{expected}`"
            ),
            Error::TimeStampOutOfOrder { session_id, frame_id, previous_us, found_us } => write!(
                f,
                "frame `{frame_id}` of session `{session_id}` has tUs {found_us} after {previous_us}"
            ),
            Error::ChecksumsNotAnObject => write!(f, "`checksums.json` is not a JSON object"),
            Error::ChecksumValueInvalid { path } => {
                write!(f, "checksum of `{path}` is not 64 hex digits")
            }
            Error::ChecksumsCoverItself => write!(f, "`checksums.json` lists itself"),
            Error::ChecksumMissingFor { path } => write!(f, "`checksums.json` has no entry for `{path}`"),
            Error::ChecksumUndeclared { path } => {
                write!(f, "`checksums.json` lists undeclared file `{path}`")
            }
            Error::ChecksumMismatch { path, expected, actual } => write!(
                f,
                "SHA-256 of `{path}` is {actual}, expected {expected}"
            ),
            Error::InvalidImage { path, reason } => write!(f, "`{path}` is not a usable JPEG: {reason}"),
            Error::ImageOrientation { path, orientation } => write!(
                f,
                "`{path}` carries EXIF orientation {orientation}; pixels must already be upright"
            ),
            Error::LimitExceeded { kind, limit, actual } => write!(
                f,
                "{} limit exceeded: {actual} is more than {limit}",
                kind.as_str()
            ),
            Error::PayloadMissing { path } => write!(f, "no payload was provided for `{path}`"),
            Error::NotADirectory { path } => write!(f, "`{path}` is not a directory"),
            Error::TargetNotEmpty { path } => write!(f, "target directory `{path}` is not empty"),
            Error::Cancelled => write!(f, "reading the package was cancelled"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io(err)
    }
}
