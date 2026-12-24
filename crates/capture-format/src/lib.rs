//! Capture package format v1.
//!
//! A capture package is a ZIP container holding `manifest.json`, `checksums.json`
//! and one JPEG per frame under `images/<sessionId>/<frameId>.jpg`. The contract is
//! `docs/实现方案/CAP-离线采集与桌面训练/采集包格式.md`. This crate is the single
//! implementation shared by the mobile writer and the desktop reader, so it must
//! stay free of Tauri, SQLite, GPU and system-command dependencies.
//!
//! Reading never writes anything. [`read_package`] validates a stream and returns a
//! [`Package`]; [`Package::extract_to`] copies the whole package and [`Extractor`]
//! copies selected files, both only into places that do not hold them yet.

#![forbid(unsafe_code)]

mod error;
mod hash;
mod jpeg;
mod json;
mod limits;
mod manifest;
mod read;
mod sensors;
pub use sensors::*;
mod write;

pub use error::Error;
pub use jpeg::{extract_focal_length_px, strip_trailing_after_primary_eoi, ImageInfo};
pub use limits::{LimitKind, Limits};
pub use manifest::{ArCorePose, Frame, FrameGeometry, Manifest, Session, SCHEMA_VERSION};
pub use read::{
    read_directory, read_package, read_package_observed, Extractor, FileInfo, FileKind, NoObserve,
    Package, ReadObserver, Stats, CHECKSUMS_PATH, MANIFEST_PATH, SUPPORTED_FEATURES,
};
pub use write::{
    is_package_file_name, write_package, PayloadSource, WriteOptions, WriteReport,
    PACKAGE_EXTENSION,
};
