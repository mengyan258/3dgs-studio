/// The limit that was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitKind {
    /// Bytes of the whole package file.
    PackageBytes,
    /// Regular files in the package, including both JSON files.
    Entries,
    /// Uncompressed bytes of a single file.
    EntryBytes,
    /// Uncompressed bytes of all files together.
    TotalBytes,
    /// Bytes of `manifest.json` or `checksums.json`.
    JsonBytes,
    /// Width × height of a single decoded image.
    DecodedPixels,
    /// Bytes of a single entry name.
    PathBytes,
}

impl LimitKind {
    /// Human-readable name for messages.
    pub fn as_str(&self) -> &'static str {
        match self {
            LimitKind::PackageBytes => "package size",
            LimitKind::Entries => "entry count",
            LimitKind::EntryBytes => "single file size",
            LimitKind::TotalBytes => "total file size",
            LimitKind::JsonBytes => "JSON size",
            LimitKind::DecodedPixels => "decoded image size",
            LimitKind::PathBytes => "path length",
        }
    }
}

/// Upper bounds applied while reading and writing a package.
///
/// The reader enforces every bound against what it actually reads. The writer
/// applies the same values, so it never produces a package its reader refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Bytes of the whole package file. The directory form uses the sum of file sizes.
    pub max_package_bytes: u64,
    /// Regular files in the package, including `manifest.json` and `checksums.json`.
    pub max_entries: usize,
    /// Uncompressed bytes of a single file.
    pub max_entry_bytes: u64,
    /// Uncompressed bytes of all files together.
    pub max_total_bytes: u64,
    /// Bytes of `manifest.json` or `checksums.json`.
    pub max_json_bytes: u64,
    /// Width × height of a single decoded image.
    pub max_decoded_pixels: u64,
    /// Bytes of a single entry name.
    pub max_path_bytes: usize,
}

impl Limits {
    /// Provisional v1 bounds.
    ///
    /// A package within these bounds needs neither ZIP64 nor more than 4 GiB of
    /// storage, which keeps it writable to FAT32 media. Values above 4 GiB and
    /// 200 MP have not been measured on devices yet; raise them per call site.
    pub const DEFAULT: Limits = Limits {
        max_package_bytes: u32::MAX as u64,
        max_entries: 10_000,
        max_entry_bytes: 256 << 20,
        max_total_bytes: u32::MAX as u64,
        max_json_bytes: 16 << 20,
        max_decoded_pixels: 200_000_000,
        max_path_bytes: 512,
    };
}

impl Default for Limits {
    fn default() -> Self {
        Limits::DEFAULT
    }
}
