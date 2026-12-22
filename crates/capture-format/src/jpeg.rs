//! JPEG checks required by v1: real JPEG, complete, decodable, upright, and
//! free of EXIF metadata when written by this library.

use std::io::Cursor;

use crate::error::Error;
use crate::limits::{LimitKind, Limits};

/// What the reader learned about one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInfo {
    /// Width of the pixels as stored, from the JPEG frame header.
    pub width: u32,
    /// Height of the pixels as stored, from the JPEG frame header.
    pub height: u32,
    /// EXIF orientation tag, when the file carries one. v1 requires 1 or none.
    pub orientation: Option<u16>,
    /// The file carries an EXIF GPS block.
    pub has_gps: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JpegError {
    NotJpeg,
    Truncated,
    Malformed(&'static str),
    TooManyPixels {
        width: u32,
        height: u32,
        pixels: u64,
    },
    Decode(String),
    DimensionMismatch {
        declared: (u32, u32),
        decoded: (u32, u32),
    },
}

impl JpegError {
    pub(crate) fn into_error(self, path: &str, limits: &Limits) -> Error {
        match self {
            JpegError::TooManyPixels { pixels, .. } => Error::LimitExceeded {
                kind: LimitKind::DecodedPixels,
                limit: limits.max_decoded_pixels,
                actual: pixels,
            },
            JpegError::NotJpeg => invalid(path, "not a JPEG"),
            JpegError::Truncated => invalid(path, "data ends before the image is complete"),
            JpegError::Malformed(reason) => invalid(path, reason),
            JpegError::Decode(detail) => invalid(path, &format!("cannot be decoded ({detail})")),
            JpegError::DimensionMismatch { declared, decoded } => invalid(
                path,
                &format!(
                    "decodes to {}×{} instead of {}×{}",
                    decoded.0, decoded.1, declared.0, declared.1
                ),
            ),
        }
    }
}

fn invalid(path: &str, reason: &str) -> Error {
    Error::InvalidImage {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

/// Walks the marker structure of the file and reads its frame header and EXIF
/// tags. Does not decode pixels.
pub(crate) fn inspect(data: &[u8]) -> Result<ImageInfo, JpegError> {
    if data.len() < 4 || data[0..2] != [0xFF, 0xD8] {
        return Err(JpegError::NotJpeg);
    }
    let mut position = 2;
    let mut dimensions = None;
    let mut orientation = None;
    let mut has_gps = false;
    let mut saw_scan = false;
    loop {
        if position >= data.len() {
            return Err(JpegError::Truncated);
        }
        if data[position] != 0xFF {
            return Err(JpegError::Malformed("expected a marker"));
        }
        while position < data.len() && data[position] == 0xFF {
            position += 1;
        }
        if position >= data.len() {
            return Err(JpegError::Truncated);
        }
        let marker = data[position];
        position += 1;
        match marker {
            0xD9 => break,
            0xD8 => return Err(JpegError::Malformed("second start of image")),
            0x01 | 0xD0..=0xD7 => {}
            _ => {
                if position + 2 > data.len() {
                    return Err(JpegError::Truncated);
                }
                let length = u16::from_be_bytes([data[position], data[position + 1]]) as usize;
                if length < 2 || position + length > data.len() {
                    return Err(JpegError::Malformed("segment length out of range"));
                }
                let segment = &data[position + 2..position + length];
                match marker {
                    0xC0..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                        if segment.len() < 6 {
                            return Err(JpegError::Malformed("frame header too short"));
                        }
                        if dimensions.is_some() {
                            return Err(JpegError::Malformed("more than one image in the file"));
                        }
                        let height = u16::from_be_bytes([segment[1], segment[2]]) as u32;
                        let width = u16::from_be_bytes([segment[3], segment[4]]) as u32;
                        if width == 0 || height == 0 {
                            return Err(JpegError::Malformed("zero image dimensions"));
                        }
                        dimensions = Some((width, height));
                    }
                    0xE1 => {
                        if let Some(tiff) = segment.strip_prefix(b"Exif\0\0") {
                            let exif = read_exif(tiff)?;
                            orientation = exif.orientation;
                            has_gps = exif.has_gps;
                        }
                    }
                    _ => {}
                }
                position += length;
                if marker == 0xDA {
                    saw_scan = true;
                    position = skip_entropy_coded(data, position)?;
                }
            }
        }
    }
    if position != data.len() {
        return Err(JpegError::Malformed("data after end of image"));
    }
    if !saw_scan {
        return Err(JpegError::Malformed("no image data"));
    }
    let (width, height) = dimensions.ok_or(JpegError::Malformed("missing frame header"))?;
    Ok(ImageInfo {
        width,
        height,
        orientation,
        has_gps,
    })
}

/// Decodes the whole image to prove the file is intact, within the pixel limit.
pub(crate) fn verify_decodable(
    data: &[u8],
    info: &ImageInfo,
    limits: &Limits,
) -> Result<(), JpegError> {
    let pixels = u64::from(info.width) * u64::from(info.height);
    if pixels > limits.max_decoded_pixels {
        return Err(JpegError::TooManyPixels {
            width: info.width,
            height: info.height,
            pixels,
        });
    }
    let mut reader = image::ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|err| JpegError::Decode(err.to_string()))?;
    let format = reader.format().ok_or(JpegError::NotJpeg)?;
    if format != image::ImageFormat::Jpeg {
        return Err(JpegError::NotJpeg);
    }
    let mut decode_limits = image::Limits::default();
    decode_limits.max_alloc = Some(pixels.saturating_mul(4).saturating_add(64 << 20));
    reader.limits(decode_limits);
    let decoded = reader
        .decode()
        .map_err(|err| JpegError::Decode(err.to_string()))?;
    let decoded_size = (decoded.width(), decoded.height());
    if decoded_size != (info.width, info.height) {
        return Err(JpegError::DimensionMismatch {
            declared: (info.width, info.height),
            decoded: decoded_size,
        });
    }
    Ok(())
}

/// Returns the marker positions of `data`: every segment start and the extent
/// of entropy-coded data. Callers must have run [`inspect`] first.
struct Walk {
    segments: Vec<(usize, usize)>,
    scans: Vec<(usize, usize)>,
}

fn walk(data: &[u8]) -> Walk {
    let mut segments = Vec::new();
    let mut scans = Vec::new();
    let mut position = 2;
    loop {
        while data[position] == 0xFF {
            position += 1;
        }
        let marker = data[position];
        let start = position - 1;
        position += 1;
        if marker == 0xD9 {
            return Walk { segments, scans };
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            segments.push((start, position));
            continue;
        }
        let length = u16::from_be_bytes([data[position], data[position + 1]]) as usize;
        let next = position + length;
        segments.push((start, next));
        position = next;
        if marker == 0xDA {
            let stop = skip_entropy_coded(data, position).expect("validated by inspect");
            scans.push((position, stop));
            position = stop;
        }
    }
}

/// Copies the image without EXIF, XMP, IPTC and comment segments. Pixels,
/// tables, colour profile and the JFIF header stay byte-for-byte.
pub(crate) fn strip_metadata(data: &[u8]) -> Result<Vec<u8>, JpegError> {
    inspect(data)?;
    const STRIPPED: [u8; 3] = [0xE1, 0xED, 0xFE];
    let walk = walk(data);
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&[0xFF, 0xD8]);
    let mut scans = walk.scans.iter();
    let mut scan = scans.next();
    for &(start, end) in walk.segments.iter() {
        let marker = data[start + 1];
        if STRIPPED.contains(&marker) {
            continue;
        }
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&data[start + 2..end]);
        if marker == 0xDA {
            if let Some(&(from, to)) = scan {
                out.extend_from_slice(&data[from..to]);
                scan = scans.next();
            }
        }
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

/// Returns the offset of the `0xFF` that starts the next marker after a scan.
fn skip_entropy_coded(data: &[u8], mut position: usize) -> Result<usize, JpegError> {
    while position < data.len() {
        if data[position] != 0xFF {
            position += 1;
            continue;
        }
        let mut next = position + 1;
        while next < data.len() && data[next] == 0xFF {
            next += 1;
        }
        if next >= data.len() {
            return Err(JpegError::Truncated);
        }
        match data[next] {
            0x00 | 0xD0..=0xD7 => position = next + 1,
            _ => return Ok(position),
        }
    }
    Err(JpegError::Truncated)
}

struct ExifSummary {
    orientation: Option<u16>,
    has_gps: bool,
}

/// Reads orientation and the presence of a GPS block from an EXIF TIFF blob.
fn read_exif(tiff: &[u8]) -> Result<ExifSummary, JpegError> {
    const MALFORMED: JpegError = JpegError::Malformed("unreadable EXIF");
    if tiff.len() < 8 {
        return Err(MALFORMED);
    }
    let little = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(MALFORMED),
    };
    let bytes = |from: usize, count: usize| -> Result<&[u8], JpegError> {
        tiff.get(from..from + count).ok_or(MALFORMED)
    };
    let u16_at = |at: usize| -> Result<u16, JpegError> {
        let b = bytes(at, 2)?;
        Ok(if little {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |at: usize| -> Result<u32, JpegError> {
        let b = bytes(at, 4)?;
        Ok(if little {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    if u16_at(2)? != 42 {
        return Err(MALFORMED);
    }
    let directory = u32_at(4)? as usize;
    let entries = u16_at(directory)? as usize;
    let mut summary = ExifSummary {
        orientation: None,
        has_gps: false,
    };
    for index in 0..entries {
        let entry = directory + 2 + index * 12;
        match u16_at(entry)? {
            0x0112 if u16_at(entry + 2)? == 3 && u32_at(entry + 4)? == 1 => {
                summary.orientation = Some(u16_at(entry + 8)?);
            }
            0x8825 => summary.has_gps = true,
            _ => {}
        }
    }
    Ok(summary)
}
