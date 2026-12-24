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

/// Returns the primary JPEG slice ending at its first scan-terminating EOI
/// marker (`FF D9`), stripping trailing containers such as Android MPF /
/// Ultra HDR gain-map images. Returns `None` if `data` is not a valid JPEG.
pub fn strip_trailing_after_primary_eoi(data: &[u8]) -> Option<&[u8]> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut position = 2usize;
    let mut saw_scan = false;
    while position < data.len() {
        if data[position] != 0xFF {
            return None;
        }
        while position < data.len() && data[position] == 0xFF {
            position += 1;
        }
        if position >= data.len() {
            return None;
        }
        let marker = data[position];
        position += 1;
        if marker == 0xD9 {
            return if saw_scan {
                Some(&data[..position])
            } else {
                None
            };
        }
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        let length_bytes = data.get(position..position + 2)?;
        let length = u16::from_be_bytes([length_bytes[0], length_bytes[1]]) as usize;
        if length < 2 {
            return None;
        }
        position = position.checked_add(length)?;
        if position > data.len() {
            return None;
        }
        if marker == 0xDA {
            saw_scan = true;
            position = skip_entropy_coded(data, position).ok()?;
        }
    }
    None
}

/// Extracts only the non-sensitive focal length prior in pixels from a JPEG's
/// EXIF APP1 block (never reads GPS, serial numbers or timestamps).
///
/// Mirrors COLMAP's prior calculation:
/// 1. `FocalLengthIn35mmFilm` (0xA405): `max(w, h) * focal_35mm / 36.0`
/// 2. Fallback: `FocalLength` (0x920A) * `FocalPlaneXResolution` (0xA20E)
///    converted by `FocalPlaneResolutionUnit` (0xA210).
pub fn extract_focal_length_px(data: &[u8]) -> Option<f64> {
    let primary = strip_trailing_after_primary_eoi(data).unwrap_or(data);
    let info = inspect(primary).ok()?;
    let max_dim = info.width.max(info.height) as f64;
    if max_dim <= 0.0 {
        return None;
    }

    let walk = walk(primary);
    for &(start, end) in &walk.segments {
        if primary[start + 1] != 0xE1 {
            continue;
        }
        let payload = primary.get(start + 4..end)?;
        if let Some(tiff) = payload.strip_prefix(b"Exif\0\0") {
            if let Some(px) = read_exif_focal_px(tiff, max_dim) {
                if px.is_finite() && px > 0.0 {
                    return Some((px * 100.0).round() / 100.0);
                }
            }
        }
    }
    None
}

fn read_exif_focal_px(tiff: &[u8], max_dim: f64) -> Option<f64> {
    if tiff.len() < 8 {
        return None;
    }
    let little = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let b = tiff.get(at..at + 2)?;
        Some(if little {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let b = tiff.get(at..at + 4)?;
        Some(if little {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let rational_at = |at: usize| -> Option<f64> {
        let num = u32_at(at)? as f64;
        let den = u32_at(at + 4)? as f64;
        if den > 0.0 && num > 0.0 {
            Some(num / den)
        } else {
            None
        }
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let ifd0 = u32_at(4)? as usize;
    let ifd0_count = u16_at(ifd0)? as usize;
    let mut exif_ifd: Option<usize> = None;
    for i in 0..ifd0_count {
        let entry = ifd0 + 2 + i * 12;
        if u16_at(entry)? == 0x8769 && u16_at(entry + 2)? == 4 && u32_at(entry + 4)? == 1 {
            exif_ifd = Some(u32_at(entry + 8)? as usize);
            break;
        }
    }
    let exif = exif_ifd?;
    let exif_count = u16_at(exif)? as usize;
    let mut focal_35mm: Option<f64> = None;
    let mut focal_mm: Option<f64> = None;
    let mut plane_x_res: Option<f64> = None;
    let mut plane_unit: Option<u16> = None;
    for i in 0..exif_count {
        let entry = exif + 2 + i * 12;
        let tag = u16_at(entry)?;
        let ty = u16_at(entry + 2)?;
        let cnt = u32_at(entry + 4)?;
        match tag {
            0xA405 if ty == 3 && cnt == 1 => {
                let v = u16_at(entry + 8)? as f64;
                if v > 0.0 {
                    focal_35mm = Some(v);
                }
            }
            0x920A if ty == 5 && cnt == 1 => {
                let off = u32_at(entry + 8)? as usize;
                focal_mm = rational_at(off);
            }
            0xA20E if ty == 5 && cnt == 1 => {
                let off = u32_at(entry + 8)? as usize;
                plane_x_res = rational_at(off);
            }
            0xA210 if ty == 3 && cnt == 1 => {
                plane_unit = Some(u16_at(entry + 8)?);
            }
            _ => {}
        }
    }
    if let Some(f35) = focal_35mm {
        return Some(max_dim * (f35 / 36.0));
    }
    if let (Some(f_mm), Some(res)) = (focal_mm, plane_x_res) {
        let unit_mm = match plane_unit {
            Some(2) => 25.4,
            Some(3) => 10.0,
            _ => return None,
        };
        return Some(f_mm * res / unit_mm);
    }
    None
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
