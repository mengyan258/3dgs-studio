use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::read::SUPPORTED_FEATURES;

/// The only format version this library reads and writes.
pub const SCHEMA_VERSION: u32 = 1;

/// Maximum length of `packageId`, `projectId`, `sessionId` and `frameId`.
pub const MAX_ID_BYTES: usize = 128;
/// Maximum length of `projectName`. It is only displayed, never used for paths.
pub const MAX_PROJECT_NAME_BYTES: usize = 1024;
const MAX_FEATURE_BYTES: usize = 64;

/// `manifest.json` of a capture package.
///
/// Unknown fields are ignored so that optional data can be added without
/// breaking older readers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    /// Format version. Must be [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Identifier of this export. A re-export may use a new one.
    pub package_id: String,
    /// Stable identifier of the project on the device that captured it.
    pub project_id: String,
    /// Display name. Never used to build paths.
    pub project_name: String,
    /// Export time as a UTC RFC 3339 timestamp. Does not order sensor data.
    pub created_at: String,
    /// Capabilities the reader must have. Basic v1 needs none.
    pub required_features: Vec<String>,
    /// Ordered, non-empty list of captured sessions.
    pub sessions: Vec<Session>,
}

/// One continuous capture. Its exported content is immutable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Session {
    /// Unique within the project, also ignoring ASCII case.
    pub session_id: String,
    /// Ordered, non-empty list of frames.
    pub frames: Vec<Frame>,
}

/// One photo of a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Frame {
    /// Unique within the session, also ignoring ASCII case.
    pub frame_id: String,
    /// Always `images/<sessionId>/<frameId>.jpg`.
    pub path: String,
    /// Microseconds since the start of the session. Never decreases.
    pub t_us: u64,
    /// Optional non-sensitive focal length prior in pixels (derived from EXIF
    /// without retaining GPS or device identifiers). Omitted when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_length_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<FrameGeometry>,
}

/// Calibration and tracking associated with the original camera buffer.
/// Intrinsics and pose use the raw image orientation, before rotating the
/// exported JPEG clockwise by rotationDegrees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameGeometry {
    pub timestamp_ns: u64,
    pub width: u32,
    pub height: u32,
    pub rotation_degrees: u16,
    /// Pixel focal lengths and principal point in raw image coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intrinsics_fx_fy_cx_cy: Option<[f64; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arcore_pose: Option<ArCorePose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<crate::CaptureMetadata>,
}

/// ARCore camera-to-world transform, right/up/back camera coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArCorePose {
    pub tracking_segment: u32,
    pub translation_m: [f64; 3],
    pub quaternion_wxyz: [f64; 4],
}

impl FrameGeometry {
    pub fn is_valid(&self) -> bool {
        self.metadata.as_ref().is_none_or(crate::CaptureMetadata::is_valid)
            && (self.arcore_pose.is_some() || self.metadata.as_ref().is_none_or(|m| m.link_index.is_none()))
            && self.timestamp_ns > 0 && self.width > 0 && self.height > 0
            && matches!(self.rotation_degrees, 0 | 90 | 180 | 270)
            && self.intrinsics_fx_fy_cx_cy.is_none_or(|[fx, fy, cx, cy]| {
                [fx, fy, cx, cy].iter().all(|value| value.is_finite())
                    && fx > 0.0 && fy > 0.0
                    && (0.0..self.width as f64).contains(&cx)
                    && (0.0..self.height as f64).contains(&cy)
            })
            && self.arcore_pose.as_ref().is_none_or(|pose| {
                self.intrinsics_fx_fy_cx_cy.is_some() && pose.tracking_segment > 0
                    && pose.translation_m.iter().all(|value| value.is_finite())
                    && (pose.quaternion_wxyz.iter().map(|value| value * value).sum::<f64>().sqrt() - 1.0).abs() <= 0.02
            })
    }
}

impl Manifest {
    /// Checks the manifest against the v1 rules: identifiers, timestamp, frame
    /// paths, uniqueness and time order. Does not look at any file content.
    pub fn validate(&self) -> Result<(), Error> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(Error::UnsupportedSchemaVersion {
                found: self.schema_version,
                supported: SCHEMA_VERSION,
            });
        }
        check_id("packageId", &self.package_id)?;
        check_id("projectId", &self.project_id)?;
        if self.project_name.len() > MAX_PROJECT_NAME_BYTES {
            return Err(Error::ProjectNameTooLong {
                bytes: self.project_name.len(),
                max: MAX_PROJECT_NAME_BYTES,
            });
        }
        check_created_at(&self.created_at)?;
        for feature in &self.required_features {
            if feature.trim().is_empty()
                || feature.len() > MAX_FEATURE_BYTES
                || !feature.bytes().all(|b| b.is_ascii_graphic())
            {
                return Err(Error::InvalidRequiredFeature {
                    feature: feature.clone(),
                });
            }
        }
        if self.sessions.is_empty() {
            return Err(Error::EmptySessions);
        }
        let mut session_keys: HashSet<String> = HashSet::new();
        for session in &self.sessions {
            check_id("sessionId", &session.session_id)?;
            if !session_keys.insert(session.session_id.to_ascii_lowercase()) {
                return Err(Error::DuplicateSessionId {
                    session_id: session.session_id.clone(),
                });
            }
            if session.frames.is_empty() {
                return Err(Error::EmptyFrames {
                    session_id: session.session_id.clone(),
                });
            }
            let mut frame_keys: HashSet<String> = HashSet::new();
            let mut previous_us: Option<u64> = None;
            for frame in &session.frames {
                check_id("frameId", &frame.frame_id)?;
                if !frame_keys.insert(frame.frame_id.to_ascii_lowercase()) {
                    return Err(Error::DuplicateFrameId {
                        session_id: session.session_id.clone(),
                        frame_id: frame.frame_id.clone(),
                    });
                }
                let expected = format!("images/{}/{}.jpg", session.session_id, frame.frame_id);
                if frame.path != expected {
                    return Err(Error::FramePathMismatch {
                        session_id: session.session_id.clone(),
                        frame_id: frame.frame_id.clone(),
                        path: frame.path.clone(),
                        expected,
                    });
                }
                if let Some(previous) = previous_us {
                    if frame.t_us < previous {
                        return Err(Error::TimeStampOutOfOrder {
                            session_id: session.session_id.clone(),
                            frame_id: frame.frame_id.clone(),
                            previous_us: previous,
                            found_us: frame.t_us,
                        });
                    }
                }
                previous_us = Some(frame.t_us);
                if frame.samples().is_some() && !self.required_features.iter().any(|s| s == crate::SENSOR_FEATURE) {
                    return Err(Error::Manifest("sensor payload missing required feature".into()));
                }
                if frame.geometry.as_ref().is_some_and(|geometry| !geometry.is_valid()) {
                    return Err(Error::Manifest(format!("invalid geometry for frame `{}/{}`", session.session_id, frame.frame_id)));
                }
                if let Some(focal) = frame.focal_length_px {
                    if !focal.is_finite() || focal <= 0.0 {
                        return Err(Error::Manifest(format!(
                            "invalid focalLengthPx `{focal}` for frame `{}/{}`",
                            session.session_id, frame.frame_id
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Number of regular files a package with this manifest holds.
    pub fn file_count(&self) -> usize {
        2 + self
            .sessions
            .iter()
            .map(|session| session.frames.len() + session.frames.iter().filter(|f| f.samples().is_some()).count())
            .sum::<usize>()
    }

    /// Path of every frame image, in manifest order.
    pub fn frame_paths(&self) -> impl Iterator<Item = &str> {
        self.sessions
            .iter()
            .flat_map(|session| session.frames.iter().map(|frame| frame.path.as_str()))
    }
}

/// Rejects required features this reader does not know.
pub(crate) fn check_required_features(required: &[String]) -> Result<(), Error> {
    let missing: Vec<String> = required
        .iter()
        .filter(|feature| !SUPPORTED_FEATURES.contains(&feature.as_str()))
        .cloned()
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(Error::MissingRequiredFeatures { features: missing })
    }
}

fn check_id(field: &'static str, value: &str) -> Result<(), Error> {
    let valid = !value.is_empty()
        && value.len() <= MAX_ID_BYTES
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if valid {
        Ok(())
    } else {
        Err(Error::InvalidId {
            field,
            value: value.to_owned(),
        })
    }
}

fn check_created_at(value: &str) -> Result<(), Error> {
    let invalid = |reason: &'static str| Error::InvalidCreatedAt { reason };
    let bytes = value.as_bytes();
    if bytes.len() < 20 {
        return Err(invalid("too short"));
    }
    let digits =
        |range: std::ops::Range<usize>| range.into_iter().all(|i| bytes[i].is_ascii_digit());
    let number = |from: usize, to: usize| {
        bytes[from..to]
            .iter()
            .fold(0u32, |acc, b| acc * 10 + u32::from(b - b'0'))
    };
    if !digits(0..4)
        || bytes[4] != b'-'
        || !digits(5..7)
        || bytes[7] != b'-'
        || !digits(8..10)
        || bytes[10] != b'T'
        || !digits(11..13)
        || bytes[13] != b':'
        || !digits(14..16)
        || bytes[16] != b':'
        || !digits(17..19)
    {
        return Err(invalid("expected YYYY-MM-DDTHH:MM:SS"));
    }
    let (month, day, hour, minute, second) = (
        number(5, 7),
        number(8, 10),
        number(11, 13),
        number(14, 16),
        number(17, 19),
    );
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(invalid("date or time out of range"));
    }
    let mut rest = &value[19..];
    if let Some(fraction) = rest.strip_prefix('.') {
        let length = fraction
            .find(['Z', '+', '-'])
            .ok_or_else(|| invalid("missing zone"))?;
        if length == 0 || length > 9 || !fraction[..length].bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid("invalid fractional seconds"));
        }
        rest = &fraction[length..];
    }
    match rest {
        "Z" | "+00:00" | "-00:00" => Ok(()),
        _ => Err(invalid("zone must be UTC")),
    }
}
