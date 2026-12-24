//! Optional Android capture data. Coordinates are in the original, unrotated image.
use serde::{Deserialize, Serialize};

pub const SENSOR_FEATURE: &str = "frame-sensors-v1";

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CaptureMetadata {
    pub exposure_ns: Option<u64>,
    pub iso: Option<u32>,
    pub aperture: Option<f32>,
    pub focal_mm: Option<f32>,
    pub awb_mode: Option<u8>,
    pub gains_rggb: Option<[f32; 4]>,
    /// Android LENS_DISTORTION: k1, k2, k3, p1, p2 in sensor coordinates.
    pub distortion: Option<[f32; 5]>,
    pub distortion_correction_mode: Option<u8>,
    /// Unit down vector in the raw optical frame (right, down, forward).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gravity_camera: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotation_xyzw: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angular_speed_rad_s: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_intrinsics: Option<bool>,
    pub sensor_intrinsics: Option<[f32; 5]>,
    pub sensor_to_buffer: Option<[f32; 9]>,
    pub lens_pose_reference: Option<u8>,
    pub lens_rotation_xyzw: Option<[f32; 4]>,
    pub lens_translation_m: Option<[f32; 3]>,
    pub camera_realtime: bool,
    pub received_elapsed_ns: Option<u64>,
    /// Most recent tracked link in the same world frame as the ARCore pose.
    pub link_translation_m: Option<[f32; 3]>,
    pub link_index: Option<u32>,
    pub route: Option<RouteContext>,
    pub quality: Option<FrameQuality>,
    pub samples: Option<SensorLayout>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteContext {
    pub scene: String,
    pub step_id: Option<String>,
    pub link_frame_id: Option<String>,
    pub anchor_index: Option<u32>,
    pub source_session_id: Option<String>,
    #[serde(default)]
    pub is_link: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameQuality {
    pub sharpness: f64,
    pub highlight_ratio: f64,
    pub shadow_ratio: f64,
    pub reference_frame_id: Option<String>,
    pub matched_features: usize,
    pub shared_feature_ratio: Option<f64>,
    pub parallax_residual_px: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SensorLayout {
    pub accel_count: u32,
    pub gyro_count: u32,
    pub imu_truncated: bool,
    pub depth: Option<RawDepth>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawDepth {
    pub width: u32,
    pub height: u32,
    pub timestamp_ns: u64,
    /// Raw image corners in normalized depth texture coordinates (TL, TR, BL, BR).
    pub uv: [f32; 8],
}

impl CaptureMetadata {
    pub fn is_valid(&self) -> bool {
        self.exposure_ns != Some(0)
            && self.iso != Some(0)
            && [self.aperture, self.focal_mm]
                .into_iter()
                .flatten()
                .chain(self.gains_rggb.into_iter().flatten())
                .all(|v| v.is_finite() && v > 0.0)
            && self
                .distortion
                .into_iter()
                .flatten()
                .chain(self.sensor_intrinsics.into_iter().flatten())
                .chain(self.sensor_to_buffer.into_iter().flatten())
                .chain(self.lens_translation_m.into_iter().flatten())
                .chain(self.lens_rotation_xyzw.into_iter().flatten())
                .all(f32::is_finite)
            && self.gravity_camera.is_none_or(|v| (0.95..=1.05).contains(&v.iter().map(|x| x*x).sum::<f32>()))
            && self.rotation_xyzw.is_none_or(|v| (0.95..=1.05).contains(&v.iter().map(|x| x*x).sum::<f32>()))
            && self.angular_speed_rad_s.is_none_or(|v| v.is_finite() && v >= 0.0)
            && self.link_translation_m.is_some() == self.link_index.is_some()
            && self.link_index != Some(0)
            && self
                .link_translation_m
                .into_iter()
                .flatten()
                .all(f32::is_finite)
            && self.route.as_ref().is_none_or(|r| {
                matches!(
                    r.scene.as_str(),
                    "object" | "free" | "corridor" | "large_scene" | "indoor"
                ) && [&r.step_id, &r.link_frame_id, &r.source_session_id]
                    .into_iter()
                    .flatten()
                    .all(|s| !s.is_empty() && s.len() <= 128 && !s.chars().any(char::is_control))
            })
            && self.quality.as_ref().is_none_or(|q| {
                q.sharpness.is_finite()
                    && q.sharpness >= 0.0
                    && [
                        Some(q.highlight_ratio),
                        Some(q.shadow_ratio),
                        q.shared_feature_ratio,
                    ]
                    .into_iter()
                    .flatten()
                    .all(|v| (0.0..=1.0).contains(&v))
                    && q.parallax_residual_px
                        .is_none_or(|v| v.is_finite() && v >= 0.0)
                    && q.reference_frame_id.as_ref().is_none_or(|s| s.len() <= 128)
            })
            && self
                .samples
                .as_ref()
                .is_none_or(|samples| samples.byte_len().is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_motion_keeps_old_session_digests_stable() {
        let mut m: CaptureMetadata = serde_json::from_str("{}").unwrap();
        let legacy = serde_json::to_value(&m).unwrap();
        for key in ["gravityCamera", "rotationXyzw", "angularSpeedRadS", "estimatedIntrinsics"] {
            assert!(legacy.get(key).is_none());
        }
        m.gravity_camera = Some([0., 1., 0.]);
        m.rotation_xyzw = Some([0., 0., 0., 1.]);
        m.angular_speed_rad_s = Some(0.15);
        m.estimated_intrinsics = Some(true);
        assert!(m.is_valid());
        assert_eq!(serde_json::from_value::<CaptureMetadata>(serde_json::to_value(&m).unwrap()).unwrap(), m);
        m.gravity_camera = Some([0.; 3]);
        assert!(!m.is_valid());
    }

    #[test]
    fn validates_lengths_timestamps_and_finite_motion_values() {
        let mut layout = SensorLayout {
            accel_count: 2,
            gyro_count: 1,
            imu_truncated: false,
            depth: None,
        };
        let mut bytes = vec![0; 60];
        bytes[0] = 10;
        bytes[20] = 11;
        bytes[40] = 10;
        layout.validate_bytes(&bytes).unwrap();
        assert!(layout.validate_bytes(&bytes[..59]).is_err());
        bytes[20] = 9;
        assert!(layout.validate_bytes(&bytes).is_err());
        bytes[20] = 11;
        bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(layout.validate_bytes(&bytes).is_err());
        layout.gyro_count = u32::MAX;
        assert!(layout.byte_len().is_none());
    }
}

impl SensorLayout {
    /// Little endian: accelerometer, gyroscope (u64 ns + xyz f32), depth u16 mm, confidence u8.
    pub fn byte_len(&self) -> Option<usize> {
        if self.accel_count > 4096 || self.gyro_count > 4096 {
            return None;
        }
        let mut size = (self.accel_count + self.gyro_count) as usize * 20;
        if let Some(d) = &self.depth {
            if d.timestamp_ns == 0
                || !(1..=2048).contains(&d.width)
                || !(1..=2048).contains(&d.height)
                || !d.uv.iter().all(|v| v.is_finite())
            {
                return None;
            }
            size += d.width as usize * d.height as usize * 3;
        }
        (size > 0).then_some(size)
    }

    pub fn validate_bytes(&self, bytes: &[u8]) -> Result<(), crate::Error> {
        if self.byte_len() != Some(bytes.len()) {
            return Err(crate::Error::Manifest(
                "sensor payload size mismatch".into(),
            ));
        }
        let mut records = bytes.chunks_exact(20);
        for count in [self.accel_count, self.gyro_count] {
            let mut last = 0;
            for row in records.by_ref().take(count as usize) {
                let time = u64::from_le_bytes(row[..8].try_into().unwrap());
                if time <= last
                    || row[8..]
                        .chunks_exact(4)
                        .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
                {
                    return Err(crate::Error::Manifest("invalid IMU time or vector".into()));
                }
                last = time;
            }
        }
        Ok(())
    }
}

impl crate::Frame {
    pub fn samples(&self) -> Option<&SensorLayout> {
        self.geometry.as_ref()?.metadata.as_ref()?.samples.as_ref()
    }

    pub fn sensor_path(&self, session: &str) -> Option<String> {
        self.samples()
            .map(|_| format!("sensors/{session}/{}.bin", self.frame_id))
    }
}
