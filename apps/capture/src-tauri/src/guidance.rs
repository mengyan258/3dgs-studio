//! CAP-P3-08 & CAP-P3-09: Local real-time preview quality, overlap, parallax
//! analyzer and auto-capture shutter state machine.
//!
//! Works completely offline on Android/desktop without ARCore, IMU or network.
//! Only a verified image advances the reference. Preview-only samples cannot fire the shutter.

use serde::{Deserialize, Serialize};
mod spatial;
pub use spatial::{LocalCamera, LocalView};

const GRID_DIM: usize = 4;
const PATCH_RADIUS: isize = 3; // 7x7 patch
// Cover up to a fifth of the 120 px preview without confusing a turn with translation.
const SEARCH_RADIUS: isize = 24;
const MAX_POINTS_PER_CELL: usize = 3;
const FB_CONSISTENCY_MAX_PX: f64 = 1.8;
const MIN_ZNCC_SCORE: f64 = 0.65;

/// Status category matching the exact priority order in the implementation plan.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AdviceKind {
    Blocked,
    Stabilize,
    RecoverOverlap,
    MoveForParallax,
    ReadyForCapture,
    NeedFirstFrame,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum MotionKind {
    NoReference,
    Stationary,
    PureRotationOrUniform,
    ParallaxDetected,
    InsufficientOverlap,
    Uncertain,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ConfidenceLevel {
    High,
    Medium,
    Low,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GuidanceMetrics {
    pub sharpness: f64,
    pub highlight_clip_ratio: f64,
    pub shadow_clip_ratio: f64,
    pub texture_cells: usize,
    pub total_cells: usize,
    pub mean_gradient: f64,
    pub frame_diff_mad: Option<f64>,
    pub matched_features: usize,
    pub reference_features: usize,
    pub shared_feature_ratio: f64,
    pub overlap_cells: usize,
    pub median_displacement_px: f64,
    pub parallax_residual_px: f64,
    pub motion_kind: MotionKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GuidanceAdvice {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_view: Option<LocalView>,
    pub kind: AdviceKind,
    pub confidence: ConfidenceLevel,
    pub headline: String,
    pub reason: String,
    pub reference_frame_id: Option<String>,
    pub feature_points: Vec<[f32; 2]>,
    pub uncertainty_notes: Vec<String>,
    pub metrics: GuidanceMetrics,
    pub auto_trigger_shutter: bool,
    pub auto_mode_enabled: bool,
    pub auto_degraded: bool,
    pub auto_degraded_reason: Option<String>,
    pub recommended_fps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewRuntimeFlags {
    #[serde(default)]
    pub local_camera: Option<LocalCamera>,
    #[serde(default)]
    pub saving: bool,
    #[serde(default)]
    pub backgrounded: bool,
    #[serde(default)]
    pub low_storage: bool,
    #[serde(default = "default_true")]
    pub permission_ok: bool,
    #[serde(default)]
    pub analysis_elapsed_ms: Option<f64>,
    /// AR preview frames are tagged even when tracking is temporarily paused.
    #[serde(default)]
    pub spatial_tracking: Option<bool>,
    #[serde(default)]
    pub spatial_displacement_m: Option<f64>,
    #[serde(default)]
    pub angular_speed_rad_s: Option<f64>,
    #[serde(default)]
    pub angle_delta_deg: Option<f64>,
    #[serde(default)]
    pub preview_only: bool,
}

fn default_true() -> bool {
    true
}

impl Default for PreviewRuntimeFlags {
    fn default() -> Self {
        Self {
            local_camera: None,
            saving: false,
            backgrounded: false,
            low_storage: false,
            permission_ok: true,
            analysis_elapsed_ms: None,
            spatial_tracking: None,
            spatial_displacement_m: None,
            angular_speed_rad_s: None,
            angle_delta_deg: None,
            preview_only: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GrayFrame {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub t_us: u64,
}

impl GrayFrame {
    pub fn new(width: usize, height: usize, luma: Vec<u8>, t_us: u64) -> Result<Self, String> {
        if width < 24 || height < 24 {
            return Err("预览帧尺寸过小，无法进行特征与视差分析".to_string());
        }
        if luma.len() != width * height {
            return Err(format!(
                "预览帧字节数不匹配：expected {}, got {}",
                width * height,
                luma.len()
            ));
        }
        Ok(Self {
            width,
            height,
            luma,
            t_us,
        })
    }

    #[inline]
    fn get(&self, x: usize, y: usize) -> f64 {
        self.luma[y * self.width + x] as f64
    }
}

#[derive(Debug, Clone)]
struct ReferenceAnchor {
    frame_id: String,
    frame: GrayFrame,
    keypoints: Vec<(usize, usize)>,
}

/// Configurable thresholds (to be calibrated per device/scene in C17).
#[derive(Debug, Clone)]
pub struct GuidanceThresholds {
    pub min_sharpness: f64,
    pub max_clip_ratio: f64,
    pub min_texture_cells: usize,
    pub max_motion_mad: f64,
    pub min_shared_ratio: f64,
    pub min_overlap_cells: usize,
    pub min_translation_overlap: f64,
    pub min_parallax_disp_px: f64,
    pub min_parallax_residual_px: f64,
    pub required_stable_frames: usize,
    pub cooldown_us: u64,
    pub max_latency_ms: f64,
}

impl Default for GuidanceThresholds {
    fn default() -> Self {
        Self {
            min_sharpness: 18.0,
            max_clip_ratio: 0.28,
            min_texture_cells: 5,
            max_motion_mad: 14.0,
            min_shared_ratio: 0.25,
            min_overlap_cells: 3,
            min_translation_overlap: 0.70,
            min_parallax_disp_px: 3.0,
            min_parallax_residual_px: 1.6,
            required_stable_frames: 3,
            cooldown_us: 900_000,
            max_latency_ms: 180.0,
        }
    }
}

/// Stateful real-time guidance & auto-capture controller (CAP-P3-08 / 09).
pub struct CaptureGuidanceEngine {
    local: spatial::LocalMap,
    pub(crate) session_id: Option<String>,
    pub thresholds: GuidanceThresholds,
    primary_ref: Option<ReferenceAnchor>,
    shutter_sample: Option<GrayFrame>,
    prev_preview: Option<GrayFrame>,
    // Auto-capture state
    auto_enabled: bool,
    auto_degraded: bool,
    auto_degraded_reason: Option<String>,
    consecutive_ready: usize,
    in_flight_capture: bool,
    pending_commits: usize,
    queue_saturated: bool,
    last_shutter_t_us: Option<u64>,
    last_commit_t_us: Option<u64>,
    consecutive_save_failures: usize,
    slow_frame_streak: usize,
    fast_motion_streak: u8,
    recommended_fps: f32,
}

impl Default for CaptureGuidanceEngine {
    fn default() -> Self {
        Self::new(GuidanceThresholds::default())
    }
}

impl CaptureGuidanceEngine {
    pub fn new(thresholds: GuidanceThresholds) -> Self {
        Self {
            local: spatial::LocalMap::default(),
            session_id: None,
            thresholds,
            primary_ref: None,
            shutter_sample: None,
            prev_preview: None,
            auto_enabled: false,
            auto_degraded: false,
            auto_degraded_reason: None,
            consecutive_ready: 0,
            in_flight_capture: false,
            pending_commits: 0,
            queue_saturated: false,
            last_shutter_t_us: None,
            last_commit_t_us: None,
            consecutive_save_failures: 0,
            slow_frame_streak: 0,
            fast_motion_streak: 0,
            recommended_fps: 4.0,
        }
    }

    pub fn reset(&mut self) {
        self.local = spatial::LocalMap::default();
        self.primary_ref = None;
        self.shutter_sample = None;
        self.prev_preview = None;
        self.fast_motion_streak = 0;
        self.consecutive_ready = 0;
        self.in_flight_capture = false;
        self.last_shutter_t_us = None;
        self.last_commit_t_us = None;
        self.consecutive_save_failures = 0;
        self.slow_frame_streak = 0;
        self.auto_degraded = false;
        self.auto_degraded_reason = None;
        self.recommended_fps = 4.0;
    }

    pub fn set_auto_enabled(&mut self, enabled: bool) {
        self.auto_enabled = enabled;
        self.consecutive_ready = 0;
        if enabled && self.auto_degraded {
            // Allow user to explicitly try re-enabling after cooling/recovery.
            self.auto_degraded = false;
            self.auto_degraded_reason = None;
            self.slow_frame_streak = 0;
            self.consecutive_save_failures = 0;
            self.recommended_fps = 4.0;
        }
    }

    pub fn is_auto_enabled(&self) -> bool {
        self.auto_enabled && !self.auto_degraded
    }

    pub fn take_shutter_sample(&mut self, t_us: u64) -> Option<GrayFrame> {
        self.shutter_sample.take().filter(|f| f.t_us == t_us)
    }

    pub fn on_shutter_started(&mut self) {
        self.local.reserve();
        self.shutter_sample.clone_from(&self.prev_preview);
        self.consecutive_ready = 0;
        self.in_flight_capture = true;
    }

    /// Marks the camera hardware shutter finished once the JPEG has been
    /// written to disk, even if background verification/thumbnailing is still
    /// running. Real-time guidance resumes immediately against the last
    /// committed reference frame.
    pub fn on_shutter_finished(&mut self, t_us: Option<u64>) {
        self.in_flight_capture = false;
        if let Some(t) = t_us {
            self.last_shutter_t_us = Some(t);
        }
    }

    /// Tracks background verification queue depth so auto-capture backs off
    /// when the bounded queue is full without pausing live guidance hints.
    pub fn set_pending_commits(&mut self, count: usize, saturated: bool) {
        self.pending_commits = count;
        self.queue_saturated = saturated;
    }

    pub fn on_pause_or_background(&mut self) {
        // Android may start a new yaw origin after unregistering the game rotation vector.
        self.local = spatial::LocalMap::default();
        self.consecutive_ready = 0;
        self.prev_preview = None;
        self.fast_motion_streak = 0;
    }

    /// Measure the selected buffer (or a decoded thumbnail on the import path).
    pub fn keyframe_quality(&self, frame: &GrayFrame) -> capture_format::FrameQuality {
        let (sharpness, highlight_ratio, shadow_ratio, _, _) = compute_frame_stats(frame);
        let mut quality = capture_format::FrameQuality {
            sharpness, highlight_ratio, shadow_ratio, reference_frame_id: None,
            matched_features: 0, shared_feature_ratio: None, parallax_residual_px: None,
        };
        if let Some(reference) = &self.primary_ref {
            let track = track_keypoints_bidirectional(&reference.frame, &reference.keypoints, frame);
            quality.reference_frame_id = Some(reference.frame_id.clone());
            quality.matched_features = track.matched_count;
            if track.ref_count > 0 {
                quality.shared_feature_ratio = Some(track.matched_count as f64 / track.ref_count as f64);
            }
            if track.matched_count >= 4 {
                quality.parallax_residual_px = Some(track.parallax_residual_px);
            }
        }
        quality
    }

    /// Commits a verified saved frame as the new primary reference anchor.
    pub fn on_capture_committed(&mut self, frame_id: String, frame: GrayFrame) {
        self.consecutive_ready = 0;
        self.consecutive_save_failures = 0;
        self.last_commit_t_us = Some(frame.t_us);
        let mut keypoints = extract_grid_keypoints(&frame);
        self.local.commit(&frame, &mut keypoints);
        let new_ref = ReferenceAnchor {
            frame_id,
            frame,
            keypoints,
        };
        self.primary_ref = Some(new_ref);
    }

    /// Records a failed save; MUST NOT advance the reference anchor.
    pub fn on_capture_failed(&mut self, reason: &str) {
        self.local.discard();
        self.in_flight_capture = false;
        self.shutter_sample = None;
        self.on_verification_failed(reason);
    }

    pub fn on_verification_failed(&mut self, reason: &str) {
        self.local.discard();
        self.consecutive_ready = 0;
        self.consecutive_save_failures += 1;
        if self.consecutive_save_failures >= 3 {
            self.auto_degraded = true;
            self.auto_enabled = false;
            self.auto_degraded_reason = Some(format!(
                "连续保存失败 {} 次（{reason}），已暂停扫描",
                self.consecutive_save_failures
            ));
        }
    }

    /// Evaluates one low-resolution grayscale preview frame and returns one
    /// prioritized actionable instruction plus optional auto-shutter signal.
    pub fn analyze_frame(
        &mut self,
        frame: GrayFrame,
        flags: &PreviewRuntimeFlags,
    ) -> GuidanceAdvice {
        self.local.begin();
        // Thermal / backlog protection
        if let Some(ms) = flags.analysis_elapsed_ms {
            if ms > self.thresholds.max_latency_ms {
                self.slow_frame_streak += 1;
                if self.slow_frame_streak >= 3 {
                    self.recommended_fps = 1.5;
                }
                if self.slow_frame_streak >= 6 && self.auto_enabled {
                    self.auto_degraded = true;
                    self.auto_enabled = false;
                    self.auto_degraded_reason = Some(
                        "实时分析延迟过高，请稍后继续扫描".to_string(),
                    );
                }
            } else {
                self.slow_frame_streak = 0;
                self.recommended_fps = 4.0;
            }
        }

        let (sharpness, hi_clip, lo_clip, tex_cells, mean_grad) = compute_frame_stats(&frame);
        let frame_diff_mad = self
            .prev_preview
            .as_ref()
            .filter(|p| p.width == frame.width && p.height == frame.height)
            .map(|p| mean_abs_diff(p, &frame));

        let mut uncertainty = Vec::new();
        let ref_id = self.primary_ref.as_ref().map(|r| r.frame_id.clone());
        let feature_points = std::cell::RefCell::new(Vec::new());

        let base_metrics = GuidanceMetrics {
            sharpness,
            highlight_clip_ratio: hi_clip,
            shadow_clip_ratio: lo_clip,
            texture_cells: tex_cells,
            total_cells: GRID_DIM * GRID_DIM,
            mean_gradient: mean_grad,
            frame_diff_mad,
            matched_features: 0,
            reference_features: self
                .primary_ref
                .as_ref()
                .map(|r| r.keypoints.len())
                .unwrap_or(0),
            shared_feature_ratio: 0.0,
            overlap_cells: 0,
            median_displacement_px: 0.0,
            parallax_residual_px: 0.0,
            motion_kind: if self.primary_ref.is_some() {
                MotionKind::Uncertain
            } else {
                MotionKind::NoReference
            },
        };

        let make_advice = |engine: &CaptureGuidanceEngine,
                           kind: AdviceKind,
                           confidence: ConfidenceLevel,
                           headline: &str,
                           reason: &str,
                           uncertainty_notes: Vec<String>,
                           metrics: GuidanceMetrics,
                           trigger: bool| {
            GuidanceAdvice {
                local_view: engine.local.view.clone(),
                kind,
                confidence,
                headline: headline.to_string(),
                reason: reason.to_string(),
                reference_frame_id: ref_id.clone(),
                feature_points: feature_points.borrow().clone(),
                uncertainty_notes,
                metrics,
                auto_trigger_shutter: trigger,
                auto_mode_enabled: engine.is_auto_enabled(),
                auto_degraded: engine.auto_degraded,
                auto_degraded_reason: engine.auto_degraded_reason.clone(),
                recommended_fps: engine.recommended_fps,
            }
        };

        // 1. Blocked states (highest priority)
        if flags.backgrounded || !flags.permission_ok || flags.low_storage || flags.saving
            || self.in_flight_capture || flags.spatial_tracking == Some(false)
        {
            self.consecutive_ready = 0;
            let (headline, reason) = if !flags.permission_ok {
                ("需要相机权限", "权限未授予或已被撤回，已暂停引导与自动拍摄")
            } else if flags.low_storage {
                ("存储空间不足", "请先导出或清理缓存再继续拍摄")
            } else if flags.backgrounded {
                ("等待恢复取景", "应用已切到后台，已停止触发并保留已提交照片")
            } else if flags.spatial_tracking == Some(false) {
                ("空间跟踪暂停", "缓慢移动，让固定边缘和纹理回到画面中")
            } else {
                ("等待上一张保存完成", "正在写入并核验高清原片，完成后再推进机位")
            };
            self.prev_preview = Some(frame);
            return make_advice(
                self,
                AdviceKind::Blocked,
                ConfidenceLevel::High,
                headline,
                reason,
                uncertainty,
                base_metrics,
                false,
            );
        }

        // 2. Stability / sharpness / exposure / weak texture checks
        let fast_change = frame_diff_mad.is_some_and(|mad| mad > self.thresholds.max_motion_mad);
        self.fast_motion_streak = if fast_change { self.fast_motion_streak.saturating_add(1) } else { 0 };
        let is_moving = self.fast_motion_streak >= 2;
        let is_blurry = sharpness < self.thresholds.min_sharpness;
        let is_low_tex = tex_cells < self.thresholds.min_texture_cells;
        let is_clipped = hi_clip > self.thresholds.max_clip_ratio || lo_clip > self.thresholds.max_clip_ratio;

        if is_low_tex {
            uncertainty.push("画面纹理稀疏，清晰度与特征匹配可信度有限".to_string());
        }
        if flags.angular_speed_rad_s.is_some_and(|v| v > 0.55) {
            self.consecutive_ready = 0;
            self.prev_preview = Some(frame);
            return make_advice(self, AdviceKind::Stabilize, ConfidenceLevel::High,
                "转动过快，稳住手机", "陀螺仪检测到快速转动，已跳过这一帧", uncertainty, base_metrics, false);
        }
        if is_moving {
            self.consecutive_ready = 0;
            self.prev_preview = Some(frame);
            return make_advice(
                self,
                AdviceKind::Stabilize,
                ConfidenceLevel::Medium,
                "画面变化较快，放慢移动",
                &format!(
                    "连续帧区域亮度变化较大（MAD={:.1}），请保留相邻视角的重叠",
                    frame_diff_mad.unwrap_or(0.0)
                ),
                uncertainty,
                base_metrics,
                false,
            );
        }
        if is_clipped {
            self.consecutive_ready = 0;
            self.prev_preview = Some(frame);
            return make_advice(
                self,
                AdviceKind::Stabilize,
                ConfidenceLevel::Medium,
                "调整角度避开过曝或死黑",
                &format!(
                    "亮部截断 {:.0}% / 暗部截断 {:.0}%，请避开逆光或强反光",
                    hi_clip * 100.0,
                    lo_clip * 100.0
                ),
                uncertainty,
                base_metrics,
                false,
            );
        }
        if is_blurry {
            self.consecutive_ready = 0;
            self.prev_preview = Some(frame);
            let headline = if is_low_tex {
                "纹理过少，带入固定边缘或物体"
            } else {
                "稳住手机，等待对焦清晰"
            };
            let conf = if is_low_tex {
                ConfidenceLevel::Low
            } else {
                ConfidenceLevel::Medium
            };
            return make_advice(
                self,
                AdviceKind::Stabilize,
                conf,
                headline,
                &format!("当前清晰度 {sharpness:.1} 低于建议值 {:.1}", self.thresholds.min_sharpness),
                uncertainty,
                base_metrics,
                false,
            );
        }

        // The first automatic photo becomes the reference after it is saved.
        let Some(ref_anchor) = self.primary_ref.as_ref() else {
            self.local.start(&frame, flags);
            *feature_points.borrow_mut() = normalized_points(&frame, &extract_grid_keypoints(&frame));
            let eligible = self.is_auto_enabled() && !is_low_tex
                && self.pending_commits == 0 && !self.queue_saturated;
            self.consecutive_ready = if eligible && frame_diff_mad.is_some() {
                self.consecutive_ready + 1
            } else {
                0
            };
            let trigger = self.consecutive_ready >= self.thresholds.required_stable_frames
                && eligible && !flags.preview_only;
            if trigger {
                self.consecutive_ready = 0;
            }
            self.prev_preview = Some(frame);
            return make_advice(
                self,
                AdviceKind::NeedFirstFrame,
                if is_low_tex { ConfidenceLevel::Low } else { ConfidenceLevel::High },
                if is_low_tex {
                    "带入边缘清晰的固定物体"
                } else if trigger {
                    "正在拍摄第一张"
                } else if self.is_auto_enabled() {
                    "对准主体，稳住拍摄第一张"
                } else {
                    "拍下第一张参照图"
                },
                "画面中保留清晰的主体轮廓和固定参照物",
                uncertainty,
                base_metrics,
                trigger,
            );
        };

        // 3. Partitioned feature tracking & motion ambiguity check against primary reference
        let track = if ref_anchor.frame.width == frame.width && ref_anchor.frame.height == frame.height {
            track_keypoints_bidirectional(&ref_anchor.frame, &ref_anchor.keypoints, &frame)
        } else {
            uncertainty.push("预览分辨率发生变化，已跳过旧参照匹配".to_string());
            TrackSummary::empty(ref_anchor.keypoints.len())
        };
        *feature_points.borrow_mut() = normalized_points(&frame, &track.points);
        let rotation_only = self.local.observe(&ref_anchor.frame, &frame, &track, flags);

        let shared_ratio = if track.ref_count > 0 {
            track.matched_count as f64 / track.ref_count as f64
        } else {
            0.0
        };

        let motion_kind = if track.ref_count < 6 {
            uncertainty.push("上一张参照图特征不足，无法可靠判断是否已移动".to_string());
            MotionKind::Uncertain
        } else if shared_ratio < self.thresholds.min_shared_ratio
            || track.overlap_cells < self.thresholds.min_overlap_cells
            || track.translation_overlap < self.thresholds.min_translation_overlap
        {
            MotionKind::InsufficientOverlap
        } else if rotation_only {
            MotionKind::PureRotationOrUniform
        } else if flags.spatial_displacement_m.is_some_and(|distance| distance < 0.05) {
            MotionKind::Stationary
        } else if flags.spatial_displacement_m.is_some_and(|distance| distance >= 0.08)
            && track.median_disp_px >= self.thresholds.min_parallax_disp_px
        {
            MotionKind::ParallaxDetected
        } else if track.median_disp_px < self.thresholds.min_parallax_disp_px
            && track.parallax_residual_px < self.thresholds.min_parallax_residual_px
        {
            MotionKind::Stationary
        } else if track.parallax_residual_px < self.thresholds.min_parallax_residual_px {
            MotionKind::PureRotationOrUniform
        } else {
            MotionKind::ParallaxDetected
        };

        let metrics = GuidanceMetrics {
            sharpness,
            highlight_clip_ratio: hi_clip,
            shadow_clip_ratio: lo_clip,
            texture_cells: tex_cells,
            total_cells: GRID_DIM * GRID_DIM,
            mean_gradient: mean_grad,
            frame_diff_mad,
            matched_features: track.matched_count,
            reference_features: track.ref_count,
            shared_feature_ratio: shared_ratio,
            overlap_cells: track.overlap_cells,
            median_displacement_px: track.median_disp_px,
            parallax_residual_px: track.parallax_residual_px,
            motion_kind,
        };

        self.prev_preview = Some(frame.clone());

        match motion_kind {
            MotionKind::Uncertain => {
                self.consecutive_ready = 0;
                make_advice(
                    self,
                    AdviceKind::Stabilize,
                    ConfidenceLevel::Low,
                    "证据不足，请带入更多固定纹理",
                    "参照特征不足，可在菜单重新建立参照",
                    uncertainty,
                    metrics,
                    false,
                )
            }
            MotionKind::InsufficientOverlap => {
                self.consecutive_ready = 0;
                let msg = if track.overlap_cells < self.thresholds.min_overlap_cells
                    && shared_ratio >= self.thresholds.min_shared_ratio
                {
                    "共同特征集中在局部角落，退回半步带入上一张的边缘或墙角"
                } else {
                    "退回半步，把上一张里的固定物重新带进画面"
                };
                make_advice(
                    self,
                    AdviceKind::RecoverOverlap,
                    ConfidenceLevel::Medium,
                    msg,
                    &format!(
                        "共视匹配 {}/{}（{:.0}%），分布于 {}/16 格",
                        track.matched_count,
                        track.ref_count,
                        shared_ratio * 100.0,
                        track.overlap_cells
                    ),
                    uncertainty,
                    metrics,
                    false,
                )
            }
            MotionKind::Stationary => {
                self.consecutive_ready = 0;
                make_advice(
                    self,
                    AdviceKind::MoveForParallax,
                    ConfidenceLevel::Medium,
                    "保持主体在画面里，向侧面移动一步",
                    &format!(
                        "与上一张几乎重合（中位位移 {:.1} px），无需原地连拍",
                        track.median_disp_px
                    ),
                    uncertainty,
                    metrics,
                    false,
                )
            }
            MotionKind::PureRotationOrUniform => {
                self.consecutive_ready = 0;
                uncertainty.push("仅检测到整体平移或原地转动，尚无明显三维视差".to_string());
                make_advice(
                    self,
                    AdviceKind::MoveForParallax,
                    ConfidenceLevel::Low,
                    "不要原地转身，平移手机制造视差",
                    &format!(
                        "共同区域充足（{:.0}%），但残余视差 {:.1} px 偏低",
                        shared_ratio * 100.0,
                        track.parallax_residual_px
                    ),
                    uncertainty,
                    metrics,
                    false,
                )
            }
            MotionKind::ParallaxDetected => {
                self.consecutive_ready += 1;
                let last_t = match (self.last_commit_t_us, self.last_shutter_t_us) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                let cooldown_ok = last_t
                    .is_none_or(|prev| frame.t_us.saturating_sub(prev) >= self.thresholds.cooldown_us);
                if is_low_tex {
                    self.consecutive_ready = 0;
                    return make_advice(self, AdviceKind::Stabilize, ConfidenceLevel::Low,
                        "带入更多门框或固定边缘", "当前纹理不足，暂停选帧", uncertainty, metrics, false);
                }
                // A six-degree turn or 10% image motion can shorten the dwell, but
                // neither substitutes for shared features and actual parallax.
                let new_view = flags.angle_delta_deg.is_some_and(|angle| angle >= 6.0)
                    || track.median_disp_px >= frame.width.min(frame.height) as f64 * 0.10;
                let dwell = if new_view { 2 } else { self.thresholds.required_stable_frames };
                let trigger = self.is_auto_enabled()
                    && !flags.preview_only && self.pending_commits == 0
                    && !self.in_flight_capture
                    && !self.queue_saturated
                    && cooldown_ok
                    && self.consecutive_ready >= dwell;
                if trigger {
                    self.consecutive_ready = 0;
                }
                make_advice(
                    self,
                    AdviceKind::ReadyForCapture,
                    ConfidenceLevel::High,
                    if trigger {
                        "已自动触发拍摄，保持片刻"
                    } else {
                        "新视角已就绪，保持片刻即可拍摄"
                    },
                    &format!(
                        "匹配 {}/{}（分布 {}/16 格），视差残差 {:.1} px",
                        track.matched_count,
                        track.ref_count,
                        track.overlap_cells,
                        track.parallax_residual_px
                    ),
                    uncertainty,
                    metrics,
                    trigger,
                )
            }
            MotionKind::NoReference => unreachable!(),
        }
    }
}

fn compute_frame_stats(frame: &GrayFrame) -> (f64, f64, f64, usize, f64) {
    let w = frame.width;
    let h = frame.height;
    let total = (w * h) as f64;
    let mut hi = 0usize;
    let mut lo = 0usize;
    for &p in &frame.luma {
        if p >= 250 {
            hi += 1;
        } else if p <= 5 {
            lo += 1;
        }
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0.0f64;
    let mut grad_sum = 0.0f64;
    let mut cell_grad = [0.0f64; GRID_DIM * GRID_DIM];
    let mut cell_cnt = [0usize; GRID_DIM * GRID_DIM];

    for y in 1..(h - 1) {
        let cy = (y * GRID_DIM / h).min(GRID_DIM - 1);
        for x in 1..(w - 1) {
            let cx = (x * GRID_DIM / w).min(GRID_DIM - 1);
            let c = frame.get(x, y);
            let gx = frame.get(x + 1, y) - frame.get(x - 1, y);
            let gy = frame.get(x, y + 1) - frame.get(x, y - 1);
            let gmag = gx.abs() + gy.abs();
            let lap = frame.get(x, y - 1) + frame.get(x, y + 1) + frame.get(x - 1, y) + frame.get(x + 1, y) - 4.0 * c;
            sum += lap;
            sum_sq += lap * lap;
            grad_sum += gmag;
            cnt += 1.0;
            let idx = cy * GRID_DIM + cx;
            cell_grad[idx] += gmag;
            cell_cnt[idx] += 1;
        }
    }

    let sharpness = if cnt > 0.0 {
        let mean = sum / cnt;
        (sum_sq / cnt - mean * mean).max(0.0)
    } else {
        0.0
    };
    let mean_grad = if cnt > 0.0 { grad_sum / cnt } else { 0.0 };
    let texture_cells = (0..GRID_DIM * GRID_DIM)
        .filter(|&i| cell_cnt[i] > 0 && (cell_grad[i] / cell_cnt[i] as f64) >= 12.0)
        .count();

    (sharpness, hi as f64 / total, lo as f64 / total, texture_cells, mean_grad)
}

fn mean_abs_diff(a: &GrayFrame, b: &GrayFrame) -> f64 {
    // Average 6x6 patches and remove a frame-wide exposure offset. Brightness
    // shifts or tiny changes on a high-contrast edge alone are not shake.
    let mut delta = Vec::with_capacity((a.width / 6) * (a.height / 6));
    for y in (0..=a.height - 6).step_by(6) {
        for x in (0..=a.width - 6).step_by(6) {
            let mut sum = 0i32;
            for row in y..y + 6 {
                for i in row * a.width + x..row * a.width + x + 6 {
                    sum += i32::from(b.luma[i]) - i32::from(a.luma[i]);
                }
            }
            delta.push(sum as f64 / 36.0);
        }
    }
    let n = delta.len() as f64;
    let bias = delta.iter().sum::<f64>() / n;
    delta.iter().map(|v| (v - bias).abs()).sum::<f64>() / n
}

fn extract_grid_keypoints(frame: &GrayFrame) -> Vec<(usize, usize)> {
    let margin = (PATCH_RADIUS as usize) + 2;
    let w = frame.width;
    let h = frame.height;
    let mut result = Vec::new();
    let cell_w = (w - 2 * margin).max(1) / GRID_DIM;
    let cell_h = (h - 2 * margin).max(1) / GRID_DIM;

    for cy in 0..GRID_DIM {
        for cx in 0..GRID_DIM {
            let x0 = margin + cx * cell_w;
            let y0 = margin + cy * cell_h;
            let x1 = (x0 + cell_w).min(w - margin);
            let y1 = (y0 + cell_h).min(h - margin);
            let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
            for y in (y0..y1).step_by(2) {
                for x in (x0..x1).step_by(2) {
                    let score = corner_response(frame, x, y);
                    if score > 250.0 {
                        candidates.push((score, x, y));
                    }
                }
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut chosen: Vec<(usize, usize)> = Vec::new();
            for (_, x, y) in candidates {
                if chosen.iter().all(|&(px, py)| {
                    (x as isize - px as isize).abs() + (y as isize - py as isize).abs() >= 6
                }) {
                    chosen.push((x, y));
                    if chosen.len() >= MAX_POINTS_PER_CELL {
                        break;
                    }
                }
            }
            result.extend(chosen);
        }
    }
    result
}

fn corner_response(frame: &GrayFrame, x: usize, y: usize) -> f64 {
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let px = (x as isize + dx) as usize;
            let py = (y as isize + dy) as usize;
            let ix = frame.get(px + 1, py) - frame.get(px - 1, py);
            let iy = frame.get(px, py + 1) - frame.get(px, py - 1);
            sxx += ix * ix;
            syy += iy * iy;
            sxy += ix * iy;
        }
    }
    let trace = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    det - 0.04 * trace * trace
}

fn zncc(a: &GrayFrame, ax: usize, ay: usize, b: &GrayFrame, bx: usize, by: usize) -> f64 {
    let r = PATCH_RADIUS as usize;
    let n = (2*r+1).pow(2) as i32;
    let (mut sa, mut sb, mut aa, mut bb, mut ab) = (0, 0, 0, 0, 0);
    for row in 0..=2*r {
        let i = (ay-r+row)*a.width + ax-r;
        let j = (by-r+row)*b.width + bx-r;
        for (&x, &y) in a.luma[i..=i+2*r].iter().zip(&b.luma[j..=j+2*r]) {
            let (x,y) = (i32::from(x), i32::from(y));
            sa += x;
            sb += y;
            aa += x*x;
            bb += y*y;
            ab += x*y;
        }
    }
    let denom = (f64::from(aa*n-sa*sa) * f64::from(bb*n-sb*sb)).sqrt();
    if denom == 0.0 { -1.0 } else { f64::from(ab*n-sa*sb) / denom }
}

fn match_best_patch(
    src: &GrayFrame,
    sx: usize,
    sy: usize,
    dst: &GrayFrame,
    center_x: usize,
    center_y: usize,
) -> Option<(usize, usize, f64)> {
    let r = PATCH_RADIUS;
    let min_x = (center_x as isize - SEARCH_RADIUS).max(r) as usize;
    let max_x = (center_x as isize + SEARCH_RADIUS).min(dst.width as isize - 1 - r) as usize;
    let min_y = (center_y as isize - SEARCH_RADIUS).max(r) as usize;
    let max_y = (center_y as isize + SEARCH_RADIUS).min(dst.height as isize - 1 - r) as usize;

    let mut best_score = MIN_ZNCC_SCORE;
    let mut best_pos = None;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let score = zncc(src, sx, sy, dst, x, y);
            if score == 1.0 && x == sx && y == sy { return Some((x, y, score)); }
            if score > best_score {
                best_score = score;
                best_pos = Some((x, y));
            }
        }
    }
    best_pos.map(|(bx, by)| (bx, by, best_score))
}

struct TrackSummary {
    origins: Vec<(usize, usize)>,
    points: Vec<(usize, usize)>,
    ref_count: usize,
    matched_count: usize,
    overlap_cells: usize,
    translation_overlap: f64,
    median_disp_px: f64,
    parallax_residual_px: f64,
}

impl TrackSummary {
    fn empty(ref_count: usize) -> Self {
        Self {
            origins: Vec::new(),
            points: Vec::new(),
            ref_count,
            matched_count: 0,
            overlap_cells: 0,
            translation_overlap: 0.0,
            median_disp_px: 0.0,
            parallax_residual_px: 0.0,
        }
    }
}

fn percentile_f64(mut vals: Vec<f64>, p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let idx = ((vals.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    vals[idx]
}

fn track_keypoints_bidirectional(
    ref_frame: &GrayFrame,
    keypoints: &[(usize, usize)],
    cur_frame: &GrayFrame,
) -> TrackSummary {
    let mut flows: Vec<(f64, f64)> = Vec::new();
    let mut origins = Vec::new();
    let mut points = Vec::new();
    let mut cells = [false; GRID_DIM * GRID_DIM];

    for &(sx, sy) in keypoints {
        let Some((dx, dy, _score)) = match_best_patch(ref_frame, sx, sy, cur_frame, sx, sy) else {
            continue;
        };
        // Forward-backward bidirectional consistency check
        let Some((bx, by, _back_score)) = match_best_patch(cur_frame, dx, dy, ref_frame, dx, dy)
        else {
            continue;
        };
        let fb_err = ((bx as f64 - sx as f64).hypot(by as f64 - sy as f64)).abs();
        if fb_err > FB_CONSISTENCY_MAX_PX {
            continue;
        }
        flows.push((dx as f64 - sx as f64, dy as f64 - sy as f64));
        origins.push((sx, sy));
        points.push((dx, dy));
        let cx = (sx * GRID_DIM / ref_frame.width).min(GRID_DIM - 1);
        let cy = (sy * GRID_DIM / ref_frame.height).min(GRID_DIM - 1);
        cells[cy * GRID_DIM + cx] = true;
    }

    if flows.is_empty() {
        return TrackSummary::empty(keypoints.len());
    }

    let dxs: Vec<f64> = flows.iter().map(|f| f.0).collect();
    let dys: Vec<f64> = flows.iter().map(|f| f.1).collect();
    let med_dx = percentile_f64(dxs, 0.5);
    let med_dy = percentile_f64(dys, 0.5);
    let disps: Vec<f64> = flows.iter().map(|f| f.0.hypot(f.1)).collect();
    let residuals: Vec<f64> = flows
        .iter()
        .map(|f| (f.0 - med_dx).hypot(f.1 - med_dy))
        .collect();

    // Use p80 residual so foreground objects covering ~20–40% of the frame
    // still register genuine 3D parallax against a distant background.
    TrackSummary {
        origins,
        points,
        ref_count: keypoints.len(),
        matched_count: flows.len(),
        // Bounding-box overlap under a translation model, independent of the matched feature ratio.
        translation_overlap: (1.0 - med_dx.abs() / cur_frame.width as f64)
            * (1.0 - med_dy.abs() / cur_frame.height as f64),
        overlap_cells: cells.iter().filter(|&&v| v).count(),
        median_disp_px: percentile_f64(disps, 0.5),
        parallax_residual_px: percentile_f64(residuals, 0.8),
    }
}

fn normalized_points(frame: &GrayFrame, points: &[(usize, usize)]) -> Vec<[f32; 2]> {
    points.iter().map(|&(x, y)| [
        (x as f32 + 0.5) / frame.width as f32,
        (y as f32 + 0.5) / frame.height as f32,
    ]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a textured non-periodic synthetic scene with two depth planes
    /// (background pseudo-random noise + foreground unique textured blocks) so
    /// pure shift vs 3D parallax can be tested without periodic aliasing.
    pub(super) fn synthetic_scene(w: usize, h: usize, bg_shift_x: isize, fg_shift_x: isize) -> GrayFrame {
        let mut luma = vec![120u8; w * h];
        let hash_val = |x: isize, y: isize| -> u8 {
            let mut v = (x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263)) as u32;
            v = (v ^ (v >> 13)).wrapping_mul(1274126177);
            ((v ^ (v >> 16)) & 0x7F) as u8
        };
        for y in 0..h {
            for x in 0..w {
                let bx = x as isize - bg_shift_x;
                luma[y * w + x] = 60u8.saturating_add(hash_val(bx / 2, y as isize / 2));
            }
        }
        // Two foreground high-contrast non-periodic blocks with independent parallax shift
        let blocks = [(24isize, 20isize, 28isize, 28isize), (76, 52, 28, 28)];
        for (bx0, by0, bw, bh) in blocks {
            for y in by0..(by0 + bh) {
                for x in bx0..(bx0 + bw) {
                    let tx = x + fg_shift_x;
                    if tx >= 0 && (tx as usize) < w && y >= 0 && (y as usize) < h {
                        let lx = x - bx0;
                        let ly = y - by0;
                        let v = 30u8.saturating_add(hash_val(lx + bx0 * 3, ly + by0 * 5).saturating_mul(2));
                        luma[y as usize * w + tx as usize] = v.min(240);
                    }
                }
            }
        }
        GrayFrame::new(w, h, luma, 0).unwrap()
    }

    #[test]
    fn imu_and_candidate_gate_never_override_visual_checks() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let sharp = synthetic_scene(128, 96, 0, 0);
        let mut flags = PreviewRuntimeFlags { angular_speed_rad_s: Some(0.8), ..Default::default() };
        for _ in 0..5 {
            let a = engine.analyze_frame(sharp.clone(), &flags);
            assert_eq!(a.kind, AdviceKind::Stabilize);
            assert!(!a.auto_trigger_shutter);
        }
        flags.angular_speed_rad_s = None;
        flags.preview_only = true;
        for _ in 0..6 { assert!(!engine.analyze_frame(sharp.clone(), &flags).auto_trigger_shutter); }
        flags.preview_only = false;
        assert!(engine.analyze_frame(sharp.clone(), &flags).auto_trigger_shutter);
        engine.on_capture_committed("ref".into(), sharp);
        flags.angle_delta_deg = Some(7.0);
        let mut turned = synthetic_scene(128, 96, 5, 5);
        turned.t_us = 1_500_000;
        for _ in 0..4 { assert!(!engine.analyze_frame(turned.clone(), &flags).auto_trigger_shutter); }
        let mut par = synthetic_scene(128, 96, 1, 7);
        par.t_us = 2_000_000;
        engine.on_pause_or_background();
        assert!(!engine.analyze_frame(par.clone(), &flags).auto_trigger_shutter);
        assert!(engine.analyze_frame(par, &flags).auto_trigger_shutter);
    }

    #[test]
    fn motion_ignores_exposure_and_requires_sustained_change() {
        let mut engine = CaptureGuidanceEngine::default();
        let make = |offset: u8, inverted: bool| {
            let pixels = (0..120 * 120).map(|i| {
                let stripe = (i % 120 / 12) % 2 == 0;
                (if stripe ^ inverted { 160 } else { 40 }) + offset
            }).collect();
            GrayFrame::new(120, 120, pixels, 0).unwrap()
        };
        let flags = PreviewRuntimeFlags::default();
        engine.analyze_frame(make(0, false), &flags);
        let brighter = engine.analyze_frame(make(30, false), &flags);
        assert_eq!(brighter.metrics.frame_diff_mad, Some(0.0));
        assert_ne!(brighter.kind, AdviceKind::Stabilize);
        assert_ne!(engine.analyze_frame(make(0, true), &flags).kind, AdviceKind::Stabilize);
        assert_eq!(engine.analyze_frame(make(0, false), &flags).kind, AdviceKind::Stabilize);
        assert_ne!(engine.analyze_frame(make(0, false), &flags).kind, AdviceKind::Stabilize);
    }

    #[test]
    fn manual_mode_leaves_first_frame_to_user_and_blur_blocks_auto_trigger() {
        let mut engine = CaptureGuidanceEngine::default();
        let sharp = synthetic_scene(128, 96, 0, 0);
        for _ in 0..=engine.thresholds.required_stable_frames {
            let advice = engine.analyze_frame(sharp.clone(), &PreviewRuntimeFlags::default());
            assert_eq!(advice.kind, AdviceKind::NeedFirstFrame);
            assert!(!advice.auto_trigger_shutter);
        }

        engine.on_capture_committed("000001".into(), sharp);
        engine.set_auto_enabled(true);
        // Flat blank wall frame -> low texture / blur warning
        let blank = GrayFrame::new(128, 96, vec![128; 128 * 96], 1_000_000).unwrap();
        let b = engine.analyze_frame(blank, &PreviewRuntimeFlags::default());
        assert_eq!(b.kind, AdviceKind::Stabilize);
        assert!(!b.auto_trigger_shutter);
        assert!(!b.uncertainty_notes.is_empty());
    }

    #[test]
    fn guided_scan_waits_for_tracking_and_captures_a_stable_first_view() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let sharp = synthetic_scene(128, 96, 0, 0);
        let tracking_lost = PreviewRuntimeFlags {
            spatial_tracking: Some(false),
            ..PreviewRuntimeFlags::default()
        };
        for _ in 0..5 {
            let advice = engine.analyze_frame(sharp.clone(), &tracking_lost);
            assert_eq!(advice.kind, AdviceKind::Blocked);
            assert!(!advice.auto_trigger_shutter);
        }
        let tracking = PreviewRuntimeFlags {
            spatial_tracking: Some(true),
            ..PreviewRuntimeFlags::default()
        };
        for _ in 1..engine.thresholds.required_stable_frames {
            assert!(!engine.analyze_frame(sharp.clone(), &tracking).auto_trigger_shutter);
        }
        assert!(engine.analyze_frame(sharp.clone(), &tracking).auto_trigger_shutter);
        engine.on_shutter_started();
        assert!(!engine.analyze_frame(sharp.clone(), &tracking).auto_trigger_shutter);
        engine.on_shutter_finished(Some(0));
        engine.set_pending_commits(1, false);
        for i in 1..=6 {
            let mut waiting = sharp.clone();
            waiting.t_us = i * 250_000;
            assert!(!engine.analyze_frame(waiting, &tracking).auto_trigger_shutter);
        }
        engine.on_capture_committed("000001".into(), sharp.clone());
        engine.set_pending_commits(0, false);
        assert!(!engine.analyze_frame(sharp, &tracking).auto_trigger_shutter);
    }

    #[test]
    fn stationary_and_uniform_shift_do_not_trigger_auto_capture() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let ref_f = synthetic_scene(128, 96, 0, 0);
        engine.on_capture_committed("000001".into(), ref_f.clone());

        // Stationary
        let mut same = ref_f.clone();
        same.t_us = 2_000_000;
        let a = engine.analyze_frame(same, &PreviewRuntimeFlags::default());
        assert_eq!(a.kind, AdviceKind::MoveForParallax);
        assert_eq!(a.metrics.motion_kind, MotionKind::Stationary);
        assert!(!a.auto_trigger_shutter);

        // Uniform global shift (simulates pure rotation without parallax); feed twice so camera is held steady.
        let mut uniform = synthetic_scene(128, 96, 5, 5);
        uniform.t_us = 3_000_000;
        let _ = engine.analyze_frame(uniform.clone(), &PreviewRuntimeFlags::default());
        uniform.t_us = 3_250_000;
        let b = engine.analyze_frame(uniform, &PreviewRuntimeFlags::default());
        assert_eq!(b.kind, AdviceKind::MoveForParallax);
        assert_eq!(b.metrics.motion_kind, MotionKind::PureRotationOrUniform);
        assert!(!b.auto_trigger_shutter);
    }

    #[test]
    fn parallax_triggers_once_and_failed_save_does_not_advance_or_loop() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let ref_f = synthetic_scene(128, 96, 0, 0);
        engine.on_capture_committed("000001".into(), ref_f);

        // Feed genuine 3D parallax (background shifts 1 px, foreground shifts 7 px) and hold steady.
        // Auto-capture must wait for `required_stable_frames` (3) consecutive ready frames.
        let mut par = synthetic_scene(128, 96, 1, 7);
        par.t_us = 1_500_000;
        let a1 = engine.analyze_frame(par.clone(), &PreviewRuntimeFlags::default());
        par.t_us = 1_750_000;
        let a2 = engine.analyze_frame(par.clone(), &PreviewRuntimeFlags::default());
        par.t_us = 2_000_000;
        let a3 = engine.analyze_frame(par.clone(), &PreviewRuntimeFlags::default());
        assert_eq!(a1.kind, AdviceKind::ReadyForCapture, "got {a1:?}");
        assert!(!a1.auto_trigger_shutter);
        assert!(!a2.auto_trigger_shutter);
        assert!(a3.auto_trigger_shutter);

        // While saving, must report Blocked and never trigger again
        let b = engine.analyze_frame(par.clone(), &PreviewRuntimeFlags { saving: true, ..Default::default() });
        assert_eq!(b.kind, AdviceKind::Blocked);
        assert!(!b.auto_trigger_shutter);

        // Three failed saves degrade back to manual without updating primary ref
        engine.on_capture_failed("IO error");
        engine.on_capture_failed("IO error");
        engine.on_capture_failed("IO error");
        assert!(!engine.is_auto_enabled());
        assert!(engine.auto_degraded);
        assert_eq!(
            engine.primary_ref.as_ref().unwrap().frame_id,
            "000001"
        );
    }

    #[test]
    fn shutter_preserves_only_the_selected_preview_until_verification() {
        let mut engine = CaptureGuidanceEngine::default();
        let mut selected = synthetic_scene(128, 96, 0, 0);
        selected.t_us = 1_000_000;
        let mut later = synthetic_scene(128, 96, 2, 8);
        later.t_us = 1_200_000;
        engine.analyze_frame(selected.clone(), &PreviewRuntimeFlags::default());
        engine.on_shutter_started();
        engine.on_shutter_finished(Some(selected.t_us));
        engine.analyze_frame(later.clone(), &PreviewRuntimeFlags::default());
        let saved = engine.take_shutter_sample(selected.t_us).unwrap();
        assert_eq!(saved.luma, selected.luma);
        assert!(engine.take_shutter_sample(selected.t_us).is_none());
        engine.on_shutter_started();
        assert!(engine.take_shutter_sample(selected.t_us).is_none());
        assert!(engine.take_shutter_sample(later.t_us).is_none());
    }

    #[test]
    fn guidance_continues_while_background_commits_pending() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let ref_img = synthetic_scene(128, 96, 0, 0);
        engine.on_capture_committed("000001".to_string(), ref_img);

        let par = synthetic_scene(128, 96, 8, 5);
        // Hardware shutter finishes while background verification is still queued.
        engine.on_shutter_started();
        engine.on_shutter_finished(Some(1_000_000));
        engine.set_pending_commits(1, false);

        // Live guidance MUST keep running (not Blocked) against the last committed ref.
        let advice = engine.analyze_frame(
            GrayFrame::new(par.width, par.height, par.luma.clone(), 1_200_000).unwrap(),
            &PreviewRuntimeFlags::default(),
        );
        assert_ne!(advice.kind, AdviceKind::Blocked);
        assert!(!advice.auto_trigger_shutter, "cooldown from shutter must still apply");

        // When queue is saturated, guidance still runs but auto-shutter stays suppressed.
        engine.set_pending_commits(6, true);
        let mut last = advice;
        for i in 0..4 {
            last = engine.analyze_frame(
                GrayFrame::new(par.width, par.height, par.luma.clone(), 2_500_000 + i * 100_000).unwrap(),
                &PreviewRuntimeFlags::default(),
            );
        }
        assert_ne!(last.kind, AdviceKind::Blocked);
        assert!(!last.auto_trigger_shutter, "saturated queue must suppress auto-shutter");
    }

    #[test]
    fn high_latency_degrades_auto_capture_and_reduces_fps() {
        let mut engine = CaptureGuidanceEngine::default();
        engine.set_auto_enabled(true);
        let sharp = synthetic_scene(128, 96, 0, 0);
        let flags = PreviewRuntimeFlags {
            analysis_elapsed_ms: Some(250.0),
            ..Default::default()
        };
        for _ in 0..6 {
            engine.analyze_frame(sharp.clone(), &flags);
        }
        assert!(engine.auto_degraded);
        assert!(engine.recommended_fps < 2.0);
    }
}
