//! Unified command facade for `apps/capture/src-tauri` (CAP-P2-01..04).
//!
//! Keeps all SQLite storage, quality analysis, recovery, cache cleanup and v1
//! export operations behind one typed API so both the Tauri mobile host and
//! desktop unit/contract tests execute the exact same logic.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use capture_format::Limits;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri_plugin_capture::{
    fallback_capabilities, verify_frame_metadata, DeviceCapabilities, FrameCaptureMetadata,
    FrameMetadataVerification,
};

use crate::exporter::{self, ExportEstimate, ExportOutcome};
use crate::guidance::{
    CaptureGuidanceEngine, GrayFrame, GuidanceAdvice, PreviewRuntimeFlags,
};
use crate::quality::{self, SessionQualitySummary};
use crate::routes::{
    self, CaptureRoutePlan, LeaveAreaChecklist, NextViewpointSuggestion, RouteItemStatus,
    SceneKind,
};
use crate::store::{
    CaptureFrame, CaptureProject, CaptureSession, CaptureStore, DeleteProjectImpact,
    RecoveryReport, StagedFrame,
};

#[derive(Clone)]
pub struct CaptureBackend {
    store: CaptureStore,
    limits: Limits,
    cancel_export: Arc<AtomicBool>,
    last_recovery: Arc<Mutex<Option<RecoveryReport>>>,
    guidance: Arc<Mutex<CaptureGuidanceEngine>>,
    last_frame_meta: Arc<Mutex<Option<FrameCaptureMetadata>>>,
}

impl CaptureBackend {
    pub fn open(data_root: impl Into<PathBuf>) -> Result<Self, String> {
        let store = CaptureStore::open(data_root)?;
        Ok(Self {
            store,
            limits: Limits::DEFAULT,
            cancel_export: Arc::new(AtomicBool::new(false)),
            last_recovery: Arc::new(Mutex::new(None)),
            guidance: Arc::new(Mutex::new(CaptureGuidanceEngine::default())),
            last_frame_meta: Arc::new(Mutex::new(None)),
        })
    }

    pub fn cancel_export_flag(&self) -> Arc<AtomicBool> {
        self.cancel_export.clone()
    }

    pub fn reset_cancel_export(&self) {
        self.cancel_export.store(false, Ordering::SeqCst);
    }

    pub fn last_recovery_report(&self) -> Option<RecoveryReport> {
        self.last_recovery.lock().ok().and_then(|g| g.clone())
    }

    pub fn store(&self) -> &CaptureStore {
        &self.store
    }

    pub fn get_capabilities(&self) -> DeviceCapabilities {
        let platform = if cfg!(target_os = "android") {
            "android"
        } else if cfg!(target_os = "ios") {
            "ios"
        } else {
            std::env::consts::OS
        };
        fallback_capabilities(platform, true)
    }

    pub fn recover_store(&self) -> Result<RecoveryReport, String> {
        let report = self.store.recover()?;
        if let Ok(mut g) = self.last_recovery.lock() {
            *g = Some(report.clone());
        }
        Ok(report)
    }

    pub fn create_project(&self, name: &str) -> Result<CaptureProject, String> {
        self.store.create_project(name)
    }

    pub fn rename_project(&self, project_id: &str, name: &str) -> Result<(), String> {
        self.store.rename_project(project_id, name)
    }

    pub fn list_projects(&self) -> Result<Vec<CaptureProject>, String> {
        self.store.list_projects()
    }

    pub fn project_delete_impact(&self, project_id: &str) -> Result<DeleteProjectImpact, String> {
        self.store.project_delete_impact(project_id)
    }

    pub fn delete_project(&self, project_id: &str) -> Result<(), String> {
        self.store.delete_project(project_id)
    }

    pub fn create_session(
        &self,
        project_id: &str,
        parent_session_id: Option<&str>,
        kind: &str,
    ) -> Result<CaptureSession, String> {
        self.store.create_session(project_id, parent_session_id, kind)
    }

    pub fn list_sessions(&self, project_id: &str) -> Result<Vec<CaptureSession>, String> {
        self.store.list_sessions(project_id)
    }

    pub fn list_frames(&self, session_id: &str) -> Result<Vec<CaptureFrame>, String> {
        self.store.list_frames(session_id)
    }

    pub fn save_photo(
        &self,
        project_id: &str,
        session_id: &str,
        jpeg: &[u8],
        t_us: u64,
    ) -> Result<CaptureFrame, String> {
        self.ensure_session_writable(project_id, session_id)?;
        let committed = self
            .store
            .save_frame_with_thumb(project_id, session_id, jpeg, t_us)?;
        self.guidance_commit_thumbnail(session_id, &committed.frame.frame_id, &committed.thumb, t_us);
        Ok(committed.frame)
    }

    pub fn ensure_session_writable(&self, project_id: &str, session_id: &str) -> Result<(), String> {
        let session = self
            .list_sessions(project_id)?
            .into_iter()
            .find(|s| s.session_id == session_id)
            .ok_or_else(|| "项目中没有此会话".to_string())?;
        if session.closed_at.is_some()
            || session.exported_at.is_some()
            || session.kind == "reselection"
        {
            return Err("会话已关闭，请新建补拍会话".into());
        }
        Ok(())
    }

    pub fn stage_photo_file(
        &self,
        project_id: &str,
        session_id: &str,
        source_path: &Path,
        t_us: u64,
    ) -> Result<StagedFrame, String> {
        self.ensure_session_writable(project_id, session_id)?;
        self.store
            .stage_frame_from_file(project_id, session_id, source_path, t_us)
    }

    pub fn commit_staged_photo(
        &self,
        staged: &StagedFrame,
    ) -> Result<(CaptureFrame, Option<f64>), String> {
        let committed = self.store.commit_staged_frame(staged)?;
        self.guidance_commit_thumbnail(
            &committed.frame.session_id,
            &committed.frame.frame_id,
            &committed.thumb,
            committed.frame.t_us,
        );
        Ok((committed.frame, committed.exif_focal_px))
    }

    pub fn set_frame_selected(
        &self,
        session_id: &str,
        frame_id: &str,
        selected: bool,
    ) -> Result<(), String> {
        self.store.set_frame_selected(session_id, frame_id, selected)
    }

    pub fn branch_reselection_session(
        &self,
        project_id: &str,
        source_session_id: &str,
        selected_frame_ids: &[String],
    ) -> Result<CaptureSession, String> {
        self.store
            .branch_reselection_session(project_id, source_session_id, selected_frame_ids)
    }

    pub fn analyze_session_quality(
        &self,
        session_id: &str,
    ) -> Result<SessionQualitySummary, String> {
        quality::analyze_session_quality(&self.store, session_id)
    }

    pub fn estimate_export(
        &self,
        project_id: &str,
        session_ids: &[String],
    ) -> Result<ExportEstimate, String> {
        exporter::estimate_export(&self.store, project_id, session_ids, &self.limits)
    }

    pub fn export_sessions_v1(
        &self,
        project_id: &str,
        session_ids: &[String],
        output_path: &PathBuf,
    ) -> Result<ExportOutcome, String> {
        self.cancel_export.store(false, Ordering::SeqCst);
        let flag = self.cancel_export.clone();
        exporter::export_sessions_v1(
            &self.store,
            project_id,
            session_ids,
            output_path,
            &self.limits,
            &move || flag.load(Ordering::SeqCst),
        )
    }

    pub fn cancel_export(&self) {
        self.cancel_export.store(true, Ordering::SeqCst);
    }

    pub fn clear_thumbnail_cache(&self) -> Result<u64, String> {
        self.store.clear_thumbnail_cache()
    }

    // --- CAP-P3-07: Camera metadata verification ---
    pub fn verify_saved_frame_metadata(
        &self,
        meta: Option<&FrameCaptureMetadata>,
        actual_w: u32,
        actual_h: u32,
        exif_focal_px: Option<f64>,
    ) -> FrameMetadataVerification {
        let prev = self.last_frame_meta.lock().ok().and_then(|g| g.clone());
        let report = verify_frame_metadata(meta, actual_w, actual_h, exif_focal_px, prev.as_ref());
        if let (Some(m), Ok(mut g)) = (meta, self.last_frame_meta.lock()) {
            *g = Some(m.clone());
        }
        report
    }

    // --- CAP-P3-08 & 09: Real-time guidance & auto-capture ---
    fn reset_guidance(&self, session_id: String) {
        if let Ok(mut g) = self.guidance.lock() {
            g.reset();
            g.session_id = Some(session_id);
            g.set_auto_enabled(false);
        }
    }

    pub fn set_auto_capture(&self, enabled: bool) -> bool {
        if let Ok(mut g) = self.guidance.lock() {
            g.set_auto_enabled(enabled);
            g.is_auto_enabled()
        } else {
            false
        }
    }

    pub fn guidance_pause(&self) {
        if let Ok(mut g) = self.guidance.lock() {
            g.on_pause_or_background();
        }
    }

    pub fn guidance_shutter_started(&self) {
        if let Ok(mut g) = self.guidance.lock() {
            g.on_shutter_started();
        }
    }

    pub fn guidance_shutter_finished(&self, t_us: Option<u64>) {
        if let Ok(mut g) = self.guidance.lock() {
            g.on_shutter_finished(t_us);
        }
    }

    pub fn guidance_set_pending_commits(&self, count: usize, saturated: bool) {
        if let Ok(mut g) = self.guidance.lock() {
            g.set_pending_commits(count, saturated);
        }
    }

    /// Builds the 120x120 grayscale guidance reference frame from an already
    /// EXIF-oriented <=320x320 thumbnail, avoiding a 40MP crop/resize and a
    /// duplicate JPEG decoder pass.
    fn guidance_commit_thumbnail(&self, session_id: &str, frame_id: &str, thumb: &image::DynamicImage, t_us: u64) {
        let gray_full = thumb.to_luma8();
        let (w, h) = (gray_full.width() as usize, gray_full.height() as usize);
        let side = w.min(h);
        if side == 0 {
            return;
        }
        let x0 = (w - side) / 2;
        let y0 = (h - side) / 2;
        let raw = gray_full.as_raw();
        let luma = resize_square_luma_bilinear(raw, w, x0, y0, side, 120);
        if let Ok(gf) = GrayFrame::new(120, 120, luma, t_us) {
            let quality = self.guidance.lock().ok().and_then(|mut g| {
                if g.session_id.as_deref() != Some(session_id) { return None; }
                let reference = g.take_shutter_sample(t_us).unwrap_or(gf);
                let quality = g.keyframe_quality(&reference);
                // Preserve the exact sampled pixels when available. Thumbnail filtering can
                // otherwise make matching the same image fail on fine texture.
                g.on_capture_committed(frame_id.to_string(), reference);
                Some(quality)
            });
            if let Some(quality) = quality {
                if let (Ok(conn), Ok(json)) = (self.store.conn(), serde_json::to_string(&quality)) {
                    let _ = conn.execute(
                        "UPDATE frame_geometry SET geometry_json=json_set(geometry_json, '$.metadata.quality', json(?3))
                         WHERE session_id=?1 AND frame_id=?2",
                        rusqlite::params![session_id, frame_id, json],
                    );
                }
            }
        }
    }

    pub fn guidance_capture_failed(&self, reason: &str) {
        if let Ok(mut g) = self.guidance.lock() {
            g.on_capture_failed(reason);
        }
    }

    pub fn guidance_verification_failed(&self, session_id: &str, reason: &str) {
        if let Ok(mut g) = self.guidance.lock() {
            if g.session_id.as_deref() == Some(session_id) {
                g.on_verification_failed(reason);
            }
        }
    }

    pub fn analyze_preview_frame(
        &self,
        width: usize,
        height: usize,
        luma: Vec<u8>,
        t_us: u64,
        flags: &PreviewRuntimeFlags,
    ) -> Result<GuidanceAdvice, String> {
        let frame = GrayFrame::new(width, height, luma, t_us)?;
        let mut g = self.guidance.lock().map_err(|_| "引导引擎状态异常")?;
        Ok(g.analyze_frame(frame, flags))
    }

    // --- CAP-P3-10: Capture routes & checklist ---
    pub fn get_or_init_route_plan(
        &self,
        project_id: &str,
        scene_kind: Option<SceneKind>,
        expected_view_note: Option<String>,
    ) -> Result<CaptureRoutePlan, String> {
        if let Some(kind) = scene_kind {
            let plan = routes::build_default_plan(project_id, kind, expected_view_note);
            routes::save_plan(&self.store, &plan)?;
            return Ok(plan);
        }
        match routes::load_plan(&self.store, project_id)? {
            Some(existing) => Ok(existing),
            None => {
                let plan = routes::build_default_plan(project_id, SceneKind::Object, expected_view_note);
                routes::save_plan(&self.store, &plan)?;
                Ok(plan)
            }
        }
    }

    pub fn update_route_step(
        &self,
        project_id: &str,
        step_id: &str,
        status: RouteItemStatus,
        reference_frame_id: Option<String>,
        skip_reason: Option<String>,
        notes: Option<String>,
    ) -> Result<CaptureRoutePlan, String> {
        let mut plan = self.get_or_init_route_plan(project_id, None, None)?;
        routes::update_step(&mut plan, step_id, status, reference_frame_id, skip_reason, notes)?;
        routes::save_plan(&self.store, &plan)?;
        Ok(plan)
    }

    pub fn set_route_paused(&self, project_id: &str, paused: bool) -> Result<CaptureRoutePlan, String> {
        let mut plan = self.get_or_init_route_plan(project_id, None, None)?;
        plan.paused = paused;
        routes::save_plan(&self.store, &plan)?;
        Ok(plan)
    }

    pub fn get_next_viewpoint(&self, project_id: &str) -> Result<NextViewpointSuggestion, String> {
        let plan = self.get_or_init_route_plan(project_id, None, None)?;
        Ok(routes::select_next_viewpoint(&plan))
    }

    pub fn get_leave_area_checklist(&self, project_id: &str) -> Result<LeaveAreaChecklist, String> {
        let plan = self.get_or_init_route_plan(project_id, None, None)?;
        routes::build_leave_area_checklist(&self.store, &plan)
    }

    /// JSON command dispatcher matching the IPC contract invoked by
    /// `apps/capture/src/platform/captureBridge.ts`.
    pub fn dispatch(&self, command: &str, payload: Value) -> Result<Value, String> {
        let to_val = |v: Result<Value, serde_json::Error>| {
            v.map_err(|e| format!("序列化返回失败: {e}"))
        };
        match command {
            "capture_get_capabilities" => to_val(serde_json::to_value(self.get_capabilities())),
            "capture_recover_store" => to_val(serde_json::to_value(self.recover_store()?)),
            "capture_last_recovery_report" => to_val(serde_json::to_value(self.last_recovery_report())),
            "capture_list_projects" => to_val(serde_json::to_value(self.list_projects()?)),
            "capture_create_project" => {
                #[derive(Deserialize)]
                struct Req {
                    name: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.create_project(&req.name)?))
            }
            "capture_rename_project" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    name: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                self.rename_project(&req.project_id, &req.name)?;
                Ok(Value::Null)
            }
            "capture_project_delete_impact" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(
                    self.project_delete_impact(&req.project_id)?,
                ))
            }
            "capture_delete_project" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                self.delete_project(&req.project_id)?;
                Ok(Value::Null)
            }
            "capture_create_session" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    parent_session_id: Option<String>,
                    kind: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.create_session(
                    &req.project_id,
                    req.parent_session_id.as_deref(),
                    &req.kind,
                )?))
            }
            "capture_list_sessions" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.list_sessions(&req.project_id)?))
            }
            "capture_list_frames" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    session_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.list_frames(&req.session_id)?))
            }
            "capture_set_frame_selected" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    session_id: String,
                    frame_id: String,
                    selected: bool,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                self.set_frame_selected(&req.session_id, &req.frame_id, req.selected)?;
                Ok(Value::Null)
            }
            "capture_branch_reselection_session" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    source_session_id: String,
                    selected_frame_ids: Vec<String>,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.branch_reselection_session(
                    &req.project_id,
                    &req.source_session_id,
                    &req.selected_frame_ids,
                )?))
            }
            "capture_analyze_session_quality" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    session_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(
                    self.analyze_session_quality(&req.session_id)?,
                ))
            }
            "capture_mark_link" => {
                let sid = payload["sessionId"].as_str().ok_or("缺少会话")?;
                let fid = payload["frameId"].as_str().ok_or("缺少帧号")?;
                self.store.mark_link(sid, fid)?;
                Ok(Value::Null)
            }
            "capture_estimate_export" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    session_ids: Vec<String>,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(
                    self.estimate_export(&req.project_id, &req.session_ids)?,
                ))
            }
            "capture_export_sessions_v1" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    session_ids: Vec<String>,
                    output_path: String,
                    #[serde(default)]
                    photos_only: bool,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                self.reset_cancel_export();
                to_val(serde_json::to_value(exporter::export_with_progress_and_delivery(
                    &self.store, &req.project_id, &req.session_ids, Path::new(&req.output_path),
                    req.photos_only, &self.limits, &|| self.cancel_export.load(Ordering::SeqCst),
                    &|_| {}, |_| Ok(()),
                )?))
            }
            "capture_cancel_export" => {
                self.cancel_export();
                Ok(Value::Bool(true))
            }
            "capture_clear_thumbnail_cache" => {
                #[derive(Serialize)]
                #[serde(rename_all = "camelCase")]
                struct Resp {
                    freed_bytes: u64,
                }
                to_val(serde_json::to_value(Resp {
                    freed_bytes: self.clear_thumbnail_cache()?,
                }))
            }
            "capture_reset_guidance" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    session_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                self.reset_guidance(req.session_id);
                Ok(Value::Bool(true))
            }
            "capture_analyze_preview_frame" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    width: usize,
                    height: usize,
                    luma: Vec<u8>,
                    t_us: u64,
                    #[serde(default)]
                    flags: PreviewRuntimeFlags,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.analyze_preview_frame(
                    req.width,
                    req.height,
                    req.luma,
                    req.t_us,
                    &req.flags,
                )?))
            }
            "capture_get_route_plan" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    #[serde(default)]
                    scene_kind: Option<SceneKind>,
                    #[serde(default)]
                    expected_view_note: Option<String>,
                    #[serde(default)]
                    template: bool,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                if req.template {
                    let kind = req.scene_kind.ok_or("请选择路线场景")?;
                    let plan = routes::build_route_template(&req.project_id, kind, req.expected_view_note);
                    routes::save_plan(&self.store, &plan)?;
                    return to_val(serde_json::to_value(plan));
                }
                to_val(serde_json::to_value(self.get_or_init_route_plan(
                    &req.project_id,
                    req.scene_kind,
                    req.expected_view_note,
                )?))
            }
            "capture_add_free_step" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req { project_id: String, label: String }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                let mut plan = self.get_or_init_route_plan(&req.project_id, None, None)?;
                routes::add_free_step(&mut plan, &req.label)?;
                routes::save_plan(&self.store, &plan)?;
                Ok(Value::Null)
            }
            "capture_update_route_step" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    step_id: String,
                    status: RouteItemStatus,
                    #[serde(default)]
                    reference_frame_id: Option<String>,
                    #[serde(default)]
                    skip_reason: Option<String>,
                    #[serde(default)]
                    notes: Option<String>,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.update_route_step(
                    &req.project_id,
                    &req.step_id,
                    req.status,
                    req.reference_frame_id,
                    req.skip_reason,
                    req.notes,
                )?))
            }
            "capture_set_route_paused" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                    paused: bool,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(
                    self.set_route_paused(&req.project_id, req.paused)?,
                ))
            }
            "capture_get_next_viewpoint" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.get_next_viewpoint(&req.project_id)?))
            }
            "capture_get_leave_area_checklist" => {
                #[derive(Deserialize)]
                #[serde(rename_all = "camelCase")]
                struct Req {
                    project_id: String,
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(
                    self.get_leave_area_checklist(&req.project_id)?,
                ))
            }
            other => Err(format!("未知命令: {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn photo_and_document_delivery_obey_session_boundaries() {
        let dir = std::env::temp_dir().join(format!("capture-delivery-{}", uuid::Uuid::new_v4()));
        let backend = CaptureBackend::open(&dir).unwrap();
        let id = backend.create_project("相机测试").unwrap().project_id;
        let other = backend.create_project("独立项目").unwrap().project_id;
        let sid = backend.create_session(&id, None, "capture").unwrap().session_id;
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(256, 256)
            .write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
        let bytes = jpeg.into_inner();
        assert!(backend.save_photo(&other, &sid, &bytes, 1).is_err());
        let saved = backend.save_photo(&id, &sid, &bytes, 2).unwrap();
        assert_eq!(saved.frame_id, "000001");
        assert_eq!(saved.t_us, 2);
        let thumb = backend.store().thumbnail(&sid, &saved.frame_id).unwrap();
        assert!(image::load_from_memory(&thumb).is_ok());
        assert!(backend.clear_thumbnail_cache().unwrap() > 0);
        assert_eq!(backend.store().thumbnail(&sid, &saved.frame_id).unwrap(), thumb);
        let path = dir.join("private.gsCapture");
        let session_ids = std::slice::from_ref(&sid);
        let result = exporter::export_with_delivery(
            backend.store(), &id, session_ids, &path, &Limits::default(), &|| false,
            |staged| {
                assert!(staged.is_file());
                Err("EXPORT_CANCELLED".into())
            },
        );
        assert_eq!(result.unwrap_err(), "EXPORT_CANCELLED");
        assert!(backend.list_sessions(&id).unwrap()[0].exported_at.is_none());
        backend.export_sessions_v1(&id, session_ids, &path).unwrap();
        assert!(backend.save_photo(&id, &sid, &bytes, 3).is_err());
        assert!(backend.delete_project("..").is_err());
        assert!(backend.store().db_path().exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn command_dispatcher_roundtrips_project_session_and_cache() {
        let dir = std::env::temp_dir().join(format!(
            "3dgs_capture_cmd_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let backend = CaptureBackend::open(&dir).unwrap();

        let created = backend
            .dispatch("capture_create_project", json!({ "name": "离线测试项目" }))
            .unwrap();
        let pid = created["projectId"].as_str().unwrap().to_string();

        let list = backend.dispatch("capture_list_projects", json!({})).unwrap();
        assert_eq!(list.as_array().unwrap().len(), 1);

        let session = backend
            .dispatch(
                "capture_create_session",
                json!({ "projectId": pid, "parentSessionId": null, "kind": "capture" }),
            )
            .unwrap();
        let sid = session["sessionId"].as_str().unwrap().to_string();

        let sessions = backend
            .dispatch("capture_list_sessions", json!({ "projectId": pid }))
            .unwrap();
        assert_eq!(sessions.as_array().unwrap().len(), 1);

        let impact = backend
            .dispatch("capture_project_delete_impact", json!({ "projectId": pid }))
            .unwrap();
        assert_eq!(impact["sessionCount"], 1);

        let q = backend
            .dispatch("capture_analyze_session_quality", json!({ "sessionId": sid }))
            .unwrap();
        assert_eq!(q["analyzedCount"], 0);

        let freed = backend
            .dispatch("capture_clear_thumbnail_cache", json!({}))
            .unwrap();
        assert_eq!(freed["freedBytes"], 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn staged_photo_writes_thumb_cache_and_commits_guidance_ref() {
        let dir = std::env::temp_dir().join(format!("capture-stage-{}", uuid::Uuid::new_v4()));
        let backend = CaptureBackend::open(&dir).unwrap();
        let pid = backend.create_project("队列测试").unwrap().project_id;
        let sid = backend.create_session(&pid, None, "capture").unwrap().session_id;
        backend.reset_guidance(sid.clone());
        let src = dir.join("camera_temp.jpg");
        std::fs::create_dir_all(&dir).unwrap();
        let mut img = image::RgbImage::new(640, 480);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([((x * 3) % 255) as u8, ((y * 5) % 255) as u8, ((x + y) % 255) as u8]);
        }
        image::DynamicImage::ImageRgb8(img)
            .save_with_format(&src, image::ImageFormat::Jpeg)
            .unwrap();

        let staged = backend.stage_photo_file(&pid, &sid, &src, 1_000_000).unwrap();
        assert!(!src.exists(), "staging should move source temp file");
        assert_eq!(staged.frame.state, crate::store::FrameState::Pending);
        assert!(backend.store().cached_thumbnail(&sid, &staged.frame.frame_id).is_err());

        let (committed, _exif) = backend.commit_staged_photo(&staged).unwrap();
        assert_eq!(committed.state, crate::store::FrameState::Committed);
        assert_eq!(committed.width, 640);
        assert_eq!(committed.height, 480);
        let cached = backend.store().cached_thumbnail(&sid, &committed.frame_id).unwrap();
        assert!(cached.is_some(), "single-pass commit should populate thumbnail cache");

        std::fs::copy(backend.store().abs_path(&committed.rel_path), &src).unwrap();
        let old_frame = backend.stage_photo_file(&pid, &sid, &src, 1_500_000).unwrap();
        let next = backend.create_session(&pid, Some(&sid), "reshoot").unwrap();
        backend.reset_guidance(next.session_id);
        backend.commit_staged_photo(&old_frame).unwrap();
        let advice = backend.analyze_preview_frame(
            120, 120, vec![128; 120 * 120], 2_000_000, &PreviewRuntimeFlags::default(),
        ).unwrap();
        assert_eq!(advice.reference_frame_id, None, "old session cannot replace the current reference");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Fast single-channel bilinear resize from a square crop inside an 8-bit luma buffer.
fn resize_square_luma_bilinear(
    src: &[u8],
    src_stride: usize,
    x0: usize,
    y0: usize,
    crop_side: usize,
    dst_side: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_side * dst_side];
    if crop_side == 0 || dst_side == 0 {
        return out;
    }
    let scale = crop_side as f32 / dst_side as f32;
    let max_idx = (crop_side - 1) as f32;
    for dy in 0..dst_side {
        let sy = ((dy as f32 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
        let y_lo = sy.floor() as usize;
        let y_hi = (y_lo + 1).min(crop_side - 1);
        let fy = sy - y_lo as f32;
        let row_lo = (y0 + y_lo) * src_stride + x0;
        let row_hi = (y0 + y_hi) * src_stride + x0;
        let dst_row = dy * dst_side;
        for dx in 0..dst_side {
            let sx = ((dx as f32 + 0.5) * scale - 0.5).clamp(0.0, max_idx);
            let x_lo = sx.floor() as usize;
            let x_hi = (x_lo + 1).min(crop_side - 1);
            let fx = sx - x_lo as f32;
            let v00 = src[row_lo + x_lo] as f32;
            let v10 = src[row_lo + x_hi] as f32;
            let v01 = src[row_hi + x_lo] as f32;
            let v11 = src[row_hi + x_hi] as f32;
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[dst_row + dx] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}
