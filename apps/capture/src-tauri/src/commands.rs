//! Unified command facade for `apps/capture/src-tauri` (CAP-P2-01..04).
//!
//! Keeps all SQLite storage, quality analysis, recovery, cache cleanup and v1
//! export operations behind one typed API so both the Tauri mobile host and
//! desktop unit/contract tests execute the exact same logic.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use capture_format::Limits;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri_plugin_capture::{fallback_capabilities, DeviceCapabilities};

use crate::exporter::{self, ExportEstimate, ExportOutcome};
use crate::quality::{self, SessionQualitySummary};
use crate::store::{
    CaptureFrame, CaptureProject, CaptureSession, CaptureStore, DeleteProjectImpact, RecoveryReport,
};

#[derive(Clone)]
pub struct CaptureBackend {
    store: CaptureStore,
    limits: Limits,
    cancel_export: Arc<AtomicBool>,
    last_recovery: Arc<Mutex<Option<RecoveryReport>>>,
}

impl CaptureBackend {
    pub fn open(data_root: impl Into<PathBuf>) -> Result<Self, String> {
        let store = CaptureStore::open(data_root)?;
        Ok(Self {
            store,
            limits: Limits::DEFAULT,
            cancel_export: Arc::new(AtomicBool::new(false)),
            last_recovery: Arc::new(Mutex::new(None)),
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
        let session = self.list_sessions(project_id)?.into_iter()
            .find(|s| s.session_id == session_id)
            .ok_or_else(|| "项目中没有此会话".to_string())?;
        if session.closed_at.is_some() || session.exported_at.is_some() || session.kind == "reselection" {
            return Err("会话已关闭，请新建补拍会话".into());
        }
        self.store.save_frame(&session.project_id, &session.session_id, jpeg, t_us)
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
                }
                let req: Req = serde_json::from_value(payload).map_err(|e| e.to_string())?;
                to_val(serde_json::to_value(self.export_sessions_v1(
                    &req.project_id,
                    &req.session_ids,
                    &PathBuf::from(req.output_path),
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
}
