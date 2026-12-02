use crate::colmap_parser::ColmapProgressPayload;
use crate::env_detector::{
    detect_toolchain, ensure_app_paths, load_tools_config, probe_ai_environment,
    resolve_ai_cache_dir, resolve_ai_python_path, resolve_python_script, sha256_file,
    validate_ascii_path,
};
use crate::job_object::JobObject;
use crate::masks::register_generated_mask_dir;
use crate::project_store::{open_project_db, register_extracted_frames};
use crate::reconstruction::{
    colmap::execute_colmap_run, vggt::execute_vggt_run, GeometryProgressPayload,
    GeometryRunRequest,
};
use crate::training::dataset::{
    prepare_training_workspace, read_train_config_map, validate_and_commit_model,
    write_train_config_files, ModelCommitParams,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::Instant;
#[cfg(test)]
use std::time::SystemTime;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncRead, BufReader};
use tokio::process::Command;
use tokio::sync::{oneshot, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessLogPayload {
    pub stage: String,
    pub stream: String,
    pub line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainProgressPayload {
    pub step: u64,
    pub total_steps: u64,
    pub percent: f64,
    pub loss: Option<f64>,
    pub psnr: Option<f64>,
    pub iter_ms: Option<f64>,
    pub speed: Option<String>,
    pub eta: Option<String>,
    pub raw_line: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessStatusPayload {
    pub stage: String,
    pub status: String,
    pub exit_code: Option<i32>,
    pub message: String,
    pub output_artifact: Option<String>,
    pub project_dir: Option<String>,
    pub run_id: Option<String>,
    pub engine: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolsProgressPayload {
    pub tool: String,
    pub phase: String,
    pub percent: f64,
    pub downloaded_mb: f64,
    pub total_mb: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtractFramesRequest {
    pub project_dir: String,
    pub batch_id: String,
    pub video_path: String,
    pub num_frames_target: Option<u32>,
    pub interval_secs: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColmapRequest {
    pub project_dir: String,
    pub camera_type: Option<String>,
    pub matcher_type: Option<String>, // "sequential" | "exhaustive"
    pub use_gpu_colmap: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebTrainPrepareRequest {
    pub project_dir: String,
    pub geometry_run_id: Option<String>,
    pub mask_set_id: Option<String>,
    pub use_masks: Option<bool>,
    pub requested_params: Option<serde_json::Value>,
    pub webgpu_adapter: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebTrainConfigUpdateRequest {
    pub run_dir: String,
    pub model_dir: String,
    pub requested_params: Option<serde_json::Value>,
    pub initial_brush_config: Option<serde_json::Value>,
    pub resolved_brush_config: serde_json::Value,
    pub webgpu_adapter: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WebTrainSession {
    pub version_id: String,
    pub version_name: String,
    pub run_dir: String,
    pub model_dir: String,
    pub input_dataset_dir: String,
    pub ply_path: String,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub dataset_summary_json: Option<String>,
    pub tool_versions_json: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebTrainCompleteRequest {
    pub project_dir: String,
    pub version_id: String,
    pub version_name: String,
    pub run_dir: String,
    pub model_dir: Option<String>,
    pub ply_path: String,
    pub total_steps: u64,
    pub final_loss: Option<f64>,
    pub geometry_run_id: String,
    pub mask_set_id: Option<String>,
    pub dataset_summary_json: Option<String>,
    pub tool_versions_json: Option<String>,
    pub train_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebTrainAbortRequest {
    pub project_dir: String,
    pub version_id: String,
    pub model_dir: String,
    pub run_dir: String,
    pub status: String,
    pub message: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sam2PromptFrameSpec {
    pub media_id: Option<i64>,
    pub dataset_stem: Option<String>,
    pub ordered_index: Option<usize>,
    pub object_id: Option<i32>,
    pub points: Vec<serde_json::Value>,
    pub box_coords: Option<[f64; 4]>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sam2PropagateRequest {
    pub project_dir: String,
    pub geometry_run_id: String,
    pub batch_id: String,
    pub name: Option<String>,
    pub exclude_object: bool,
    pub prompt_frames: Vec<Sam2PromptFrameSpec>,
    pub range_start: Option<usize>,
    pub range_end: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolsSetupRequest {
    #[serde(default)]
    pub download_brush: bool,
    pub download_ffmpeg: bool,
    pub download_colmap: bool,
    pub colmap_cuda: bool,
    pub use_mirror: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallAiPackRequest {
    pub mode: String, // "online_url" | "offline_archive" | "offline_dir"
    pub source: String,
    pub expected_sha256: Option<String>,
    pub use_mirror: bool,
}

pub type NativeStopFn = Arc<
    dyn Fn() -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send>> + Send + Sync,
>;

struct ActiveProcess {
    stage: String,
    project_dir: Option<String>,
    run_id: Option<String>,
    engine: Option<String>,
    job: Option<JobObject>,
    cancel_tx: Option<oneshot::Sender<()>>,
}

#[derive(Clone, Default)]
pub struct ProcessManager {
    active: Arc<Mutex<Option<ActiveProcess>>>,
    native_stop_hook: Arc<std::sync::Mutex<Option<NativeStopFn>>>,
}

impl ProcessManager {
    pub fn set_native_stop_hook(&self, hook: NativeStopFn) {
        *self.native_stop_hook.lock().unwrap() = Some(hook);
    }

    pub async fn is_running(&self) -> bool {
        self.active.lock().await.is_some()
    }

    pub async fn reserve_external_slot(
        &self,
        stage: &str,
        project_dir: Option<String>,
        run_id: Option<String>,
        engine: Option<String>,
    ) -> Result<(), String> {
        let mut guard = self.active.lock().await;
        if guard.is_some() {
            return Err("已有正在运行的任务，请先停止当前任务".to_string());
        }
        *guard = Some(ActiveProcess {
            stage: stage.to_string(),
            project_dir,
            run_id,
            engine,
            job: None,
            cancel_tx: None,
        });
        Ok(())
    }

    pub async fn update_slot_run_id(
        &self,
        stage: &str,
        expected_run_id: Option<&str>,
        new_run_id: Option<String>,
    ) {
        let mut guard = self.active.lock().await;
        if let Some(active) = guard.as_mut() {
            if active.stage == stage && active.run_id.as_deref() == expected_run_id {
                active.run_id = new_run_id;
            }
        }
    }

    pub async fn release_slot_if_matching(&self, stage: &str, expected_run_id: Option<&str>) {
        let mut guard = self.active.lock().await;
        if let Some(active) = guard.as_ref() {
            if active.stage == stage
                && (expected_run_id.is_none() || active.run_id.as_deref() == expected_run_id)
            {
                *guard = None;
            }
        }
    }

    pub(crate) async fn set_active_job(&self, job: Option<JobObject>) {
        let mut guard = self.active.lock().await;
        if let Some(active) = guard.as_mut() {
            active.job = job;
        }
    }

    pub async fn stop(&self, app: Option<&AppHandle>) -> Result<bool, String> {
        let is_native_train = {
            let guard = self.active.lock().await;
            guard.as_ref().is_some_and(|p| {
                p.stage == "train" && p.engine.as_deref() == Some("brush-native")
            })
        };
        if is_native_train {
            let hook = self.native_stop_hook.lock().unwrap().clone();
            if let Some(stop_fn) = hook {
                if let Some(app_handle) = app {
                    let _ = app_handle.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "train".to_string(),
                            stream: "system".to_string(),
                            line: "[Studio] 已发送原生 Brush 训练停止信号，正在等待安全边界释放显存..."
                                .to_string(),
                        },
                    );
                }
                return stop_fn().await;
            }
        }

        let mut guard = self.active.lock().await;
        if let Some(mut proc_info) = guard.take() {
            let is_web_train = proc_info.stage == "train"
                && proc_info.engine.as_deref() == Some("brush-webgpu");
            if let Some(tx) = proc_info.cancel_tx.take() {
                let _ = tx.send(());
            }
            if let Some(job) = proc_info.job.take() {
                job.terminate();
            }
            if let Some(app_handle) = app {
                if is_web_train {
                    let _ = app_handle.emit("web-train-cancel", proc_info.run_id.clone());
                }
                let _ = app_handle.emit(
                    "process-log",
                    ProcessLogPayload {
                        stage: proc_info.stage.clone(),
                        stream: "system".to_string(),
                        line: if is_web_train {
                            "[Studio] 已发送 WebGPU 训练停止信号 (brush-js)...".to_string()
                        } else {
                            "[Studio] 已发送进程树终止信号 (Windows Job Object)，显存正在释放..."
                                .to_string()
                        },
                    },
                );
                let _ = app_handle.emit(
                    "process-status",
                    ProcessStatusPayload {
                        stage: proc_info.stage,
                        status: "cancelled".to_string(),
                        exit_code: None,
                        message: "任务已由用户手动停止".to_string(),
                        output_artifact: None,
                        project_dir: proc_info.project_dir,
                        run_id: proc_info.run_id,
                        engine: proc_info.engine,
                    },
                );
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub fn terminate_sync_on_exit(&self) {
        if let Ok(mut guard) = self.active.try_lock() {
            if let Some(ref proc_info) = *guard {
                if proc_info.stage == "train"
                    && proc_info.engine.as_deref() == Some("brush-native")
                {
                    // Native training is stopped gracefully via NativeTrainingCoordinator::cancel_on_app_exit;
                    // never apply JobObject termination to the in-process training handle.
                    return;
                }
            }
            if let Some(mut proc_info) = guard.take() {
                if let Some(tx) = proc_info.cancel_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(job) = proc_info.job.take() {
                    job.terminate();
                }
            }
        }
    }

    pub async fn run_extract_frames(
        &self,
        app: AppHandle,
        req: ExtractFramesRequest,
    ) -> Result<(), String> {
        validate_ascii_path(&req.project_dir)?;
        validate_ascii_path(&req.video_path)?;

        let tc = detect_toolchain();
        let ffmpeg_exe = PathBuf::from(
            tc.ffmpeg_path
                .ok_or_else(|| "未检测到 ffmpeg.exe，请在「工具链设置」中自动下载".to_string())?,
        );

        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: "extract-frames".to_string(),
                project_dir: Some(req.project_dir.clone()),
                run_id: None,
                engine: None,
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "extract-frames".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: format!("正在为批次 {} 抽取视频帧...", req.batch_id),
                output_artifact: None,
                project_dir: Some(req.project_dir.clone()),
                run_id: None,
                engine: None,
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();
        let proj_dir_str = req.project_dir.clone();

        tokio::spawn(async move {
            let result = execute_extract_frames(
                &manager_clone,
                &app_clone,
                &ffmpeg_exe,
                &req,
                &mut cancel_rx,
            )
            .await;

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match result {
                Ok(Some((extracted_dir, count))) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "extract-frames".to_string(),
                            stream: "system".to_string(),
                            line: format!(
                                "[Studio] ✅ 视频抽帧完成：共生成 {count} 张图片，可在「素材管理」中筛选保留/排除。"
                            ),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "extract-frames".to_string(),
                            status: "completed".to_string(),
                            exit_code: Some(0),
                            message: format!("抽帧完成 ({count} 张)"),
                            output_artifact: Some(extracted_dir.to_string_lossy().to_string()),
                            project_dir: Some(proj_dir_str),
                            run_id: None,
                            engine: None,
                        },
                    );
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "extract-frames".to_string(),
                            stream: "system".to_string(),
                            line: format!("[Studio] 抽帧失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "extract-frames".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("抽帧失败: {err}"),
                            output_artifact: None,
                            project_dir: Some(proj_dir_str),
                            run_id: None,
                            engine: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }

    pub async fn run_colmap_sfm(
        &self,
        app: AppHandle,
        req: ColmapRequest,
    ) -> Result<(), String> {
        let geo_req = GeometryRunRequest {
            project_dir: req.project_dir,
            engine: "colmap".to_string(),
            selected_media_ids: None,
            camera_type: req.camera_type,
            matcher_type: req.matcher_type,
            use_gpu_colmap: Some(req.use_gpu_colmap),
            use_ba: None,
            max_frames: None,
            seed: None,
            conf_thres: None,
            max_points: None,
            max_reproj_error: None,
            vis_thresh: None,
            query_frame_num: None,
            max_query_pts: None,
            shared_camera: None,
            save_depth_diag: None,
        };
        self.run_geometry_reconstruction(app, geo_req).await
    }

    pub async fn run_geometry_reconstruction(
        &self,
        app: AppHandle,
        req: GeometryRunRequest,
    ) -> Result<(), String> {
        validate_ascii_path(&req.project_dir)?;
        let engine_norm = if req.engine.eq_ignore_ascii_case("vggt") {
            "vggt"
        } else {
            "colmap"
        };

        let colmap_exe_opt = if engine_norm == "colmap" {
            let tc = detect_toolchain();
            Some(PathBuf::from(tc.colmap_path.ok_or_else(|| {
                "未检测到 colmap.exe，请在「工具链设置」中自动下载".to_string()
            })?))
        } else {
            None
        };

        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: engine_norm.to_string(),
                project_dir: Some(req.project_dir.clone()),
                run_id: None,
                engine: Some(engine_norm.to_string()),
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: engine_norm.to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: if engine_norm == "vggt" {
                    "正在运行 VGGT AI 几何重建...".to_string()
                } else {
                    "正在运行 COLMAP 相机位姿估计与稀疏重建...".to_string()
                },
                output_artifact: None,
                project_dir: Some(req.project_dir.clone()),
                run_id: None,
                engine: Some(engine_norm.to_string()),
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();
        let proj_str = req.project_dir.clone();
        let stage_str = engine_norm.to_string();

        tokio::spawn(async move {
            let project_dir = PathBuf::from(&req.project_dir);
            let result = if engine_norm == "vggt" {
                execute_vggt_run(&manager_clone, &app_clone, &project_dir, &req, &mut cancel_rx)
                    .await
            } else {
                execute_colmap_run(
                    &manager_clone,
                    &app_clone,
                    colmap_exe_opt.as_ref().unwrap(),
                    &project_dir,
                    &req,
                    &mut cancel_rx,
                )
                .await
            };

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match result {
                Ok(Some((run_id, run_dir, report, _snap))) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: stage_str.clone(),
                            stream: "system".to_string(),
                            line: format!(
                                "[Studio] 🎉 几何重建 {run_id} ({engine_norm}) 完成：有效相机 {}/{}，初始点数 {}，已设为当前训练输入！",
                                report.registered_images, report.total_input_images, report.point_count
                            ),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: stage_str,
                            status: "completed".to_string(),
                            exit_code: Some(0),
                            message: format!(
                                "{} 重建完成 ({}/{} 相机, {} 点)",
                                engine_norm.to_uppercase(),
                                report.registered_images,
                                report.total_input_images,
                                report.point_count
                            ),
                            output_artifact: Some(run_dir.to_string_lossy().to_string()),
                            project_dir: Some(proj_str),
                            run_id: Some(run_id),
                            engine: Some(engine_norm.to_string()),
                        },
                    );
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: stage_str.clone(),
                            stream: "system".to_string(),
                            line: format!("[Studio] {engine_norm} 几何重建失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: stage_str,
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: err,
                            output_artifact: None,
                            project_dir: Some(proj_str),
                            run_id: None,
                            engine: Some(engine_norm.to_string()),
                        },
                    );
                }
            }
        });

        Ok(())
    }

    pub async fn prepare_web_train(
        &self,
        app: AppHandle,
        req: WebTrainPrepareRequest,
    ) -> Result<WebTrainSession, String> {
        self.reserve_external_slot(
            "train",
            Some(req.project_dir.clone()),
            None,
            Some("brush-webgpu".to_string()),
        )
        .await?;

        let workspace = match prepare_training_workspace(
            &req.project_dir,
            req.geometry_run_id.as_deref(),
            req.mask_set_id.as_deref(),
            req.use_masks.unwrap_or(false),
        ) {
            Ok(ws) => ws,
            Err(e) => {
                self.release_slot_if_matching("train", None).await;
                return Err(e);
            }
        };

        self.update_slot_run_id("train", None, Some(workspace.version_id.clone()))
            .await;

        let brush_wasm = crate::env_detector::load_brush_wasm_manifest();
        let short_commit = &brush_wasm.upstream_commit[..brush_wasm.upstream_commit.len().min(7)];
        let brush_version_str = format!(
            "{} {} (WebGPU / {})",
            brush_wasm.crate_name, brush_wasm.crate_version, short_commit
        );

        let tool_versions_val = serde_json::json!({
            "brushVersion": brush_version_str,
            "brushWasm": brush_wasm,
            "webGpuAdapter": req.webgpu_adapter,
            "geometryEngine": workspace.geometry_engine,
            "geometryRunId": workspace.geometry_run_id,
            "maskSetId": workspace.mask_set_id,
            "requestedParams": req.requested_params,
        });
        let tool_versions_json = serde_json::to_string(&tool_versions_val).ok();

        let initial_train_cfg = serde_json::json!({
            "schemaVersion": 1,
            "versionId": workspace.version_id,
            "versionName": workspace.version_name,
            "engine": "brush-webgpu",
            "status": "prepared",
            "geometryRunId": workspace.geometry_run_id,
            "geometryEngine": workspace.geometry_engine,
            "maskSetId": workspace.mask_set_id,
            "brushWasm": brush_wasm,
            "webGpuAdapter": req.webgpu_adapter,
            "requestedParams": req.requested_params,
            "datasetSummary": workspace.dataset_summary_val,
        });
        if let Err(e) = write_train_config_files(
            &workspace.run_dir,
            Some(&workspace.model_dir),
            &initial_train_cfg,
        ) {
            let _ = std::fs::remove_dir_all(&workspace.model_dir);
            let _ = std::fs::remove_dir_all(&workspace.run_dir);
            self.release_slot_if_matching("train", Some(&workspace.version_id))
                .await;
            return Err(e);
        }

        let _ = app.emit(
            "process-log",
            ProcessLogPayload {
                stage: "train".to_string(),
                stream: "system".to_string(),
                line: format!(
                    "[Studio] 准备 WebGPU 训练版本 {} ({}, 几何={}, Mask={})",
                    workspace.version_name,
                    workspace.version_id,
                    workspace.geometry_run_id,
                    workspace.mask_set_id.as_deref().unwrap_or("未启用")
                ),
            },
        );

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "train".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: format!("正在训练 {} (brush-js WebGPU)...", workspace.version_name),
                output_artifact: Some(workspace.model_dir.to_string_lossy().to_string()),
                project_dir: Some(req.project_dir),
                run_id: Some(workspace.version_id.clone()),
                engine: Some("brush-webgpu".to_string()),
            },
        );

        Ok(WebTrainSession {
            version_id: workspace.version_id,
            version_name: workspace.version_name,
            run_dir: workspace.run_dir.to_string_lossy().to_string(),
            model_dir: workspace.model_dir.to_string_lossy().to_string(),
            input_dataset_dir: workspace.input_dataset_dir.to_string_lossy().to_string(),
            ply_path: workspace.ply_path.to_string_lossy().to_string(),
            geometry_run_id: workspace.geometry_run_id,
            mask_set_id: workspace.mask_set_id,
            dataset_summary_json: workspace.dataset_summary_json,
            tool_versions_json,
        })
    }

    pub async fn update_web_train_config(
        &self,
        req: WebTrainConfigUpdateRequest,
    ) -> Result<(), String> {
        let brush_wasm = crate::env_detector::load_brush_wasm_manifest();
        let run_dir = PathBuf::from(&req.run_dir);
        let model_dir = PathBuf::from(&req.model_dir);
        let mut base_obj = read_train_config_map(&run_dir)?;
        base_obj.insert("status".to_string(), serde_json::json!("running"));
        base_obj.insert("brushWasm".to_string(), serde_json::json!(brush_wasm));
        if let Some(adapter) = req.webgpu_adapter {
            base_obj.insert("webGpuAdapter".to_string(), adapter);
        }
        if let Some(rp) = req.requested_params {
            base_obj.insert("requestedParams".to_string(), rp);
        }
        if let Some(init_cfg) = req.initial_brush_config {
            base_obj.insert("initialBrushConfig".to_string(), init_cfg);
        }
        base_obj.insert("resolvedBrushConfig".to_string(), req.resolved_brush_config);

        write_train_config_files(
            &run_dir,
            Some(&model_dir),
            &serde_json::Value::Object(base_obj),
        )
    }

    pub async fn complete_web_train(
        &self,
        app: AppHandle,
        req: WebTrainCompleteRequest,
    ) -> Result<(), String> {
        self.release_slot_if_matching("train", Some(&req.version_id))
            .await;

        let ply_path = PathBuf::from(&req.ply_path);
        let project_dir = PathBuf::from(&req.project_dir);
        let run_dir = PathBuf::from(&req.run_dir);
        let model_dir = req
            .model_dir
            .as_deref()
            .map(PathBuf::from)
            .or_else(|| ply_path.parent().map(|p| p.to_path_buf()));

        let meta = std::fs::metadata(&ply_path)
            .map_err(|e| format!("未找到已保存的模型文件 {}: {e}", ply_path.display()))?;
        let ply_sha256 = sha256_file(&ply_path).ok();

        let brush_wasm = crate::env_detector::load_brush_wasm_manifest();
        let mut tool_val: serde_json::Map<String, serde_json::Value> = req
            .tool_versions_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or_default();
        tool_val.entry("brushWasm").or_insert_with(|| serde_json::json!(brush_wasm));
        if let Some(ref tc) = req.train_config {
            tool_val.insert("trainConfig".to_string(), tc.clone());
        }
        if let Some(ref sha) = ply_sha256 {
            tool_val.insert("plySha256".to_string(), serde_json::json!(sha));
        }
        tool_val.insert("plySizeBytes".to_string(), serde_json::json!(meta.len()));
        tool_val.insert("totalSteps".to_string(), serde_json::json!(req.total_steps));

        let final_tool_versions_json =
            serde_json::to_string(&serde_json::Value::Object(tool_val)).ok();

        let mut cfg_obj = read_train_config_map(&run_dir)?;
        if let Some(serde_json::Value::Object(tc_map)) = req.train_config {
            for (k, v) in tc_map {
                cfg_obj.insert(k, v);
            }
        }
        write_train_config_files(
            &run_dir,
            model_dir.as_deref(),
            &serde_json::Value::Object(cfg_obj),
        )?;

        validate_and_commit_model(ModelCommitParams {
            project_dir: &project_dir,
            version_id: &req.version_id,
            version_name: &req.version_name,
            engine: "brush-webgpu",
            run_dir: &run_dir,
            model_dir: model_dir.as_deref(),
            ply_path: &ply_path,
            total_steps: req.total_steps,
            final_loss: req.final_loss,
            geometry_run_id: &req.geometry_run_id,
            mask_set_id: req.mask_set_id.as_deref(),
            dataset_summary_json: req.dataset_summary_json.as_deref(),
            tool_versions_json: final_tool_versions_json.as_deref(),
        })?;

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "train".to_string(),
                status: "completed".to_string(),
                exit_code: Some(0),
                message: format!("训练 {} 完成 (brush-js WebGPU)", req.version_name),
                output_artifact: Some(req.ply_path),
                project_dir: Some(req.project_dir),
                run_id: Some(req.version_id),
                engine: Some("brush-webgpu".to_string()),
            },
        );

        Ok(())
    }

    pub async fn abort_web_train(
        &self,
        app: AppHandle,
        req: WebTrainAbortRequest,
    ) -> Result<(), String> {
        {
            let mut guard = self.active.lock().await;
            if let Some(active) = guard.as_ref() {
                if active.stage == "train" {
                    *guard = None;
                }
            }
        }

        let model_dir = PathBuf::from(&req.model_dir);
        let run_dir = PathBuf::from(&req.run_dir);
        let _ = std::fs::remove_dir_all(&model_dir);
        let _ = std::fs::remove_dir_all(&run_dir);

        let status = if req.status == "cancelled" {
            "cancelled".to_string()
        } else {
            "failed".to_string()
        };

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "train".to_string(),
                status,
                exit_code: None,
                message: req.message,
                output_artifact: None,
                project_dir: Some(req.project_dir),
                run_id: Some(req.version_id),
                engine: Some("brush-webgpu".to_string()),
            },
        );

        Ok(())
    }

    pub async fn run_sam2_propagate(
        &self,
        app: AppHandle,
        req: Sam2PropagateRequest,
    ) -> Result<(), String> {
        validate_ascii_path(&req.project_dir)?;
        let project_dir = PathBuf::from(&req.project_dir);

        let cfg = load_tools_config();
        let (python_exe, _) = resolve_ai_python_path(&cfg)
            .ok_or_else(|| "未配置独立 AI Python 环境，请在「工具链设置」中配置 Python 路径".to_string())?;
        let sam2_script = resolve_python_script("sam2_adapter.py")
            .ok_or_else(|| "未找到 sam2_adapter.py 脚本".to_string())?;
        let cache_dir = resolve_ai_cache_dir(&cfg);
        let _ = std::fs::create_dir_all(&cache_dir);

        let (_ds_dir, geo_images) =
            crate::masks::resolve_geometry_run_dataset_images(&project_dir, &req.geometry_run_id)?;
        let batch_frames: Vec<_> = geo_images
            .into_iter()
            .filter(|im| im.batch_id == req.batch_id || req.batch_id == "__all__")
            .collect();
        if batch_frames.is_empty() {
            return Err(format!("几何版本中未找到批次 {} 的图片", req.batch_id));
        }

        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let mask_set_num = {
            let conn = open_project_db(&project_dir)?;
            conn.query_row("SELECT COUNT(*) FROM mask_sets", [], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                + 1
        };
        let mask_set_id = format!("mask_{:03}_sam2", mask_set_num);
        let mask_set_dir = project_dir.join("masks/sets").join(&mask_set_id);
        let masks_out_dir = mask_set_dir.join("masks");
        std::fs::create_dir_all(&masks_out_dir)
            .map_err(|e| format!("创建 SAM 2 Mask 目录失败: {e}"))?;

        let spec_path = mask_set_dir.join("sam2_spec.json");
        let frames_json: Vec<serde_json::Value> = batch_frames
            .iter()
            .map(|f| {
                serde_json::json!({
                    "mediaId": f.media_id,
                    "batchId": f.batch_id,
                    "datasetStem": f.dataset_stem,
                    "sourcePath": f.source_path,
                    "frameIndex": f.frame_index,
                    "timestampSecs": f.timestamp_secs,
                })
            })
            .collect();
        let prompt_frames_json: Vec<serde_json::Value> = req
            .prompt_frames
            .iter()
            .map(|pf| {
                serde_json::json!({
                    "mediaId": pf.media_id,
                    "datasetStem": pf.dataset_stem,
                    "orderedIndex": pf.ordered_index,
                    "objectId": pf.object_id.unwrap_or(1),
                    "points": pf.points,
                    "box": pf.box_coords,
                })
            })
            .collect();
        let spec_json = serde_json::json!({
            "frames": frames_json,
            "promptFrames": prompt_frames_json,
            "rangeStart": req.range_start,
            "rangeEnd": req.range_end,
        });
        std::fs::write(
            &spec_path,
            serde_json::to_string_pretty(&spec_json).unwrap_or_default(),
        )
        .map_err(|e| format!("写入 SAM 2 请求描述失败: {e}"))?;

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: "sam2".to_string(),
                project_dir: Some(req.project_dir.clone()),
                run_id: Some(mask_set_id.clone()),
                engine: Some("sam2".to_string()),
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "sam2".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: "正在运行 SAM 2 视频对象分割与传播...".to_string(),
                output_artifact: None,
                project_dir: Some(req.project_dir.clone()),
                run_id: Some(mask_set_id.clone()),
                engine: Some("sam2".to_string()),
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();
        let proj_str = req.project_dir.clone();
        let geo_id = req.geometry_run_id.clone();
        let set_name = req
            .name
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("SAM 2 视频分割 ({})", req.batch_id));

        tokio::spawn(async move {
            let mut args = vec![
                sam2_script.to_string_lossy().to_string(),
                "propagate-video".to_string(),
                "--spec-json".to_string(),
                spec_path.to_string_lossy().to_string(),
                "--output-dir".to_string(),
                masks_out_dir.to_string_lossy().to_string(),
                "--project-id".to_string(),
                project_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("project")
                    .to_string(),
                "--run-id".to_string(),
                mask_set_id.clone(),
                "--cache-dir".to_string(),
                cache_dir.to_string_lossy().to_string(),
            ];
            if !req.exclude_object {
                args.push("--keep-object".to_string());
            }
            if let Some(ref ckpt) = cfg.sam2_checkpoint_path {
                if !ckpt.trim().is_empty() {
                    args.push("--checkpoint".to_string());
                    args.push(ckpt.clone());
                }
            }
            if let Some(ref sha) = cfg.sam2_checkpoint_sha256 {
                if !sha.trim().is_empty() {
                    args.push("--checkpoint-sha256".to_string());
                    args.push(sha.clone());
                }
            }

            let res = run_step_command(
                &manager_clone,
                &app_clone,
                "sam2",
                &python_exe,
                &args,
                &mut cancel_rx,
            )
            .await;

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match res {
                Ok(true) => {
                    match register_generated_mask_dir(
                        &project_dir,
                        &geo_id,
                        &set_name,
                        "sam2",
                        &mask_set_id,
                        &mask_set_dir,
                        None,
                    ) {
                        Ok(ms) => {
                            let _ = app_clone.emit(
                                "process-status",
                                ProcessStatusPayload {
                                    stage: "sam2".to_string(),
                                    status: "completed".to_string(),
                                    exit_code: Some(0),
                                    message: format!(
                                        "SAM 2 Mask 生成完成 ({}/{} 张)",
                                        ms.covered_count, ms.total_count
                                    ),
                                    output_artifact: Some(ms.id),
                                    project_dir: Some(proj_str),
                                    run_id: Some(mask_set_id),
                                    engine: Some("sam2".to_string()),
                                },
                            );
                        }
                        Err(e) => {
                            let _ = app_clone.emit(
                                "process-status",
                                ProcessStatusPayload {
                                    stage: "sam2".to_string(),
                                    status: "failed".to_string(),
                                    exit_code: Some(1),
                                    message: format!("登记 SAM 2 Mask 集合失败: {e}"),
                                    output_artifact: None,
                                    project_dir: Some(proj_str),
                                    run_id: Some(mask_set_id),
                                    engine: Some("sam2".to_string()),
                                },
                            );
                        }
                    }
                }
                Ok(false) => {}
                Err(e) => {
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "sam2".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("SAM 2 分割传播失败: {e}"),
                            output_artifact: None,
                            project_dir: Some(proj_str),
                            run_id: Some(mask_set_id),
                            engine: Some("sam2".to_string()),
                        },
                    );
                }
            }
        });

        Ok(())
    }

    pub async fn run_tools_setup(
        &self,
        app: AppHandle,
        req: ToolsSetupRequest,
    ) -> Result<(), String> {
        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let paths = ensure_app_paths();
        let tools_dir = PathBuf::from(&paths.tools_dir);
        let _ = std::fs::create_dir_all(&tools_dir);

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: "env-setup".to_string(),
                project_dir: None,
                run_id: None,
                engine: None,
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "env-setup".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: "正在自动下载并配置 Brush 工具链...".to_string(),
                output_artifact: None,
                project_dir: None,
                run_id: None,
                engine: None,
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();

        tokio::spawn(async move {
            let result = execute_tools_setup_steps(
                &manager_clone,
                &app_clone,
                &tools_dir,
                &req,
                &mut cancel_rx,
            )
            .await;

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match result {
                Ok(true) => {
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "env-setup".to_string(),
                            status: "completed".to_string(),
                            exit_code: Some(0),
                            message: "Brush 工具链下载与配置完成".to_string(),
                            output_artifact: Some(tools_dir.to_string_lossy().to_string()),
                            project_dir: None,
                            run_id: None,
                            engine: None,
                        },
                    );
                }
                Ok(false) => {}
                Err(err) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "env-setup".to_string(),
                            stream: "system".to_string(),
                            line: format!("[ToolsSetup] 失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "env-setup".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("工具链下载失败: {err}"),
                            output_artifact: None,
                            project_dir: None,
                            run_id: None,
                            engine: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }

    pub async fn run_install_ai_pack(
        &self,
        app: AppHandle,
        req: InstallAiPackRequest,
    ) -> Result<(), String> {
        let source_trimmed = req.source.trim().to_string();
        if source_trimmed.is_empty() {
            return Err("请提供 AI 引擎包路径或下载地址".to_string());
        }
        match req.mode.as_str() {
            "online_url" => {
                if !(source_trimmed.starts_with("https://") || source_trimmed.starts_with("http://")) {
                    return Err("在线地址必须以 http:// 或 https:// 开头".to_string());
                }
            }
            "offline_archive" => {
                if !Path::new(&source_trimmed).is_file() {
                    return Err(format!("离线压缩包不存在: {source_trimmed}"));
                }
            }
            "offline_dir" => {
                if !Path::new(&source_trimmed).is_dir() {
                    return Err(format!("离线目录不存在: {source_trimmed}"));
                }
            }
            other => return Err(format!("不支持的 AI 引擎安装模式: {other}")),
        }

        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let paths = ensure_app_paths();
        let tools_dir = PathBuf::from(&paths.tools_dir);
        std::fs::create_dir_all(&tools_dir)
            .map_err(|e| format!("创建工具目录失败 ({}): {e}", tools_dir.display()))?;

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: "env-setup".to_string(),
                project_dir: None,
                run_id: None,
                engine: None,
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let start_msg = match req.mode.as_str() {
            "online_url" => "正在在线下载并配置 AI 引擎包...",
            "offline_archive" => "正在解压并导入本地离线 AI 引擎包...",
            _ => "正在导入本地离线 AI 引擎目录...",
        };

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "env-setup".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: start_msg.to_string(),
                output_artifact: None,
                project_dir: None,
                run_id: None,
                engine: None,
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();
        let normalized_req = InstallAiPackRequest {
            source: source_trimmed,
            ..req
        };

        tokio::spawn(async move {
            let result = execute_install_ai_pack_steps(
                &manager_clone,
                &app_clone,
                &tools_dir,
                &normalized_req,
                &mut cancel_rx,
            )
            .await;

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match result {
                Ok(true) => {
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "env-setup".to_string(),
                            status: "completed".to_string(),
                            exit_code: Some(0),
                            message: "AI 引擎包安装与校验完成".to_string(),
                            output_artifact: Some(tools_dir.to_string_lossy().to_string()),
                            project_dir: None,
                            run_id: None,
                            engine: None,
                        },
                    );
                }
                Ok(false) => {}
                Err(err) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "env-setup".to_string(),
                            stream: "system".to_string(),
                            line: format!("[AI-Pack] 失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "env-setup".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("AI 引擎安装失败: {err}"),
                            output_artifact: None,
                            project_dir: None,
                            run_id: None,
                            engine: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }
}

pub(crate) fn emit_stage_log(app: &AppHandle, stage: &str, msg: impl Into<String>) {
    let _ = app.emit(
        "process-log",
        ProcessLogPayload {
            stage: stage.to_string(),
            stream: "system".to_string(),
            line: msg.into(),
        },
    );
}

#[derive(Clone)]
pub(crate) struct ColmapPhaseCtx {
    pub project_id: String,
    pub run_id: String,
    pub phase: String,
    pub phase_label: String,
    pub total_images: usize,
    pub start_time: Instant,
    pub registered_count: Arc<Mutex<usize>>,
}

pub(crate) async fn run_step_command(
    manager: &ProcessManager,
    app: &AppHandle,
    stage: &str,
    program: &Path,
    args: &[String],
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    run_step_command_with_colmap(manager, app, stage, program, args, cancel_rx, None).await
}

pub(crate) async fn run_step_command_with_colmap(
    manager: &ProcessManager,
    app: &AppHandle,
    stage: &str,
    program: &Path,
    args: &[String],
    cancel_rx: &mut oneshot::Receiver<()>,
    colmap_ctx: Option<ColmapPhaseCtx>,
) -> Result<bool, String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(dir) = program.parent() {
        let mut path_entries = vec![dir.display().to_string()];
        if let Ok(existing_path) = std::env::var("PATH") {
            path_entries.push(existing_path);
        }
        let sep = if cfg!(windows) { ";" } else { ":" };
        cmd.env("PATH", path_entries.join(sep));
    }

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    emit_stage_log(
        app,
        stage,
        format!("[Studio] 执行: {} {}", program.display(), args.join(" ")),
    );

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法启动 {}: {e}", program.display()))?;

    let job = JobObject::new().ok();
    if let (Some(j), Some(pid)) = (&job, child.id()) {
        let _ = j.assign_pid(pid);
    }
    {
        let mut guard = manager.active.lock().await;
        if let Some(active) = guard.as_mut() {
            active.job = job;
        }
    }

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let stdout_task = stdout.map(|out| {
        let app_h = app.clone();
        let st = stage.to_string();
        let ctx = colmap_ctx.clone();
        tokio::spawn(async move {
            stream_reader(out, app_h, st, "stdout", None, None, ctx).await;
        })
    });
    let stderr_task = stderr.map(|err| {
        let app_h = app.clone();
        let st = stage.to_string();
        let ctx = colmap_ctx.clone();
        tokio::spawn(async move {
            stream_reader(err, app_h, st, "stderr", None, None, ctx).await;
        })
    });

    let status = tokio::select! {
        res = child.wait() => res,
        _ = cancel_rx => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return Ok(false);
        }
    };

    if let Some(t) = stdout_task {
        let _ = t.await;
    }
    if let Some(t) = stderr_task {
        let _ = t.await;
    }

    let exit = status.map_err(|e| format!("等待命令退出失败: {e}"))?;
    if !exit.success() {
        return Err(format!("命令退出码异常: {:?}", exit.code()));
    }
    Ok(true)
}

fn probe_video_duration_seconds(ffmpeg_exe: &Path, video_path: &str) -> Option<f64> {
    let mut cmd = std::process::Command::new(ffmpeg_exe);
    cmd.args(["-nostdin", "-i", video_path])
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    let text = String::from_utf8_lossy(&out.stderr);
    let re = Regex::new(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)").ok()?;
    let caps = re.captures(&text)?;
    let h: f64 = caps.get(1)?.as_str().parse().ok()?;
    let m: f64 = caps.get(2)?.as_str().parse().ok()?;
    let s: f64 = caps.get(3)?.as_str().parse().ok()?;
    let total = h * 3600.0 + m * 60.0 + s;
    if total > 0.0 {
        Some(total)
    } else {
        None
    }
}

async fn execute_extract_frames(
    manager: &ProcessManager,
    app: &AppHandle,
    ffmpeg: &Path,
    req: &ExtractFramesRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Option<(PathBuf, usize)>, String> {
    let project_dir = PathBuf::from(&req.project_dir);
    let extracted_dir = project_dir.join("assets/extracted").join(&req.batch_id);
    if extracted_dir.exists() {
        let _ = std::fs::remove_dir_all(&extracted_dir);
    }
    std::fs::create_dir_all(&extracted_dir)
        .map_err(|e| format!("创建抽帧目录失败: {e}"))?;

    let fps = if let Some(interval) = req.interval_secs {
        if interval > 0.05 {
            (1.0 / interval).clamp(0.1, 60.0)
        } else {
            2.0
        }
    } else {
        let target_frames = req.num_frames_target.unwrap_or(150).max(10) as f64;
        let vpath = req.video_path.clone();
        let fpath = ffmpeg.to_path_buf();
        let dur_opt =
            tokio::task::spawn_blocking(move || probe_video_duration_seconds(&fpath, &vpath))
                .await
                .ok()
                .flatten();
        match dur_opt {
            Some(dur) if dur > 0.1 => (target_frames / dur).clamp(0.2, 60.0),
            _ => 2.0,
        }
    };

    emit_stage_log(
        app,
        "extract-frames",
        format!("[Studio] 正在使用 FFmpeg 抽帧 (fps={fps:.2}) -> {}", extracted_dir.display()),
    );

    let thumbs_dir = extracted_dir.join("thumbs");
    std::fs::create_dir_all(&thumbs_dir)
        .map_err(|e| format!("创建缩略图目录失败: {e}"))?;

    let pattern = extracted_dir.join("frame_%05d.jpg");
    let thumb_pattern = thumbs_dir.join("frame_%05d.jpg");
    let filter_complex = format!(
        "[0:v]fps={fps:.4},split=2[full][small];[small]scale='trunc(min(400,iw)/2)*2':-2[thumb]"
    );
    let args = vec![
        "-nostdin".to_string(),
        "-y".to_string(),
        "-i".to_string(),
        req.video_path.clone(),
        "-filter_complex".to_string(),
        filter_complex,
        "-map".to_string(),
        "[full]".to_string(),
        "-q:v".to_string(),
        "2".to_string(),
        pattern.to_string_lossy().to_string(),
        "-map".to_string(),
        "[thumb]".to_string(),
        "-q:v".to_string(),
        "6".to_string(),
        thumb_pattern.to_string_lossy().to_string(),
    ];

    if !run_step_command(manager, app, "extract-frames", ffmpeg, &args, cancel_rx).await? {
        return Ok(None);
    }

    let count = register_extracted_frames(&project_dir, &req.batch_id, &extracted_dir, Some(fps))?;
    Ok(Some((extracted_dir, count)))
}

fn ps_download_helper(tool_label: &str, url: &str, mirror: bool, out_zip: &Path, out_dir: &Path) -> String {
    let mirror_url = if mirror {
        format!("https://ghfast.top/{url}")
    } else {
        String::new()
    };
    format!(
        "$ErrorActionPreference = 'Stop'; \
         Add-Type -AssemblyName System.Net.Http; \
         Add-Type -AssemblyName System.IO.Compression.FileSystem; \
         function Download-File($u, $dest, $label) {{ \
           if (Test-Path $dest) {{ Remove-Item -Force $dest }}; \
           $client = New-Object System.Net.Http.HttpClient; \
           $client.Timeout = [TimeSpan]::FromMinutes(20); \
           $client.DefaultRequestHeaders.UserAgent.ParseAdd('3DGS-Studio/1.0'); \
           $resp = $client.GetAsync($u, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result; \
           $resp.EnsureSuccessStatusCode() | Out-Null; \
           $total = $resp.Content.Headers.ContentLength; \
           $inStream = $resp.Content.ReadAsStreamAsync().Result; \
           $outStream = [System.IO.File]::Create($dest); \
           $buf = New-Object byte[] 131072; \
           $readTotal = [long]0; \
           $sw = [System.Diagnostics.Stopwatch]::StartNew(); \
           while (($n = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {{ \
             $outStream.Write($buf, 0, $n); \
             $readTotal += $n; \
             if ($sw.ElapsedMilliseconds -ge 300) {{ \
               $dlMb = [math]::Round($readTotal / 1MB, 2); \
               if ($total -and $total -gt 0) {{ \
                 $totMb = [math]::Round($total / 1MB, 2); \
                 $pct = [math]::Min(100, [math]::Round(($readTotal * 100.0) / $total, 1)); \
                 Write-Output \"PROGRESS:${{label}}:downloading:${{pct}}:${{dlMb}}:${{totMb}}\"; \
               }} else {{ \
                 Write-Output \"PROGRESS:${{label}}:downloading:0:${{dlMb}}:\"; \
               }} \
               $sw.Restart(); \
             }} \
           }} \
           $outStream.Close(); $inStream.Close(); $client.Dispose(); \
           $fs = [System.IO.File]::OpenRead($dest); \
           $b1 = $fs.ReadByte(); $b2 = $fs.ReadByte(); $fs.Close(); \
           if ($b1 -ne 0x50 -or $b2 -ne 0x4B) {{ \
             throw \"下载内容不是有效的 ZIP 压缩包 (可能是镜像返回了网页)\"; \
           }}; \
           $dlMb = [math]::Round($readTotal / 1MB, 2); \
           Write-Output \"PROGRESS:${{label}}:extracting:100:${{dlMb}}:${{dlMb}}\"; \
         }}; \
         $mUrl = '{}'; $rUrl = '{}'; $z = '{}'; $d = '{}'; $lbl = '{}'; \
         if ($mUrl) {{ try {{ Download-File $mUrl $z $lbl }} catch {{ Write-Host \"[Mirror Fallback] $_\"; Download-File $rUrl $z $lbl }} }} else {{ Download-File $rUrl $z $lbl }}; \
         if (Test-Path $d) {{ Remove-Item -Recurse -Force $d }}; \
         New-Item -ItemType Directory -Force -Path $d | Out-Null; \
         try {{ tar -xf $z -C $d }} catch {{ Expand-Archive -Path $z -DestinationPath $d -Force }}; \
         if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {{ Expand-Archive -Path $z -DestinationPath $d -Force }}; \
         Remove-Item -Force -ErrorAction SilentlyContinue $z; \
         Write-Output \"PROGRESS:${{lbl}}:done:100:0:0\"",
        mirror_url,
        url,
        out_zip.display(),
        out_dir.display(),
        tool_label
    )
}

async fn execute_tools_setup_steps(
    manager: &ProcessManager,
    app: &AppHandle,
    tools_dir: &Path,
    req: &ToolsSetupRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    let ps_exe = PathBuf::from("powershell");

    if req.download_brush {
        emit_stage_log(
            app,
            "env-setup",
            "[ToolsSetup] Brush 已切换为内置 brush-js (WebGPU) 引擎，无需下载 brush_app.exe",
        );
    }

    if req.download_ffmpeg {
        emit_stage_log(
            app,
            "env-setup",
            "[ToolsSetup] 正在下载 FFmpeg (Windows x64)...",
        );
        let ffmpeg_dir = tools_dir.join("ffmpeg");
        let zip_path = tools_dir.join("ffmpeg.zip");
        let raw_url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip";
        let ps_script = ps_download_helper("FFmpeg", raw_url, req.use_mirror, &zip_path, &ffmpeg_dir);
        let args = vec![
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-Command".to_string(),
            ps_script,
        ];
        if !run_step_command(manager, app, "env-setup", &ps_exe, &args, cancel_rx).await? {
            return Ok(false);
        }
        if detect_toolchain().ffmpeg_path.is_none() {
            return Err("FFmpeg 解压后未检测到 ffmpeg.exe，请检查网络或关闭镜像重试".to_string());
        }
        emit_stage_log(app, "env-setup", "[ToolsSetup] ✅ FFmpeg 下载并解压完成");
    }

    if req.download_colmap {
        emit_stage_log(
            app,
            "env-setup",
            "[ToolsSetup] 正在查询并下载 COLMAP (Windows x64)...",
        );
        let colmap_dir = tools_dir.join("colmap");
        let zip_path = tools_dir.join("colmap.zip");
        let pattern = if req.colmap_cuda {
            "*windows*cuda*.zip"
        } else {
            "*windows*nocuda*.zip"
        };
        let mirror_prefix = if req.use_mirror {
            "https://ghfast.top/"
        } else {
            ""
        };
        let query_and_dl = format!(
            "$rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/colmap/colmap/releases/latest' -Headers @{{'User-Agent'='3DGS-Studio'}}; \
             $asset = $rel.assets | Where-Object {{ $_.name -like '{}' }} | Select-Object -First 1; \
             if (-not $asset) {{ throw '未找到匹配的 COLMAP Windows 安装包' }}; \
             $rawUrl = $asset.browser_download_url; ",
            pattern
        );
        let helper = ps_download_helper("COLMAP", "$rawUrl_placeholder", req.use_mirror, &zip_path, &colmap_dir)
            .replace("'$rawUrl_placeholder'", "$rawUrl")
            .replace(
                &format!("'https://ghfast.top/$rawUrl_placeholder'"),
                &format!("('{mirror_prefix}' + $rawUrl)"),
            );
        let ps_script = format!("{query_and_dl}{helper}");
        let args = vec![
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-Command".to_string(),
            ps_script,
        ];
        if !run_step_command(manager, app, "env-setup", &ps_exe, &args, cancel_rx).await? {
            return Ok(false);
        }
        if detect_toolchain().colmap_path.is_none() {
            return Err("COLMAP 解压后未检测到 colmap.exe / COLMAP.bat，请检查网络或关闭镜像重试".to_string());
        }
        emit_stage_log(app, "env-setup", "[ToolsSetup] ✅ COLMAP 下载并解压完成");
    }

    Ok(true)
}

#[derive(Debug, Clone)]
struct AiPackLayout {
    python_dir: Option<(PathBuf, &'static str)>,
    checkpoints_dir: Option<PathBuf>,
    root_pt_files: Vec<PathBuf>,
    manifest_file: Option<PathBuf>,
}

fn ps_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn resolve_ai_pack_layout(root: &Path) -> Result<AiPackLayout, String> {
    if !root.is_dir() {
        return Err(format!("AI 引擎源目录不存在: {}", root.display()));
    }
    let mut cur = root.to_path_buf();
    for _ in 0..3 {
        let has_known = cur.join("ai_python").is_dir()
            || cur.join("ai_venv").is_dir()
            || cur.join("ai_cache").is_dir()
            || cur.join("checkpoints").is_dir()
            || cur.join("tools").is_dir()
            || cur.join("ai_pack_manifest.json").is_file();
        if has_known {
            if cur.join("tools").is_dir()
                && (cur.join("tools/ai_python").is_dir()
                    || cur.join("tools/ai_venv").is_dir()
                    || cur.join("tools/ai_cache").is_dir())
            {
                cur = cur.join("tools");
            }
            break;
        }
        let entries: Vec<PathBuf> = std::fs::read_dir(&cur)
            .map_err(|e| format!("读取 AI 引擎目录失败: {e}"))?
            .flatten()
            .map(|e| e.path())
            .collect();
        let dirs: Vec<&PathBuf> = entries.iter().filter(|p| p.is_dir()).collect();
        let has_pt = entries.iter().any(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| matches!(e.to_ascii_lowercase().as_str(), "pt" | "pth" | "safetensors"))
                    .unwrap_or(false)
        });
        if has_pt || dirs.len() != 1 || entries.len() != 1 {
            break;
        }
        cur = dirs[0].clone();
    }

    let python_dir = if cur.join("ai_python").is_dir() {
        Some((cur.join("ai_python"), "ai_python"))
    } else if cur.join("ai_venv").is_dir() {
        Some((cur.join("ai_venv"), "ai_venv"))
    } else {
        None
    };

    let checkpoints_dir = if cur.join("ai_cache/checkpoints").is_dir() {
        Some(cur.join("ai_cache/checkpoints"))
    } else if cur.join("checkpoints").is_dir() {
        Some(cur.join("checkpoints"))
    } else {
        None
    };

    let mut root_pt_files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&cur) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if matches!(ext.to_ascii_lowercase().as_str(), "pt" | "pth" | "safetensors") {
                        root_pt_files.push(p);
                    }
                }
            }
        }
    }

    let manifest_file = cur.join("ai_pack_manifest.json");
    let manifest_file = manifest_file.is_file().then_some(manifest_file);

    if python_dir.is_none() && checkpoints_dir.is_none() && root_pt_files.is_empty() {
        return Err(
            "未识别到有效的 AI 引擎包内容（需包含 ai_python/、ai_venv/、ai_cache/checkpoints/ 或 .pt 权重文件）"
                .to_string(),
        );
    }

    Ok(AiPackLayout {
        python_dir,
        checkpoints_dir,
        root_pt_files,
        manifest_file,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("创建目标目录失败 ({}): {e}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .map_err(|e| format!("读取源目录失败 ({}): {e}", src.display()))?
        .flatten()
    {
        let s = entry.path();
        let d = dst.join(entry.file_name());
        if s.is_dir() {
            copy_dir_recursive(&s, &d)?;
        } else if s.is_file() {
            std::fs::copy(&s, &d)
                .map_err(|e| format!("复制文件失败 ({} -> {}): {e}", s.display(), d.display()))?;
        }
    }
    Ok(())
}

fn install_ai_pack_layout_into_tools(
    layout: &AiPackLayout,
    tools_dir: &Path,
    prefer_move: bool,
) -> Result<(), String> {
    if let Some((ref src_py, target_name)) = layout.python_dir {
        let target_py = tools_dir.join(target_name);
        let backup_py = tools_dir.join(format!("_{target_name}_backup_tmp"));
        if backup_py.exists() {
            let _ = std::fs::remove_dir_all(&backup_py);
        }
        let had_old = target_py.exists();
        if had_old {
            std::fs::rename(&target_py, &backup_py)
                .map_err(|e| format!("备份旧 AI Python 目录失败（可能仍有进程占用）: {e}"))?;
        }

        let install_res = if prefer_move {
            std::fs::rename(src_py, &target_py).or_else(|_| copy_dir_recursive(src_py, &target_py))
        } else {
            copy_dir_recursive(src_py, &target_py)
        };

        if let Err(err) = install_res {
            if target_py.exists() {
                let _ = std::fs::remove_dir_all(&target_py);
            }
            if had_old && backup_py.exists() {
                let _ = std::fs::rename(&backup_py, &target_py);
            }
            return Err(err);
        }

        if had_old && backup_py.exists() {
            let _ = std::fs::remove_dir_all(&backup_py);
        }
    }

    let target_ckpt_dir = tools_dir.join("ai_cache").join("checkpoints");
    if let Some(ref src_ckpts) = layout.checkpoints_dir {
        copy_dir_recursive(src_ckpts, &target_ckpt_dir)?;
    }
    if !layout.root_pt_files.is_empty() {
        std::fs::create_dir_all(&target_ckpt_dir)
            .map_err(|e| format!("创建权重目录失败: {e}"))?;
        for pt in &layout.root_pt_files {
            if let Some(name) = pt.file_name() {
                std::fs::copy(pt, target_ckpt_dir.join(name))
                    .map_err(|e| format!("复制权重文件失败 ({}): {e}", pt.display()))?;
            }
        }
    }

    if let Some(ref manifest) = layout.manifest_file {
        let _ = std::fs::copy(manifest, tools_dir.join("ai_pack_manifest.json"));
    }

    Ok(())
}

fn ps_ai_pack_download_script(url: &str, use_mirror: bool, out_pkg: &Path) -> String {
    let mirror_url = if use_mirror && url.starts_with("https://github.com/") {
        format!("https://ghfast.top/{url}")
    } else {
        String::new()
    };
    format!(
        "$ErrorActionPreference = 'Stop'; \
         Add-Type -AssemblyName System.Net.Http; \
         function Download-AiPack($u, $dest) {{ \
           if (Test-Path $dest) {{ Remove-Item -Force $dest }}; \
           $client = New-Object System.Net.Http.HttpClient; \
           $client.Timeout = [TimeSpan]::FromMinutes(180); \
           $client.DefaultRequestHeaders.UserAgent.ParseAdd('3DGS-Studio/1.0'); \
           $resp = $client.GetAsync($u, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).Result; \
           $resp.EnsureSuccessStatusCode() | Out-Null; \
           $ctype = ''; if ($resp.Content.Headers.ContentType) {{ $ctype = $resp.Content.Headers.ContentType.MediaType }}; \
           if ($ctype -like 'text/html*') {{ throw \"下载链接返回了 HTML 页面而非压缩包 ($u)\" }}; \
           $total = $resp.Content.Headers.ContentLength; \
           $inStream = $resp.Content.ReadAsStreamAsync().Result; \
           $outStream = [System.IO.File]::Create($dest); \
           $buf = New-Object byte[] 262144; \
           $readTotal = [long]0; \
           $sw = [System.Diagnostics.Stopwatch]::StartNew(); \
           while (($n = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {{ \
             $outStream.Write($buf, 0, $n); \
             $readTotal += $n; \
             if ($sw.ElapsedMilliseconds -ge 350) {{ \
               $dlMb = [math]::Round($readTotal / 1MB, 1); \
               if ($total -and $total -gt 0) {{ \
                 $totMb = [math]::Round($total / 1MB, 1); \
                 $pct = [math]::Min(100, [math]::Round(($readTotal * 100.0) / $total, 1)); \
                 Write-Output \"PROGRESS:AI-Pack:downloading:${{pct}}:${{dlMb}}:${{totMb}}\"; \
               }} else {{ \
                 Write-Output \"PROGRESS:AI-Pack:downloading:0:${{dlMb}}:\"; \
               }} \
               $sw.Restart(); \
             }} \
           }} \
           $outStream.Close(); $inStream.Close(); $client.Dispose(); \
           $dlMb = [math]::Round($readTotal / 1MB, 1); \
           Write-Output \"PROGRESS:AI-Pack:done:100:${{dlMb}}:${{dlMb}}\"; \
         }}; \
         $mUrl = {}; $rUrl = {}; $dest = {}; \
         if ($mUrl) {{ try {{ Download-AiPack $mUrl $dest }} catch {{ Write-Host \"[Mirror Fallback] $_\"; Download-AiPack $rUrl $dest }} }} else {{ Download-AiPack $rUrl $dest }}",
        ps_quote(&mirror_url),
        ps_quote(url),
        ps_quote(&out_pkg.to_string_lossy()),
    )
}

fn ps_ai_pack_extract_script(archive: &Path, staging_dir: &Path) -> String {
    format!(
        "$ErrorActionPreference = 'Stop'; \
         $a = {}; $d = {}; \
         if (Test-Path $d) {{ Remove-Item -Recurse -Force $d }}; \
         New-Item -ItemType Directory -Force -Path $d | Out-Null; \
         Write-Output 'PROGRESS:AI-Pack:extracting:100:0:0'; \
         $entries = & tar -tf $a 2>$null; \
         if ($LASTEXITCODE -eq 0 -and $entries) {{ \
           foreach ($e in $entries) {{ \
             $line = [string]$e; \
             if ($line -match '(^|[\\\\/])\\.\\.([\\\\/]|$)' -or $line -match '^([A-Za-z]:|[\\\\/])') {{ \
               throw \"压缩包包含不安全路径（Zip Slip 拦截）: $line\"; \
             }} \
           }} \
         }}; \
         try {{ & tar -xf $a -C $d; if ($LASTEXITCODE -ne 0) {{ throw 'tar failed' }} }} catch {{ \
           if ($a -match '\\.zip$') {{ Expand-Archive -Path $a -DestinationPath $d -Force }} else {{ throw \"解压失败，请确认压缩包格式为 .zip 或 .tar.gz: $_\" }} \
         }}; \
         Write-Output 'PROGRESS:AI-Pack:done:100:0:0'",
        ps_quote(&archive.to_string_lossy()),
        ps_quote(&staging_dir.to_string_lossy()),
    )
}

async fn execute_install_ai_pack_steps(
    manager: &ProcessManager,
    app: &AppHandle,
    tools_dir: &Path,
    req: &InstallAiPackRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    let ps_exe = PathBuf::from("powershell");
    let staging_dir = tools_dir.join("_ai_pack_staging");
    if staging_dir.exists() {
        let _ = std::fs::remove_dir_all(&staging_dir);
    }

    let downloaded_temp: Option<PathBuf> = if req.mode == "online_url" {
        let ext = if req.source.to_ascii_lowercase().contains(".tar.gz") {
            ".tar.gz"
        } else if req.source.to_ascii_lowercase().contains(".tgz") {
            ".tgz"
        } else {
            ".zip"
        };
        let tmp_pkg = tools_dir.join(format!("_ai_pack_download{ext}"));
        emit_stage_log(
            app,
            "env-setup",
            format!("[AI-Pack] 正在从 {} 下载 AI 引擎包...", req.source),
        );
        let dl_script = ps_ai_pack_download_script(&req.source, req.use_mirror, &tmp_pkg);
        let args = vec![
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-Command".to_string(),
            dl_script,
        ];
        if !run_step_command(manager, app, "env-setup", &ps_exe, &args, cancel_rx).await? {
            let _ = std::fs::remove_file(&tmp_pkg);
            return Ok(false);
        }
        Some(tmp_pkg)
    } else {
        None
    };

    if req.mode == "online_url" || req.mode == "offline_archive" {
        let archive_path = downloaded_temp
            .as_deref()
            .unwrap_or_else(|| Path::new(&req.source));

        if let Some(expected) = req
            .expected_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            emit_stage_log(app, "env-setup", "[AI-Pack] 正在校验压缩包 SHA-256...");
            let arch_owned = archive_path.to_path_buf();
            let actual = tokio::task::spawn_blocking(move || sha256_file(&arch_owned))
                .await
                .map_err(|e| format!("校验任务异常: {e}"))??;
            if !actual.eq_ignore_ascii_case(expected) {
                if let Some(ref tmp) = downloaded_temp {
                    let _ = std::fs::remove_file(tmp);
                }
                return Err(format!(
                    "AI 引擎包 SHA-256 校验失败: 期望 {expected}，实际 {actual}"
                ));
            }
            emit_stage_log(app, "env-setup", format!("[AI-Pack] SHA-256 校验通过: {actual}"));
        }

        emit_stage_log(
            app,
            "env-setup",
            format!("[AI-Pack] 正在解压 {} 到暂存目录...", archive_path.display()),
        );
        let extract_script = ps_ai_pack_extract_script(archive_path, &staging_dir);
        let args = vec![
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-Command".to_string(),
            extract_script,
        ];
        let extract_ok = run_step_command(manager, app, "env-setup", &ps_exe, &args, cancel_rx).await;
        if let Some(ref tmp) = downloaded_temp {
            let _ = std::fs::remove_file(tmp);
        }
        if !extract_ok? {
            let _ = std::fs::remove_dir_all(&staging_dir);
            return Ok(false);
        }

        let staging_clone = staging_dir.clone();
        let tools_clone = tools_dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            let layout = resolve_ai_pack_layout(&staging_clone)?;
            install_ai_pack_layout_into_tools(&layout, &tools_clone, true)?;
            let _ = std::fs::remove_dir_all(&staging_clone);
            Ok(())
        })
        .await
        .map_err(|e| format!("部署任务异常: {e}"))??;
    } else {
        emit_stage_log(
            app,
            "env-setup",
            format!("[AI-Pack] 正在从目录 {} 导入 AI 引擎与权重...", req.source),
        );
        let src_dir = PathBuf::from(&req.source);
        let tools_clone = tools_dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            let layout = resolve_ai_pack_layout(&src_dir)?;
            install_ai_pack_layout_into_tools(&layout, &tools_clone, false)
        })
        .await
        .map_err(|e| format!("目录导入任务异常: {e}"))??;
    }

    emit_stage_log(app, "env-setup", "[AI-Pack] 正在探测更新后的 AI 环境...");
    let report = tokio::task::spawn_blocking(probe_ai_environment)
        .await
        .map_err(|e| format!("AI 探测任务异常: {e}"))?;

    emit_stage_log(
        app,
        "env-setup",
        format!(
            "[AI-Pack] ✅ 部署完成: Python={}, VGGT={}, SAM2={}, VGGT权重={}",
            report.python_path.as_deref().unwrap_or("未检测到"),
            if report.vggt_ready { "就绪" } else { "未就绪" },
            if report.sam2_ready { "就绪" } else { "未就绪" },
            if report.vggt_checkpoint_exists { "存在" } else { "缺失" },
        ),
    );

    Ok(true)
}

async fn stream_reader<R: AsyncRead + Unpin>(
    reader: R,
    app: AppHandle,
    stage: String,
    stream: &str,
    total_steps_hint: Option<u64>,
    last_loss: Option<Arc<Mutex<Option<f64>>>>,
    colmap_ctx: Option<ColmapPhaseCtx>,
) {
    use tokio::io::AsyncReadExt;

    let mut br = BufReader::new(reader);
    let mut buf = Vec::with_capacity(512);
    let mut byte = [0u8; 1];

    loop {
        buf.clear();
        let mut eof = false;
        loop {
            match br.read(&mut byte).await {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(_) => {
                    if byte[0] == b'\n' || byte[0] == b'\r' {
                        break;
                    }
                    buf.push(byte[0]);
                    if buf.len() > 8192 {
                        break;
                    }
                }
                Err(_) => {
                    eof = true;
                    break;
                }
            }
        }

        if !buf.is_empty() {
            let raw = String::from_utf8_lossy(&buf).to_string();
            let clean = strip_ansi(&raw);
            let trimmed = clean.trim();
            if !trimmed.is_empty() {
                if stage == "env-setup" {
                    if let Some(rest) = trimmed.strip_prefix("PROGRESS:") {
                        let parts: Vec<&str> = rest.split(':').collect();
                        if parts.len() >= 4 {
                            let tool = parts[0].to_string();
                            let phase = parts[1].to_string();
                            let percent = parts[2].parse::<f64>().unwrap_or(0.0);
                            let downloaded_mb = parts[3].parse::<f64>().unwrap_or(0.0);
                            let total_mb = parts
                                .get(4)
                                .and_then(|s| s.parse::<f64>().ok())
                                .filter(|v| *v > 0.0);
                            let _ = app.emit(
                                "tools-progress",
                                ToolsProgressPayload {
                                    tool,
                                    phase,
                                    percent,
                                    downloaded_mb,
                                    total_mb,
                                },
                            );
                        }
                        continue;
                    }
                }

                let _ = app.emit(
                    "process-log",
                    ProcessLogPayload {
                        stage: stage.clone(),
                        stream: stream.to_string(),
                        line: trimmed.to_string(),
                    },
                );

                if stage == "train" {
                    if let Some(progress) =
                        parse_train_line(trimmed, total_steps_hint.unwrap_or(30000))
                    {
                        if let (Some(l), Some(holder)) = (progress.loss, &last_loss) {
                            *holder.lock().await = Some(l);
                        }
                        let _ = app.emit("train-progress", progress);
                    }
                } else if let Some(ctx) = &colmap_ctx {
                    if let Some(progress) = parse_colmap_line(trimmed, ctx).await {
                        let _ = app.emit(
                            "geometry-progress",
                            GeometryProgressPayload {
                                project_id: ctx.project_id.clone(),
                                run_id: ctx.run_id.clone(),
                                engine: "colmap".to_string(),
                                phase: progress.phase.clone(),
                                phase_label: progress.phase_label.clone(),
                                phase_percent: progress.phase_percent,
                                overall_percent: progress.overall_percent,
                                processed: progress.processed,
                                total: progress.total,
                                registered_images: progress.registered_images,
                                elapsed_secs: progress.elapsed_secs,
                                indeterminate: false,
                                peak_vram_mb: None,
                            },
                        );
                        let _ = app.emit("colmap-progress", progress);
                    }
                }
            }
        }

        if eof {
            break;
        }
    }
}

async fn parse_colmap_line(line: &str, ctx: &ColmapPhaseCtx) -> Option<ColmapProgressPayload> {
    static FEAT_RE: OnceLock<Regex> = OnceLock::new();
    static MATCH_BLOCK_RE: OnceLock<Regex> = OnceLock::new();
    static MATCH_IMG_RE: OnceLock<Regex> = OnceLock::new();
    static REG_IMG_RE: OnceLock<Regex> = OnceLock::new();

    let feat_re = FEAT_RE.get_or_init(|| Regex::new(r"Processed file \[(\d+)/(\d+)\]").unwrap());
    let match_block_re =
        MATCH_BLOCK_RE.get_or_init(|| Regex::new(r"Matching block \[(\d+)/(\d+)").unwrap());
    let match_img_re =
        MATCH_IMG_RE.get_or_init(|| Regex::new(r"Matching image \[(\d+)/(\d+)\]").unwrap());
    let reg_img_re =
        REG_IMG_RE.get_or_init(|| Regex::new(r"Registering image #(\d+)\s*\((?:num_reg_frames=)?(\d+)\)").unwrap());

    let elapsed_secs = ctx.start_time.elapsed().as_secs_f64();

    match ctx.phase.as_str() {
        "feature_extraction" => {
            if let Some(caps) = feat_re.captures(line) {
                let proc_n: usize = caps.get(1)?.as_str().parse().ok()?;
                let total_n: usize = caps.get(2)?.as_str().parse().ok()?;
                let pct = if total_n > 0 {
                    (proc_n as f32 / total_n as f32) * 100.0
                } else {
                    0.0
                }
                .clamp(0.0, 100.0);
                return Some(ColmapProgressPayload {
                    phase: ctx.phase.clone(),
                    phase_label: ctx.phase_label.clone(),
                    phase_percent: pct,
                    overall_percent: pct * 0.25,
                    processed: proc_n,
                    total: total_n,
                    registered_images: 0,
                    elapsed_secs,
                });
            }
        }
        "feature_matching" => {
            if let Some(caps) = match_block_re
                .captures(line)
                .or_else(|| match_img_re.captures(line))
            {
                let proc_n: usize = caps.get(1)?.as_str().parse().ok()?;
                let total_n: usize = caps.get(2)?.as_str().parse().ok()?;
                let pct = if total_n > 0 {
                    (proc_n as f32 / total_n as f32) * 100.0
                } else {
                    0.0
                }
                .clamp(0.0, 100.0);
                return Some(ColmapProgressPayload {
                    phase: ctx.phase.clone(),
                    phase_label: ctx.phase_label.clone(),
                    phase_percent: pct,
                    overall_percent: 25.0 + pct * 0.25,
                    processed: proc_n,
                    total: total_n,
                    registered_images: 0,
                    elapsed_secs,
                });
            }
        }
        "mapper" => {
            if let Some(caps) = reg_img_re.captures(line) {
                let reg_n: usize = caps.get(2)?.as_str().parse().ok()?;
                {
                    let mut g = ctx.registered_count.lock().await;
                    if reg_n > *g {
                        *g = reg_n;
                    }
                }
                let total_n = ctx.total_images.max(1);
                let pct = ((reg_n as f32 / total_n as f32) * 100.0).clamp(0.0, 99.0);
                return Some(ColmapProgressPayload {
                    phase: ctx.phase.clone(),
                    phase_label: ctx.phase_label.clone(),
                    phase_percent: pct,
                    overall_percent: 50.0 + pct * 0.50,
                    processed: reg_n,
                    total: total_n,
                    registered_images: reg_n,
                    elapsed_secs,
                });
            }
        }
        _ => {}
    }
    None
}

fn strip_ansi(s: &str) -> String {
    static ANSI_RE: OnceLock<Regex> = OnceLock::new();
    let re = ANSI_RE.get_or_init(|| Regex::new(r"\x1b\[[0-9;]*[a-zA-Z]").unwrap());
    re.replace_all(s, "").to_string()
}

pub fn parse_train_line(line: &str, total_steps_hint: u64) -> Option<TrainProgressPayload> {
    static STEP_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static STEP_SINGLE_RE: OnceLock<Regex> = OnceLock::new();
    static LOSS_RE: OnceLock<Regex> = OnceLock::new();
    static PSNR_RE: OnceLock<Regex> = OnceLock::new();
    static ITER_MS_RE: OnceLock<Regex> = OnceLock::new();
    static SPEED_RE: OnceLock<Regex> = OnceLock::new();
    static ETA_RE: OnceLock<Regex> = OnceLock::new();

    let step_slash_re = STEP_SLASH_RE
        .get_or_init(|| Regex::new(r"(?i)(?:step|iter)?[:\s(]*(\d+)\s*/\s*(\d+)").unwrap());
    let step_single_re =
        STEP_SINGLE_RE.get_or_init(|| Regex::new(r"(?i)\b(?:step|iter)[:\s]+(\d+)\b").unwrap());
    let loss_re = LOSS_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:train/)?loss\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)").unwrap()
    });
    let psnr_re = PSNR_RE
        .get_or_init(|| Regex::new(r"(?i)(?:eval/)?psnr\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)").unwrap());
    let iter_ms_re =
        ITER_MS_RE.get_or_init(|| Regex::new(r"([0-9]+(?:\.[0-9]+)?)\s*ms\b").unwrap());
    let speed_re = SPEED_RE
        .get_or_init(|| Regex::new(r"([0-9]+(?:\.[0-9]+)?\s*(?:it/s|steps/s))").unwrap());
    let eta_re = ETA_RE
        .get_or_init(|| Regex::new(r"(?i)(?:eta[:\s]+|<)(\d+:\d{2}(?::\d{2})?)").unwrap());

    let (step, total_steps) = if let Some(caps) = step_slash_re.captures(line) {
        let s = caps.get(1)?.as_str().parse::<u64>().ok()?;
        let t = caps.get(2)?.as_str().parse::<u64>().ok()?;
        if t == 0 || s > t * 2 {
            return None;
        }
        (s, t)
    } else if let Some(caps) = step_single_re.captures(line) {
        let s = caps.get(1)?.as_str().parse::<u64>().ok()?;
        (s, total_steps_hint.max(1))
    } else {
        return None;
    };

    let loss = loss_re
        .captures(line)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok());
    let psnr = psnr_re
        .captures(line)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok());
    let iter_ms = iter_ms_re
        .captures(line)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok());
    let speed = speed_re
        .captures(line)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string());
    let eta = eta_re
        .captures(line)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string());

    let percent = ((step as f64 / total_steps as f64) * 100.0).clamp(0.0, 100.0);

    Some(TrainProgressPayload {
        step,
        total_steps,
        percent,
        loss,
        psnr,
        iter_ms,
        speed,
        eta,
        raw_line: line.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_train_line() {
        let p1 = parse_train_line(
            "Step 12500/30000 loss=0.0234 psnr=27.81 100.2 it/s ETA: 0:03:12",
            30000,
        )
        .unwrap();
        assert_eq!(p1.step, 12500);
        assert_eq!(p1.total_steps, 30000);
        assert!((p1.loss.unwrap() - 0.0234).abs() < 1e-6);
        assert!((p1.psnr.unwrap() - 27.81).abs() < 1e-6);
        assert_eq!(p1.eta.as_deref(), Some("0:03:12"));
    }

    #[test]
    fn test_resolve_ai_pack_layout_and_install_preserves_other_tools() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_aipack_test_{}",
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pack_root = base.join("pack_wrapper/tools");
        let tools_dir = base.join("app_tools");
        std::fs::create_dir_all(pack_root.join("ai_python")).unwrap();
        std::fs::write(pack_root.join("ai_python/python.exe"), b"py").unwrap();
        std::fs::create_dir_all(pack_root.join("ai_cache/checkpoints")).unwrap();
        std::fs::write(pack_root.join("ai_cache/checkpoints/vggt_1b_model.pt"), b"w").unwrap();
        std::fs::create_dir_all(tools_dir.join("brush")).unwrap();
        std::fs::write(tools_dir.join("brush/brush_app.exe"), b"brush").unwrap();

        let layout = resolve_ai_pack_layout(&base.join("pack_wrapper")).unwrap();
        assert!(layout.python_dir.is_some());
        assert!(layout.checkpoints_dir.is_some());
        install_ai_pack_layout_into_tools(&layout, &tools_dir, true).unwrap();

        assert!(tools_dir.join("ai_python/python.exe").is_file());
        assert!(tools_dir.join("ai_cache/checkpoints/vggt_1b_model.pt").is_file());
        assert!(tools_dir.join("brush/brush_app.exe").is_file());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_write_train_config_files_propagates_write_errors() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_train_cfg_test_{}",
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let run_dir = base.join("run_001");
        let blocking_file = base.join("not_a_dir");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(&blocking_file, b"occupied").unwrap();

        let cfg = serde_json::json!({ "status": "running", "totalSteps": 100 });
        // model_dir points to an existing regular file, so writing model_dir/train_config.json must fail.
        let err = write_train_config_files(&run_dir, Some(&blocking_file), &cfg).unwrap_err();
        assert!(
            err.contains("模型") || err.contains("train_config.json"),
            "unexpected error: {err}"
        );

        // When both run_dir and model_dir are valid directories, both files must be persisted.
        let model_dir = base.join("version_001");
        write_train_config_files(&run_dir, Some(&model_dir), &cfg).unwrap();
        assert!(run_dir.join("train_config.json").is_file());
        assert!(model_dir.join("train_config.json").is_file());

        let _ = std::fs::remove_dir_all(&base);
    }
}
