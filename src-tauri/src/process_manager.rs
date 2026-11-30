use crate::colmap_parser::{
    find_latest_snapshot_dir, parse_sparse_model_dir, promote_largest_sparse_model,
    ColmapProgressPayload,
};
use crate::env_detector::{
    detect_toolchain, ensure_app_paths, find_newest_ply, validate_ascii_path,
};
use crate::job_object::JobObject;
use crate::project_store::{
    allocate_next_training_version, collect_keep_images_for_colmap, record_recon_run,
    register_extracted_frames, register_model_version,
};
use crate::training_engine::{BrushEngine, TrainingEngine, TrainingEngineConfig};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainSnapshotPayload {
    pub ply_path: String,
    pub file_name: String,
    pub file_size_bytes: u64,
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
pub struct TrainRequest {
    pub project_dir: String,
    #[allow(dead_code)]
    pub engine: Option<String>, // "brush"
    pub max_iterations: u64,
    pub max_resolution: Option<u32>,
    pub max_splats: Option<u64>,
    pub export_every: Option<u64>,
    pub with_viewer: bool,
    pub extra_args: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolsSetupRequest {
    pub download_brush: bool,
    pub download_ffmpeg: bool,
    pub download_colmap: bool,
    pub colmap_cuda: bool,
    pub use_mirror: bool,
}

struct ActiveProcess {
    stage: String,
    job: Option<JobObject>,
    cancel_tx: Option<oneshot::Sender<()>>,
}

#[derive(Clone, Default)]
pub struct ProcessManager {
    active: Arc<Mutex<Option<ActiveProcess>>>,
}

impl ProcessManager {
    pub async fn is_running(&self) -> bool {
        self.active.lock().await.is_some()
    }

    pub async fn stop(&self, app: Option<&AppHandle>) -> Result<bool, String> {
        let mut guard = self.active.lock().await;
        if let Some(mut proc_info) = guard.take() {
            if let Some(tx) = proc_info.cancel_tx.take() {
                let _ = tx.send(());
            }
            if let Some(job) = proc_info.job.take() {
                job.terminate();
            }
            if let Some(app_handle) = app {
                let _ = app_handle.emit(
                    "process-log",
                    ProcessLogPayload {
                        stage: proc_info.stage.clone(),
                        stream: "system".to_string(),
                        line: "[Studio] 已发送进程树终止信号 (Windows Job Object)，显存正在释放..."
                            .to_string(),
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
                    },
                );
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub fn terminate_sync_on_exit(&self) {
        if let Ok(mut guard) = self.active.try_lock() {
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
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();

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
        validate_ascii_path(&req.project_dir)?;

        let tc = detect_toolchain();
        let colmap_exe = PathBuf::from(
            tc.colmap_path
                .ok_or_else(|| "未检测到 colmap.exe，请在「工具链设置」中自动下载".to_string())?,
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
                stage: "colmap".to_string(),
                job: None,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "colmap".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: "正在运行 COLMAP 相机位姿估计与稀疏重建...".to_string(),
                output_artifact: None,
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();

        tokio::spawn(async move {
            let project_dir = PathBuf::from(&req.project_dir);
            let result = execute_colmap_steps(
                &manager_clone,
                &app_clone,
                &colmap_exe,
                &project_dir,
                &req,
                &mut cancel_rx,
            )
            .await;

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            match result {
                Ok(Some((colmap_dir, img_count))) => {
                    record_recon_run(&project_dir, "colmap", "completed", img_count, &colmap_dir);
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "colmap".to_string(),
                            stream: "system".to_string(),
                            line: format!(
                                "[Studio] 🎉 COLMAP 稀疏重建完成（使用 {img_count} 张已保留图片），现在可多次启动不同参数的 Brush 训练！"
                            ),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "colmap".to_string(),
                            status: "completed".to_string(),
                            exit_code: Some(0),
                            message: "COLMAP 位姿恢复完成".to_string(),
                            output_artifact: Some(colmap_dir.to_string_lossy().to_string()),
                        },
                    );
                }
                Ok(None) => {
                    record_recon_run(
                        &project_dir,
                        "colmap",
                        "cancelled",
                        0,
                        &project_dir.join("reconstruction/colmap"),
                    );
                }
                Err(err) => {
                    record_recon_run(
                        &project_dir,
                        "colmap",
                        "failed",
                        0,
                        &project_dir.join("reconstruction/colmap"),
                    );
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "colmap".to_string(),
                            stream: "system".to_string(),
                            line: format!("[Studio] COLMAP 失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "colmap".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("COLMAP 失败: {err}"),
                            output_artifact: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }

    pub async fn run_train(&self, app: AppHandle, req: TrainRequest) -> Result<(), String> {
        validate_ascii_path(&req.project_dir)?;
        let project_dir = PathBuf::from(&req.project_dir);
        let colmap_dir = project_dir.join("reconstruction/colmap");
        let has_sparse = colmap_dir.join("transforms.json").exists()
            || colmap_dir.join("sparse/0/cameras.bin").exists()
            || colmap_dir.join("sparse/0/cameras.txt").exists()
            || colmap_dir.join("sparse/cameras.bin").exists()
            || colmap_dir.join("sparse/cameras.txt").exists();
        if !has_sparse {
            return Err("未找到有效的 COLMAP 稀疏重建结果，请先成功执行相机位姿重建".to_string());
        }
        if !colmap_dir.join("transforms.json").exists() {
            let proj_for_promote = project_dir.clone();
            if let Ok(Ok(snap)) =
                tokio::task::spawn_blocking(move || promote_largest_sparse_model(&proj_for_promote))
                    .await
            {
                if snap.snapshot_id != "0" && snap.snapshot_id != "sparse" {
                    emit_stage_log(
                        &app,
                        "train",
                        format!(
                            "[Studio] 已将最大 COLMAP 子模型 sparse/{}（{} 帧）设为 sparse/0 供 Brush 训练",
                            snap.snapshot_id, snap.registered_images
                        ),
                    );
                }
            }
        }

        let engine = BrushEngine;
        let exe = engine.validate()?;

        let (version_id, version_name, run_dir, model_dir) =
            allocate_next_training_version(&project_dir)?;

        let cfg = TrainingEngineConfig {
            data_dir: colmap_dir,
            export_dir: model_dir.clone(),
            total_steps: req.max_iterations,
            export_every: req.export_every,
            max_resolution: req.max_resolution,
            max_splats: req.max_splats,
            with_viewer: req.with_viewer,
            extra_args: req.extra_args.clone(),
        };
        let args = engine.build_args(&cfg);

        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let mut cmd = Command::new(&exe);
        cmd.args(&args)
            .env("NO_COLOR", "1")
            .env("TERM", "dumb")
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Some(dir) = exe.parent() {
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

        let cmd_preview = format!("{} {}", exe.display(), args.join(" "));
        let _ = app.emit(
            "process-log",
            ProcessLogPayload {
                stage: "train".to_string(),
                stream: "system".to_string(),
                line: format!("[Studio] 启动训练版本 {version_name} ({version_id}): {cmd_preview}"),
            },
        );

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("无法启动进程 {}: {e}", exe.display()))?;

        let job = JobObject::new().ok();
        if let (Some(j), Some(pid)) = (&job, child.id()) {
            if let Err(e) = j.assign_pid(pid) {
                let _ = app.emit(
                    "process-log",
                    ProcessLogPayload {
                        stage: "train".to_string(),
                        stream: "system".to_string(),
                        line: format!("[Studio] Warning: JobObject 绑定失败: {e}"),
                    },
                );
            }
        }

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();
        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: "train".to_string(),
                job,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: "train".to_string(),
                status: "running".to_string(),
                exit_code: None,
                message: format!("正在训练 {version_name} (Brush)..."),
                output_artifact: Some(model_dir.to_string_lossy().to_string()),
            },
        );

        let last_loss: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let app_out = app.clone();
        let loss_out = last_loss.clone();
        let total_hint = req.max_iterations;
        let stdout_task = stdout.map(|out| {
            tokio::spawn(async move {
                stream_reader(out, app_out, "train".to_string(), "stdout", Some(total_hint), Some(loss_out), None).await;
            })
        });

        let app_err = app.clone();
        let loss_err = last_loss.clone();
        let stderr_task = stderr.map(|err| {
            tokio::spawn(async move {
                stream_reader(err, app_err, "train".to_string(), "stderr", Some(total_hint), Some(loss_err), None).await;
            })
        });

        let manager_clone = self.clone();
        let app_wait = app.clone();
        let engine_id = engine.id().to_string();

        // Watch model_dir for intermediate scene_{iter}.ply snapshots and push to live 3D viewport
        let watch_app = app.clone();
        let watch_dir = model_dir.clone();
        let train_watcher = tokio::spawn(async move {
            let mut last_emitted: Option<(String, SystemTime, u64)> = None;
            loop {
                tokio::time::sleep(Duration::from_millis(800)).await;
                if let Some(ply_str) = find_newest_ply(&watch_dir) {
                    if let Ok(meta1) = std::fs::metadata(&ply_str) {
                        let m1 = meta1.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                        let len1 = meta1.len();
                        if len1 == 0 {
                            continue;
                        }
                        let already_sent = last_emitted
                            .as_ref()
                            .map(|(p, m, l)| p == &ply_str && *m == m1 && *l == len1)
                            .unwrap_or(false);
                        if already_sent {
                            continue;
                        }
                        // Confirm file write finished (size & mtime stable across 350ms)
                        tokio::time::sleep(Duration::from_millis(350)).await;
                        if let Ok(meta2) = std::fs::metadata(&ply_str) {
                            let m2 = meta2.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                            let len2 = meta2.len();
                            if m1 == m2 && len1 == len2 && len2 > 0 {
                                last_emitted = Some((ply_str.clone(), m2, len2));
                                let file_name = Path::new(&ply_str)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("scene.ply")
                                    .to_string();
                                let _ = watch_app.emit(
                                    "train-snapshot",
                                    TrainSnapshotPayload {
                                        ply_path: ply_str,
                                        file_name,
                                        file_size_bytes: len2,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        });

        tokio::spawn(async move {
            let mut cancelled = false;
            let status_res = tokio::select! {
                res = child.wait() => Some(res),
                _ = &mut cancel_rx => {
                    cancelled = true;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    None
                }
            };

            train_watcher.abort();

            if let Some(t) = stdout_task {
                let _ = t.await;
            }
            if let Some(t) = stderr_task {
                let _ = t.await;
            }

            {
                let mut guard = manager_clone.active.lock().await;
                if let Some(active) = guard.as_ref() {
                    if active.stage == "train" {
                        *guard = None;
                    }
                }
            }

            if cancelled {
                return;
            }

            match status_res {
                Some(Ok(exit)) => {
                    let code = exit.code();
                    if exit.success() {
                        let newest_ply = find_newest_ply(&model_dir);
                        let final_loss = *last_loss.lock().await;
                        if let Some(ply_str) = &newest_ply {
                            let _ = register_model_version(
                                &project_dir,
                                &version_id,
                                &version_name,
                                &engine_id,
                                &run_dir,
                                Path::new(ply_str),
                                total_hint,
                                final_loss,
                            );
                        }
                        let _ = app_wait.emit(
                            "process-status",
                            ProcessStatusPayload {
                                stage: "train".to_string(),
                                status: "completed".to_string(),
                                exit_code: code,
                                message: format!("训练 {version_name} 完成"),
                                output_artifact: newest_ply,
                            },
                        );
                    } else {
                        let _ = app_wait.emit(
                            "process-status",
                            ProcessStatusPayload {
                                stage: "train".to_string(),
                                status: "failed".to_string(),
                                exit_code: code,
                                message: format!("训练异常退出 (code: {:?})", code),
                                output_artifact: None,
                            },
                        );
                    }
                }
                Some(Err(e)) => {
                    let _ = app_wait.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "train".to_string(),
                            status: "failed".to_string(),
                            exit_code: None,
                            message: format!("进程等待失败: {e}"),
                            output_artifact: None,
                        },
                    );
                }
                None => {}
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
                        },
                    );
                }
            }
        });

        Ok(())
    }
}

pub fn spawn_brush_viewer_detached(target_path: Option<&str>) -> Result<(), String> {
    let tc = detect_toolchain();
    let brush_exe = PathBuf::from(
        tc.brush_path
            .ok_or_else(|| "未检测到 brush_app.exe / brush.exe，请先下载工具链".to_string())?,
    );
    let mut cmd = std::process::Command::new(&brush_exe);
    if let Some(path) = target_path {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            cmd.arg(trimmed);
        }
    }
    cmd.spawn()
        .map_err(|e| format!("无法启动 Brush 查看器 {}: {e}", brush_exe.display()))?;
    Ok(())
}

fn emit_stage_log(app: &AppHandle, stage: &str, msg: impl Into<String>) {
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
struct ColmapPhaseCtx {
    phase: String,
    phase_label: String,
    total_images: usize,
    start_time: Instant,
    registered_count: Arc<Mutex<usize>>,
}

async fn run_step_command(
    manager: &ProcessManager,
    app: &AppHandle,
    stage: &str,
    program: &Path,
    args: &[String],
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    run_step_command_with_colmap(manager, app, stage, program, args, cancel_rx, None).await
}

async fn run_step_command_with_colmap(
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

    let count = register_extracted_frames(&project_dir, &req.batch_id, &extracted_dir)?;
    Ok(Some((extracted_dir, count)))
}

async fn execute_colmap_steps(
    manager: &ProcessManager,
    app: &AppHandle,
    colmap: &Path,
    project_dir: &Path,
    req: &ColmapRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Option<(PathBuf, usize)>, String> {
    let (images_dir, img_count) = collect_keep_images_for_colmap(project_dir)?;
    let colmap_dir = project_dir.join("reconstruction/colmap");
    let db_path = colmap_dir.join("database.db");
    let sparse_dir = colmap_dir.join("sparse");
    let snapshots_dir = colmap_dir.join("snapshots");
    if db_path.exists() {
        let _ = std::fs::remove_file(&db_path);
    }
    if sparse_dir.exists() {
        let _ = std::fs::remove_dir_all(&sparse_dir);
    }
    if snapshots_dir.exists() {
        let _ = std::fs::remove_dir_all(&snapshots_dir);
    }
    std::fs::create_dir_all(&sparse_dir)
        .map_err(|e| format!("无法创建 sparse 目录: {e}"))?;
    std::fs::create_dir_all(&snapshots_dir)
        .map_err(|e| format!("无法创建 snapshots 目录: {e}"))?;

    let start_time = Instant::now();
    let registered_count = Arc::new(Mutex::new(0usize));

    let camera_model = match req.camera_type.as_deref() {
        Some("fisheye") => "OPENCV_FISHEYE",
        _ => "OPENCV",
    };

    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] 1/3 特征提取 (共 {img_count} 张已保留图片, camera={camera_model})..."),
    );
    let _ = app.emit(
        "colmap-progress",
        ColmapProgressPayload {
            phase: "feature_extraction".to_string(),
            phase_label: "1/3 特征提取".to_string(),
            phase_percent: 0.0,
            overall_percent: 0.0,
            processed: 0,
            total: img_count,
            registered_images: 0,
            elapsed_secs: 0.0,
        },
    );
    let mut feat_args = vec![
        "feature_extractor".to_string(),
        "--database_path".to_string(),
        db_path.to_string_lossy().to_string(),
        "--image_path".to_string(),
        images_dir.to_string_lossy().to_string(),
        "--ImageReader.single_camera".to_string(),
        "1".to_string(),
        "--ImageReader.camera_model".to_string(),
        camera_model.to_string(),
    ];
    if !req.use_gpu_colmap {
        feat_args.push("--FeatureExtraction.use_gpu".to_string());
        feat_args.push("0".to_string());
    }
    let feat_ctx = ColmapPhaseCtx {
        phase: "feature_extraction".to_string(),
        phase_label: "1/3 特征提取".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
    };
    if !run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &feat_args,
        cancel_rx,
        Some(feat_ctx),
    )
    .await?
    {
        let _ = std::fs::remove_dir_all(&snapshots_dir);
        return Ok(None);
    }

    let matcher_cmd = match req.matcher_type.as_deref() {
        Some("sequential") => "sequential_matcher",
        _ => "exhaustive_matcher",
    };
    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] 2/3 特征匹配 ({matcher_cmd})..."),
    );
    let _ = app.emit(
        "colmap-progress",
        ColmapProgressPayload {
            phase: "feature_matching".to_string(),
            phase_label: "2/3 特征匹配".to_string(),
            phase_percent: 0.0,
            overall_percent: 25.0,
            processed: 0,
            total: img_count,
            registered_images: 0,
            elapsed_secs: start_time.elapsed().as_secs_f64(),
        },
    );
    let mut match_args = vec![
        matcher_cmd.to_string(),
        "--database_path".to_string(),
        db_path.to_string_lossy().to_string(),
    ];
    if !req.use_gpu_colmap {
        match_args.push("--FeatureMatching.use_gpu".to_string());
        match_args.push("0".to_string());
    }
    let match_ctx = ColmapPhaseCtx {
        phase: "feature_matching".to_string(),
        phase_label: "2/3 特征匹配".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
    };
    if !run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &match_args,
        cancel_rx,
        Some(match_ctx),
    )
    .await?
    {
        let _ = std::fs::remove_dir_all(&snapshots_dir);
        return Ok(None);
    }

    emit_stage_log(
        app,
        "colmap",
        "[Studio] 3/3 稀疏三维重建 (mapper，已开启实时快照推送)...",
    );
    let _ = app.emit(
        "colmap-progress",
        ColmapProgressPayload {
            phase: "mapper".to_string(),
            phase_label: "3/3 稀疏重建".to_string(),
            phase_percent: 0.0,
            overall_percent: 50.0,
            processed: 0,
            total: img_count,
            registered_images: 0,
            elapsed_secs: start_time.elapsed().as_secs_f64(),
        },
    );

    let watcher_app = app.clone();
    let watcher_dir = snapshots_dir.clone();
    let watcher_handle = tokio::spawn(async move {
        let mut last_seen: Option<(String, SystemTime)> = None;
        loop {
            tokio::time::sleep(Duration::from_millis(700)).await;
            if let Some((snap_dir, snap_id, mtime)) = find_latest_snapshot_dir(&watcher_dir) {
                let changed = match &last_seen {
                    Some((prev_id, prev_t)) => prev_id != &snap_id || *prev_t != mtime,
                    None => true,
                };
                if changed {
                    let id_clone = snap_id.clone();
                    let parsed = tokio::task::spawn_blocking(move || {
                        parse_sparse_model_dir(&snap_dir, "snapshot", &id_clone, img_count)
                    })
                    .await;
                    if let Ok(Ok(snapshot)) = parsed {
                        last_seen = Some((snap_id, mtime));
                        let _ = watcher_app.emit("colmap-snapshot", snapshot);
                    }
                }
            }
        }
    });

    let mapper_args = vec![
        "mapper".to_string(),
        "--database_path".to_string(),
        db_path.to_string_lossy().to_string(),
        "--image_path".to_string(),
        images_dir.to_string_lossy().to_string(),
        "--output_path".to_string(),
        sparse_dir.to_string_lossy().to_string(),
        "--Mapper.snapshot_path".to_string(),
        snapshots_dir.to_string_lossy().to_string(),
        "--Mapper.snapshot_frames_freq".to_string(),
        "5".to_string(),
    ];
    let mapper_ctx = ColmapPhaseCtx {
        phase: "mapper".to_string(),
        phase_label: "3/3 稀疏重建".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
    };
    let mapper_res = run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &mapper_args,
        cancel_rx,
        Some(mapper_ctx),
    )
    .await;

    watcher_handle.abort();
    let _ = std::fs::remove_dir_all(&snapshots_dir);

    if !mapper_res? {
        return Ok(None);
    }

    let proj_clone = project_dir.to_path_buf();
    let final_snap = tokio::task::spawn_blocking(move || promote_largest_sparse_model(&proj_clone))
        .await
        .map_err(|e| format!("解析 COLMAP 产物任务异常: {e}"))?
        .map_err(|_| {
            "COLMAP 未能成功生成稀疏点云与相机位姿（常见原因：初始图像对匹配不足、纯旋转无平移或画面模糊；建议切换为 exhaustive 匹配策略或提高抽帧密度后重试）".to_string()
        })?;

    if final_snap.snapshot_id != "0" && final_snap.snapshot_id != "sparse" {
        emit_stage_log(
            app,
            "colmap",
            format!(
                "[Studio] 检测到最大子模型为 sparse/{}（{} 帧, {} 点），已自动设为 sparse/0 主模型",
                final_snap.snapshot_id, final_snap.registered_images, final_snap.point_count
            ),
        );
    }

    if final_snap.registered_images == 0 {
        return Err("COLMAP 注册相机数为 0，无法继续进行 3DGS 训练".to_string());
    }

    let reg = final_snap.registered_images;
    let _ = app.emit("colmap-snapshot", final_snap);
    let _ = app.emit(
        "colmap-progress",
        ColmapProgressPayload {
            phase: "done".to_string(),
            phase_label: "重建完成".to_string(),
            phase_percent: 100.0,
            overall_percent: 100.0,
            processed: reg,
            total: img_count,
            registered_images: reg,
            elapsed_secs: start_time.elapsed().as_secs_f64(),
        },
    );

    Ok(Some((colmap_dir, img_count)))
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
            "[ToolsSetup] 正在从 GitHub Releases 下载 Brush (Windows x64)...",
        );
        let brush_dir = tools_dir.join("brush");
        let zip_path = tools_dir.join("brush.zip");
        let raw_url = "https://github.com/ArthurBrussee/brush/releases/latest/download/brush-app-x86_64-pc-windows-msvc.zip";
        let ps_script = ps_download_helper("Brush", raw_url, req.use_mirror, &zip_path, &brush_dir);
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
        if detect_toolchain().brush_path.is_none() {
            return Err("Brush 解压后未检测到 brush_app.exe / brush.exe，请检查网络或关闭镜像重试".to_string());
        }
        emit_stage_log(app, "env-setup", "[ToolsSetup] ✅ Brush 下载并解压完成");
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
}
