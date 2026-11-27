use crate::env_detector::{ensure_workspace_paths, resolve_scripts_dir, validate_ascii_path};
use crate::job_object::JobObject;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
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

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProcessDataRequest {
    pub env_path: String,
    pub data_type: String, // "video" | "images"
    pub input_path: String,
    pub output_dir: String,
    pub num_frames_target: Option<u32>,
    pub camera_type: Option<String>,
    pub skip_colmap: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainRequest {
    pub env_path: String,
    pub method: String, // "splatfacto" | "splatfacto-big" | "splatfacto-mcmc" | "2dgs" ...
    pub data_dir: String,
    pub output_dir: String,
    pub experiment_name: String,
    pub timestamp: String, // e.g. "fixed_run"
    pub max_iterations: u64,
    pub viewer_port: u16,
    pub extra_args: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportRequest {
    pub env_path: String,
    pub config_yml: String,
    pub output_dir: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvSetupRequest {
    pub env_name: String,
    pub python_version: String, // e.g. "3.10" | "3.11"
    pub cuda_tag: String,       // e.g. "cu121" | "cu124" | "cu118"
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

    pub async fn run_process_data(
        &self,
        app: AppHandle,
        req: ProcessDataRequest,
    ) -> Result<(), String> {
        validate_ascii_path(&req.input_path)?;
        validate_ascii_path(&req.output_dir)?;

        let exe = resolve_exe(&req.env_path, "ns-process-data")?;
        let mut args = vec![
            req.data_type.clone(),
            "--data".to_string(),
            req.input_path.clone(),
            "--output-dir".to_string(),
            req.output_dir.clone(),
        ];

        if let Some(n) = req.num_frames_target {
            if req.data_type == "video" && n > 0 {
                args.push("--num-frames-target".to_string());
                args.push(n.to_string());
            }
        }
        if let Some(cam) = &req.camera_type {
            let trimmed = cam.trim();
            if !trimmed.is_empty() {
                args.push("--camera-type".to_string());
                args.push(trimmed.to_string());
            }
        }
        if req.skip_colmap {
            args.push("--skip-colmap".to_string());
        }

        self.spawn_and_stream(
            app,
            "process-data".to_string(),
            exe,
            args,
            None,
            Some(req.output_dir),
        )
        .await
    }

    pub async fn run_train(&self, app: AppHandle, req: TrainRequest) -> Result<(), String> {
        validate_ascii_path(&req.data_dir)?;
        validate_ascii_path(&req.output_dir)?;

        let exe = resolve_exe(&req.env_path, "ns-train")?;
        let timestamp = if req.timestamp.trim().is_empty() {
            "fixed_run".to_string()
        } else {
            req.timestamp.trim().to_string()
        };
        let exp_name = if req.experiment_name.trim().is_empty() {
            "scene".to_string()
        } else {
            req.experiment_name.trim().to_string()
        };

        let mut args = vec![
            req.method.clone(),
            "--data".to_string(),
            req.data_dir.clone(),
            "--output-dir".to_string(),
            req.output_dir.clone(),
            "--experiment-name".to_string(),
            exp_name.clone(),
            "--timestamp".to_string(),
            timestamp.clone(),
            "--max-num-iterations".to_string(),
            req.max_iterations.to_string(),
            "--viewer.websocket-port".to_string(),
            req.viewer_port.to_string(),
            "--viewer.quit-on-train-completion".to_string(),
            "True".to_string(),
        ];

        if let Some(extra) = &req.extra_args {
            for token in extra.split_whitespace() {
                args.push(token.to_string());
            }
        }

        let expected_config = PathBuf::from(&req.output_dir)
            .join(&exp_name)
            .join(&req.method)
            .join(&timestamp)
            .join("config.yml")
            .to_string_lossy()
            .to_string();

        self.spawn_and_stream(
            app,
            "train".to_string(),
            exe,
            args,
            Some(req.max_iterations),
            Some(expected_config),
        )
        .await
    }

    pub async fn run_export(&self, app: AppHandle, req: ExportRequest) -> Result<(), String> {
        validate_ascii_path(&req.config_yml)?;
        validate_ascii_path(&req.output_dir)?;

        let exe = resolve_exe(&req.env_path, "ns-export")?;
        let args = vec![
            "gaussian-splat".to_string(),
            "--load-config".to_string(),
            req.config_yml.clone(),
            "--output-dir".to_string(),
            req.output_dir.clone(),
        ];

        let expected_ply = PathBuf::from(&req.output_dir)
            .join("splat.ply")
            .to_string_lossy()
            .to_string();

        self.spawn_and_stream(
            app,
            "export".to_string(),
            exe,
            args,
            None,
            Some(expected_ply),
        )
        .await
    }

    pub async fn run_env_setup(
        &self,
        app: AppHandle,
        req: EnvSetupRequest,
    ) -> Result<(), String> {
        validate_ascii_path(&req.env_name)?;
        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let ws = ensure_workspace_paths();
        let env_dir = PathBuf::from(&ws.envs_dir).join(req.env_name.trim());
        let scripts_dir = env_dir.join("Scripts");
        let tools_dir = PathBuf::from(&ws.workspace_dir).join("tools");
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
                message: format!("正在初始化环境 {} ...", req.env_name),
                output_artifact: None,
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();

        tokio::spawn(async move {
            let result = execute_env_setup_steps(
                &manager_clone,
                &app_clone,
                &tools_dir,
                &env_dir,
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
                            message: format!("环境 {} 初始化完成并已自动配置", req.env_name),
                            output_artifact: Some(scripts_dir.to_string_lossy().to_string()),
                        },
                    );
                }
                Ok(false) => {
                    // Cancelled by user
                }
                Err(err) => {
                    let _ = app_clone.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: "env-setup".to_string(),
                            stream: "system".to_string(),
                            line: format!("[EnvSetup] 失败: {err}"),
                        },
                    );
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: "env-setup".to_string(),
                            status: "failed".to_string(),
                            exit_code: Some(1),
                            message: format!("环境初始化失败: {err}"),
                            output_artifact: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }

    async fn spawn_and_stream(
        &self,
        app: AppHandle,
        stage: String,
        exe: PathBuf,
        args: Vec<String>,
        total_steps_hint: Option<u64>,
        output_artifact: Option<String>,
    ) -> Result<(), String> {
        {
            let guard = self.active.lock().await;
            if guard.is_some() {
                return Err("已有正在运行的任务，请先停止当前任务".to_string());
            }
        }

        let scripts_dir = exe.parent().map(|p| p.to_path_buf());
        let mut cmd = Command::new(&exe);
        cmd.args(&args)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("NO_COLOR", "1")
            .env("TERM", "dumb")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Some(dir) = &scripts_dir {
            let mut path_entries = vec![dir.display().to_string()];
            if let Some(env_root) = dir.parent() {
                path_entries.push(env_root.display().to_string());
                path_entries.push(env_root.join("Library").join("bin").display().to_string());
                path_entries.push(
                    env_root
                        .join("Library")
                        .join("mingw-w64")
                        .join("bin")
                        .display()
                        .to_string(),
                );
                path_entries.push(
                    env_root
                        .join("Library")
                        .join("usr")
                        .join("bin")
                        .display()
                        .to_string(),
                );
            }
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
                stage: stage.clone(),
                stream: "system".to_string(),
                line: format!("[Studio] 启动命令: {cmd_preview}"),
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
                        stage: stage.clone(),
                        stream: "system".to_string(),
                        line: format!("[Studio] Warning: JobObject 绑定失败: {e}"),
                    },
                );
            }
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let (cancel_tx, mut cancel_rx) = oneshot::channel::<()>();

        {
            let mut guard = self.active.lock().await;
            *guard = Some(ActiveProcess {
                stage: stage.clone(),
                job,
                cancel_tx: Some(cancel_tx),
            });
        }

        let _ = app.emit(
            "process-status",
            ProcessStatusPayload {
                stage: stage.clone(),
                status: "running".to_string(),
                exit_code: None,
                message: format!("正在执行 {stage}..."),
                output_artifact: output_artifact.clone(),
            },
        );

        let manager_clone = self.clone();
        let app_clone = app.clone();
        let stage_clone = stage.clone();

        tokio::spawn(async move {
            let stdout_task = stdout.map(|out| {
                let app_h = app_clone.clone();
                let stg = stage_clone.clone();
                tokio::spawn(async move {
                    stream_reader(out, app_h, stg, "stdout", total_steps_hint).await;
                })
            });

            let stderr_task = stderr.map(|err| {
                let app_h = app_clone.clone();
                let stg = stage_clone.clone();
                tokio::spawn(async move {
                    stream_reader(err, app_h, stg, "stderr", total_steps_hint).await;
                })
            });

            let mut was_cancelled = false;
            let exit_status = tokio::select! {
                res = child.wait() => res,
                _ = &mut cancel_rx => {
                    was_cancelled = true;
                    let _ = child.kill().await;
                    child.wait().await
                }
            };

            if let Some(t) = stdout_task {
                let _ = t.await;
            }
            if let Some(t) = stderr_task {
                let _ = t.await;
            }

            {
                let mut guard = manager_clone.active.lock().await;
                *guard = None;
            }

            if was_cancelled {
                return;
            }

            match exit_status {
                Ok(status) => {
                    let code = status.code();
                    let ok = status.success();
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: stage_clone.clone(),
                            status: if ok {
                                "completed".to_string()
                            } else {
                                "failed".to_string()
                            },
                            exit_code: code,
                            message: if ok {
                                match stage_clone.as_str() {
                                    "process-data" => {
                                        "🎉 抽帧建图全部完成！现在可以点击左侧「2. 开始训练」"
                                            .to_string()
                                    }
                                    "train" => {
                                        "🎉 模型训练完成！现在可以点击左侧「3. 导出模型 (.ply)」"
                                            .to_string()
                                    }
                                    "export" => {
                                        "🎉 模型导出完成！已自动载入 3D 成品预览".to_string()
                                    }
                                    _ => format!("{stage_clone} 执行成功"),
                                }
                            } else {
                                format!("{stage_clone} 退出码异常: {:?}", code)
                            },
                            output_artifact: if ok { output_artifact } else { None },
                        },
                    );
                }
                Err(e) => {
                    let _ = app_clone.emit(
                        "process-status",
                        ProcessStatusPayload {
                            stage: stage_clone,
                            status: "failed".to_string(),
                            exit_code: None,
                            message: format!("等待进程结束失败: {e}"),
                            output_artifact: None,
                        },
                    );
                }
            }
        });

        Ok(())
    }
}

fn emit_setup_log(app: &AppHandle, msg: impl Into<String>) {
    let _ = app.emit(
        "process-log",
        ProcessLogPayload {
            stage: "env-setup".to_string(),
            stream: "system".to_string(),
            line: msg.into(),
        },
    );
}

async fn run_step_command(
    manager: &ProcessManager,
    app: &AppHandle,
    program: &std::path::Path,
    args: &[String],
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    emit_setup_log(
        app,
        format!("[EnvSetup] 执行: {} {}", program.display(), args.join(" ")),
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
        tokio::spawn(async move {
            stream_reader(out, app_h, "env-setup".to_string(), "stdout", None).await;
        })
    });
    let stderr_task = stderr.map(|err| {
        let app_h = app.clone();
        tokio::spawn(async move {
            stream_reader(err, app_h, "env-setup".to_string(), "stderr", None).await;
        })
    });

    let mut cancelled = false;
    let status = tokio::select! {
        res = child.wait() => res,
        _ = cancel_rx => {
            cancelled = true;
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

    if cancelled {
        return Ok(false);
    }

    let exit = status.map_err(|e| format!("等待命令退出失败: {e}"))?;
    if !exit.success() {
        return Err(format!("命令退出码异常: {:?}", exit.code()));
    }
    Ok(true)
}

async fn execute_env_setup_steps(
    manager: &ProcessManager,
    app: &AppHandle,
    tools_dir: &std::path::Path,
    env_dir: &std::path::Path,
    req: &EnvSetupRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<bool, String> {
    let micromamba_exe = tools_dir.join("micromamba.exe");

    // Step 1: Ensure micromamba.exe exists
    if !micromamba_exe.exists() {
        emit_setup_log(
            app,
            "[EnvSetup] 1/4 正在下载便携版 micromamba.exe 到工作区 tools 目录...",
        );
        let archive_path = tools_dir.join("micromamba.tar.bz2");
        let ps_script = format!(
            "Invoke-WebRequest -Uri 'https://micro.mamba.pm/api/micromamba/win-64/latest' -OutFile '{}'; \
             tar -xjf '{}' -C '{}' --strip-components=2 Library/bin/micromamba.exe; \
             Remove-Item -Force -ErrorAction SilentlyContinue '{}'",
            archive_path.display(),
            archive_path.display(),
            tools_dir.display(),
            archive_path.display()
        );
        let ps_exe = PathBuf::from("powershell");
        let args = vec![
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-Command".to_string(),
            ps_script,
        ];
        if !run_step_command(manager, app, &ps_exe, &args, cancel_rx).await? {
            return Ok(false);
        }
        if !micromamba_exe.exists() {
            return Err("micromamba.exe 下载或解压失败".to_string());
        }
    } else {
        emit_setup_log(app, "[EnvSetup] 1/4 已检测到本地 micromamba.exe");
    }

    // Step 2: Create versioned Python + FFmpeg + COLMAP environment
    let python_exe = env_dir.join("python.exe");
    if !python_exe.exists() {
        emit_setup_log(
            app,
            format!(
                "[EnvSetup] 2/4 正在创建 Python {} + FFmpeg + COLMAP 环境: {}",
                req.python_version,
                env_dir.display()
            ),
        );
        let args = vec![
            "create".to_string(),
            "-y".to_string(),
            "-p".to_string(),
            env_dir.to_string_lossy().to_string(),
            "-c".to_string(),
            "conda-forge".to_string(),
            format!("python={}", req.python_version),
            "ffmpeg<8".to_string(),
            "colmap>=3.8,<3.10".to_string(),
            "openimageio".to_string(),
        ];
        if !run_step_command(manager, app, &micromamba_exe, &args, cancel_rx).await? {
            return Ok(false);
        }
    } else {
        emit_setup_log(app, "[EnvSetup] 2/4 目标 Python 环境已存在，跳过基础环境创建");
    }

    // Step 3: Install PyTorch 2.4.1 + CUDA (matches prebuilt gsplat Windows wheels)
    emit_setup_log(
        app,
        format!("[EnvSetup] 3/4 正在安装 PyTorch 2.4.1 ({}) ...", req.cuda_tag),
    );
    let torch_index = format!("https://download.pytorch.org/whl/{}", req.cuda_tag);
    let pip_torch_args = vec![
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "torch==2.4.1".to_string(),
        "torchvision==0.19.1".to_string(),
        "--index-url".to_string(),
        torch_index,
    ];
    if !run_step_command(manager, app, &python_exe, &pip_torch_args, cancel_rx).await? {
        return Ok(false);
    }

    // Step 4: Install Nerfstudio + prebuilt gsplat wheel (avoids needing nvcc/CUDA Toolkit)
    emit_setup_log(app, "[EnvSetup] 4/4 正在安装 Nerfstudio 与预编译 gsplat...");
    let mut pip_ns_args = vec![
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "nerfstudio".to_string(),
    ];
    if req.use_mirror {
        pip_ns_args.push("-i".to_string());
        pip_ns_args.push("https://mirrors.aliyun.com/pypi/simple".to_string());
        pip_ns_args.push("--trusted-host".to_string());
        pip_ns_args.push("mirrors.aliyun.com".to_string());
    } else {
        pip_ns_args.push("-i".to_string());
        pip_ns_args.push("https://pypi.org/simple".to_string());
    }
    if !run_step_command(manager, app, &python_exe, &pip_ns_args, cancel_rx).await? {
        return Ok(false);
    }

    let gsplat_index = format!("https://docs.gsplat.studio/whl/pt24{}", req.cuda_tag);
    let pip_gsplat_args = vec![
        "-m".to_string(),
        "pip".to_string(),
        "install".to_string(),
        "--no-deps".to_string(),
        "--force-reinstall".to_string(),
        format!("gsplat==1.4.0+pt24{}", req.cuda_tag),
        "--index-url".to_string(),
        gsplat_index,
    ];
    if !run_step_command(manager, app, &python_exe, &pip_gsplat_args, cancel_rx).await? {
        return Ok(false);
    }

    let ns_train = env_dir.join("Scripts").join("ns-train.exe");
    if !ns_train.exists() {
        return Err("安装完成但未找到 ns-train.exe，请检查日志".to_string());
    }

    Ok(true)
}

fn resolve_exe(env_path: &str, name: &str) -> Result<PathBuf, String> {
    let scripts_dir = resolve_scripts_dir(env_path);
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let full = scripts_dir.join(&exe_name);
    if !full.exists() {
        return Err(format!(
            "未找到可执行文件: {}（请检查 Python 虚拟环境路径配置）",
            full.display()
        ));
    }
    Ok(full)
}

async fn stream_reader<R: AsyncRead + Unpin>(
    reader: R,
    app: AppHandle,
    stage: String,
    stream: &str,
    total_steps_hint: Option<u64>,
) {
    let mut buf_reader = BufReader::new(reader);
    let mut buf = Vec::with_capacity(512);

    loop {
        buf.clear();
        let mut byte = [0u8; 1];
        let mut eof = false;
        loop {
            match tokio::io::AsyncReadExt::read(&mut buf_reader, &mut byte).await {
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
                let _ = app.emit(
                    "process-log",
                    ProcessLogPayload {
                        stage: stage.clone(),
                        stream: stream.to_string(),
                        line: trimmed.to_string(),
                    },
                );

                if let Some(zh_hint) = translate_milestone_hint(trimmed) {
                    let _ = app.emit(
                        "process-log",
                        ProcessLogPayload {
                            stage: stage.clone(),
                            stream: "system".to_string(),
                            line: zh_hint.to_string(),
                        },
                    );
                }

                if stage == "train" {
                    if let Some(progress) =
                        parse_nerfstudio_line(trimmed, total_steps_hint.unwrap_or(30000))
                    {
                        let _ = app.emit("train-progress", progress);
                    }
                }
            }
        }

        if eof {
            break;
        }
    }
}

fn translate_milestone_hint(line: &str) -> Option<&'static str> {
    if line.contains("Done converting video to images") {
        Some("[Studio 提示] ✅ 视频抽帧完成，正在启动 COLMAP 提取图像特征...")
    } else if line.contains("Done extracting COLMAP features") {
        Some("[Studio 提示] ✅ COLMAP 特征提取完成，正在进行特征匹配...")
    } else if line.contains("Done matching COLMAP features") {
        Some("[Studio 提示] ✅ COLMAP 特征匹配完成，正在进行三维稀疏重建（耗时较长请耐心等待）...")
    } else if line.contains("Done COLMAP bundle adjustment") {
        Some("[Studio 提示] ✅ COLMAP 三维重建完成，正在优化相机内参...")
    } else if line.contains("All DONE") {
        Some("[Studio 提示] 🎉 抽帧与建图全部完成！现在可以点击左侧「2. 开始训练」。")
    } else {
        None
    }
}

fn strip_ansi(s: &str) -> String {
    static ANSI_RE: OnceLock<Regex> = OnceLock::new();
    let re = ANSI_RE.get_or_init(|| Regex::new(r"\x1b\[[0-9;]*[a-zA-Z]").unwrap());
    re.replace_all(s, "").to_string()
}

pub fn parse_nerfstudio_line(line: &str, total_steps_hint: u64) -> Option<TrainProgressPayload> {
    static STEP_PCT_RE: OnceLock<Regex> = OnceLock::new();
    static STEP_SLASH_RE: OnceLock<Regex> = OnceLock::new();
    static STEP_SINGLE_RE: OnceLock<Regex> = OnceLock::new();
    static LOSS_RE: OnceLock<Regex> = OnceLock::new();
    static PSNR_RE: OnceLock<Regex> = OnceLock::new();
    static ITER_MS_RE: OnceLock<Regex> = OnceLock::new();
    static SPEED_RE: OnceLock<Regex> = OnceLock::new();
    static ETA_RE: OnceLock<Regex> = OnceLock::new();
    static HUMAN_ETA_RE: OnceLock<Regex> = OnceLock::new();

    // Matches Nerfstudio LocalWriter table line: "27970 (93.23%) 49.813 ms 1 m, 41 s 18.80 M"
    let step_pct_re =
        STEP_PCT_RE.get_or_init(|| Regex::new(r"^(\d+)\s+\((\d+(?:\.\d+)?)%\)").unwrap());
    let step_slash_re =
        STEP_SLASH_RE.get_or_init(|| Regex::new(r"(?i)(?:step[:\s(]*)?(\d+)\s*/\s*(\d+)").unwrap());
    let step_single_re =
        STEP_SINGLE_RE.get_or_init(|| Regex::new(r"(?i)\bstep[:\s]+(\d+)\b").unwrap());
    let loss_re = LOSS_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:train/)?loss\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)").unwrap()
    });
    let psnr_re = PSNR_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:eval/)?psnr\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)").unwrap()
    });
    let iter_ms_re = ITER_MS_RE.get_or_init(|| Regex::new(r"([0-9]+(?:\.[0-9]+)?)\s*ms\b").unwrap());
    let speed_re = SPEED_RE.get_or_init(|| {
        Regex::new(r"([0-9]+(?:\.[0-9]+)?\s*(?:rays/s|it/s|M rays/s|M\b))").unwrap()
    });
    let eta_re = ETA_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:eta[:\s]+|<)(\d+:\d{2}(?::\d{2})?)").unwrap()
    });
    let human_eta_re = HUMAN_ETA_RE.get_or_init(|| {
        Regex::new(r"(\d+\s*h,\s*\d+\s*m|\d+\s*m,\s*\d+\s*s|\b\d+\s*s\b)").unwrap()
    });

    let (step, total_steps, parsed_percent) = if let Some(caps) = step_pct_re.captures(line) {
        let s = caps.get(1)?.as_str().parse::<u64>().ok()?;
        let pct = caps.get(2)?.as_str().parse::<f64>().ok()?;
        (s, total_steps_hint.max(s).max(1), Some(pct))
    } else if let Some(caps) = step_slash_re.captures(line) {
        let s = caps.get(1)?.as_str().parse::<u64>().ok()?;
        let t = caps.get(2)?.as_str().parse::<u64>().ok()?;
        if t == 0 || s > t * 2 {
            return None;
        }
        (s, t, None)
    } else if let Some(caps) = step_single_re.captures(line) {
        let s = caps.get(1)?.as_str().parse::<u64>().ok()?;
        (s, total_steps_hint.max(1), None)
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
    let speed = speed_re.captures(line).and_then(|c| c.get(1)).map(|m| {
        let s = m.as_str();
        if s.ends_with(" M") {
            format!("{s} rays/s")
        } else {
            s.to_string()
        }
    });
    let eta = eta_re
        .captures(line)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .or_else(|| {
            human_eta_re
                .captures(line)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string())
        });

    let percent = parsed_percent
        .unwrap_or_else(|| (step as f64 / total_steps as f64) * 100.0)
        .clamp(0.0, 100.0);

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
    fn test_parse_nerfstudio_line() {
        let p1 = parse_nerfstudio_line("Step: 12500 / 30000 | loss=0.0234 | psnr=27.81 | 41234.5 rays/s | ETA: 0:03:12", 30000).unwrap();
        assert_eq!(p1.step, 12500);
        assert_eq!(p1.total_steps, 30000);
        assert!((p1.loss.unwrap() - 0.0234).abs() < 1e-6);
        assert!((p1.psnr.unwrap() - 27.81).abs() < 1e-6);
        assert_eq!(p1.eta.as_deref(), Some("0:03:12"));

        let p2 = parse_nerfstudio_line("4500/30000 [00:45<04:15, 100.2 it/s] loss: 0.041", 30000).unwrap();
        assert_eq!(p2.step, 4500);
        assert_eq!(p2.total_steps, 30000);
        assert!((p2.loss.unwrap() - 0.041).abs() < 1e-6);
        assert_eq!(p2.eta.as_deref(), Some("04:15"));

        let p3 = parse_nerfstudio_line("27970 (93.23%) 49.813 ms 1 m, 41 s 18.80 M", 30000).unwrap();
        assert_eq!(p3.step, 27970);
        assert_eq!(p3.total_steps, 30000);
        assert!((p3.percent - 93.23).abs() < 1e-3);
        assert!((p3.iter_ms.unwrap() - 49.813).abs() < 1e-3);
        assert_eq!(p3.eta.as_deref(), Some("1 m, 41 s"));
        assert_eq!(p3.speed.as_deref(), Some("18.80 M rays/s"));
    }
}
