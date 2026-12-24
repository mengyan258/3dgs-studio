use crate::colmap_parser::ColmapSparseSnapshot;
use crate::env_detector::{
    load_tools_config, resolve_ai_cache_dir, resolve_ai_python_path, resolve_python_script,
};
use crate::job_object::JobObject;
use crate::process_manager::{emit_stage_log, ProcessLogPayload, ProcessManager};
use crate::project_store::{
    allocate_next_geometry_run, materialize_keep_images_to_dir, preview_vggt_keyframes,
    update_geometry_run_status,
};
use crate::reconstruction::artifact::{ArtifactToolInfo, GeometryQualityReport, InputManifest};
use crate::reconstruction::{finalize_geometry_artifact, GeometryProgressPayload, GeometryRunRequest};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::{oneshot, Mutex};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeometryJsonEvent {
    #[allow(dead_code)]
    project_id: Option<String>,
    #[allow(dead_code)]
    run_id: Option<String>,
    stage: Option<String>,
    status: Option<String>,
    message: Option<String>,
    progress: Option<f64>,
    peak_vram_mb: Option<f64>,
    error_code: Option<String>,
}

fn phase_label_for_stage(stage: &str) -> &'static str {
    match stage {
        "prepare" => "准备输入清单",
        "load_model" => "加载模型权重",
        "infer" => "几何推理",
        "ba" => "光束法平差 (BA)",
        "export" => "导出 COLMAP 稀疏模型",
        "validate" => "校验几何产物",
        "done" => "重建完成",
        _ => "AI 几何重建",
    }
}

pub async fn execute_ai_run(
    manager: &ProcessManager,
    app: &AppHandle,
    project_dir: &Path,
    req: &GeometryRunRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Option<(String, PathBuf, GeometryQualityReport, ColmapSparseSnapshot)>, String> {
    let mast3r = req.engine.eq_ignore_ascii_case("mast3r");
    let (engine, label) = if mast3r { ("mast3r", "MASt3R") } else { ("vggt", "VGGT") };
    if !mast3r && !cfg!(windows) {
        return Err("VGGT 首版仅支持 Windows + NVIDIA CUDA 平台，请改用 COLMAP".to_string());
    }

    let cfg = load_tools_config();
    let (python_exe, _) = resolve_ai_python_path(&cfg)
        .ok_or_else(|| "未配置独立 AI Python 环境，请在「工具链设置」中配置 Python 路径".to_string())?;
    let adapter_script = resolve_python_script(&format!("{engine}_adapter.py"))
        .ok_or_else(|| format!("未找到 {engine}_adapter.py 适配器脚本"))?;
    let cache_dir = resolve_ai_cache_dir(&cfg);
    let _ = std::fs::create_dir_all(&cache_dir);

    let max_frames = req.max_frames.unwrap_or(24).clamp(2, 200);
    let use_ba = !mast3r && req.use_ba.unwrap_or(false);
    let seed = req.seed.unwrap_or(42);
    let conf_thres = req.conf_thres.unwrap_or(5.0);
    let max_points = req.max_points.unwrap_or(100_000);
    let max_reproj_error = req.max_reproj_error.unwrap_or(8.0);
    let vis_thresh = req.vis_thresh.unwrap_or(0.2);
    let query_frame_num = req.query_frame_num.unwrap_or(8);
    let max_query_pts = req.max_query_pts.unwrap_or(4096);
    let shared_camera = req.shared_camera.unwrap_or(false);
    let save_depth_diag = !mast3r && req.save_depth_diag.unwrap_or(false);
    let assets = if mast3r {
        Some(crate::env_detector::mast3r_assets(&cache_dir)
            .ok_or("缺少 MASt3R 离线源码、权重或 SHA-256 文件，请检查工具目录")?)
    } else { None };

    // If user didn't pass explicit selected_media_ids, apply our uniform + sharpness keyframe selector
    // without mutating original media_items keep statuses.
    let effective_ids: Vec<i64> = if let Some(ref ids) = req.selected_media_ids {
        ids.clone()
    } else {
        let candidates = preview_vggt_keyframes(project_dir, max_frames, None)?;
        candidates.into_iter().map(|c| c.media_id).collect()
    };

    let config_val = serde_json::json!({
        "engine": engine,
        "useBa": use_ba,
        "maxFrames": max_frames,
        "seed": seed,
        "confThres": conf_thres,
        "maxPoints": max_points,
        "maxReprojError": max_reproj_error,
        "visThresh": vis_thresh,
        "queryFrameNum": query_frame_num,
        "maxQueryPts": max_query_pts,
        "sharedCamera": shared_camera,
        "saveDepthDiag": save_depth_diag,
        "selectedMediaIds": effective_ids,
    });
    let config_json = serde_json::to_string_pretty(&config_val).unwrap_or_default();

    let (run_id, run_dir) =
        allocate_next_geometry_run(project_dir, engine, Some(&config_json), None)?;
    let _ = std::fs::write(run_dir.join("config.json"), &config_json);

    let dataset_dir = run_dir.join("dataset");
    let images_dir = dataset_dir.join("images");
    let manifest: InputManifest = match materialize_keep_images_to_dir(
        project_dir,
        &run_id,
        &images_dir,
        Some(&effective_ids),
    ) {
        Ok(m) => m,
        Err(e) => {
            update_geometry_run_status(project_dir, &run_id, "failed", 0, 0, 0, None, None, None);
            return Err(e);
        }
    };
    let manifest_path = run_dir.join("input-manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap_or_default();
    let _ = std::fs::write(&manifest_path, &manifest_json);

    let img_count = manifest.image_count;
    let project_id = project_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project")
        .to_string();

    let mut args = vec![
        adapter_script.to_string_lossy().to_string(),
        "run".to_string(),
        "--manifest".to_string(),
        manifest_path.to_string_lossy().to_string(),
        "--images-dir".to_string(),
        images_dir.to_string_lossy().to_string(),
        "--output-dir".to_string(),
        run_dir.to_string_lossy().to_string(),
        "--project-id".to_string(),
        project_id.clone(),
        "--run-id".to_string(),
        run_id.clone(),
        "--max-frames".to_string(),
        max_frames.to_string(),
        "--seed".to_string(),
        seed.to_string(),
        "--conf-thres".to_string(),
        conf_thres.to_string(),
        "--max-points".to_string(),
        max_points.to_string(),
        "--cache-dir".to_string(),
        cache_dir.to_string_lossy().to_string(),
    ];

    if use_ba {
        args.push("--use-ba".to_string());
        args.push("--max-reproj-error".to_string());
        args.push(max_reproj_error.to_string());
        args.push("--vis-thresh".to_string());
        args.push(vis_thresh.to_string());
        args.push("--query-frame-num".to_string());
        args.push(query_frame_num.to_string());
        args.push("--max-query-pts".to_string());
        args.push(max_query_pts.to_string());
        if shared_camera {
            args.push("--shared-camera".to_string());
        }
    }
    if save_depth_diag {
        args.push("--save-depth-diag".to_string());
    }
    if let Some((repo, model, hash)) = assets {
        args.extend([
            "--repo".into(), repo.to_string_lossy().into_owned(),
            "--checkpoint".into(), model.to_string_lossy().into_owned(),
            "--checkpoint-sha256".into(), hash,
        ]);
    } else {
        for (option, value) in [
            ("--checkpoint", cfg.vggt_checkpoint_path),
            ("--checkpoint-sha256", cfg.vggt_checkpoint_sha256),
            ("--vggt-repo", cfg.vggt_repo_path),
        ] {
            if let Some(value) = value.filter(|v| !v.trim().is_empty()) {
                args.extend([option.into(), value]);
            }
        }
    }
    let mut cmd = Command::new(&python_exe);
    if mast3r {
        cmd.env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1")
            .env("PYTHONNOUSERSITE", "1").env_remove("PYTHONPATH");
    }
    cmd.args(&args)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("HF_HOME", cache_dir.to_string_lossy().to_string())
        .env("TORCH_HOME", cache_dir.to_string_lossy().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    emit_stage_log(
        app,
        engine,
        format!("[Studio] [{run_id}] 启动 {label} 几何重建 (frames={img_count}, use_ba={use_ba})..."),
    );

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(format!("无法启动 {label} Python 进程: {e}"));
        }
    };

    let job = JobObject::new().ok();
    if let (Some(j), Some(pid)) = (&job, child.id()) {
        let _ = j.assign_pid(pid);
    }
    manager.set_active_job(job).await;

    let start_time = Instant::now();
    let peak_vram_holder: Arc<Mutex<Option<f64>>> = Arc::new(Mutex::new(None));
    let last_error_holder: Arc<Mutex<(Option<String>, Option<String>)>> =
        Arc::new(Mutex::new((None, None)));

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let log_file_path = run_dir.join("logs/run.log");
    let log_file = Arc::new(Mutex::new(std::fs::File::create(&log_file_path).ok()));

    let stdout_task = stdout.map(|out| {
        let app_h = app.clone();
        let pid_c = project_id.clone();
        let rid_c = run_id.clone();
        let vram_h = peak_vram_holder.clone();
        let err_h = last_error_holder.clone();
        let lf = log_file.clone();
        tokio::spawn(async move {
            let mut br = BufReader::new(out);
            let mut buf = Vec::with_capacity(512);
            let mut b = [0u8; 1];
            loop {
                buf.clear();
                let mut eof = false;
                loop {
                    match br.read(&mut b).await {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(_) => {
                            if b[0] == b'\n' || b[0] == b'\r' {
                                break;
                            }
                            buf.push(b[0]);
                            if buf.len() > 16384 {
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
                    let line = String::from_utf8_lossy(&buf).trim().to_string();
                    if !line.is_empty() {
                        if let Some(ref mut f) = *lf.lock().await {
                            use std::io::Write;
                            let _ = writeln!(f, "{line}");
                        }
                        if let Ok(ev) = serde_json::from_str::<GeometryJsonEvent>(&line) {
                            if let Some(pv) = ev.peak_vram_mb {
                                *vram_h.lock().await = Some(pv);
                            }
                            if ev.status.as_deref() == Some("failed") {
                                *err_h.lock().await = (ev.error_code.clone(), ev.message.clone());
                            }
                            let st = ev.stage.as_deref().unwrap_or("infer");
                            let msg = ev.message.clone().unwrap_or_else(|| line.clone());
                            let formatted = format!("[{label}/{st}] {msg}");
                            crate::app_logger::log_line(engine, "stdout", &formatted);
                            let _ = app_h.emit(
                                "process-log",
                                ProcessLogPayload {
                                    stage: engine.to_string(),
                                    stream: "stdout".to_string(),
                                    line: formatted,
                                },
                            );
                            let pct = ev.progress.unwrap_or(0.0) as f32;
                            let _ = app_h.emit(
                                "geometry-progress",
                                GeometryProgressPayload {
                                    project_id: pid_c.clone(),
                                    run_id: rid_c.clone(),
                                    engine: engine.to_string(),
                                    phase: st.to_string(),
                                    phase_label: phase_label_for_stage(st).to_string(),
                                    phase_percent: pct,
                                    overall_percent: pct,
                                    processed: 0,
                                    total: img_count,
                                    registered_images: 0,
                                    elapsed_secs: start_time.elapsed().as_secs_f64(),
                                    indeterminate: ev.progress.is_none(),
                                    peak_vram_mb: ev.peak_vram_mb,
                                },
                            );
                        } else {
                            crate::app_logger::log_line(engine, "stdout", &line);
                            let _ = app_h.emit(
                                "process-log",
                                ProcessLogPayload {
                                    stage: engine.to_string(),
                                    stream: "stdout".to_string(),
                                    line,
                                },
                            );
                        }
                    }
                }
                if eof {
                    break;
                }
            }
        })
    });

    let stderr_task = stderr.map(|err| {
        let app_h = app.clone();
        let lf = log_file.clone();
        tokio::spawn(async move {
            let mut br = BufReader::new(err);
            let mut buf = Vec::with_capacity(512);
            let mut b = [0u8; 1];
            loop {
                buf.clear();
                let mut eof = false;
                loop {
                    match br.read(&mut b).await {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(_) => {
                            if b[0] == b'\n' || b[0] == b'\r' {
                                break;
                            }
                            buf.push(b[0]);
                            if buf.len() > 16384 {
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
                    let line = String::from_utf8_lossy(&buf).trim().to_string();
                    if !line.is_empty() {
                        if let Some(ref mut f) = *lf.lock().await {
                            use std::io::Write;
                            let _ = writeln!(f, "[stderr] {line}");
                        }
                        crate::app_logger::log_line(engine, "stderr", &line);
                        let _ = app_h.emit(
                            "process-log",
                            ProcessLogPayload {
                                stage: engine.to_string(),
                                stream: "stderr".to_string(),
                                line,
                            },
                        );
                    }
                }
                if eof {
                    break;
                }
            }
        })
    });

    let mut cancelled = false;
    let status_res = tokio::select! {
        res = child.wait() => Some(res),
        _ = cancel_rx => {
            cancelled = true;
            let _ = child.kill().await;
            let _ = child.wait().await;
            None
        }
    };

    if let Some(t) = stdout_task {
        let _ = t.await;
    }
    if let Some(t) = stderr_task {
        let _ = t.await;
    }

    if cancelled {
        update_geometry_run_status(
            project_dir,
            &run_id,
            "cancelled",
            img_count,
            0,
            0,
            Some(&manifest.manifest_sha256),
            None,
            None,
        );
        return Ok(None);
    }

    let exit = status_res
        .ok_or_else(|| format!("{label} 进程等待异常"))?
        .map_err(|e| format!("等待 {label} 进程失败: {e}"))?;

    if !exit.success() {
        update_geometry_run_status(
            project_dir,
            &run_id,
            "failed",
            img_count,
            0,
            0,
            Some(&manifest.manifest_sha256),
            None,
            None,
        );
        let (code_opt, msg_opt) = last_error_holder.lock().await.clone();
        if exit.code() == Some(2) || code_opt.as_deref() == Some("CUDA_OOM") {
            let recommended = (img_count / 2).max(4);
            return Err(format!(
                "CUDA_OOM:GPU 显存不足（当前输入 {img_count} 张图片）。建议将最大帧数降为 {recommended} 张后新建运行重试，或关闭其他占用显存的程序。原始错误: {}",
                msg_opt.unwrap_or_default()
            ));
        }
        return Err(format!(
            "{label} 执行失败 (code={:?}): {}",
            exit.code(),
            msg_opt.unwrap_or_else(|| "请查看下方日志详情".to_string())
        ));
    }

    let elapsed = start_time.elapsed().as_secs_f64();
    let peak_vram_mb = *peak_vram_holder.lock().await;

    // Each adapter records its own runtime and model provenance.
    let mut tool_info = ArtifactToolInfo::default();
    if let Ok(raw_meta) = std::fs::read_to_string(run_dir.join(format!("{engine}_meta.json"))) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw_meta) {
            if let Some(ti) = v.get("toolInfo") {
                tool_info.engine_commit = ti.get("engineCommit").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.python_version = ti.get("pythonVersion").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.pytorch_version = ti.get("pytorchVersion").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.pycolmap_version = ti.get("pycolmapVersion").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.checkpoint_id = ti.get("checkpointId").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.checkpoint_path = ti.get("checkpointPath").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.checkpoint_sha256 = ti.get("checkpointSha256").and_then(|x| x.as_str()).map(str::to_string);
                tool_info.checkpoint_license = ti.get("checkpointLicense").and_then(|x| x.as_str()).map(str::to_string);
            }
        }
    }

    let (report, mut final_snap, artifact_path) = match finalize_geometry_artifact(
        &run_id,
        &run_dir,
        engine,
        &manifest,
        &config_json,
        tool_info,
        None,
        "pinhole_assumed_no_distortion_params",
        use_ba,
        elapsed,
        peak_vram_mb,
    ) {
        Ok(res) => res,
        Err(e) => {
            update_geometry_run_status(
                project_dir,
                &run_id,
                "failed",
                img_count,
                0,
                0,
                Some(&manifest.manifest_sha256),
                None,
                None,
            );
            return Err(e);
        }
    };

    final_snap.project_dir = Some(project_dir.to_string_lossy().to_string());
    let quality_json = serde_json::to_string(&report).ok();
    update_geometry_run_status(
        project_dir,
        &run_id,
        "completed",
        img_count,
        report.registered_images,
        report.point_count,
        Some(&manifest.manifest_sha256),
        Some(&artifact_path),
        quality_json.as_deref(),
    );

    let _ = app.emit("geometry-snapshot", &final_snap);
    let _ = app.emit("colmap-snapshot", &final_snap);
    let _ = app.emit(
        "geometry-progress",
        GeometryProgressPayload {
            project_id,
            run_id: run_id.clone(),
            engine: engine.to_string(),
            phase: "done".to_string(),
            phase_label: "重建完成".to_string(),
            phase_percent: 100.0,
            overall_percent: 100.0,
            processed: report.registered_images,
            total: img_count,
            registered_images: report.registered_images,
            elapsed_secs: elapsed,
            indeterminate: false,
            peak_vram_mb,
        },
    );

    Ok(Some((run_id, run_dir, report, final_snap)))
}
