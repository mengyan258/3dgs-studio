use crate::colmap_parser::{
    find_latest_snapshot_dir, parse_sparse_model_dir, promote_largest_sparse_model_in_dir,
    ColmapProgressPayload, ColmapSparseSnapshot,
};
use crate::process_manager::{
    emit_stage_log, run_step_command_with_colmap, ColmapPhaseCtx, ProcessManager,
};
use crate::project_store::{
    allocate_next_geometry_run, materialize_keep_images_to_dir, update_geometry_run_status,
};
use crate::reconstruction::artifact::{ArtifactToolInfo, GeometryQualityReport, InputManifest};
use crate::reconstruction::{finalize_geometry_artifact, GeometryProgressPayload, GeometryRunRequest};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tauri::{AppHandle, Emitter};
use tokio::sync::{oneshot, Mutex};

fn query_colmap_version(colmap_exe: &Path) -> Option<String> {
    let mut cmd = std::process::Command::new(colmap_exe);
    cmd.arg("-h").stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next().unwrap_or("").trim().to_string();
    if first.is_empty() {
        None
    } else {
        Some(first)
    }
}

pub async fn execute_colmap_run(
    manager: &ProcessManager,
    app: &AppHandle,
    colmap: &Path,
    project_dir: &Path,
    req: &GeometryRunRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Option<(String, PathBuf, GeometryQualityReport, ColmapSparseSnapshot)>, String> {
    let config_val = serde_json::json!({
        "engine": "colmap",
        "cameraType": req.camera_type.as_deref().unwrap_or("perspective"),
        "matcherType": req.matcher_type.as_deref().unwrap_or("sequential"),
        "useGpuColmap": req.use_gpu_colmap.unwrap_or(true),
        "selectedMediaIds": req.selected_media_ids,
    });
    let config_json = serde_json::to_string_pretty(&config_val).unwrap_or_default();

    let (run_id, run_dir) =
        allocate_next_geometry_run(project_dir, "colmap", Some(&config_json), None)?;
    let _ = std::fs::write(run_dir.join("config.json"), &config_json);

    let dataset_dir = run_dir.join("dataset");
    let images_dir = dataset_dir.join("images");
    let sparse_dir = dataset_dir.join("sparse");
    let raw_dir = run_dir.join("raw");
    let db_path = raw_dir.join("database.db");
    let snapshots_dir = raw_dir.join("snapshots");
    std::fs::create_dir_all(&snapshots_dir)
        .map_err(|e| format!("创建 snapshots 目录失败: {e}"))?;

    let manifest: InputManifest = match materialize_keep_images_to_dir(
        project_dir,
        &run_id,
        &images_dir,
        req.selected_media_ids.as_deref(),
    ) {
        Ok(m) => m,
        Err(e) => {
            update_geometry_run_status(
                project_dir,
                &run_id,
                "failed",
                0,
                0,
                0,
                None,
                None,
                None,
            );
            return Err(e);
        }
    };

    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap_or_default();
    let _ = std::fs::write(run_dir.join("input-manifest.json"), &manifest_json);
    let img_count = manifest.image_count;
    let project_id = project_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project")
        .to_string();

    let start_time = Instant::now();
    let registered_count = Arc::new(Mutex::new(0usize));

    let camera_model = match req.camera_type.as_deref() {
        Some("fisheye") => "OPENCV_FISHEYE",
        _ => "OPENCV",
    };

    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] [{run_id}] 1/3 特征提取 (共 {img_count} 张图片, camera={camera_model})..."),
    );
    emit_dual_progress(
        app,
        &project_id,
        &run_id,
        "feature_extraction",
        "1/3 特征提取",
        0.0,
        0.0,
        0,
        img_count,
        0,
        0.0,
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
    if !req.use_gpu_colmap.unwrap_or(true) {
        feat_args.push("--FeatureExtraction.use_gpu".to_string());
        feat_args.push("0".to_string());
    }
    let feat_ctx = ColmapPhaseCtx {
        project_id: project_id.clone(),
        run_id: run_id.clone(),
        phase: "feature_extraction".to_string(),
        phase_label: "1/3 特征提取".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
    };

    match run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &feat_args,
        cancel_rx,
        Some(feat_ctx),
    )
    .await
    {
        Ok(true) => {}
        Ok(false) => {
            update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Ok(None);
        }
        Err(e) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(e);
        }
    }

    let matcher_cmd = match req.matcher_type.as_deref() {
        Some("exhaustive") => "exhaustive_matcher",
        _ => "sequential_matcher",
    };
    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] [{run_id}] 2/3 特征匹配 ({matcher_cmd})..."),
    );
    emit_dual_progress(
        app,
        &project_id,
        &run_id,
        "feature_matching",
        "2/3 特征匹配",
        0.0,
        25.0,
        0,
        img_count,
        0,
        start_time.elapsed().as_secs_f64(),
    );

    let mut match_args = vec![
        matcher_cmd.to_string(),
        "--database_path".to_string(),
        db_path.to_string_lossy().to_string(),
    ];
    if !req.use_gpu_colmap.unwrap_or(true) {
        match_args.push("--FeatureMatching.use_gpu".to_string());
        match_args.push("0".to_string());
    }
    let match_ctx = ColmapPhaseCtx {
        project_id: project_id.clone(),
        run_id: run_id.clone(),
        phase: "feature_matching".to_string(),
        phase_label: "2/3 特征匹配".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
    };

    match run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &match_args,
        cancel_rx,
        Some(match_ctx),
    )
    .await
    {
        Ok(true) => {}
        Ok(false) => {
            update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Ok(None);
        }
        Err(e) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(e);
        }
    }

    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] [{run_id}] 3/3 稀疏三维重建 (mapper，已开启实时快照推送)..."),
    );
    emit_dual_progress(
        app,
        &project_id,
        &run_id,
        "mapper",
        "3/3 稀疏重建",
        0.0,
        50.0,
        0,
        img_count,
        0,
        start_time.elapsed().as_secs_f64(),
    );

    let watcher_app = app.clone();
    let watcher_dir = snapshots_dir.clone();
    let watcher_run_id = run_id.clone();
    let watcher_proj = project_dir.to_string_lossy().to_string();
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
                    if let Ok(Ok(mut snapshot)) = parsed {
                        snapshot.run_id = Some(watcher_run_id.clone());
                        snapshot.project_dir = Some(watcher_proj.clone());
                        snapshot.engine = Some("colmap".to_string());
                        last_seen = Some((snap_id, mtime));
                        let _ = watcher_app.emit("geometry-snapshot", &snapshot);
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
        project_id: project_id.clone(),
        run_id: run_id.clone(),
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

    match mapper_res {
        Ok(true) => {}
        Ok(false) => {
            update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Ok(None);
        }
        Err(e) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(e);
        }
    }

    let ds_clone = dataset_dir.clone();
    let promoted = tokio::task::spawn_blocking(move || promote_largest_sparse_model_in_dir(&ds_clone))
        .await
        .map_err(|e| format!("解析 COLMAP 产物任务异常: {e}"))?;
    let final_snap_raw = match promoted {
        Ok(s) => s,
        Err(_) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err("COLMAP 未能成功生成稀疏点云与相机位姿（常见原因：初始图像对匹配不足、纯旋转无平移或画面模糊；建议切换为 exhaustive 匹配策略或提高抽帧密度后重试）".to_string());
        }
    };

    if final_snap_raw.snapshot_id != "0" && final_snap_raw.snapshot_id != "sparse" {
        emit_stage_log(
            app,
            "colmap",
            format!(
                "[Studio] 检测到最大子模型为 sparse/{}（{} 帧, {} 点），已自动设为 sparse/0 主模型",
                final_snap_raw.snapshot_id, final_snap_raw.registered_images, final_snap_raw.point_count
            ),
        );
    }

    let elapsed = start_time.elapsed().as_secs_f64();
    let colmap_ver = query_colmap_version(colmap);
    let tool_info = ArtifactToolInfo {
        colmap_version: colmap_ver,
        ..Default::default()
    };

    let (report, mut final_snap, artifact_path) = match finalize_geometry_artifact(
        &run_id,
        &run_dir,
        "colmap",
        &manifest,
        &config_json,
        tool_info,
        Some(camera_model),
        if camera_model == "OPENCV_FISHEYE" {
            "fisheye_estimated_by_colmap"
        } else {
            "opencv_distortion_estimated_by_colmap"
        },
        true,
        elapsed,
        None,
    ) {
        Ok(res) => res,
        Err(err) => {
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(err);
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
    emit_dual_progress(
        app,
        &project_id,
        &run_id,
        "done",
        "重建完成",
        100.0,
        100.0,
        report.registered_images,
        img_count,
        report.registered_images,
        elapsed,
    );

    Ok(Some((run_id, run_dir, report, final_snap)))
}

fn emit_dual_progress(
    app: &AppHandle,
    project_id: &str,
    run_id: &str,
    phase: &str,
    phase_label: &str,
    phase_percent: f32,
    overall_percent: f32,
    processed: usize,
    total: usize,
    registered_images: usize,
    elapsed_secs: f64,
) {
    let _ = app.emit(
        "geometry-progress",
        GeometryProgressPayload {
            project_id: project_id.to_string(),
            run_id: run_id.to_string(),
            engine: "colmap".to_string(),
            phase: phase.to_string(),
            phase_label: phase_label.to_string(),
            phase_percent,
            overall_percent,
            processed,
            total,
            registered_images,
            elapsed_secs,
            indeterminate: false,
            peak_vram_mb: None,
        },
    );
    let _ = app.emit(
        "colmap-progress",
        ColmapProgressPayload {
            phase: phase.to_string(),
            phase_label: phase_label.to_string(),
            phase_percent,
            overall_percent,
            processed,
            total,
            registered_images,
            elapsed_secs,
        },
    );
}
