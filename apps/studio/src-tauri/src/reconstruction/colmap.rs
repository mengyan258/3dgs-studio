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
use super::incremental::{prepare_incremental_run, IncrementalPlan};
use super::priors::{
    build_prior_plan, check_incremental_prior_compatibility, save_prior_plan,
};
use crate::project_store::capture::lookup_capture_priors_for_media;
use crate::project_store::open_project_db;

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MapperType {
    // Preserve the contract of existing API callers and continuation jobs.
    #[default]
    Incremental,
    Global,
    Auto,
}

fn wants_global(
    mode: MapperType,
    continuing: bool,
    perspective: bool,
    image_count: usize,
) -> Result<bool, String> {
    match mode {
        MapperType::Global if continuing => Err("全局重建不能复用已有位姿，请选择新建重建".into()),
        MapperType::Global => Ok(true),
        MapperType::Auto => Ok(!continuing && perspective && image_count >= 80),
        MapperType::Incremental => Ok(false),
    }
}

// The global pipeline relies on reasonable focal priors. Check the real
// cameras after EXIF and Capture metadata have both been handled by COLMAP.
fn calibrated_enough(connection: &rusqlite::Connection) -> bool {
    connection.query_row(
        "SELECT count(*) > 0 AND 2 * sum(prior_focal_length > 0) >= count(*) FROM cameras",
        [],
        |row| row.get(0),
    ).unwrap_or(false)
}

/// Probe the actual resolved binary. Version numbers alone do not identify
/// which subcommands and CPU switches were compiled into a distribution.
async fn global_mapper_args(exe: &Path, use_gpu: bool) -> Result<Vec<String>, String> {
    let mut command = tokio::process::Command::new(exe);
    command.args(["global_mapper", "-h"]).stdin(Stdio::null()).kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    let output = tokio::time::timeout(Duration::from_secs(5), command.output())
        .await.map_err(|_| "全局重建能力检测超时")?
        .map_err(|e| format!("无法检测全局重建能力：{e}"))?;
    let help = format!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    if !output.status.success() || !help.contains("--GlobalMapper.") {
        return Err("当前 COLMAP 未提供 global_mapper，请升级工具或选择增量式".into());
    }
    let mut args = vec!["global_mapper".to_owned()];
    if !use_gpu {
        for flag in ["--GlobalMapper.gp_use_gpu", "--GlobalMapper.ba_ceres_use_gpu"] {
            if help.split_whitespace().any(|word| word == flag) {
                args.extend([flag.into(), "0".into()]);
            }
        }
    }
    Ok(args)
}

#[cfg(test)]
fn share_camera_for_dimensions(mut dimensions: impl Iterator<Item = (u32, u32)>) -> bool {
    let Some(first) = dimensions.next() else {
        return false;
    };
    first.0 > 0 && first.1 > 0 && dimensions.all(|size| size == first)
}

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
    tool: &crate::tool_manager::ResolvedTool,
    gpu_decision: Option<&crate::tool_manager::colmap_gpu::ColmapGpuDecision>,
    project_dir: &Path,
    req: &GeometryRunRequest,
    cancel_rx: &mut oneshot::Receiver<()>,
) -> Result<Option<(String, PathBuf, GeometryQualityReport, ColmapSparseSnapshot)>, String> {
    let colmap = tool.executable.as_path();
    let use_gpu = req.use_gpu_colmap.unwrap_or(true);
    let use_capture_priors = req.use_capture_priors.unwrap_or(true);
    let use_capture_pairs = req.use_capture_pairs.unwrap_or(false)
        && req.base_geometry_run_id.is_none()
        && req.matcher_type.as_deref().unwrap_or("sequential") == "sequential";
    let camera_type = req.camera_type.as_deref().unwrap_or("perspective");
    // Fail early for an explicit request. Automatic selection uses the
    // frozen manifest and the camera table from feature extraction below.
    let mut mapper_args = if wants_global(
        req.mapper_type, req.base_geometry_run_id.is_some(), camera_type == "perspective", 0,
    )? {
        global_mapper_args(colmap, use_gpu).await?
    } else {
        vec!["mapper".to_owned()]
    };
    let mut config_val = serde_json::json!({
        "engine": "colmap",
        "mapperType": req.mapper_type,
        "effectiveMapper": mapper_args[0],
        "cameraType": camera_type,
        "matcherType": req.matcher_type.as_deref().unwrap_or("sequential"),
        "useGpuColmap": use_gpu,
        "effectiveUseGpuColmap": use_gpu,
        "useCapturePriors": use_capture_priors,
        "useCapturePairs": use_capture_pairs,
        "colmapGpuCompatibility": gpu_decision,
        "selectedMediaIds": req.selected_media_ids,
        "cameraSharing": "capture_prior_groups_or_uniform_dimensions",
        "baseGeometryRunId": req.base_geometry_run_id,
    });
    let mut config_json = serde_json::to_string_pretty(&config_val).unwrap_or_default();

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
    let colmap_log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(run_dir.join("logs/run.log"))
        .ok()
        .map(|f| Arc::new(std::sync::Mutex::new(f)));
    let write_run_log = |msg: &str| {
        if let Some(ref lf) = colmap_log_file {
            if let Ok(mut f) = lf.lock() {
                use std::io::Write;
                let _ = writeln!(f, "{msg}");
            }
        }
    };
    let device = if use_gpu { "GPU" } else { "CPU" };
    let reason = gpu_decision.map_or("用户关闭了 GPU 加速。", |decision| decision.message.as_str());
    let device_msg = format!("[Studio] [{run_id}] COLMAP 特征提取和匹配使用 {device}。{reason}");
    write_run_log(&device_msg);
    emit_stage_log(app, "colmap", device_msg);

    let prep_project = project_dir.to_path_buf();
    let prep_run_id = run_id.clone();
    let prep_run_dir = run_dir.clone();
    let prep_images = images_dir.clone();
    let selected_ids = req.selected_media_ids.clone();
    let base_id = req.base_geometry_run_id.clone();
    let start_msg = format!("[Studio] [{run_id}] 正在准备输入与几何版本快照…");
    write_run_log(&start_msg);
    emit_stage_log(app, "colmap", start_msg);
    let preparation = tokio::task::spawn_blocking(move || -> Result<(InputManifest, Option<IncrementalPlan>), String> {
        if let Some(base_id) = base_id.as_deref() {
            let plan = prepare_incremental_run(&prep_project, &prep_run_id, &prep_run_dir, base_id, selected_ids.as_deref())?;
            Ok((plan.manifest.clone(), Some(plan)))
        } else {
            let manifest = materialize_keep_images_to_dir(&prep_project, &prep_run_id, &prep_images, selected_ids.as_deref())?;
            Ok((manifest, None))
        }
    }).await.map_err(|e| format!("准备几何输入任务异常: {e}"))?;
    let (manifest, incremental) = match preparation {
        Ok(prepared) => prepared,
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
    let feature_count = incremental.as_ref().map_or(img_count, |plan| plan.feature_names.len());
    if let Some(plan) = &incremental {
        emit_stage_log(app, "colmap", format!(
            "[Studio] [{run_id}] 基于 {} 增量续建：复用 {} 张照片的特征，仅提取 {} 张照片，新增匹配对 {}；旧版本保持不变。",
            req.base_geometry_run_id.as_deref().unwrap_or_default(), plan.reused_feature_count, feature_count, plan.pair_count
        ));
    }

    let camera_model = match req.camera_type.as_deref() {
        Some("fisheye") => "OPENCV_FISHEYE",
        _ => "OPENCV",
    };

    // CAP-P1-05: Resolve optional focal priors strictly from project-local
    // capture provenance (`capture_frames` + archived `manifest.json`).
    let media_ids: Vec<i64> = manifest.images.iter().map(|i| i.media_id).collect();
    let capture_priors = open_project_db(project_dir)
        .map(|conn| lookup_capture_priors_for_media(project_dir, &conn, &media_ids))
        .unwrap_or_default();
    let prior_plan = build_prior_plan(
        &manifest,
        &capture_priors,
        camera_type,
        use_capture_priors,
        incremental.is_some(),
    );
    if let Err(err) = save_prior_plan(&run_dir, &prior_plan) {
        write_run_log(&format!("[Studio] [{run_id}] 保存 prior-plan.json 警告：{err}"));
    }
    if let Some(base_id) = req.base_geometry_run_id.as_deref() {
        if let Ok(base_run) = crate::project_store::get_recon_run(project_dir, base_id) {
            let retained_ids: std::collections::HashSet<i64> = manifest
                .images
                .iter()
                .filter(|img| !incremental.as_ref().is_some_and(|p| p.feature_names.contains(&img.dataset_file_name)))
                .map(|img| img.media_id)
                .collect();
            if let Err(err) = check_incremental_prior_compatibility(
                Path::new(&base_run.output_dir),
                &prior_plan,
                &retained_ids,
            ) {
                write_run_log(&format!("[Studio] [{run_id}] {err}"));
                emit_stage_log(app, "colmap", format!("[Studio] [{run_id}] {err}"));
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
                return Err(err);
            }
        }
    }
    for warn in &prior_plan.warnings {
        write_run_log(&format!("[Studio] [{run_id}] [Prior] {warn}"));
        emit_stage_log(app, "colmap", format!("[Studio] [{run_id}] [Prior] {warn}"));
    }
    let prior_summary_msg = if prior_plan.applied_count > 0 || prior_plan.skipped_count > 0 {
        format!(
            "[Studio] [{run_id}] 焦距先验（{}）：应用 {} 张，跳过 {} 张，普通素材 {} 张，相机分组 {} 个。",
            if prior_plan.enabled { "已开启" } else { "已关闭" },
            prior_plan.applied_count,
            prior_plan.skipped_count,
            prior_plan.ordinary_count,
            prior_plan.groups.len()
        )
    } else {
        format!(
            "[Studio] [{run_id}] 未检测到手机采集包焦距先验（普通素材 {} 张），沿用 COLMAP 默认内参估计。",
            prior_plan.ordinary_count
        )
    };
    write_run_log(&prior_summary_msg);
    emit_stage_log(app, "colmap", prior_summary_msg);

    let single_camera = incremental.is_none()
        && prior_plan.groups.len() == 1
        && prior_plan.groups[0].single_camera;
    if !single_camera && incremental.is_none() && prior_plan.applied_count == 0 {
        emit_stage_log(
            app,
            "colmap",
            format!("[Studio] [{run_id}] 检测到不同图片尺寸，自动识别相机内参；不强制共用相机，避免跳过不同分辨率的照片。"),
        );
    }

    let extract_groups = if let Some(plan) = &incremental {
        prior_plan.for_image_subset(&plan.feature_names)
    } else {
        prior_plan.groups.clone()
    };

    emit_stage_log(
        app,
        "colmap",
        format!(
            "[Studio] [{run_id}] 1/3 特征提取 (需处理 {feature_count} / {img_count} 张图片, camera={camera_model}, groups={})...",
            extract_groups.len()
        ),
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

    // Run `feature_extractor` per homogeneous camera/prior group so each group
    // receives exact `single_camera` and `camera_params` without ever bleeding
    // capture priors into ordinary or mixed-lens images.
    let mut feature_result: Result<bool, String> = Ok(true);
    let use_single_full_pass =
        incremental.is_none() && extract_groups.len() == 1 && extract_groups[0].camera_params.is_none();
    if feature_count > 0 {
        let mut group_lists_to_clean: Vec<PathBuf> = Vec::new();
        for (g_idx, group) in extract_groups.iter().enumerate() {
            let mut feat_args = vec![
                "feature_extractor".to_string(),
                "--database_path".to_string(),
                db_path.to_string_lossy().to_string(),
                "--image_path".to_string(),
                images_dir.to_string_lossy().to_string(),
                "--ImageReader.single_camera".to_string(),
                if group.single_camera { "1" } else { "0" }.to_string(),
                "--ImageReader.camera_model".to_string(),
                group.camera_model.clone(),
            ];
            if let Some(ref params_str) = group.camera_params {
                feat_args.push("--ImageReader.camera_params".to_string());
                feat_args.push(params_str.clone());
                let g_msg = format!(
                    "[Studio] [{run_id}] 相机组 {} ({} 张): {} single_camera={} params={}",
                    group.group_id,
                    group.image_names.len(),
                    group.camera_model,
                    if group.single_camera { 1 } else { 0 },
                    params_str
                );
                write_run_log(&g_msg);
                emit_stage_log(app, "colmap", g_msg);
            }
            if !use_single_full_pass {
                let list_path = raw_dir.join(format!("feature-group-{g_idx}.txt"));
                std::fs::write(&list_path, group.image_names.join("\n"))
                    .map_err(|e| format!("保存相机组图像列表失败: {e}"))?;
                feat_args.extend([
                    "--image_list_path".to_string(),
                    list_path.to_string_lossy().to_string(),
                ]);
                group_lists_to_clean.push(list_path);
            }
            if !use_gpu {
                feat_args.push("--FeatureExtraction.use_gpu".to_string());
                feat_args.push("0".to_string());
            }
            let feat_ctx = ColmapPhaseCtx {
                project_id: project_id.clone(),
                run_id: run_id.clone(),
                phase: "feature_extraction".to_string(),
                phase_label: "1/3 特征提取".to_string(),
                total_images: feature_count,
                start_time,
                registered_count: registered_count.clone(),
                log_file: colmap_log_file.clone(),
            };
            feature_result = run_step_command_with_colmap(
                manager,
                app,
                "colmap",
                colmap,
                &feat_args,
                cancel_rx,
                Some(feat_ctx),
            )
            .await;
            if !matches!(feature_result, Ok(true)) {
                break;
            }
        }
        for p in group_lists_to_clean {
            let _ = std::fs::remove_file(p);
        }
    }
    match feature_result {
        Ok(true) => {}
        Ok(false) => {
            update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Ok(None);
        }
        Err(e) => {
            let failure = format!("[Studio] [{run_id}] 特征提取失败 ({device})：{e}");
            write_run_log(&failure);
            emit_stage_log(app, "colmap", failure);
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(e);
        }
    }

    if req.mapper_type == MapperType::Auto
        && wants_global(req.mapper_type, incremental.is_some(), camera_type == "perspective", img_count)?
    {
        let calibrated = rusqlite::Connection::open_with_flags(
            &db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        ).is_ok_and(|db| calibrated_enough(&db));
        let selection = if calibrated {
            global_mapper_args(colmap, use_gpu).await
        } else {
            Err("相机焦距先验不足或无法核实".to_string())
        };
        match selection {
            Ok(args) => {
                mapper_args = args;
                config_val["effectiveMapper"] = serde_json::json!(mapper_args[0]);
                config_json = config_val.to_string();
                let persisted = open_project_db(project_dir).and_then(|connection| {
                    connection.execute(
                        "UPDATE recon_runs SET config_json=?1 WHERE id=?2", (&config_json, &run_id),
                    ).map_err(|err| err.to_string())?;
                    std::fs::write(run_dir.join("config.json"), &config_json).map_err(|err| err.to_string())
                });
                if let Err(error) = persisted {
                    update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
                    return Err(format!("保存最终重建配置失败：{error}"));
                }
            }
            Err(reason) => {
                let message = format!("[Studio] [{run_id}] {reason}，自动使用增量式重建");
                write_run_log(&message);
                emit_stage_log(app, "colmap", message);
            }
        }
    }
    let global = mapper_args[0] == "global_mapper";
    let matcher_cmd = if incremental.is_some() { "matches_importer" } else { match req.matcher_type.as_deref() {
        Some("exhaustive") => "exhaustive_matcher",
        _ => "sequential_matcher",
    }};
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
    if let Some(plan) = &incremental {
        match_args.extend(["--match_type".to_string(), "pairs".to_string(), "--match_list_path".to_string(), plan.match_list.to_string_lossy().to_string()]);
    }
    if !use_gpu {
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
        log_file: colmap_log_file.clone(),
    };

    let match_result = if incremental.as_ref().is_some_and(|plan| plan.pair_count == 0) { Ok(true) } else { run_step_command_with_colmap(
        manager,
        app,
        "colmap",
        colmap,
        &match_args,
        cancel_rx,
        Some(match_ctx.clone()),
    )
    .await };
    match match_result {
        Ok(true) => {}
        Ok(false) => {
            update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Ok(None);
        }
        Err(e) => {
            let failure = format!("[Studio] [{run_id}] 特征匹配失败 ({device})：{e}");
            write_run_log(&failure);
            emit_stage_log(app, "colmap", failure);
            update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
            return Err(e);
        }
    }

    if use_capture_pairs && matcher_cmd == "sequential_matcher" {
        let pairs = super::priors::capture_match_pairs(&manifest, &capture_priors);
        if pairs.is_empty() {
            emit_stage_log(app, "colmap", "[Studio] 未找到可补充的手机采集匹配对，保留顺序匹配结果".to_string());
        } else {
            let path = run_dir.join("capture-pairs.txt");
            emit_stage_log(app, "colmap", format!("[Studio] 由手机位姿与连接点补充 {} 对候选匹配", pairs.len()));
            let result = match std::fs::write(&path, pairs.join("\n") + "\n") {
                Ok(()) => {
                    let mut args = match_args.clone();
                    args[0] = "matches_importer".into();
                    args.extend(["--match_type".into(), "pairs".into(), "--match_list_path".into(),
                        path.to_string_lossy().into_owned()]);
                    run_step_command_with_colmap(manager, app, "colmap", colmap, &args, cancel_rx, Some(match_ctx)).await
                }
                Err(e) => Err(e.to_string()),
            };
            match result {
                Ok(true) => {}
                Ok(false) => {
                    update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None);
                    return Ok(None);
                }
                Err(e) => emit_stage_log(app, "colmap", format!("[Studio] 补充匹配不可用，继续使用顺序匹配结果：{e}")),
            }
        }
    }

    if let Some(plan) = &incremental {
        if let Some(excluded) = &plan.excluded_seed_list {
            emit_stage_log(app, "colmap", format!("[Studio] [{run_id}] 正在从续建起始模型移除已排除照片…"));
            let args = vec!["image_deleter".to_string(), "--input_path".to_string(), plan.seed_dir.to_string_lossy().to_string(),
                "--output_path".to_string(), plan.pruned_seed_dir.to_string_lossy().to_string(),
                "--image_names_path".to_string(), excluded.to_string_lossy().to_string()];
            match run_step_command_with_colmap(manager, app, "colmap", colmap, &args, cancel_rx, None).await {
                Ok(true) => {},
                Ok(false) => { update_geometry_run_status(project_dir, &run_id, "cancelled", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None); return Ok(None); },
                Err(error) => { update_geometry_run_status(project_dir, &run_id, "failed", img_count, 0, 0, Some(&manifest.manifest_sha256), None, None); return Err(error); }
            }
        }
    }

    emit_stage_log(
        app,
        "colmap",
        format!("[Studio] [{run_id}] 3/3 稀疏三维重建 · {}", if global {
            "全局式 global_mapper，完成后显示结果"
        } else { "增量式 mapper，已开启实时快照推送" }),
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
    let watcher_handle = (!global).then(|| tokio::spawn(async move {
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
    }));

    mapper_args.extend([
        "--database_path".to_string(),
        db_path.to_string_lossy().to_string(),
        "--image_path".to_string(),
        images_dir.to_string_lossy().to_string(),
        "--output_path".to_string(),
        sparse_dir.to_string_lossy().to_string(),
    ]);
    if !global {
        mapper_args.extend([
            "--Mapper.snapshot_path".to_string(),
            snapshots_dir.to_string_lossy().to_string(),
            "--Mapper.snapshot_frames_freq".to_string(),
            "5".to_string(),
        ]);
    }
    if let Some(plan) = &incremental {
        let seed = if plan.excluded_seed_list.is_some() { &plan.pruned_seed_dir } else { &plan.seed_dir };
        mapper_args.extend(["--input_path".to_string(), seed.to_string_lossy().to_string(),
            "--Mapper.image_list_path".to_string(), plan.image_list.to_string_lossy().to_string()]);
    }
    let mapper_ctx = ColmapPhaseCtx {
        project_id: project_id.clone(),
        run_id: run_id.clone(),
        phase: "mapper".to_string(),
        phase_label: "3/3 稀疏重建".to_string(),
        total_images: img_count,
        start_time,
        registered_count: registered_count.clone(),
        log_file: colmap_log_file.clone(),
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

    if let Some(handle) = watcher_handle { handle.abort(); }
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
        None, // Read actual registered camera models, including calibrated FULL_OPENCV groups.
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

#[cfg(test)]
mod camera_sharing_tests {
    use super::{calibrated_enough, share_camera_for_dimensions, wants_global, MapperType::*};

    #[test]
    fn automatic_mapper_checks_actual_colmap_focal_priors() {
        let db = rusqlite::Connection::open_in_memory().unwrap();
        assert!(!calibrated_enough(&db));
        db.execute_batch("CREATE TABLE cameras (prior_focal_length INTEGER);
            INSERT INTO cameras VALUES (0), (0), (1);").unwrap();
        assert!(!calibrated_enough(&db));
        db.execute_batch("INSERT INTO cameras VALUES (1);").unwrap();
        assert!(calibrated_enough(&db));
    }

    #[test]
    fn automatic_mapper_preserves_continuations_and_small_or_fisheye_datasets() {
        assert!(wants_global(Global, true, true, 120).is_err());
        assert!(!wants_global(Auto, true, true, 120).unwrap());
        assert!(!wants_global(Auto, false, true, 79).unwrap());
        assert!(!wants_global(Auto, false, false, 200).unwrap());
        assert!(wants_global(Auto, false, true, 80).unwrap());
        assert!(wants_global(Global, false, true, 4).unwrap());
        assert!(!wants_global(Incremental, false, true, 120).unwrap());
    }

    #[test]
    fn camera_sharing_accepts_uniform_sizes_and_separates_mixed_resolutions() {
        assert!(share_camera_for_dimensions([(5712, 4284); 265].into_iter()));
        let mixed = [(5712, 4284); 265].into_iter().chain([(4032, 3024); 149]);
        assert!(!share_camera_for_dimensions(mixed));
        assert!(!share_camera_for_dimensions(
            [(5712, 4284), (4284, 5712)].into_iter()
        ));
        assert!(!share_camera_for_dimensions(std::iter::empty()));
        assert!(!share_camera_for_dimensions([(0, 0)].into_iter()));
    }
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
