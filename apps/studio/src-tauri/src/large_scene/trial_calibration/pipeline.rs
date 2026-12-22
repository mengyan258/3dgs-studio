use super::*;

/// Execute the full sequential LS-P0-08 trial & VRAM calibration workflow inside
/// an isolated `training/ls_p0_trials/` directory without allocating formal versions.
#[cfg(feature = "brush-native")]
pub async fn run_large_scene_trials_and_calibration(
    trial_req: &LargeSceneTrialRequest,
    mut runner: IsolatedSessionRunner<'_>,
) -> Result<LargeSceneTrialReport, String> {
    let analysis_req = &trial_req.analysis_request;
    let ctx: LoadedLargeSceneContext = load_large_scene_context(analysis_req)?;
    let part_cfg = build_partition_config(analysis_req);
    let candidate_plan: CandidatePartitionPlan =
        build_candidate_partition_plan(&ctx.model, &ctx.split, &part_cfg, None)?;

    if candidate_plan.blocks.is_empty() {
        return Err("候选分块计划为空，无法启动试训".to_string());
    }

    let seq = TRIAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let epoch_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let trial_id = format!("trial_{epoch_ms}_{seq}");
    let trial_dir = ctx
        .project_dir
        .join("training")
        .join("ls_p0_trials")
        .join(&trial_id);
    std::fs::create_dir_all(&trial_dir)
        .map_err(|e| format!("创建隔离试训目录失败 ({}): {e}", trial_dir.display()))?;

    let mut warnings = ctx.extra_warnings.clone();
    let mut sampling_gaps = Vec::new();
    let gpu_probe_initial = probe_nvidia_gpu();
    if !gpu_probe_initial.nvidia_smi_ok {
        sampling_gaps.push(
            "未检测到可用的 nvidia-smi：无法直接读取显卡硬件物理总/剩余显存，已改用 CubeCL 分配统计与用户预算进行估计。"
                .to_string(),
        );
    }

    let block_res = trial_req
        .block_trial_max_resolution
        .unwrap_or(analysis_req.max_resolution);
    let block_splats = trial_req
        .block_trial_max_splats
        .unwrap_or(analysis_req.max_splats_per_block);
    let block_sh = trial_req
        .block_trial_sh_degree
        .unwrap_or(analysis_req.sh_degree);

    let effective_refine_every = if trial_req.block_trial_iterations
        / trial_req.block_refine_every.max(1)
        < 2
    {
        let adj = (trial_req.block_trial_iterations / 3).max(10);
        warnings.push(format!(
            "试训步数 {} 相对 refine_every={} 不足两轮增密，本次试训已将 --refine-every 调为 {} 以确保覆盖至少 2 轮增密。",
            trial_req.block_trial_iterations, trial_req.block_refine_every, adj
        ));
        adj
    } else {
        trial_req.block_refine_every
    };

    let global_eval_dir = if !ctx.split.eval_image_ids.is_empty() {
        let eval_dir = trial_dir.join("eval-reference-dataset");
        materialize_colmap_subset(&MaterializeSubsetRequest {
            role: DatasetRole::StandaloneEval,
            input_hash: &ctx.split.input_hash,
            model: &ctx.model,
            selected_image_ids: &ctx.split.eval_image_ids,
            src_images_dir: &ctx.src_images_dir,
            src_masks_dir: None,
            target_dir: &eval_dir,
            local_origin: None,
            max_seed_points: None,
            point_bounds: None,
        })?;
        Some(eval_dir)
    } else {
        sampling_gaps.push(
            "全局验证集为空（evalSplitEvery=0），试训无法报告独立验证视角 PSNR/SSIM 指标。"
                .to_string(),
        );
        None
    };

    let user_masks_dir_for_mat =
        materialize_user_masks_staging(&ctx, &trial_dir.join("user-masks-staging"))?;

    let mut runs = Vec::new();
    let mut last_device_info: Option<brush_engine::NativeDeviceInfo> = None;

    // 1. Optional ordinary full-scene baseline run (train-only + standalone eval).
    if trial_req.run_baseline {
        let base_dir = trial_dir.join("baseline-train-dataset");
        let base_manifest = materialize_colmap_subset(&MaterializeSubsetRequest {
            role: DatasetRole::Baseline,
            input_hash: &ctx.split.input_hash,
            model: &ctx.model,
            selected_image_ids: &ctx.split.train_image_ids,
            src_images_dir: &ctx.src_images_dir,
            src_masks_dir: user_masks_dir_for_mat.as_deref(),
            target_dir: &base_dir,
            local_origin: None,
            max_seed_points: None,
            point_bounds: None,
        })?;
        let probe = verify_brush_loader_matches_manifest(
            &ctx.model,
            &base_manifest,
            &ctx.split.eval_image_ids,
            block_res,
        )
        .await?;
        if !probe.warnings.is_empty() {
            warnings.extend(probe.warnings);
        }

        let (tel, state) = run_metered_trial_session(
            &mut runner,
            "baseline",
            "普通整场对照基线",
            None,
            format!("{trial_id}_baseline"),
            base_dir,
            global_eval_dir.clone(),
            trial_dir.join("baseline-checkpoints"),
            trial_dir.join("baseline.ply"),
            ctx.split.train_image_ids.len() as u32,
            ctx.split.eval_image_ids.len() as u32,
            trial_req.baseline_iterations,
            effective_refine_every,
            block_res,
            block_splats,
            block_sh,
            trial_req.sample_memory_every,
        )
        .await?;
        if last_device_info.is_none() {
            last_device_info = state.device;
        }
        runs.push(tel);
    }

    // 2. Global coarse model run (train-only, stratified seed subsampling).
    let coarse_ds_dir = trial_dir.join("coarse-train-dataset");
    let coarse_manifest = materialize_colmap_subset(&MaterializeSubsetRequest {
        role: DatasetRole::CoarseModel,
        input_hash: &ctx.split.input_hash,
        model: &ctx.model,
        selected_image_ids: &ctx.split.train_image_ids,
        src_images_dir: &ctx.src_images_dir,
        src_masks_dir: user_masks_dir_for_mat.as_deref(),
        target_dir: &coarse_ds_dir,
        local_origin: None,
        max_seed_points: Some(trial_req.coarse_max_seed_points),
        point_bounds: None,
    })?;
    let _ = verify_brush_loader_matches_manifest(
        &ctx.model,
        &coarse_manifest,
        &ctx.split.eval_image_ids,
        trial_req.coarse_max_resolution,
    )
    .await?;

    let coarse_ply_path = trial_dir.join("coarse.ply");
    let (coarse_tel, coarse_state) = run_metered_trial_session(
        &mut runner,
        "coarse",
        "全局粗模参考",
        None,
        format!("{trial_id}_coarse"),
        coarse_ds_dir,
        None,
        trial_dir.join("coarse-checkpoints"),
        coarse_ply_path.clone(),
        ctx.split.train_image_ids.len() as u32,
        0,
        trial_req.coarse_iterations,
        (trial_req.coarse_iterations / 3).max(20),
        trial_req.coarse_max_resolution,
        trial_req.coarse_max_splats,
        trial_req.coarse_sh_degree,
        trial_req.sample_memory_every,
    )
    .await?;
    if last_device_info.is_none() {
        last_device_info = coarse_state.device;
    }
    runs.push(coarse_tel);

    // Publish latest coarse PLY into isolated cache keyed by input_hash so LS-P0-07 preview reuses it.
    let latest_coarse_dir = ctx
        .project_dir
        .join("training")
        .join("ls_p0_trials")
        .join("latest_coarse")
        .join(&ctx.split.input_hash);
    if std::fs::create_dir_all(&latest_coarse_dir).is_ok() {
        let _ = std::fs::copy(&coarse_ply_path, latest_coarse_dir.join("coarse.ply"));
    }

    // 3. Recompute per-block supervision masks using the real coarse model.
    let coarse_gaussians = load_coarse_gaussians_from_ply(&coarse_ply_path)?;
    let sup_cfg = SupervisionConfig::default();
    let mut supervision_by_block: BTreeMap<String, BlockSupervisionSummary> = BTreeMap::new();
    let mut sup_mask_dirs: HashMap<String, PathBuf> = HashMap::new();

    for b in &candidate_plan.blocks {
        let mask_dir = trial_dir
            .join(format!("block_{}", b.block_id))
            .join("supervision-masks");
        let sum = generate_block_supervision(
            b,
            &ctx.model,
            &ctx.split,
            &coarse_gaussians,
            &ctx.user_masks_by_image_id,
            &mask_dir,
            &sup_cfg,
        )?;
        sup_mask_dirs.insert(b.block_id.clone(), mask_dir);
        supervision_by_block.insert(b.block_id.clone(), sum);
    }

    // 4. Sequentially run two independent block trials (heaviest block first).
    let mut block_order: Vec<usize> = (0..candidate_plan.blocks.len()).collect();
    block_order.sort_by(|&a, &b| {
        candidate_plan.blocks[b]
            .budget
            .relative_load_score
            .cmp(&candidate_plan.blocks[a].budget.relative_load_score)
            .then_with(|| {
                candidate_plan.blocks[a]
                    .block_id
                    .cmp(&candidate_plan.blocks[b].block_id)
            })
    });

    let mut block_telemetry_by_id: HashMap<String, TrialRunTelemetryDto> = HashMap::new();
    for &idx in block_order.iter().take(2) {
        let block = &candidate_plan.blocks[idx];
        let sup = supervision_by_block
            .get(&block.block_id)
            .ok_or_else(|| format!("缺少块 {} 的监督报告", block.block_id))?;
        let (trial_image_ids, trial_masks_dir): (Vec<u32>, Option<&Path>) = if !sup
            .retained_image_ids
            .is_empty()
        {
            (
                sup.retained_image_ids.clone(),
                sup_mask_dirs.get(&block.block_id).map(|p| p.as_path()),
            )
        } else {
            let any_non_black_user_mask = sup.views.iter().any(|v| v.user_mask_zero_ratio < 0.99);
            if block.train_image_ids.is_empty() || !any_non_black_user_mask {
                return Err(format!(
                    "块 {} 经粗模遮挡与用户遮罩精筛后无有效训练视角，请调整切面或关闭异常遮罩",
                    block.block_id
                ));
            }
            let msg = format!(
                    "粗模在块 {} 有效像素覆盖不足（保留 0/{} 视角），试训暂回退使用初筛视角清单并记为采样缺口",
                    block.block_id,
                    block.train_image_ids.len()
                );
            warnings.push(msg.clone());
            sampling_gaps.push(msg);
            (
                block.train_image_ids.clone(),
                user_masks_dir_for_mat.as_deref(),
            )
        };

        let block_root = trial_dir.join(format!("block_{}", block.block_id));
        let block_ds_dir = block_root.join("train-dataset");
        let local_xform = LocalOriginTransform::new(block.local_origin)?;
        let block_manifest = materialize_colmap_subset(&MaterializeSubsetRequest {
            role: DatasetRole::BlockTrain {
                block_id: block.block_id.clone(),
            },
            input_hash: &ctx.split.input_hash,
            model: &ctx.model,
            selected_image_ids: &trial_image_ids,
            src_images_dir: &ctx.src_images_dir,
            src_masks_dir: trial_masks_dir,
            target_dir: &block_ds_dir,
            local_origin: Some(local_xform),
            max_seed_points: None,
            point_bounds: Some((block.expanded_bounds.min, block.expanded_bounds.max)),
        })?;
        let probe = verify_brush_loader_matches_manifest(
            &ctx.model,
            &block_manifest,
            &ctx.split.eval_image_ids,
            block_res,
        )
        .await?;
        if !probe.warnings.is_empty() {
            warnings.extend(probe.warnings);
        }

        let block_eval_dir = if !ctx.split.eval_image_ids.is_empty() {
            let bed = block_root.join("eval-dataset");
            materialize_colmap_subset(&MaterializeSubsetRequest {
                role: DatasetRole::StandaloneEval,
                input_hash: &ctx.split.input_hash,
                model: &ctx.model,
                selected_image_ids: &ctx.split.eval_image_ids,
                src_images_dir: &ctx.src_images_dir,
                src_masks_dir: None,
                target_dir: &bed,
                local_origin: Some(local_xform),
                max_seed_points: None,
                point_bounds: None,
            })?;
            Some(bed)
        } else {
            None
        };

        let (btel, bstate) = run_metered_trial_session(
            &mut runner,
            "block",
            &format!("块 {} 独立试训", block.block_id),
            Some(block.block_id.clone()),
            format!("{trial_id}_block_{}", block.block_id),
            block_ds_dir,
            block_eval_dir,
            block_root.join("checkpoints"),
            block_root.join("point_cloud.ply"),
            trial_image_ids.len() as u32,
            ctx.split.eval_image_ids.len() as u32,
            trial_req.block_trial_iterations,
            effective_refine_every,
            block_res,
            block_splats,
            block_sh,
            trial_req.sample_memory_every,
        )
        .await?;
        if last_device_info.is_none() {
            last_device_info = bstate.device;
        }
        if !btel.warnings.is_empty() {
            warnings.extend(btel.warnings.clone());
        }
        block_telemetry_by_id.insert(block.block_id.clone(), btel.clone());
        runs.push(btel);
    }

    // 5. Build hardware budget summary & calibration fingerprint.
    let hw_summary = build_hardware_budget_summary(
        &gpu_probe_initial,
        last_device_info
            .as_ref()
            .and_then(|d| d.adapter_name.clone()),
        last_device_info
            .as_ref()
            .and_then(|d| d.adapter_backend.clone()),
        last_device_info
            .as_ref()
            .and_then(|d| d.driver_info.clone()),
        trial_req.user_vram_budget_mb,
    );
    let usable_vram_budget: Option<u64> = hw_summary
        .usable_vram_budget_bytes
        .as_deref()
        .and_then(|s| s.parse::<u64>().ok());
    let hardware_vram_known = hw_summary.budget_source == "nvidia-smi";

    let coarse_ply_sha256 =
        crate::large_scene::queue_store::verify_ls_ply_file(&coarse_ply_path)?.sha256;
    let cal_fp = compute_calibration_fingerprint(&hw_summary, &runs, &coarse_ply_sha256)?;

    // 6. Re-analyze plan with calibration fingerprint & calibrated per-block budgets.
    let mut calibrated_plan =
        build_candidate_partition_plan(&ctx.model, &ctx.split, &part_cfg, Some(&cal_fp))?;

    let mut budget_table = Vec::with_capacity(calibrated_plan.blocks.len());
    let mut block_diffs = Vec::with_capacity(calibrated_plan.blocks.len());

    for b in &mut calibrated_plan.blocks {
        let (_, est_disk_bytes) = estimate_block_disk_bytes(
            b.budget.max_splats,
            b.budget.sh_degree,
            &b.train_image_ids,
            &ctx.image_size_bytes_by_id,
        );
        let btel = block_telemetry_by_id.get(&b.block_id);
        let tested_splats = btel.map_or(0, |t| t.peak_splat_count);
        let measured_cubecl = btel
            .and_then(|t| t.cubecl_peak_reserved_bytes.as_deref())
            .and_then(|s| s.parse::<u64>().ok());
        let measured_vram_delta = btel
            .and_then(|t| t.device_vram_peak_delta_bytes.as_deref())
            .and_then(|s| s.parse::<u64>().ok());

        let (est_vram, fits_budget, confidence, notes) = if btel.is_some() {
            estimate_calibrated_peak_vram(
                tested_splats,
                measured_cubecl,
                measured_vram_delta,
                b.budget.max_splats,
                b.budget.sh_degree,
                usable_vram_budget,
                hardware_vram_known,
            )
        } else {
            (
                None,
                None,
                "uncalibrated".to_string(),
                "本块未纳入本轮试训对象".to_string(),
            )
        };

        let coverage_ratio = f64::from(tested_splats) / f64::from(b.budget.max_splats.max(1));
        if btel.is_some() && coverage_ratio < 0.70 {
            sampling_gaps.push(format!(
                "块 {} 试训峰值点数 {} 未接近目标上限 {}（覆盖 {:.1}%），未覆盖区间标为低置信度。",
                b.block_id,
                tested_splats,
                b.budget.max_splats,
                coverage_ratio * 100.0
            ));
        }

        b.budget.measured_peak_bytes = measured_vram_delta.or(measured_cubecl);
        b.budget.estimated_peak_bytes = est_vram;
        b.budget.confidence = confidence.clone();

        let retained_views = supervision_by_block
            .get(&b.block_id)
            .map_or(b.train_image_ids.len(), |s| s.retained_image_ids.len());
        let cand_block = candidate_plan
            .blocks
            .iter()
            .find(|cb| cb.block_id == b.block_id);

        budget_table.push(BlockCalibrationBudgetRowDto {
            block_id: b.block_id.clone(),
            target_max_splats: b.budget.max_splats,
            target_max_resolution: b.budget.max_resolution,
            target_sh_degree: b.budget.sh_degree,
            tested_upper_splats: tested_splats,
            coverage_ratio_of_target: coverage_ratio,
            measured_cubecl_peak_bytes: measured_cubecl.map(|v| v.to_string()),
            measured_vram_delta_bytes: measured_vram_delta.map(|v| v.to_string()),
            estimated_peak_vram_bytes: est_vram.map(|v| v.to_string()),
            estimated_disk_bytes: est_disk_bytes.to_string(),
            fits_budget,
            confidence: confidence.clone(),
            notes,
        });

        block_diffs.push(PlanBlockDiffDto {
            block_id: b.block_id.clone(),
            candidate_train_views: cand_block.map_or(0, |cb| cb.train_image_ids.len()),
            calibrated_retained_views: retained_views,
            candidate_estimated_vram_bytes: cand_block
                .and_then(|cb| cb.budget.estimated_peak_bytes)
                .map(|v| v.to_string()),
            calibrated_estimated_vram_bytes: est_vram.map(|v| v.to_string()),
            calibrated_confidence: confidence,
        });
    }

    calibrated_plan.plan_hash = compute_plan_hash(
        &ctx.split.input_hash,
        Some(&cal_fp),
        &part_cfg,
        calibrated_plan.auto_confirm_allowed,
        &calibrated_plan.blocks,
    )?;

    let mut diff_notes = Vec::new();
    if candidate_plan.plan_hash != calibrated_plan.plan_hash {
        diff_notes
            .push("计划已由粗模遮罩与试训显存峰值更新为待确认计划（未自动提高上限）。".to_string());
    }
    if hw_summary.budget_source == "cubecl-only" {
        sampling_gaps.push(
            "硬件可用显存未知，预算表中 fitsBudget 为 null；请在配置中填写参考显存上限或使用 NVIDIA 驱动探测。"
                .to_string(),
        );
    }

    let plan_diff = PlanDiffSummaryDto {
        candidate_plan_hash: candidate_plan.plan_hash.clone(),
        calibrated_plan_hash: calibrated_plan.plan_hash.clone(),
        calibration_fingerprint: cal_fp.clone(),
        mask_source_before: "sparse-proxy".to_string(),
        mask_source_after: "coarse-model".to_string(),
        block_diffs,
        notes: diff_notes,
    };

    let calibrated_analysis = build_analysis_dto_from_parts(
        analysis_req.request_id.clone(),
        analysis_req,
        &ctx,
        &calibrated_plan,
        &supervision_by_block,
        "coarse-model".to_string(),
        Some(&trial_dir),
        warnings.clone(),
    );

    let report_path = trial_dir.join("trial_report.json");
    let report = LargeSceneTrialReport {
        trial_id,
        trial_dir: trial_dir.to_string_lossy().to_string(),
        report_path: report_path.to_string_lossy().to_string(),
        input_hash: ctx.split.input_hash,
        calibration_fingerprint: cal_fp,
        coarse_ply_sha256,
        hardware: hw_summary,
        runs,
        budget_table,
        sampling_gaps,
        plan_diff,
        calibrated_analysis,
        warnings,
    };

    let report_json =
        serde_json::to_string_pretty(&report).map_err(|e| format!("序列化试训报告失败: {e}"))?;
    std::fs::write(&report_path, report_json)
        .map_err(|e| format!("写入试训报告失败 ({}): {e}", report_path.display()))?;

    Ok(report)
}

#[cfg(feature = "brush-native")]
fn materialize_user_masks_staging(
    ctx: &LoadedLargeSceneContext,
    staging_dir: &Path,
) -> Result<Option<PathBuf>, String> {
    if ctx.user_masks_by_image_id.is_empty() {
        return Ok(None);
    }
    std::fs::create_dir_all(staging_dir).map_err(|e| format!("创建用户 Mask 暂存目录失败: {e}"))?;
    for img in &ctx.model.images {
        if let Some(src_mask) = ctx.user_masks_by_image_id.get(&img.image_id) {
            let rel = Path::new(&img.name);
            let stem = rel.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
            let mut dst = staging_dir.to_path_buf();
            if let Some(parent) = rel.parent() {
                if !parent.as_os_str().is_empty() {
                    dst = dst.join(parent);
                }
            }
            dst = dst.join(format!("{stem}.png"));
            if let Some(p) = dst.parent() {
                std::fs::create_dir_all(p).map_err(|e| format!("创建 Mask 子目录失败: {e}"))?;
            }
            if std::fs::hard_link(src_mask, &dst).is_err() {
                std::fs::copy(src_mask, &dst).map_err(|e| format!("复制用户 Mask 失败: {e}"))?;
            }
        }
    }
    Ok(Some(staging_dir.to_path_buf()))
}
