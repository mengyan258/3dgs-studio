use super::*;

/// Create or return an idempotent confirmed LS version & parent run (`LS-P1-01`).
/// Verifies current geometry/images/masks match `expected_input_hash` before allocating
/// any version number.
pub fn prepare_or_get_confirmed_parent_run(
    req: &LsStartQueueRequest,
) -> Result<(LsQueueSnapshotDto, LsPersistedPlan, bool), String> {
    let project_dir = PathBuf::from(&req.analysis_request.project_dir);
    if !project_dir.is_dir() {
        return Err(format!("项目目录不存在: {}", project_dir.display()));
    }
    if req.target_iterations_per_block == 0 {
        return Err("每块目标步数必须大于 0".to_string());
    }

    // 1. Idempotent check on `client_request_id` before any verification/allocation.
    {
        let conn = open_project_db(&project_dir)?;
        let existing_run_id: Option<String> = conn
            .query_row(
                "SELECT run_id FROM ls_parent_runs WHERE client_request_id = ?1",
                params![&req.client_request_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("查询重复启动请求失败: {e}"))?;
        if let Some(run_id) = existing_run_id {
            let snap = load_ls_queue_snapshot(&project_dir, &run_id)?;
            let plan = load_ls_persisted_plan(&project_dir, &run_id)?;
            return Ok((snap, plan, false));
        }
    }

    // 2. Re-verify input fingerprint & plan hash before allocating version_NNN.
    let ctx: LoadedLargeSceneContext = load_large_scene_context(&req.analysis_request)?;
    if ctx.split.input_hash != req.expected_input_hash {
        return Err(format!(
            "输入数据或几何/Mask 已发生变更（当前指纹 {}，计划要求 {}），已拒绝启动，请重新分析。",
            &ctx.split.input_hash[..12.min(ctx.split.input_hash.len())],
            &req.expected_input_hash[..12.min(req.expected_input_hash.len())]
        ));
    }

    let part_cfg =
        crate::large_scene::analysis_preview::build_partition_config(&req.analysis_request);
    let mut plan = build_candidate_partition_plan(&ctx.model, &ctx.split, &part_cfg, None)?;
    if !plan.auto_confirm_allowed {
        return Err("当前分块计划存在阻塞性共视或观测警告，禁止确认启动队列".to_string());
    }
    let latest_coarse_path = crate::large_scene::trial_confirmation::confirm_trial(
        &ctx.project_dir,
        req,
        &part_cfg,
        &mut plan,
    )?;

    // Compute per-block supervision masks (using real coarse.ply if present, else sparse-proxy fallback).
    let coarse_gaussians = if let Some(ref cp) = latest_coarse_path {
        load_coarse_gaussians_from_ply(cp)?
    } else {
        let b = crate::large_scene::analysis_preview::compute_scene_bounds(&plan);
        let span = (b.max[0] - b.min[0])
            .max(b.max[1] - b.min[1])
            .max(b.max[2] - b.min[2])
            .max(1.0);
        let density_factor = (2000.0 / (ctx.model.points3d.len().max(1) as f64))
            .sqrt()
            .clamp(1.0, 12.0);
        let rad = (span * 0.015 * density_factor).clamp(0.03, span * 0.25);
        ctx.model
            .points3d
            .iter()
            .take(80_000)
            .map(|p| crate::large_scene::block_supervision::CoarseGaussian {
                xyz: p.xyz,
                radius: rad,
                opacity: 0.9,
            })
            .collect()
    };

    // 3. Allocate unique version_NNN and run_NNN shared across normal + LS versions.
    let (version_id, version_name, run_dir, model_dir) =
        allocate_next_training_version(&project_dir)?;
    let run_id = run_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run_001")
        .to_string();

    let setup_res: Result<LsPersistedPlan, String> = (|| {
        // Freeze global input dataset once under `models/version_NNN/input-dataset/`
        let frozen_dir = model_dir.join("input-dataset");
        let all_registered: Vec<u32> = ctx.model.images.iter().map(|i| i.image_id).collect();
        let staging_user_masks = run_dir.join("user-masks-staging");
        if !ctx.user_masks_by_image_id.is_empty() {
            std::fs::create_dir_all(&staging_user_masks)
                .map_err(|e| format!("创建用户 Mask 冻结目录失败: {e}"))?;
            for img in &ctx.model.images {
                if let Some(src_mask) = ctx.user_masks_by_image_id.get(&img.image_id) {
                    let rel = Path::new(&img.name);
                    let stem = rel.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
                    let mut dst = staging_user_masks.clone();
                    if let Some(parent) = rel.parent() {
                        if !parent.as_os_str().is_empty() {
                            dst = dst.join(parent);
                        }
                    }
                    dst = dst.join(format!("{stem}.png"));
                    if let Some(p) = dst.parent() {
                        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                    }
                    std::fs::copy(src_mask, &dst).map_err(|e| e.to_string())?;
                }
            }
        }
        crate::large_scene::dataset_materializer::freeze_colmap_subset(
            &MaterializeSubsetRequest {
                role: DatasetRole::Baseline,
                input_hash: &ctx.split.input_hash,
                model: &ctx.model,
                selected_image_ids: &all_registered,
                src_images_dir: &ctx.src_images_dir,
                src_masks_dir: (!ctx.user_masks_by_image_id.is_empty())
                    .then_some(staging_user_masks.as_path()),
                target_dir: &frozen_dir,
                local_origin: None,
                max_seed_points: None,
                point_bounds: None,
            },
        )?;
        let _ = std::fs::remove_dir_all(&staging_user_masks);

        // Copy coarse model if available
        if let Some(ref cp) = latest_coarse_path {
            std::fs::copy(cp, run_dir.join("coarse.ply"))
                .map_err(|e| format!("复制已确认粗模失败：{e}"))?;
        }

        let sup_cfg = SupervisionConfig::default();
        let mut confirmed_blocks = Vec::with_capacity(plan.blocks.len());
        for (order_idx, b) in plan.blocks.iter().enumerate() {
            let b_root = block_root_dir(&run_dir, &b.block_id);
            let sup_masks_dir = b_root.join("masks");
            let sup = generate_block_supervision(
                b,
                &ctx.model,
                &ctx.split,
                &coarse_gaussians,
                &ctx.user_masks_by_image_id,
                &sup_masks_dir,
                &sup_cfg,
            )?;
            let retained_ids = sup.retained_image_ids;
            if retained_ids.is_empty() {
                return Err(format!("块 {} 无可用训练视角", b.block_id));
            }
            let local_xform = LocalOriginTransform::new(b.local_origin)?;
            let train_ds_dir = b_root.join("train-dataset");
            materialize_colmap_subset(&MaterializeSubsetRequest {
                role: DatasetRole::BlockTrain {
                    block_id: b.block_id.clone(),
                },
                input_hash: &ctx.split.input_hash,
                model: &ctx.model,
                selected_image_ids: &retained_ids,
                src_images_dir: &frozen_dir.join("images"),
                src_masks_dir: Some(sup_masks_dir.as_path()),
                target_dir: &train_ds_dir,
                local_origin: Some(local_xform),
                max_seed_points: None,
                point_bounds: Some((b.expanded_bounds.min, b.expanded_bounds.max)),
            })?;
            if !ctx.split.eval_image_ids.is_empty() {
                let eval_ds_dir = b_root.join("eval-dataset");
                materialize_colmap_subset(&MaterializeSubsetRequest {
                    role: DatasetRole::StandaloneEval,
                    input_hash: &ctx.split.input_hash,
                    model: &ctx.model,
                    selected_image_ids: &ctx.split.eval_image_ids,
                    src_images_dir: &frozen_dir.join("images"),
                    src_masks_dir: None,
                    target_dir: &eval_ds_dir,
                    local_origin: Some(local_xform),
                    max_seed_points: None,
                    point_bounds: None,
                })?;
            }
            std::fs::create_dir_all(b_root.join("attempts"))
                .map_err(|e| format!("创建块尝试目录失败: {e}"))?;

            confirmed_blocks.push(LsConfirmedBlockSpec {
                block_id: b.block_id.clone(),
                order_index: order_idx,
                core_min: b.core_bounds.bounds.min,
                core_max: b.core_bounds.bounds.max,
                core_closed_max: b.core_bounds.closed_max,
                expanded_min: b.expanded_bounds.min,
                expanded_max: b.expanded_bounds.max,
                local_origin: b.local_origin,
                retained_image_ids: retained_ids,
                max_splats: b.budget.max_splats,
                max_resolution: b.budget.max_resolution,
                sh_degree: b.budget.sh_degree,
            });
        }

        let persisted = LsPersistedPlan {
            schema_version: plan.schema_version,
            algorithm_version: plan.algorithm_version.clone(),
            geometry_run_id: ctx.geometry_run_id.clone(),
            mask_set_id: ctx.mask_set_id.clone(),
            input_hash: ctx.split.input_hash.clone(),
            plan_hash: req.expected_plan_hash.clone(),
            calibration_fingerprint: plan.calibration_fingerprint.clone(),
            eval_split_every: req.analysis_request.eval_split_every,
            seed: req.analysis_request.seed,
            target_iterations: req.target_iterations_per_block,
            eval_image_ids: ctx.split.eval_image_ids.clone(),
            blocks: confirmed_blocks,
        };

        let plan_json = serde_json::to_string_pretty(&persisted)
            .map_err(|e| format!("序列化确认计划失败: {e}"))?;
        std::fs::write(run_dir.join("plan.json"), &plan_json)
            .map_err(|e| format!("写入 plan.json 失败: {e}"))?;
        std::fs::write(model_dir.join("plan.json"), &plan_json)
            .map_err(|e| format!("写入版本 plan.json 失败: {e}"))?;

        let now = now_iso();
        let mut conn = open_project_db(&project_dir)?;
        let tx = conn
            .transaction()
            .map_err(|e| format!("开启大场景入库事务失败: {e}"))?;
        tx.execute(
            "INSERT INTO ls_versions (
                version_id, version_name, geometry_run_id, mask_set_id, input_hash, plan_hash,
                calibration_fingerprint, frozen_dir, plan_json, status, published_revision_id, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'confirmed', NULL, ?10, ?10)",
            params![
                &version_id,
                &version_name,
                &persisted.geometry_run_id,
                &persisted.mask_set_id,
                &persisted.input_hash,
                &persisted.plan_hash,
                &persisted.calibration_fingerprint,
                frozen_dir.to_string_lossy().to_string(),
                &plan_json,
                &now
            ],
        )
        .map_err(|e| format!("写入 ls_versions 失败: {e}"))?;

        tx.execute(
            "INSERT INTO ls_parent_runs (
                run_id, version_id, plan_hash, input_hash, client_request_id, run_dir,
                status, current_block_id, last_event_seq, target_iterations, error_message, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'preparing', NULL, 0, ?7, NULL, ?8, ?8)",
            params![
                &run_id,
                &version_id,
                &persisted.plan_hash,
                &persisted.input_hash,
                &req.client_request_id,
                run_dir.to_string_lossy().to_string(),
                i64::from(persisted.target_iterations),
                &now
            ],
        )
        .map_err(|e| format!("写入 ls_parent_runs 失败: {e}"))?;

        for b in &persisted.blocks {
            tx.execute(
                "INSERT INTO ls_block_states (
                    run_id, block_id, order_index, status, latest_attempt, completed_iter, recoverable_iter,
                    target_iterations, effective_max_splats, effective_max_resolution, effective_sh_degree,
                    final_ply_path, final_ply_sha256, final_splat_count, error_stage, error_message, updated_at
                 ) VALUES (?1, ?2, ?3, 'pending', 0, 0, 0, ?4, ?5, ?6, ?7, NULL, NULL, NULL, NULL, NULL, ?8)",
                params![
                    &run_id,
                    &b.block_id,
                    b.order_index as i64,
                    i64::from(persisted.target_iterations),
                    i64::from(b.max_splats),
                    i64::from(b.max_resolution),
                    i64::from(b.sh_degree),
                    &now
                ],
            )
            .map_err(|e| format!("写入 ls_block_states 失败: {e}"))?;
        }
        tx.commit()
            .map_err(|e| format!("提交大场景版本事务失败: {e}"))?;
        Ok(persisted)
    })();

    let persisted = match setup_res {
        Ok(p) => p,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&run_dir);
            let _ = std::fs::remove_dir_all(&model_dir);
            return Err(err);
        }
    };

    let snap = load_ls_queue_snapshot(&project_dir, &run_id)?;
    Ok((snap, persisted, true))
}
