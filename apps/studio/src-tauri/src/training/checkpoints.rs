use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::dataset::{read_train_config_map, PreparedTrainingWorkspace};
use super::types::{TrainingCheckpointDto, TrainingCheckpointRef};
use crate::ply_processor::{parse_ply_header, PlyFormat};

fn numbered_name(name: &str, prefix: &str, suffix: &str) -> Option<u32> {
    let number = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    if number.is_empty() || !number.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    number.parse().ok()
}

fn checkpoint_path(project: &Path, selection: &TrainingCheckpointRef) -> Result<PathBuf, String> {
    if numbered_name(&selection.run_id, "run_", "").is_none()
        || numbered_name(&selection.file_name, "export_", ".ply").is_none()
    {
        return Err("无效的训练检查点名称".into());
    }
    let training = project
        .join("training")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let run = training.join(&selection.run_id);
    let file = run
        .join("checkpoints")
        .join(&selection.file_name);
    if !file.exists() {
        let config = read_train_config_map(&run)?;
        let step = numbered_name(&selection.file_name, "export_", ".ply").unwrap();
        if matches!(config.get("status").and_then(Value::as_str), Some("completed" | "cancelled"))
            && config.get("totalSteps").and_then(Value::as_u64) == Some(u64::from(step))
        {
            let version = config.get("versionId").and_then(Value::as_str)
                .filter(|name| numbered_name(name, "version_", "").is_some())
                .ok_or("原模型版本名称无效")?;
            let models = project.join("models").canonicalize().map_err(|e| e.to_string())?;
            let path = models.join(version).join("point_cloud.ply")
                .canonicalize().map_err(|e| e.to_string())?;
            if path.starts_with(&models) {
                return Ok(path);
            }
        }
    }
    let path = file
        .canonicalize()
        .map_err(|e| format!("检查点不存在: {e}"))?;
    if !path.starts_with(&training) {
        return Err("检查点必须位于当前项目的 training 目录内".into());
    }
    Ok(path)
}

fn inspect_checkpoint(path: &Path) -> Result<(u64, u64), String> {
    let header = parse_ply_header(&path.to_string_lossy())?;
    if !matches!(header.format, PlyFormat::BinaryLittleEndian)
        || header.vertex_count == 0
        || header.opacity_idx.is_none()
        || header.scale_idx.is_none()
        || header.rot_idx.is_none()
        || !(0..3).all(|i| header.prop_names.contains(&format!("f_dc_{i}")))
    {
        return Err("检查点必须包含完整的二进制高斯参数".into());
    }
    let stride: u64 = header.prop_sizes.iter().map(|&n| n as u64).sum();
    let expected = (header.vertex_count as u64)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(header.header_byte_len as u64))
        .ok_or("检查点大小溢出")?;
    if expected != header.file_size_bytes {
        return Err("检查点数据不完整，可能尚未写完或已损坏".into());
    }
    Ok((header.vertex_count as u64, header.file_size_bytes))
}

pub(super) fn stage_resume_ply(source: &Path, target: &Path) -> Result<(), String> {
    let staging = target.with_extension("resume-tmp");
    if staging.exists() {
        std::fs::remove_file(&staging).map_err(|e| e.to_string())?;
    }
    let result = std::fs::hard_link(source, &staging)
        .or_else(|_| std::fs::copy(source, &staging).map(|_| ()))
        .and_then(|_| std::fs::rename(&staging, target));
    let _ = std::fs::remove_file(&staging);
    result.map_err(|error| error.to_string())
}

pub fn list_training_checkpoints(project: &Path) -> Result<Vec<TrainingCheckpointDto>, String> {
    let mut checkpoints = Vec::new();
    let training = project.join("training");
    if !training.is_dir() {
        return Ok(checkpoints);
    }
    for entry in std::fs::read_dir(&training).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let run_id = entry.file_name().to_string_lossy().into_owned();
        if numbered_name(&run_id, "run_", "").is_none() {
            continue;
        }
        let Ok(config) = read_train_config_map(&entry.path()) else {
            continue;
        };
        if config.get("engine").and_then(Value::as_str) != Some("brush-native") {
            continue;
        }
        let Some(resolved) = config.get("resolvedBrushConfig") else {
            continue;
        };
        let number = |key: &str| resolved.get(key).and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok());
        let Some(total) = number("total-train-iters") else {
            continue;
        };
        if number("lod-levels").unwrap_or(0) != 0 {
            continue;
        }
        let mut files: Vec<_> = std::fs::read_dir(entry.path().join("checkpoints"))
            .into_iter().flatten().flatten()
            .map(|file| file.file_name().to_string_lossy().into_owned())
            .collect();
        if matches!(config.get("status").and_then(Value::as_str), Some("completed" | "cancelled")) {
            if let Some(step) = config.get("totalSteps").and_then(Value::as_u64) {
                files.push(format!("export_{step}.ply"));
            }
        }
        for file_name in files {
            let Some(iteration) = numbered_name(&file_name, "export_", ".ply") else {
                continue;
            };
            if iteration == 0 {
                continue;
            }
            let selection = TrainingCheckpointRef {
                run_id: run_id.clone(),
                file_name: file_name.clone(),
            };
            let Ok(path) = checkpoint_path(project, &selection) else {
                continue;
            };
            let Ok((splat_count, file_size_bytes)) = inspect_checkpoint(&path) else {
                continue;
            };
            checkpoints.push(TrainingCheckpointDto {
                run_id: run_id.clone(),
                version_id: config.get("versionId").and_then(Value::as_str).unwrap_or(&run_id).to_owned(),
                file_name,
                version_name: config
                    .get("versionName")
                    .and_then(Value::as_str)
                    .unwrap_or(&run_id)
                    .to_owned(),
                iteration,
                total_iterations: total,
                max_splats: number("max-splats").filter(|&n| n != u32::MAX).unwrap_or(0),
                max_resolution: number("max-resolution").unwrap_or(1920),
                sh_degree: number("sh-degree").unwrap_or(3),
                eval_every: number("eval-every").unwrap_or(1000),
                eval_split_every: number("eval-split-every").unwrap_or(0),
                gpu_memory_error: config.get("errorStage").and_then(Value::as_str) == Some("gpu_memory"),
                splat_count,
                file_size_bytes,
            });
        }
    }
    checkpoints.sort_by_key(|item| std::cmp::Reverse((
        numbered_name(&item.run_id, "run_", "").unwrap_or_default(), item.iteration,
    )));
    Ok(checkpoints)
}

pub fn prepare_checkpoint_resume(
    project: &Path,
    selection: &TrainingCheckpointRef,
    total_iterations: u32,
    max_splats: Option<u32>,
) -> Result<(PreparedTrainingWorkspace, Value, u32), String> {
    let checkpoint = checkpoint_path(project, selection)?;
    let (splat_count, _) = inspect_checkpoint(&checkpoint)?;
    if max_splats.is_some_and(|limit| u64::from(limit) < splat_count) {
        return Err(format!("续训高斯上限不能小于检查点已有的 {splat_count} 个高斯"));
    }
    let iteration = numbered_name(&selection.file_name, "export_", ".ply").unwrap();
    if iteration == 0 || total_iterations <= iteration {
        return Err(format!("目标总步数必须大于检查点步数 {iteration}"));
    }
    let run_dir = project
        .join("training")
        .join(&selection.run_id)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let config = read_train_config_map(&run_dir)?;
    if config.get("engine").and_then(Value::as_str) != Some("brush-native") {
        return Err("只能继续 brush-native 的训练检查点".into());
    }
    let mut resolved = config
        .get("resolvedBrushConfig")
        .cloned()
        .ok_or("缺少原训练配置，无法安全继续")?;
    if resolved
        .get("lod-levels")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        != 0
    {
        return Err("暂不支持从 LOD 训练检查点继续".into());
    }
    if resolved
        .get("max-splats")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        < splat_count
    {
        return Err("原训练的高斯数量上限小于检查点点数".into());
    }
    let version_id = config
        .get("versionId")
        .and_then(Value::as_str)
        .ok_or("缺少原模型版本")?;
    if numbered_name(version_id, "version_", "").is_none() {
        return Err("原模型版本名称无效".into());
    }
    let models = project
        .join("models")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let source = models
        .join(version_id)
        .join("input-dataset")
        .canonicalize()
        .map_err(|e| format!("原训练输入快照不存在: {e}"))?;
    if !source.starts_with(&models) {
        return Err("原训练输入不在当前项目中".into());
    }
    let geometry_run_id = config
        .get("geometryRunId")
        .and_then(Value::as_str)
        .ok_or("缺少原几何版本")?
        .to_owned();
    let geometry_engine = config
        .get("geometryEngine")
        .and_then(Value::as_str)
        .unwrap_or("colmap")
        .to_owned();
    let mask_set_id = config
        .get("maskSetId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut summary = config
        .get("datasetSummary")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !summary.is_object() {
        summary = json!({});
    }
    resolved["subsample-points"] = Value::Null; // Never thin an already trained model.
    if let Some(limit) = max_splats {
        resolved["max-splats"] = json!(limit);
    }
    let version_name = config.get("versionName").and_then(Value::as_str).unwrap_or(version_id).to_owned();
    let model_dir = models.join(version_id);
    crate::scene_store::SceneStore::default()
        .preserve_path_if_referenced(&model_dir.join("point_cloud.ply"))?;
    let input_dataset_dir = source;
    let checkpoint_dir = run_dir.join("checkpoints");
    let retained = checkpoint_dir.join(&selection.file_name);
    if !retained.exists() {
        std::fs::create_dir_all(&checkpoint_dir).map_err(|e| e.to_string())?;
        stage_resume_ply(&checkpoint, &retained)?;
    }
    stage_resume_ply(&retained, &input_dataset_dir.join("init.ply"))?;
    summary["inputDatasetDir"] = json!(input_dataset_dir);
    summary["resumedFrom"] = json!({"runId": selection.run_id, "checkpoint": selection.file_name,
        "iteration": iteration, "mode": "ply-warm-start"});
    Ok((
        PreparedTrainingWorkspace {
            project_dir: project.to_path_buf(),
            version_id: version_id.to_owned(),
            version_name,
            run_dir,
            ply_path: model_dir.join("point_cloud.ply"),
            model_dir,
            input_dataset_dir,
            geometry_run_id,
            geometry_engine,
            mask_set_id,
            dataset_summary_json: serde_json::to_string(&summary).ok(),
            dataset_summary_val: summary,
        },
        resolved,
        iteration,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn fixture() -> Fixture {
        let root = std::env::temp_dir().join(format!(
            "brush_checkpoint_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let run = root.join("training/run_003");
        let input = root.join("models/version_003/input-dataset");
        std::fs::create_dir_all(run.join("checkpoints")).unwrap();
        std::fs::create_dir_all(input.join("images")).unwrap();
        std::fs::create_dir_all(input.join("masks")).unwrap();
        std::fs::write(input.join("images/frozen.png"), b"original image").unwrap();
        std::fs::write(input.join("masks/frozen.png"), b"original mask").unwrap();
        std::fs::write(input.join("transforms.json"), b"frozen cameras").unwrap();
        std::fs::write(run.join("train_config.json"), serde_json::to_vec(&json!({
            "engine": "brush-native", "versionId": "version_003", "versionName": "V3",
            "geometryRunId": "old_geometry", "geometryEngine": "colmap", "maskSetId": "old_masks",
            "datasetSummary": {"imageCount": 1},
            "resolvedBrushConfig": {"total-train-iters": 30000, "max-splats": 100, "lod-levels": 0,
                "subsample-points": 2}
        })).unwrap()).unwrap();
        let names = [
            "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
            "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ];
        let mut header = "ply\nformat binary_little_endian 1.0\nelement vertex 2\n".to_owned();
        for name in names {
            header.push_str(&format!("property float {name}\n"));
        }
        header.push_str("end_header\n");
        let mut bytes = header.into_bytes();
        bytes.extend_from_slice(&vec![0; names.len() * 4 * 2]);
        std::fs::write(run.join("checkpoints/export_10000.ply"), &bytes).unwrap();
        std::fs::write(run.join("checkpoints/export_05000.ply"), &bytes).unwrap();
        // Incomplete writes must never be offered as resumable checkpoints.
        std::fs::write(
            run.join("checkpoints/export_15000.ply"),
            &bytes[..bytes.len() - 4],
        )
        .unwrap();
        Fixture(root)
    }
    fn selection() -> TrainingCheckpointRef {
        TrainingCheckpointRef {
            run_id: "run_003".into(),
            file_name: "export_10000.ply".into(),
        }
    }

    #[test]
    fn checkpoint_list_skips_truncated_files_and_orders_latest_first() {
        let f = fixture();
        let checkpoints = list_training_checkpoints(&f.0).unwrap();
        assert_eq!(checkpoints.len(), 2);
        assert_eq!(checkpoints[0].iteration, 10000);
        assert_eq!(checkpoints[0].splat_count, 2);
        assert_eq!(checkpoints[1].iteration, 5000);
    }

    #[test]
    fn failed_run_offers_latest_valid_autosave_and_effective_limits() {
        let f = fixture();
        let run = f.0.join("training/run_003");
        let mut cfg = read_train_config_map(&run).unwrap();
        cfg.insert("status".into(), json!("failed"));
        cfg.insert("errorStage".into(), json!("gpu_memory"));
        cfg.get_mut("resolvedBrushConfig").unwrap()["max-resolution"] = json!(1280);
        std::fs::write(run.join("train_config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let latest = &list_training_checkpoints(&f.0).unwrap()[0];
        assert_eq!(latest.version_id, "version_003");
        assert_eq!(latest.iteration, 10000);
        assert!(latest.gpu_memory_error);
        assert_eq!((latest.max_splats, latest.max_resolution), (100, 1280));
        let (_, _, start) = prepare_checkpoint_resume(&f.0, &selection(), 30000, Some(100)).unwrap();
        assert_eq!(start, latest.iteration);
    }

    #[test]
    fn completed_model_can_continue_in_place_without_a_checkpoint() {
        let f = fixture();
        let run = f.0.join("training/run_003");
        let model = f.0.join("models/version_003/point_cloud.ply");
        std::fs::rename(run.join("checkpoints/export_10000.ply"), &model).unwrap();
        std::fs::remove_dir_all(run.join("checkpoints")).unwrap();
        let config_path = run.join("train_config.json");
        let mut config: Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["status"] = json!("completed");
        config["totalSteps"] = json!(10000);
        std::fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();

        let list = list_training_checkpoints(&f.0).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].iteration, 10000);
        let (workspace, _, start) = prepare_checkpoint_resume(&f.0, &selection(), 11000, None).unwrap();
        assert_eq!(start, 10000);
        assert_eq!(workspace.ply_path, model.canonicalize().unwrap());
        assert!(run.join("checkpoints/export_10000.ply").is_file());
    }

    #[test]
    fn checkpoint_resume_preserves_source_and_uses_frozen_inputs() {
        let f = fixture();
        let original = f.0.join("training/run_003/checkpoints/export_10000.ply");
        let bytes = std::fs::read(&original).unwrap();
        // Even an orphan run directory must not be reused/overwritten.
        std::fs::create_dir_all(f.0.join("training/run_001")).unwrap();
        let (ws, config, iter) = prepare_checkpoint_resume(&f.0, &selection(), 30000, Some(2)).unwrap();
        assert_eq!(iter, 10000);
        assert_eq!(ws.run_dir, f.0.join("training/run_003").canonicalize().unwrap());
        assert_eq!(ws.version_id, "version_003");
        assert_eq!(ws.geometry_run_id, "old_geometry");
        assert_eq!(ws.mask_set_id.as_deref(), Some("old_masks"));
        assert_eq!(
            std::fs::read(ws.input_dataset_dir.join("init.ply")).unwrap(),
            bytes
        );
        assert_eq!(std::fs::read(&original).unwrap(), bytes);
        assert_eq!(
            std::fs::read(ws.input_dataset_dir.join("images/frozen.png")).unwrap(),
            b"original image"
        );
        assert_eq!(
            std::fs::read(ws.input_dataset_dir.join("masks/frozen.png")).unwrap(),
            b"original mask"
        );
        assert!(config["subsample-points"].is_null());
        assert_eq!(config["max-splats"], 2);
        assert_eq!(ws.dataset_summary_val["resumedFrom"]["iteration"], 10000);
    }

    #[test]
    fn checkpoint_resume_rejects_traversal_and_completed_target_before_allocation() {
        let f = fixture();
        let mut bad = selection();
        bad.run_id = "../run_003".into();
        assert!(prepare_checkpoint_resume(&f.0, &bad, 30000, None).is_err());
        bad = selection();
        bad.file_name = "../export_10000.ply".into();
        assert!(prepare_checkpoint_resume(&f.0, &bad, 30000, None).is_err());
        assert!(prepare_checkpoint_resume(&f.0, &selection(), 10000, None).is_err());
        assert!(prepare_checkpoint_resume(&f.0, &selection(), 30000, Some(1)).is_err());
        assert!(!f.0.join("project.db").exists());
    }
}
