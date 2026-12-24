use crate::env_detector::{sha256_bytes, sha256_file, validate_ascii_path};
use crate::masks::materialize_training_input_dataset;
use crate::ply_processor::inspect_ply_bounds;
use crate::project_store::{
    allocate_next_training_version, get_project_setting, open_project_db, register_model_version,
};
use crate::reconstruction::resolve_geometry_run_dataset_dir;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const VENDOR_MANIFEST_RAW: &str = include_str!("../../vendor/VENDOR_MANIFEST.json");
const CARGO_LOCK_BYTES: &[u8] = include_bytes!("../../Cargo.lock");

static CARGO_LOCK_SHA256: OnceLock<String> = OnceLock::new();
static VENDOR_MANIFEST_VAL: OnceLock<Value> = OnceLock::new();

pub fn cargo_lock_sha256() -> &'static str {
    CARGO_LOCK_SHA256
        .get_or_init(|| sha256_bytes(CARGO_LOCK_BYTES))
        .as_str()
}

pub fn vendor_manifest() -> &'static Value {
    VENDOR_MANIFEST_VAL
        .get_or_init(|| serde_json::from_str(VENDOR_MANIFEST_RAW).unwrap_or(Value::Null))
}

pub fn native_brush_version() -> &'static str {
    vendor_manifest()
        .pointer("/vendors/brush/forkTag")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
}

pub fn native_build_provenance() -> Value {
    let manifest = vendor_manifest();
    let brush_commit = manifest
        .pointer("/vendors/brush/upstreamCommit")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let cubecl_commit = manifest
        .pointer("/vendors/cubecl/upstreamCommit")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let brush_patches = manifest
        .pointer("/vendors/brush/localPatches")
        .cloned()
        .unwrap_or(Value::Array(vec![]));
    let cubecl_patches = manifest
        .pointer("/vendors/cubecl/localPatches")
        .cloned()
        .unwrap_or(Value::Array(vec![]));

    json!({
        "appVersion": env!("CARGO_PKG_VERSION"),
        "engine": "brush-native",
        "brushVersion": native_brush_version(),
        "brushForkRepo": manifest.pointer("/vendors/brush/forkRepo"),
        "brushForkCommit": manifest.pointer("/vendors/brush/forkCommit"),
        "brushSourceTree": manifest.pointer("/vendors/brush/sourceTree"),
        "brushCommit": brush_commit,
        "cubeclCommit": cubecl_commit,
        "brushPatches": brush_patches,
        "cubeclPatches": cubecl_patches,
        "cargoLockSha256": cargo_lock_sha256(),
        "targetOs": std::env::consts::OS,
        "targetArch": std::env::consts::ARCH,
    })
}

/// Prepared immutable training workspace directories and dataset summary.
#[derive(Debug, Clone)]
pub struct PreparedTrainingWorkspace {
    #[cfg_attr(not(feature = "brush-native"), allow(dead_code))]
    pub project_dir: PathBuf,
    pub version_id: String,
    pub version_name: String,
    pub run_dir: PathBuf,
    pub model_dir: PathBuf,
    pub input_dataset_dir: PathBuf,
    pub ply_path: PathBuf,
    pub geometry_run_id: String,
    pub geometry_engine: String,
    pub mask_set_id: Option<String>,
    pub dataset_summary_val: Value,
    pub dataset_summary_json: Option<String>,
}

/// Resolve geometry run, mask set, allocate next training/model directories,
/// and materialize an immutable `input-dataset` snapshot.
pub fn prepare_training_workspace(
    project_dir_str: &str,
    geometry_run_id: Option<&str>,
    mask_set_id: Option<&str>,
    use_masks: bool,
) -> Result<PreparedTrainingWorkspace, String> {
    validate_ascii_path(project_dir_str)?;
    let project_dir = PathBuf::from(project_dir_str);

    let (geo_run, _geo_ds_dir) = resolve_geometry_run_dataset_dir(&project_dir, geometry_run_id)?;
    let effective_mask_set_id = if use_masks {
        if let Some(mid) = mask_set_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(mid.to_string())
        } else {
            let conn = open_project_db(&project_dir)?;
            get_project_setting(&conn, "active_mask_set_id")
        }
    } else {
        None
    };

    let (version_id, version_name, run_dir, model_dir) =
        allocate_next_training_version(&project_dir)?;

    let (input_dataset_dir, dataset_summary_val) = match materialize_training_input_dataset(
        &project_dir,
        &model_dir,
        &geo_run.id,
        effective_mask_set_id.as_deref(),
    ) {
        Ok(res) => res,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&model_dir);
            let _ = std::fs::remove_dir_all(&run_dir);
            return Err(e);
        }
    };

    let dataset_summary_json = serde_json::to_string(&dataset_summary_val).ok();
    let ply_path = model_dir.join("point_cloud.ply");

    Ok(PreparedTrainingWorkspace {
        project_dir,
        version_id,
        version_name,
        run_dir,
        model_dir,
        input_dataset_dir,
        ply_path,
        geometry_run_id: geo_run.id,
        geometry_engine: geo_run.engine,
        mask_set_id: effective_mask_set_id,
        dataset_summary_val,
        dataset_summary_json,
    })
}

pub fn write_train_config_files(
    run_dir: &Path,
    model_dir: Option<&Path>,
    config: &Value,
) -> Result<(), String> {
    let pretty =
        serde_json::to_string_pretty(config).map_err(|e| format!("序列化训练配置失败: {e}"))?;
    std::fs::create_dir_all(run_dir)
        .map_err(|e| format!("创建训练运行目录失败 ({}): {e}", run_dir.display()))?;
    let run_cfg_path = run_dir.join("train_config.json");
    std::fs::write(&run_cfg_path, &pretty)
        .map_err(|e| format!("写入训练配置失败 ({}): {e}", run_cfg_path.display()))?;
    if let Some(md) = model_dir {
        std::fs::create_dir_all(md)
            .map_err(|e| format!("创建模型版本目录失败 ({}): {e}", md.display()))?;
        let model_cfg_path = md.join("train_config.json");
        std::fs::write(&model_cfg_path, &pretty)
            .map_err(|e| format!("写入模型训练配置失败 ({}): {e}", model_cfg_path.display()))?;
    }
    Ok(())
}

pub fn read_train_config_map(run_dir: &Path) -> Result<Map<String, Value>, String> {
    let run_cfg_path = run_dir.join("train_config.json");
    if !run_cfg_path.exists() {
        return Ok(Map::new());
    }
    let raw = std::fs::read_to_string(&run_cfg_path)
        .map_err(|e| format!("读取训练配置失败 ({}): {e}", run_cfg_path.display()))?;
    serde_json::from_str::<Map<String, Value>>(&raw)
        .map_err(|e| format!("解析训练配置失败 ({}): {e}", run_cfg_path.display()))
}

pub fn patch_train_config_files<F>(
    run_dir: &Path,
    model_dir: Option<&Path>,
    patch: F,
) -> Result<Map<String, Value>, String>
where
    F: FnOnce(&mut Map<String, Value>),
{
    let mut obj = read_train_config_map(run_dir)?;
    patch(&mut obj);
    write_train_config_files(run_dir, model_dir, &Value::Object(obj.clone()))?;
    Ok(obj)
}

pub struct ModelCommitParams<'a> {
    pub project_dir: &'a Path,
    pub version_id: &'a str,
    pub version_name: &'a str,
    pub engine: &'a str,
    pub run_dir: &'a Path,
    pub model_dir: Option<&'a Path>,
    pub ply_path: &'a Path,
    pub total_steps: u64,
    pub final_loss: Option<f64>,
    pub geometry_run_id: &'a str,
    pub mask_set_id: Option<&'a str>,
    pub dataset_summary_json: Option<&'a str>,
    pub tool_versions_json: Option<&'a str>,
}

/// Validate exported PLY, persist completion-stage state, and idempotently register the model version.
///
/// Writes `status = "completing"` before touching SQLite and `status = "completed"` afterward so
/// startup recovery can deterministically repair the crash window between file write and DB commit.
pub fn validate_and_commit_model(params: ModelCommitParams<'_>) -> Result<(u64, String, u32), String> {
    let meta = std::fs::metadata(params.ply_path)
        .map_err(|e| format!("未找到已导出的模型文件 {}: {e}", params.ply_path.display()))?;
    if meta.len() == 0 {
        return Err("导出的 PLY 模型文件为空".to_string());
    }
    let bounds = inspect_ply_bounds(&params.ply_path.to_string_lossy())?;
    if bounds.vertex_count == 0 {
        return Err("导出的 PLY 模型包含 0 个高斯顶点".to_string());
    }
    let ply_sha256 = sha256_file(params.ply_path)?;

    patch_train_config_files(params.run_dir, params.model_dir, |obj| {
        obj.insert("status".to_string(), json!("completing"));
        obj.insert("engine".to_string(), json!(params.engine));
        obj.insert("versionId".to_string(), json!(params.version_id));
        obj.insert("versionName".to_string(), json!(params.version_name));
        obj.insert("runDir".to_string(), json!(params.run_dir.to_string_lossy()));
        obj.insert("plyPath".to_string(), json!(params.ply_path.to_string_lossy()));
        obj.insert("totalSteps".to_string(), json!(params.total_steps));
        obj.insert("geometryRunId".to_string(), json!(params.geometry_run_id));
        if let Some(ms) = params.mask_set_id {
            obj.insert("maskSetId".to_string(), json!(ms));
        }
        if let Some(ds) = params.dataset_summary_json {
            obj.insert("datasetSummaryJson".to_string(), json!(ds));
        }
        if let Some(tv) = params.tool_versions_json {
            obj.insert("toolVersionsJson".to_string(), json!(tv));
        }
        obj.insert("plySha256".to_string(), json!(&ply_sha256));
        obj.insert("plySizeBytes".to_string(), json!(meta.len()));
        obj.insert("vertexCount".to_string(), json!(bounds.vertex_count));
    })?;

    register_model_version(
        params.project_dir,
        params.version_id,
        params.version_name,
        params.engine,
        params.run_dir,
        params.ply_path,
        params.total_steps,
        params.final_loss,
        Some(params.geometry_run_id),
        params.mask_set_id,
        params.dataset_summary_json,
        params.tool_versions_json,
    )?;

    patch_train_config_files(params.run_dir, params.model_dir, |obj| {
        obj.insert("status".to_string(), json!("completed"));
    })?;

    Ok((meta.len(), ply_sha256, bounds.vertex_count as u32))
}
