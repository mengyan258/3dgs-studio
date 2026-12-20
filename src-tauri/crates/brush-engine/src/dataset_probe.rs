use std::path::Path;

use brush_dataset::config::LoadDatasetConfig;
use brush_dataset::load_dataset;
use brush_process::DataSource;
use serde::{Deserialize, Serialize};

use crate::events::EngineError;

/// Summary of a single view actually loaded by `brush_dataset::load_dataset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbedView {
    pub position: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub alpha_mode: String,
    pub max_resolution: u32,
}

/// CPU/IO inspection report of what `brush_dataset::load_dataset` produces for a directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetProbeReport {
    pub train_views: Vec<ProbedView>,
    pub eval_views: Vec<ProbedView>,
    pub init_splat_count: Option<u32>,
    pub warnings: Vec<String>,
}

/// Run Brush's exact `load_dataset` path (without touching GPU) to verify loaded views and split behavior.
pub async fn probe_dataset_views(
    dataset_dir: &Path,
    max_resolution: u32,
    eval_split_every: Option<u32>,
    subsample_points: Option<u32>,
) -> Result<DatasetProbeReport, EngineError> {
    let vfs = DataSource::Path(dataset_dir.to_string_lossy().into_owned())
        .into_vfs()
        .await
        .map_err(|e| EngineError::ConfigRejected(format!("打开数据集 VFS 失败: {e}")))?;

    let load_cfg = LoadDatasetConfig {
        max_frames: None,
        max_resolution,
        eval_split_every: eval_split_every.map(|v| v as usize),
        subsample_frames: None,
        subsample_points,
        alpha_mode: None,
        invert_masks: false,
        units_per_meter: 1.0,
        max_scene_batch_cache_size: 256 * 1024 * 1024,
    };

    let result = load_dataset(vfs, &load_cfg)
        .await
        .map_err(|e| EngineError::ConfigRejected(format!("Brush 数据加载失败: {e}")))?;

    let map_view = |v: &brush_dataset::scene::SceneView| ProbedView {
        position: v.camera.position.to_array(),
        rotation_xyzw: v.camera.rotation.to_array(),
        alpha_mode: format!("{:?}", v.image.alpha_mode()),
        max_resolution,
    };

    let train_views = result.dataset.train.views.iter().map(map_view).collect();
    let eval_views = result
        .dataset
        .eval
        .as_ref()
        .map(|s| s.views.iter().map(map_view).collect())
        .unwrap_or_default();
    let init_splat_count = result
        .init_splat
        .as_ref()
        .and_then(|s| u32::try_from(s.data.num_splats()).ok());

    Ok(DatasetProbeReport {
        train_views,
        eval_views,
        init_splat_count,
        warnings: result.warnings,
    })
}
