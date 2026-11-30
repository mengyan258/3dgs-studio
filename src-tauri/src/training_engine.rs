use crate::env_detector::detect_toolchain;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct TrainingEngineConfig {
    pub data_dir: PathBuf,
    pub export_dir: PathBuf,
    pub total_steps: u64,
    pub export_every: Option<u64>,
    pub max_resolution: Option<u32>,
    pub max_splats: Option<u64>,
    pub with_viewer: bool,
    pub extra_args: Option<String>,
}

pub trait TrainingEngine {
    fn id(&self) -> &'static str;
    fn validate(&self) -> Result<PathBuf, String>;
    fn build_args(&self, cfg: &TrainingEngineConfig) -> Vec<String>;
}

pub struct BrushEngine;

impl TrainingEngine for BrushEngine {
    fn id(&self) -> &'static str {
        "brush"
    }

    fn validate(&self) -> Result<PathBuf, String> {
        let tc = detect_toolchain();
        tc.brush_path
            .map(PathBuf::from)
            .ok_or_else(|| "未检测到 brush_app.exe / brush.exe，请在「工具链设置」中自动下载".to_string())
    }

    fn build_args(&self, cfg: &TrainingEngineConfig) -> Vec<String> {
        let mut args = vec![
            cfg.data_dir.to_string_lossy().to_string(),
            "--total-steps".to_string(),
            cfg.total_steps.to_string(),
            "--export-path".to_string(),
            cfg.export_dir.to_string_lossy().to_string(),
            "--export-name".to_string(),
            "scene_{iter}.ply".to_string(),
        ];

        if let Some(every) = cfg.export_every {
            if every > 0 {
                args.push("--export-every".to_string());
                args.push(every.to_string());
            }
        }
        if let Some(max_res) = cfg.max_resolution {
            if max_res > 0 {
                args.push("--max-resolution".to_string());
                args.push(max_res.to_string());
            }
        }
        if let Some(max_splats) = cfg.max_splats {
            if max_splats > 0 {
                args.push("--max-splats".to_string());
                args.push(max_splats.to_string());
            }
        }
        if cfg.with_viewer {
            args.push("--with-viewer".to_string());
        }
        if let Some(extra) = &cfg.extra_args {
            for token in extra.split_whitespace() {
                args.push(token.to_string());
            }
        }
        args
    }
}
