use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvInfo {
    pub name: String,
    pub path: String,
    pub valid: bool,
    pub has_process_data: bool,
    pub has_train: bool,
    pub has_export: bool,
    pub python_path: Option<String>,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspacePaths {
    pub base_dir: String,
    pub workspace_dir: String,
    pub envs_dir: String,
    pub datasets_dir: String,
    pub outputs_dir: String,
    pub exports_dir: String,
}

/// Resolve the application root directory:
/// - In dev (`debug_assertions`): project root (parent of `src-tauri`).
/// - In release/installed builds: directory containing the executable.
pub fn resolve_app_base_dir() -> PathBuf {
    if cfg!(debug_assertions) {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(project_root) = manifest_dir.parent() {
            return project_root.to_path_buf();
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

pub fn ensure_workspace_paths() -> WorkspacePaths {
    let base = resolve_app_base_dir();
    let workspace = base.join("workspace");
    let envs = workspace.join("envs");
    let datasets = workspace.join("datasets");
    let outputs = workspace.join("outputs");
    let exports = workspace.join("exports");

    for dir in [&workspace, &envs, &datasets, &outputs, &exports] {
        let _ = std::fs::create_dir_all(dir);
    }

    WorkspacePaths {
        base_dir: base.to_string_lossy().to_string(),
        workspace_dir: workspace.to_string_lossy().to_string(),
        envs_dir: envs.to_string_lossy().to_string(),
        datasets_dir: datasets.to_string_lossy().to_string(),
        outputs_dir: outputs.to_string_lossy().to_string(),
        exports_dir: exports.to_string_lossy().to_string(),
    }
}

fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

/// Resolve either a venv root (`D:\envs\ns`) or its `Scripts`/`bin` directory.
pub fn resolve_scripts_dir(input: &str) -> PathBuf {
    let p = PathBuf::from(input.trim());
    let train_exe = exe_name("ns-train");
    if p.join(&train_exe).exists() {
        return p;
    }
    let scripts = p.join("Scripts");
    if scripts.exists() {
        return scripts;
    }
    let bin = p.join("bin");
    if bin.exists() {
        return bin;
    }
    p
}

pub fn inspect_env_dir(dir: &str, source: &str) -> EnvInfo {
    let scripts_dir = resolve_scripts_dir(dir);
    let has_process_data = scripts_dir.join(exe_name("ns-process-data")).exists();
    let has_train = scripts_dir.join(exe_name("ns-train")).exists();
    let has_export = scripts_dir.join(exe_name("ns-export")).exists();

    let python_candidate = if cfg!(windows) {
        let in_scripts = scripts_dir.join("python.exe");
        if in_scripts.exists() {
            Some(in_scripts)
        } else {
            scripts_dir
                .parent()
                .map(|p| p.join("python.exe"))
                .filter(|p| p.exists())
        }
    } else {
        let in_bin = scripts_dir.join("python");
        if in_bin.exists() {
            Some(in_bin)
        } else {
            None
        }
    };

    let env_name = scripts_dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "nerfstudio".to_string());

    EnvInfo {
        name: env_name,
        path: scripts_dir.to_string_lossy().to_string(),
        valid: has_process_data && has_train && has_export,
        has_process_data,
        has_train,
        has_export,
        python_path: python_candidate.map(|p| p.to_string_lossy().to_string()),
        source: source.to_string(),
    }
}

pub fn detect_environments() -> Vec<EnvInfo> {
    let mut candidates: Vec<(PathBuf, &str)> = Vec::new();

    // 1. Prioritize local workspace/envs and <app_base>/envs for portable/dev setups
    let ws = ensure_workspace_paths();
    let ws_envs = PathBuf::from(&ws.envs_dir);
    collect_subdirs(&ws_envs, "workspace", &mut candidates);
    let base_envs = PathBuf::from(&ws.base_dir).join("envs");
    collect_subdirs(&base_envs, "workspace", &mut candidates);

    if let Ok(conda_prefix) = std::env::var("CONDA_PREFIX") {
        candidates.push((PathBuf::from(conda_prefix), "CONDA_PREFIX"));
    }
    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        candidates.push((PathBuf::from(venv), "VIRTUAL_ENV"));
    }

    if let Ok(user_profile) = std::env::var("USERPROFILE") {
        let home = PathBuf::from(user_profile);
        for root in [
            home.join("miniconda3").join("envs"),
            home.join("anaconda3").join("envs"),
            home.join("mambaforge").join("envs"),
            home.join("miniforge3").join("envs"),
            home.join(".conda").join("envs"),
        ] {
            collect_subdirs(&root, "conda", &mut candidates);
        }
    }

    for fixed_root in [
        r"C:\ProgramData\miniconda3\envs",
        r"C:\ProgramData\anaconda3\envs",
        r"D:\envs",
        r"D:\cxkf\envs",
        r"D:\conda\envs",
    ] {
        collect_subdirs(Path::new(fixed_root), "conda", &mut candidates);
    }

    let mut seen = std::collections::HashSet::new();
    let mut results = Vec::new();
    for (path, source) in candidates {
        let info = inspect_env_dir(&path.to_string_lossy(), source);
        if (info.has_train || info.has_process_data || info.has_export)
            && seen.insert(info.path.to_lowercase())
        {
            results.push(info);
        }
    }
    results.sort_by(|a, b| b.valid.cmp(&a.valid).then_with(|| a.path.cmp(&b.path)));
    results
}

fn collect_subdirs(root: &Path, source: &'static str, out: &mut Vec<(PathBuf, &'static str)>) {
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                out.push((p, source));
            }
        }
    }
}

/// COLMAP on Windows fails on paths with non-ASCII characters (e.g. Chinese) or spaces.
pub fn validate_ascii_path(path: &str) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("路径不能为空".to_string());
    }
    if !trimmed.is_ascii() {
        return Err(format!(
            "路径包含非 ASCII 字符（如中文），COLMAP 将无法兼容: {trimmed}"
        ));
    }
    if trimmed.contains(' ') {
        return Err(format!(
            "路径包含空格，COLMAP 可能报错，请使用无空格路径: {trimmed}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_ascii_path() {
        assert!(validate_ascii_path(r"D:\cxkf\datasets\room").is_ok());
        assert!(validate_ascii_path("").is_err());
        assert!(validate_ascii_path(r"D:\测试\room").is_err());
        assert!(validate_ascii_path(r"D:\my datasets\room").is_err());
    }
}
