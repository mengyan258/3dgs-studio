use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolchainInfo {
    pub valid: bool,
    pub can_process_data: bool,
    pub tools_dir: String,
    pub brush_path: Option<String>,
    pub ffmpeg_path: Option<String>,
    pub colmap_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPaths {
    pub install_dir: String,
    pub tools_dir: String,
    pub projects_dir: String,
}

/// Resolve the application installation directory:
/// Always the directory containing the running executable (both in debug and release).
pub fn resolve_install_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

pub fn ensure_app_paths() -> AppPaths {
    let install_dir = resolve_install_dir();
    let tools_dir = install_dir.join("tools");
    let projects_dir = install_dir.join("projects");

    for dir in [&tools_dir, &projects_dir] {
        let _ = std::fs::create_dir_all(dir);
    }

    AppPaths {
        install_dir: install_dir.to_string_lossy().to_string(),
        tools_dir: tools_dir.to_string_lossy().to_string(),
        projects_dir: projects_dir.to_string_lossy().to_string(),
    }
}

pub fn find_newest_ply(dir: &Path) -> Option<String> {
    fn walk(dir: &Path, best: &mut Option<(SystemTime, PathBuf)>) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("ply"))
                        .unwrap_or(false)
                {
                    let mtime = entry
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    let replace = match best {
                        Some((best_t, _)) => mtime > *best_t,
                        None => true,
                    };
                    if replace {
                        *best = Some((mtime, p));
                    }
                } else if p.is_dir() {
                    walk(&p, best);
                }
            }
        }
    }

    let mut best = None;
    walk(dir, &mut best);
    best.map(|(_, p)| p.to_string_lossy().to_string())
}

fn find_file_recursive(dir: &Path, names: &[&str], max_depth: usize) -> Option<PathBuf> {
    if !dir.exists() {
        return None;
    }
    for name in names {
        let direct = dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    if max_depth == 0 {
        return None;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
                    if names.iter().any(|target| fname.eq_ignore_ascii_case(target)) {
                        return Some(p);
                    }
                }
            } else if p.is_dir() {
                subdirs.push(p);
            }
        }
        for sub in subdirs {
            if let Some(found) = find_file_recursive(&sub, names, max_depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn find_tool_executable(names: &[&str]) -> Option<PathBuf> {
    let paths = ensure_app_paths();
    let tools_dir = PathBuf::from(&paths.tools_dir);
    if let Some(found) = find_file_recursive(&tools_dir, names, 4) {
        return Some(found);
    }
    find_in_path(names)
}

pub fn detect_toolchain() -> ToolchainInfo {
    let paths = ensure_app_paths();
    let brush_names: &[&str] = if cfg!(windows) {
        &["brush_app.exe", "brush.exe"]
    } else {
        &["brush_app", "brush"]
    };
    let ffmpeg_names: &[&str] = if cfg!(windows) { &["ffmpeg.exe"] } else { &["ffmpeg"] };
    let colmap_names: &[&str] = if cfg!(windows) {
        &["colmap.exe", "COLMAP.bat"]
    } else {
        &["colmap"]
    };

    let brush = find_tool_executable(brush_names);
    let ffmpeg = find_tool_executable(ffmpeg_names);
    let colmap = find_tool_executable(colmap_names);

    ToolchainInfo {
        valid: brush.is_some(),
        can_process_data: ffmpeg.is_some() && colmap.is_some(),
        tools_dir: paths.tools_dir,
        brush_path: brush.map(|p| p.to_string_lossy().to_string()),
        ffmpeg_path: ffmpeg.map(|p| p.to_string_lossy().to_string()),
        colmap_path: colmap.map(|p| p.to_string_lossy().to_string()),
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
