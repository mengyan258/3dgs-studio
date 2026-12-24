use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::SystemTime;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolsConfig {
    pub python_path: Option<String>,
    pub vggt_repo_path: Option<String>,
    pub vggt_checkpoint_path: Option<String>,
    pub vggt_checkpoint_sha256: Option<String>,
    pub sam2_checkpoint_path: Option<String>,
    pub sam2_checkpoint_sha256: Option<String>,
    pub ai_cache_dir: Option<String>,
    pub ai_pack_url: Option<String>,
    pub ai_pack_sha256: Option<String>,
    pub custom_tools_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolchainInfo {
    pub valid: bool,
    pub can_process_data: bool,
    pub platform: String,
    pub tools_dir: String,
    pub writable_tools_dir: String,
    pub native_engine_compiled: bool,
    pub native_brush_version: String,
    pub native_brush_commit: String,
    pub native_cubecl_commit: String,
    pub ffmpeg_path: Option<String>,
    pub ffmpeg_source: Option<String>,
    pub colmap_path: Option<String>,
    pub colmap_source: Option<String>,
    pub colmap_gpu: Option<crate::tool_manager::colmap_gpu::ColmapGpuDecision>,
    pub python_path: Option<String>,
    pub ai_cache_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProbeInfo {
    pub nvidia_smi_ok: bool,
    pub gpu_name: Option<String>,
    pub driver_version: Option<String>,
    pub vram_total_mb: Option<f64>,
    pub vram_free_mb: Option<f64>,
    pub platform_supported_for_vggt: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiEnvReport {
    pub checked_at: String,
    pub python_path: Option<String>,
    pub python_version: Option<String>,
    pub python_source: String,
    pub ai_cache_dir: String,
    pub gpu: GpuProbeInfo,
    pub pytorch_version: Option<String>,
    pub cuda_available: bool,
    pub cuda_version: Option<String>,
    pub vggt_available: bool,
    pub vggt_version: Option<String>,
    pub vggt_commit: Option<String>,
    pub vggt_import_error: Option<String>,
    pub pycolmap_version: Option<String>,
    pub lightglue_available: bool,
    pub vggt_checkpoint_path: Option<String>,
    pub vggt_checkpoint_exists: bool,
    pub vggt_license_note: Option<String>,
    pub sam2_available: bool,
    pub sam2_version: Option<String>,
    pub sam2_commit: Option<String>,
    pub sam2_import_error: Option<String>,
    pub sam2_checkpoint_path: Option<String>,
    pub sam2_checkpoint_exists: bool,
    pub vggt_ready: bool,
    #[serde(default)]
    pub mast3r_ready: bool,
    pub sam2_ready: bool,
    pub recommended_max_frames: usize,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppPaths {
    pub install_dir: String,
    pub tools_dir: String,
    pub projects_dir: String,
    pub logs_dir: String,
}

/// Resolve the application installation directory:
/// Always the directory containing the running executable (both in debug and release).
pub fn resolve_install_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

/// Resolve the writable application data root:
/// - Windows: always the installation directory (`resolve_install_dir()`), keeping tools, configs,
///   databases, and projects self-contained alongside the executable.
/// - macOS/Linux: Tauri `app_local_data_dir()` when initialized, falling back to `resolve_install_dir()`.
pub fn resolve_data_root() -> PathBuf {
    #[cfg(windows)]
    {
        resolve_install_dir()
    }
    #[cfg(not(windows))]
    {
        crate::tool_manager::runtime_roots()
            .and_then(|r| r.app_local_data_dir.as_ref())
            .cloned()
            .unwrap_or_else(resolve_install_dir)
    }
}

fn dir_has_tools(dir: &Path) -> bool {
    dir.join("brush").is_dir()
        || dir.join("colmap").is_dir()
        || dir.join("ffmpeg").is_dir()
        || dir.join("ai_python").is_dir()
        || dir.join("ai_venv").is_dir()
        || dir.join("ai_cache").is_dir()
}

/// Ordered candidate tool directories:
/// 1) `<app_local_data_dir>/tools` (writable runtime downloads/updates via Tauri path API)
/// 2) `<install_dir>/tools` (user-selected install root in release, or debug binary dir)
/// 3) `<resource_dir>/tools` & `<install_dir>/resources/tools` (Tauri resource fallback)
/// 4) `src-tauri/tools` in debug dev builds so dev & packaging share one unified location
pub fn resolve_tools_search_dirs() -> Vec<PathBuf> {
    let install_dir = resolve_install_dir();
    let mut dirs = Vec::new();
    if let Some(app_local_tools) = crate::tool_manager::app_local_tools_dir() {
        dirs.push(app_local_tools);
    }
    for cand in [
        install_dir.join("tools"),
        install_dir.join("resources/tools"),
    ] {
        if !dirs.contains(&cand) {
            dirs.push(cand);
        }
    }
    if let Some(res_tools) = crate::tool_manager::resource_tools_dir() {
        if !dirs.contains(&res_tools) {
            dirs.push(res_tools);
        }
    }
    #[cfg(debug_assertions)]
    {
        let dev_tools = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools");
        if !dirs.iter().any(|d| d == &dev_tools) {
            dirs.push(dev_tools);
        }
    }
    dirs
}

pub fn resolve_writable_tools_root() -> PathBuf {
    let cfg = load_tools_config_raw();
    let fallback = resolve_install_dir().join("tools");
    crate::tool_manager::resolve_writable_tools_dir(cfg.custom_tools_dir.as_deref(), &fallback)
}

pub fn ensure_app_paths() -> AppPaths {
    let install_dir = resolve_install_dir();
    let runtime_tools = install_dir.join("tools");
    let resources_tools = install_dir.join("resources/tools");
    let app_local_tools = crate::tool_manager::app_local_tools_dir();
    let tools_dir = if let Some(ref local) = app_local_tools.as_ref().filter(|d| dir_has_tools(d)) {
        (*local).clone()
    } else if dir_has_tools(&runtime_tools) {
        runtime_tools
    } else if dir_has_tools(&resources_tools) {
        resources_tools
    } else if let Some(res_tools) = crate::tool_manager::resource_tools_dir().filter(|d| dir_has_tools(d)) {
        res_tools
    } else {
        #[cfg(debug_assertions)]
        {
            let dev_tools = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools");
            if dev_tools.exists() {
                dev_tools
            } else {
                app_local_tools.unwrap_or(runtime_tools)
            }
        }
        #[cfg(not(debug_assertions))]
        {
            app_local_tools.unwrap_or(runtime_tools)
        }
    };
    let projects_dir = install_dir.join("projects");
    let logs_dir = resolve_data_root().join("logs");

    for dir in [&tools_dir, &projects_dir, &logs_dir] {
        let _ = std::fs::create_dir_all(dir);
    }

    AppPaths {
        install_dir: install_dir.to_string_lossy().to_string(),
        tools_dir: tools_dir.to_string_lossy().to_string(),
        projects_dir: projects_dir.to_string_lossy().to_string(),
        logs_dir: logs_dir.to_string_lossy().to_string(),
    }
}

pub fn tools_config_path() -> PathBuf {
    #[cfg(windows)]
    {
        resolve_install_dir().join("tools").join("tools_config.json")
    }
    #[cfg(not(windows))]
    {
        if let Some(roots) = crate::tool_manager::runtime_roots() {
            if let Some(ref app_local) = roots.app_local_data_dir {
                return app_local.join("tools_config.json");
            }
        }
        resolve_install_dir().join("tools").join("tools_config.json")
    }
}

fn legacy_app_local_tools_config_path() -> Option<PathBuf> {
    crate::tool_manager::runtime_roots()
        .and_then(|r| r.app_local_data_dir.as_ref())
        .map(|d| d.join("tools_config.json"))
}

fn load_tools_config_raw() -> ToolsConfig {
    let primary = tools_config_path();
    let install_cfg = resolve_install_dir().join("tools").join("tools_config.json");
    let mut candidates = vec![primary, install_cfg];
    if let Some(legacy) = legacy_app_local_tools_config_path() {
        candidates.push(legacy);
    }
    for path in candidates {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str::<ToolsConfig>(&raw) {
                return cfg;
            }
        }
    }
    ToolsConfig::default()
}

pub fn load_tools_config() -> ToolsConfig {
    let primary = tools_config_path();
    let install_cfg = resolve_install_dir().join("tools").join("tools_config.json");
    let fallback = PathBuf::from(&ensure_app_paths().tools_dir).join("tools_config.json");
    let mut candidates = vec![primary, install_cfg, fallback];
    if let Some(legacy) = legacy_app_local_tools_config_path() {
        candidates.push(legacy);
    }
    for path in candidates {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(cfg) = serde_json::from_str::<ToolsConfig>(&raw) {
                return cfg;
            }
        }
    }
    ToolsConfig::default()
}

pub fn save_tools_config(cfg: &ToolsConfig) -> Result<ToolsConfig, String> {
    let path = tools_config_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("创建工具配置目录失败: {e}"))?;
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("序列化 tools_config.json 失败: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("保存 tools_config.json 失败: {e}"))?;
    Ok(cfg.clone())
}

pub fn resolve_ai_cache_dir(cfg: &ToolsConfig) -> PathBuf {
    if let Some(custom) = cfg.ai_cache_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(custom);
    }
    for dir in resolve_tools_search_dirs() {
        let cand = dir.join("ai_cache");
        if cand.is_dir() {
            return cand;
        }
    }
    let paths = ensure_app_paths();
    PathBuf::from(&paths.tools_dir).join("ai_cache")
}

/// Resolve the AI Python executable strictly from explicit configuration or bundled/app-local tools.
/// Never falls back to arbitrary Python installations in system PATH or machine-specific paths.
pub fn resolve_ai_python_path(cfg: &ToolsConfig) -> Option<(PathBuf, String)> {
    if let Some(p) = cfg.python_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some((pb, "tools_config.json".to_string()));
        }
    }
    if let Ok(env_p) = std::env::var("STUDIO_AI_PYTHON") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let pb = PathBuf::from(trimmed);
            if pb.is_file() {
                return Some((pb, "STUDIO_AI_PYTHON".to_string()));
            }
        }
    }
    for tools_dir in resolve_tools_search_dirs() {
        let candidates: Vec<(PathBuf, &str)> = if cfg!(windows) {
            vec![
                (tools_dir.join("ai_python/python.exe"), "tools/ai_python"),
                (tools_dir.join("ai_venv/Scripts/python.exe"), "tools/ai_venv"),
            ]
        } else {
            vec![
                (tools_dir.join("ai_python/bin/python"), "tools/ai_python"),
                (tools_dir.join("ai_venv/bin/python"), "tools/ai_venv"),
            ]
        };
        for (pb, src) in candidates {
            if pb.is_file() {
                return Some((pb, src.to_string()));
            }
        }
    }
    None
}

pub fn resolve_python_script(script_name: &str) -> Option<PathBuf> {
    let install_dir = resolve_install_dir();
    let mut candidates = vec![
        install_dir.join("python").join(script_name),
        install_dir.join("resources/python").join(script_name),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python").join(script_name),
    ];
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("src-tauri/python").join(script_name));
        candidates.push(cwd.join("python").join(script_name));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("无法打开文件计算 SHA-256 ({}): {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("读取文件计算 SHA-256 失败: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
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
    for tools_dir in resolve_tools_search_dirs() {
        if let Some(found) = find_file_recursive(&tools_dir, names, 4) {
            return Some(found);
        }
    }
    find_in_path(names)
}

pub fn resolve_managed_tool(tool_name: &str) -> Option<crate::tool_manager::ResolvedTool> {
    let writable = resolve_writable_tools_root();
    let search_dirs: Vec<PathBuf> = resolve_tools_search_dirs()
        .into_iter()
        .filter(|d| d != &writable)
        .collect();
    crate::tool_manager::resolve_tool(tool_name, &writable, &search_dirs)
}

pub async fn probe_core_tool_version(tool_name: &str) -> Option<String> {
    let (arg, prefix) = match tool_name {
        "ffmpeg" => ("-version", "ffmpeg version "),
        "colmap" => ("-h", "COLMAP "),
        _ => return None,
    };
    let tool = resolve_managed_tool(tool_name)?;
    let mut cmd = tokio::process::Command::new(&tool.executable);
    cmd.arg(arg)
        .envs(tool.build_env_overrides(tool_name))
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let output = tokio::time::timeout(std::time::Duration::from_secs(30), cmd.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    stdout.lines().chain(stderr.lines()).find_map(|line| {
        if let Some(rest) = line.trim().strip_prefix(prefix) {
            return rest.split_whitespace().next().map(str::to_owned);
        }
        if tool_name != "colmap" {
            return None;
        }
        let (_, rest) = line.split_once(prefix)?;
        let version = rest.split_whitespace().next()?;
        version.starts_with(|c: char| c.is_ascii_digit()).then(|| version.to_string())
    })
}

pub fn detect_toolchain_with_app(app: Option<&tauri::AppHandle>) -> ToolchainInfo {
    if let Some(handle) = app {
        use tauri::Manager;
        crate::tool_manager::init_runtime_roots(
            handle.path().app_local_data_dir().ok(),
            handle.path().resource_dir().ok(),
        );
    }
    let paths = ensure_app_paths();
    let writable_tools_dir = resolve_writable_tools_root();
    let cfg = load_tools_config();
    let ai_cache_dir = resolve_ai_cache_dir(&cfg);

    let ffmpeg_resolved = resolve_managed_tool("ffmpeg");
    let colmap_resolved = resolve_managed_tool("colmap");
    let python = resolve_ai_python_path(&cfg).map(|(p, _)| p);

    let prov = crate::training::dataset::native_build_provenance();
    let native_brush_commit = prov
        .get("brushCommit")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let native_cubecl_commit = prov
        .get("cubeclCommit")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    ToolchainInfo {
        valid: cfg!(feature = "brush-native"),
        can_process_data: ffmpeg_resolved.is_some() && colmap_resolved.is_some(),
        platform: crate::tool_manager::get_platform(),
        tools_dir: paths.tools_dir,
        writable_tools_dir: writable_tools_dir.to_string_lossy().to_string(),
        native_engine_compiled: cfg!(feature = "brush-native"),
        native_brush_version: crate::training::dataset::native_brush_version().to_owned(),
        native_brush_commit,
        native_cubecl_commit,
        ffmpeg_path: ffmpeg_resolved
            .as_ref()
            .map(|r| r.executable.to_string_lossy().to_string()),
        ffmpeg_source: ffmpeg_resolved.map(|r| r.source),
        colmap_path: colmap_resolved
            .as_ref()
            .map(|r| r.executable.to_string_lossy().to_string()),
        colmap_source: colmap_resolved.map(|r| r.source),
        colmap_gpu: None,
        python_path: python.map(|p| p.to_string_lossy().to_string()),
        ai_cache_dir: ai_cache_dir.to_string_lossy().to_string(),
    }
}

pub fn detect_toolchain() -> ToolchainInfo {
    detect_toolchain_with_app(None)
}

pub fn probe_nvidia_gpu() -> GpuProbeInfo {
    let platform_supported = cfg!(windows);
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = match cmd.output() {
        Ok(o) if o.status.success() => o,
        _ => {
            return GpuProbeInfo {
                nvidia_smi_ok: false,
                gpu_name: None,
                driver_version: None,
                vram_total_mb: None,
                vram_free_mb: None,
                platform_supported_for_vggt: false,
            }
        }
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next().unwrap_or("").trim();
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() >= 4 {
        GpuProbeInfo {
            nvidia_smi_ok: true,
            gpu_name: Some(parts[0].to_string()),
            driver_version: Some(parts[1].to_string()),
            vram_total_mb: parts[2].parse::<f64>().ok(),
            vram_free_mb: parts[3].parse::<f64>().ok(),
            platform_supported_for_vggt: platform_supported,
        }
    } else {
        GpuProbeInfo {
            nvidia_smi_ok: true,
            gpu_name: Some(line.to_string()),
            driver_version: None,
            vram_total_mb: None,
            vram_free_mb: None,
            platform_supported_for_vggt: platform_supported,
        }
    }
}

fn run_python_probe_json(python: &Path, script: &Path, extra_args: &[String]) -> Option<serde_json::Value> {
    let mut cmd = std::process::Command::new(python);
    cmd.arg(script).arg("probe").args(extra_args).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str::<serde_json::Value>(text.trim()).ok()
}

pub fn recommended_max_frames_for_vram(vram_total_mb: Option<f64>) -> usize {
    match vram_total_mb {
        Some(v) if v >= 22000.0 => 80,
        Some(v) if v >= 15000.0 => 50,
        Some(v) if v >= 11000.0 => 36,
        Some(v) if v >= 7500.0 => 24,
        Some(_) => 12,
        None => 24,
    }
}

fn resolve_bundled_checkpoint(cache_dir: &Path, candidates: &[&str]) -> Option<String> {
    let ckpt_dir = cache_dir.join("checkpoints");
    for name in candidates {
        let cand = ckpt_dir.join(name);
        if cand.is_file() {
            return Some(cand.to_string_lossy().to_string());
        }
    }
    None
}

/// A separately provisioned, local-only research model. Do not download its
/// sources, submodules or checkpoint when scanning the standard AI pack.
pub fn mast3r_assets(cache: &Path) -> Option<(PathBuf, PathBuf, String)> {
    let repo = resolve_tools_search_dirs().into_iter()
        .map(|dir| dir.join("mast3r"))
        .find(|dir| dir.join("mast3r/model.py").is_file()
            && dir.join("dust3r/dust3r/model.py").is_file())?;
    let model = cache.join("checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth");
    let digest = std::fs::read_to_string(model.with_extension("pth.sha256")).ok()?;
    let hash = digest.split_whitespace().next()?;
    (model.is_file() && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| (repo, model, hash.to_ascii_lowercase()))
}

pub fn probe_ai_environment() -> AiEnvReport {
    let cfg = load_tools_config();
    let cache_dir = resolve_ai_cache_dir(&cfg);
    let gpu = probe_nvidia_gpu();
    let mut diagnostics = Vec::new();

    if !cfg!(windows) {
        diagnostics.push("VGGT 首版仅以 Windows + NVIDIA CUDA 为支持目标，当前平台建议使用 COLMAP".to_string());
    }
    if !gpu.nvidia_smi_ok {
        diagnostics.push("未检测到 NVIDIA GPU (nvidia-smi 不可用)，AI 重建与 SAM 2 不可用，可继续使用 COLMAP + 原版 Brush".to_string());
    }

    let bundled_vggt_ckpt = cfg
        .vggt_checkpoint_path
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| resolve_bundled_checkpoint(&cache_dir, &["vggt_1b_model.pt", "model.pt", "vggt_1b.pt"]));
    let bundled_sam2_ckpt = cfg
        .sam2_checkpoint_path
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            resolve_bundled_checkpoint(
                &cache_dir,
                &[
                    "sam2.1_hiera_small.pt",
                    "sam2.1_hiera_tiny.pt",
                    "sam2.1_hiera_base_plus.pt",
                    "sam2.1_hiera_large.pt",
                ],
            )
        });

    let Some((py_path, py_source)) = resolve_ai_python_path(&cfg) else {
        diagnostics.push("未检测到独立 AI Python 环境（请将打包好的独立 Python 置于 tools/ai_python，或在设置中指定路径）".to_string());
        return AiEnvReport {
            checked_at: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            python_path: None,
            python_version: None,
            python_source: "unconfigured".to_string(),
            ai_cache_dir: cache_dir.to_string_lossy().to_string(),
            recommended_max_frames: recommended_max_frames_for_vram(gpu.vram_total_mb),
            gpu,
            pytorch_version: None,
            cuda_available: false,
            cuda_version: None,
            vggt_available: false,
            vggt_version: None,
            vggt_commit: None,
            vggt_import_error: None,
            pycolmap_version: None,
            lightglue_available: false,
            vggt_checkpoint_path: bundled_vggt_ckpt,
            vggt_checkpoint_exists: false,
            vggt_license_note: None,
            sam2_available: false,
            sam2_version: None,
            sam2_commit: None,
            sam2_import_error: None,
            sam2_checkpoint_path: bundled_sam2_ckpt,
            sam2_checkpoint_exists: false,
            vggt_ready: false,
            mast3r_ready: false,
            sam2_ready: false,
            diagnostics,
        };
    };

    let mut vggt_args = Vec::new();
    if let Some(ref c) = bundled_vggt_ckpt {
        vggt_args.push("--checkpoint".to_string());
        vggt_args.push(c.clone());
    }
    if let Some(ref r) = cfg.vggt_repo_path {
        if !r.trim().is_empty() {
            vggt_args.push("--vggt-repo".to_string());
            vggt_args.push(r.clone());
        }
    }

    let vggt_probe = resolve_python_script("vggt_adapter.py")
        .and_then(|s| run_python_probe_json(&py_path, &s, &vggt_args));

    let mut sam2_args = Vec::new();
    if let Some(ref c) = bundled_sam2_ckpt {
        sam2_args.push("--checkpoint".to_string());
        sam2_args.push(c.clone());
    }
    let sam2_probe = resolve_python_script("sam2_adapter.py")
        .and_then(|s| run_python_probe_json(&py_path, &s, &sam2_args));

    let v = vggt_probe.as_ref();
    let s = sam2_probe.as_ref();

    let python_version = v
        .and_then(|x| x.get("pythonVersion").and_then(|j| j.as_str()))
        .map(str::to_string);
    let pytorch_version = v
        .and_then(|x| x.get("pytorchVersion").and_then(|j| j.as_str()))
        .map(str::to_string);
    let cuda_available = v
        .and_then(|x| x.get("cudaAvailable").and_then(|j| j.as_bool()))
        .unwrap_or(false);
    let cuda_version = v
        .and_then(|x| x.get("cudaVersion").and_then(|j| j.as_str()))
        .map(str::to_string);
    let vggt_available = v
        .and_then(|x| x.get("vggtAvailable").and_then(|j| j.as_bool()))
        .unwrap_or(false);
    let vggt_version = v
        .and_then(|x| x.get("vggtVersion").and_then(|j| j.as_str()))
        .map(str::to_string);
    let vggt_commit = v
        .and_then(|x| x.get("vggtCommit").and_then(|j| j.as_str()))
        .map(str::to_string);
    let vggt_import_error = v
        .and_then(|x| x.get("vggtImportError").and_then(|j| j.as_str()))
        .map(str::to_string);
    let pycolmap_version = v
        .and_then(|x| x.get("pycolmapVersion").and_then(|j| j.as_str()))
        .map(str::to_string);
    let lightglue_available = v
        .and_then(|x| x.get("lightglueAvailable").and_then(|j| j.as_bool()))
        .unwrap_or(false);
    let vggt_checkpoint_path = v
        .and_then(|x| x.get("checkpointPath").and_then(|j| j.as_str()))
        .map(str::to_string)
        .or(bundled_vggt_ckpt);
    let vggt_checkpoint_exists = v
        .and_then(|x| x.get("checkpointExists").and_then(|j| j.as_bool()))
        .unwrap_or(false);
    let vggt_license_note = v
        .and_then(|x| x.get("licenseNote").and_then(|j| j.as_str()))
        .map(str::to_string);

    let sam2_available = s
        .and_then(|x| x.get("sam2Available").and_then(|j| j.as_bool()))
        .unwrap_or(false);
    let sam2_version = s
        .and_then(|x| x.get("sam2Version").and_then(|j| j.as_str()))
        .map(str::to_string);
    let sam2_commit = s
        .and_then(|x| x.get("sam2Commit").and_then(|j| j.as_str()))
        .map(str::to_string);
    let sam2_import_error = s
        .and_then(|x| x.get("sam2ImportError").and_then(|j| j.as_str()))
        .map(str::to_string);
    let sam2_checkpoint_path = s
        .and_then(|x| x.get("checkpointPath").and_then(|j| j.as_str()))
        .map(str::to_string)
        .or(bundled_sam2_ckpt);
    let sam2_checkpoint_exists = s
        .and_then(|x| x.get("checkpointExists").and_then(|j| j.as_bool()))
        .unwrap_or(false);

    if !cuda_available {
        diagnostics.push("当前 Python 环境中 PyTorch CUDA 不可用".to_string());
    }
    if !vggt_available {
        diagnostics.push(format!(
            "VGGT Python 模块未就绪: {}",
            vggt_import_error.as_deref().unwrap_or("未安装")
        ));
    }
    if pycolmap_version.is_none() {
        diagnostics.push("pycolmap 未安装，VGGT 导出 COLMAP 格式需要 pycolmap".to_string());
    }
    if !vggt_checkpoint_exists {
        diagnostics.push("未检测到本地 VGGT 权重，首次运行将按配置路径或 HuggingFace 缓存下载".to_string());
    }
    if !sam2_available {
        diagnostics.push("SAM 2 Python 模块未安装（P5 交互分割需要 sam2）".to_string());
    }

    let vggt_ready = cfg!(windows) && cuda_available && vggt_available && pycolmap_version.is_some();
    let mast3r_ready = cuda_available && mast3r_assets(&cache_dir).is_some_and(|(repo, _, _)| {
        resolve_python_script("mast3r_adapter.py")
            .and_then(|s| run_python_probe_json(&py_path, &s, &[
                "--repo".into(), repo.to_string_lossy().into_owned(),
            ]))
            .is_some_and(|v| v["ready"] == true)
    });
    let sam2_ready = cuda_available && sam2_available;

    AiEnvReport {
        checked_at: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        python_path: Some(py_path.to_string_lossy().to_string()),
        python_version,
        python_source: py_source,
        ai_cache_dir: cache_dir.to_string_lossy().to_string(),
        recommended_max_frames: recommended_max_frames_for_vram(gpu.vram_total_mb),
        gpu,
        pytorch_version,
        cuda_available,
        cuda_version,
        vggt_available,
        vggt_version,
        vggt_commit,
        vggt_import_error,
        pycolmap_version,
        lightglue_available,
        vggt_checkpoint_path,
        vggt_checkpoint_exists,
        vggt_license_note,
        sam2_available,
        sam2_version,
        sam2_commit,
        sam2_import_error,
        sam2_checkpoint_path,
        sam2_checkpoint_exists,
        vggt_ready,
        mast3r_ready,
        sam2_ready,
        diagnostics,
    }
}

/// COLMAP on Windows fails on paths with non-ASCII characters (e.g. Chinese).
/// Spaces are supported because executables are invoked directly via Command::args without shell splitting
/// (including the default `3DGS Studio` installation directory).
/// Strip Windows extended-length verbatim path prefixes (`\\?\` and `\\?\UNC\`)
/// produced by `std::fs::canonicalize()` so user-facing paths, SQLite records,
/// and external tool arguments remain clean (`D:\...` / `\\server\share\...`).
/// No-op on non-Windows platforms.
pub fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let raw = path.to_string_lossy();
        if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(rest) = raw.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_ascii_path() {
        assert!(validate_ascii_path(r"D:\cxkf\datasets\room").is_ok());
        assert!(validate_ascii_path(r"D:\3DGS Studio\projects\room").is_ok());
        assert!(validate_ascii_path("").is_err());
        assert!(validate_ascii_path(r"D:\测试\room").is_err());
    }

    #[test]
    fn test_recommended_max_frames_for_vram() {
        assert_eq!(recommended_max_frames_for_vram(Some(8188.0)), 24);
        assert_eq!(recommended_max_frames_for_vram(Some(16384.0)), 50);
        assert_eq!(recommended_max_frames_for_vram(Some(24576.0)), 80);
    }

    #[test]
    fn test_tools_search_dirs_include_bundled_dev_tools_without_hardcoded_user_drive() {
        let dirs = resolve_tools_search_dirs();
        assert!(!dirs.is_empty());
        assert!(dirs.iter().any(|d| d.ends_with("tools")));
        for d in &dirs {
            let s = d.to_string_lossy().to_ascii_lowercase();
            assert!(
                !s.contains(r"d:\cxkf\tools"),
                "tools search dir must never hardcode external D:\\cxkf\\tools: {s}"
            );
        }
    }

    #[test]
    fn test_windows_data_root_and_tools_config_stay_under_install_dir() {
        let install = resolve_install_dir();
        let data_root = resolve_data_root();
        let cfg_path = tools_config_path();
        if cfg!(windows) {
            assert_eq!(data_root, install);
            assert!(cfg_path.starts_with(install.join("tools")));
            assert!(crate::tool_manager::app_local_tools_dir().is_none());
        }
    }
}
