pub mod downloader;
pub mod manifest;
pub mod colmap_gpu;

use downloader::{
    cleanup_extracted_files, download_file_with_progress, ensure_unix_executable_permissions,
    extract_archive_safe, resolve_github_release_asset,
};
use manifest::{ArchiveFormat, SourceType, ToolArtifactSpec, ToolManifest};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetPlatform {
    WindowsX86_64,
    LinuxX86_64,
    MacosX86_64,
    MacosAarch64,
    Unsupported(String),
}

impl TargetPlatform {
    pub fn current() -> Self {
        Self::from_os_arch(std::env::consts::OS, std::env::consts::ARCH)
    }

    pub fn from_os_arch(os: &str, arch: &str) -> Self {
        match (os, arch) {
            ("windows", "x86_64") => Self::WindowsX86_64,
            ("linux", "x86_64") => Self::LinuxX86_64,
            ("macos", "x86_64") => Self::MacosX86_64,
            ("macos", "aarch64") => Self::MacosAarch64,
            _ => Self::Unsupported(format!("{os}-{arch}")),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::WindowsX86_64 => "windows-x86_64",
            Self::LinuxX86_64 => "linux-x86_64",
            Self::MacosX86_64 => "macos-x86_64",
            Self::MacosAarch64 => "macos-aarch64",
            Self::Unsupported(s) => s.as_str(),
        }
    }

    pub fn is_supported(&self) -> bool {
        !matches!(self, Self::Unsupported(_))
    }
}

pub fn get_platform() -> String {
    TargetPlatform::current().as_str().to_string()
}

#[derive(Debug, Clone)]
pub struct ToolRuntimeRoots {
    pub app_local_data_dir: Option<PathBuf>,
    pub resource_dir: Option<PathBuf>,
}

static RUNTIME_ROOTS: OnceLock<ToolRuntimeRoots> = OnceLock::new();

pub fn init_runtime_roots(app_local_data_dir: Option<PathBuf>, resource_dir: Option<PathBuf>) {
    let _ = RUNTIME_ROOTS.set(ToolRuntimeRoots {
        app_local_data_dir,
        resource_dir,
    });
}

pub fn runtime_roots() -> Option<&'static ToolRuntimeRoots> {
    RUNTIME_ROOTS.get()
}

pub fn app_local_tools_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        None
    }
    #[cfg(not(windows))]
    {
        RUNTIME_ROOTS
            .get()
            .and_then(|r| r.app_local_data_dir.as_ref())
            .map(|d| d.join("tools"))
    }
}

pub fn resource_tools_dir() -> Option<PathBuf> {
    RUNTIME_ROOTS
        .get()
        .and_then(|r| r.resource_dir.as_ref())
        .map(|d| d.join("tools"))
}

/// Resolve the writable tools directory used for on-demand downloads and updates.
/// On Windows, always resolves to `<install_dir>/tools` unless `customToolsDir` is explicitly set.
/// On macOS/Linux, prefers `<app_local_data_dir>/tools` over `<install_dir>/tools`.
pub fn resolve_writable_tools_dir(custom_tools_dir: Option<&str>, fallback_install_tools: &Path) -> PathBuf {
    if let Some(custom) = custom_tools_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(custom);
    }
    if let Some(local) = app_local_tools_dir() {
        return local;
    }
    fallback_install_tools.to_path_buf()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveToolRecord {
    pub version: String,
    pub variant: String,
    #[serde(default)]
    pub sha256: Option<String>,
    pub executable_rel: String,
    pub installed_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_folder: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResolvedTool {
    pub executable: PathBuf,
    #[allow(dead_code)]
    pub root_dir: PathBuf,
    pub version: Option<String>,
    pub source: String,
    pub lib_dirs: Vec<PathBuf>,
    pub qt_plugin_dir: Option<PathBuf>,
    pub active_record: Option<ActiveToolRecord>,
}

impl ResolvedTool {
    /// Build platform-appropriate environment overrides (PATH, LD_LIBRARY_PATH, DYLD_LIBRARY_PATH,
    /// QT_PLUGIN_PATH, QT_QPA_PLATFORM) for running this binary directly without `.bat` wrappers.
    pub fn build_env_overrides(&self, tool_name: &str) -> Vec<(String, String)> {
        let mut envs = Vec::new();
        let sep = if cfg!(windows) { ";" } else { ":" };

        let mut path_dirs: Vec<PathBuf> = Vec::new();
        if let Some(parent) = self.executable.parent() {
            path_dirs.push(parent.to_path_buf());
        }
        for lib in &self.lib_dirs {
            if lib.is_dir() && !path_dirs.contains(lib) {
                path_dirs.push(lib.clone());
            }
        }
        if !path_dirs.is_empty() {
            let mut merged: Vec<String> = path_dirs
                .iter()
                .map(|p| p.to_string_lossy().to_string())
                .collect();
            if let Ok(existing) = std::env::var("PATH") {
                if !existing.is_empty() {
                    merged.push(existing);
                }
            }
            envs.push(("PATH".to_string(), merged.join(sep)));
        }

        #[cfg(target_os = "linux")]
        {
            if !self.lib_dirs.is_empty() {
                let mut libs: Vec<String> = self
                    .lib_dirs
                    .iter()
                    .filter(|d| d.is_dir())
                    .map(|d| d.to_string_lossy().to_string())
                    .collect();
                if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
                    if !existing.is_empty() {
                        libs.push(existing);
                    }
                }
                if !libs.is_empty() {
                    envs.push(("LD_LIBRARY_PATH".to_string(), libs.join(":")));
                }
            }
            if tool_name.eq_ignore_ascii_case("colmap")
                && std::env::var_os("DISPLAY").is_none()
                && std::env::var_os("WAYLAND_DISPLAY").is_none()
                && std::env::var_os("QT_QPA_PLATFORM").is_none()
            {
                envs.push(("QT_QPA_PLATFORM".to_string(), "offscreen".to_string()));
            }
        }

        #[cfg(target_os = "macos")]
        {
            if !self.lib_dirs.is_empty() {
                let mut libs: Vec<String> = self
                    .lib_dirs
                    .iter()
                    .filter(|d| d.is_dir())
                    .map(|d| d.to_string_lossy().to_string())
                    .collect();
                if let Ok(existing) = std::env::var("DYLD_LIBRARY_PATH") {
                    if !existing.is_empty() {
                        libs.push(existing);
                    }
                }
                if !libs.is_empty() {
                    envs.push(("DYLD_LIBRARY_PATH".to_string(), libs.join(":")));
                }
            }
        }

        #[cfg(not(target_os = "linux"))]
        let _ = tool_name;

        if let Some(ref qt_dir) = self.qt_plugin_dir {
            if qt_dir.is_dir() {
                let mut parts = vec![qt_dir.to_string_lossy().to_string()];
                if let Ok(existing) = std::env::var("QT_PLUGIN_PATH") {
                    if !existing.is_empty() {
                        parts.push(existing);
                    }
                }
                envs.push(("QT_PLUGIN_PATH".to_string(), parts.join(sep)));
            }
        }

        envs
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrossPlatformToolStatus {
    pub name: String,
    pub display_name: String,
    pub platform: String,
    pub platform_supported: bool,
    pub installed: bool,
    pub executable_path: Option<String>,
    pub active_version: Option<String>,
    pub source: Option<String>,
    pub can_auto_download: bool,
    pub default_variant: Option<String>,
    pub available_variants: Vec<String>,
    pub install_hint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InstallProgressUpdate {
    pub phase: String, // "downloading" | "verifying" | "extracting" | "done"
    pub percent: f64,
    pub downloaded_mb: f64,
    pub total_mb: Option<f64>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct InstallOutcome {
    pub tool_name: String,
    pub version: String,
    pub variant: String,
    pub install_dir: PathBuf,
    pub executable: PathBuf,
    pub sha256: String,
}

fn manifest_override_path(writable_tools_dir: &Path) -> PathBuf {
    writable_tools_dir.join("tool_manifest.json")
}

pub fn load_manifest_for_tools_dir(writable_tools_dir: &Path) -> Result<ToolManifest, String> {
    let override_path = manifest_override_path(writable_tools_dir);
    ToolManifest::load_with_override(Some(&override_path))
}

fn default_binary_names(tool_name: &str) -> &'static [&'static str] {
    match tool_name {
        "ffmpeg" => {
            if cfg!(windows) {
                &["ffmpeg.exe"]
            } else {
                &["ffmpeg"]
            }
        }
        "colmap" => {
            if cfg!(windows) {
                // Prefer colmap.exe over COLMAP.bat to avoid cmd.exe wrapper issues.
                &["colmap.exe", "COLMAP.bat"]
            } else {
                &["colmap"]
            }
        }
        _ => &[],
    }
}

fn find_file_in_dir_order(dir: &Path, names: &[&str], max_depth: usize) -> Option<PathBuf> {
    if !dir.exists() {
        return None;
    }
    for name in names {
        let direct = dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
        let in_bin = dir.join("bin").join(name);
        if in_bin.is_file() {
            return Some(in_bin);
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
                    if names.iter().any(|t| fname.eq_ignore_ascii_case(t)) {
                        return Some(p);
                    }
                }
            } else if p.is_dir() {
                subdirs.push(p);
            }
        }
        for sub in subdirs {
            if let Some(found) = find_file_in_dir_order(&sub, names, max_depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

fn build_resolved_tool(
    tool_name: &str,
    root_dir: PathBuf,
    executable: PathBuf,
    version: Option<String>,
    source: String,
    spec_opt: Option<&ToolArtifactSpec>,
) -> ResolvedTool {
    let mut lib_dirs = Vec::new();
    let mut qt_plugin_dir = None;

    if let Some(spec) = spec_opt {
        for rel in &spec.lib_dirs {
            let candidate = root_dir.join(rel);
            if candidate.is_dir() {
                lib_dirs.push(candidate);
            }
        }
        if let Some(ref qt_rel) = spec.qt_plugin_dir {
            let candidate = root_dir.join(qt_rel);
            if candidate.is_dir() {
                qt_plugin_dir = Some(candidate);
            }
        }
    } else if tool_name.eq_ignore_ascii_case("colmap") {
        for rel in ["bin", "lib", "lib64"] {
            let candidate = root_dir.join(rel);
            if candidate.is_dir() {
                lib_dirs.push(candidate);
            }
        }
        let plugins = root_dir.join("plugins");
        if plugins.is_dir() {
            qt_plugin_dir = Some(plugins);
        }
    }

    ResolvedTool {
        executable,
        root_dir,
        version,
        source,
        lib_dirs,
        qt_plugin_dir,
        active_record: None,
    }
}

fn resolve_versioned_install(
    tool_name: &str,
    tool_root: &Path,
    manifest: Option<&ToolManifest>,
    spec_opt: Option<&ToolArtifactSpec>,
) -> Option<ResolvedTool> {
    if !tool_root.is_dir() {
        return None;
    }

    // 1) Check active.json inside `<tools>/<tool>/active.json`
    let active_path = tool_root.join("active.json");
    if let Ok(raw) = std::fs::read_to_string(&active_path) {
        if let Ok(active) = serde_json::from_str::<ActiveToolRecord>(&raw) {
            let ver_dir = tool_root.join(active.install_folder.as_deref().unwrap_or(&active.version));
            let exe = ver_dir.join(&active.executable_rel);
            let recorded_executable = exe.is_file();
            let executable = if recorded_executable {
                Some(exe)
            } else {
                find_file_in_dir_order(&ver_dir, default_binary_names(tool_name), 3)
            };
            if let Some(found) = executable {
                let active_spec = manifest
                    .and_then(|m| m.resolve_variant(tool_name, TargetPlatform::current().as_str(), Some(&active.variant)))
                    .map(|(_, _, spec)| spec)
                    .or(spec_opt);
                let mut resolved = build_resolved_tool(
                    tool_name,
                    ver_dir,
                    found,
                    Some(active.version.clone()),
                    "app_local".to_string(),
                    active_spec,
                );
                resolved.active_record = recorded_executable.then_some(active);
                return Some(resolved);
            }
        }
    }

    // 2) Scan versioned or flat subdirectories inside `<tools>/<tool>/`
    let names = default_binary_names(tool_name);
    if let Some(found) = find_file_in_dir_order(tool_root, names, 4) {
        return Some(build_resolved_tool(
            tool_name,
            tool_root.to_path_buf(),
            found,
            None,
            "tools_dir".to_string(),
            spec_opt,
        ));
    }

    None
}

fn find_in_system_paths(names: &[&str]) -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for dir in ["/opt/homebrew/bin", "/usr/local/bin"] {
            let base = Path::new(dir);
            for name in names {
                let candidate = base.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

/// Layered resolution for a managed tool:
/// 1) Writable `app_local_data_dir()/tools/<tool>` (or custom override)
/// 2) Bundled/read-only `search_dirs/<tool>` (install_dir/tools, resources/tools, dev src-tauri/tools)
/// 3) System PATH / Homebrew fallback
pub fn resolve_tool(
    tool_name: &str,
    writable_tools_dir: &Path,
    extra_search_dirs: &[PathBuf],
) -> Option<ResolvedTool> {
    let manifest = load_manifest_for_tools_dir(writable_tools_dir).ok();
    let platform = TargetPlatform::current();
    let spec_opt = manifest
        .as_ref()
        .and_then(|m| m.resolve_variant(tool_name, platform.as_str(), None))
        .map(|(_, _, spec)| spec);

    if let Some(resolved) = resolve_versioned_install(tool_name, &writable_tools_dir.join(tool_name), manifest.as_ref(), spec_opt) {
        return Some(resolved);
    }

    for dir in extra_search_dirs {
        let tool_sub = dir.join(tool_name);
        if let Some(mut resolved) = resolve_versioned_install(tool_name, &tool_sub, manifest.as_ref(), spec_opt) {
            resolved.source = if dir.ends_with("src-tauri/tools") || dir.ends_with(r"src-tauri\tools") {
                "dev_tools".to_string()
            } else {
                "bundled".to_string()
            };
            return Some(resolved);
        }
    }

    let names = default_binary_names(tool_name);
    if let Some(sys_bin) = find_in_system_paths(names) {
        let root_dir = sys_bin
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or_else(|| sys_bin.parent().unwrap_or(Path::new(".")))
            .to_path_buf();
        return Some(build_resolved_tool(
            tool_name,
            root_dir,
            sys_bin,
            None,
            "system_path".to_string(),
            spec_opt,
        ));
    }

    None
}

pub fn list_tool_statuses(
    writable_tools_dir: &Path,
    extra_search_dirs: &[PathBuf],
) -> Result<Vec<CrossPlatformToolStatus>, String> {
    let manifest = load_manifest_for_tools_dir(writable_tools_dir)?;
    let platform = TargetPlatform::current();
    let platform_key = platform.as_str().to_string();
    let mut out = Vec::with_capacity(manifest.tools.len());

    for entry in &manifest.tools {
        let plat_entry = entry.platforms.get(&platform_key);
        let resolved = resolve_tool(&entry.name, writable_tools_dir, extra_search_dirs);
        let default_variant = plat_entry.map(|p| p.default_variant.clone());
        let mut available_variants: Vec<String> = plat_entry
            .map(|p| p.variants.keys().cloned().collect())
            .unwrap_or_default();
        available_variants.sort();

        let default_spec = plat_entry.and_then(|p| {
            p.variants
                .get(&p.default_variant)
                .or_else(|| p.variants.values().next())
        });
        let can_auto_download = default_spec.is_some_and(|s| {
            matches!(
                s.source_type,
                SourceType::DirectUrl | SourceType::GithubReleaseAsset
            ) || s.url.as_deref().is_some_and(|u| !u.trim().is_empty())
        });
        let install_hint = default_spec.and_then(|s| s.install_hint.clone());

        out.push(CrossPlatformToolStatus {
            name: entry.name.clone(),
            display_name: if entry.display_name.is_empty() {
                entry.name.clone()
            } else {
                entry.display_name.clone()
            },
            platform: platform_key.clone(),
            platform_supported: platform.is_supported() && plat_entry.is_some(),
            installed: resolved.is_some(),
            executable_path: resolved
                .as_ref()
                .map(|r| r.executable.to_string_lossy().to_string()),
            active_version: resolved.as_ref().and_then(|r| r.version.clone()),
            source: resolved.map(|r| r.source),
            can_auto_download,
            default_variant,
            available_variants,
            install_hint,
        });
    }

    Ok(out)
}

pub async fn install_tool_from_manifest<FLog, FProg>(
    tool_name: &str,
    requested_variant: Option<&str>,
    writable_tools_dir: &Path,
    use_mirror: bool,
    cancel_flag: Arc<AtomicBool>,
    mut on_log: FLog,
    mut on_progress: FProg,
) -> Result<InstallOutcome, String>
where
    FLog: FnMut(String) + Send + 'static,
    FProg: FnMut(InstallProgressUpdate) + Send + 'static,
{
    let manifest = load_manifest_for_tools_dir(writable_tools_dir)?;
    let platform = TargetPlatform::current();
    let platform_key = platform.as_str().to_string();

    let windows_colmap = tool_name == "colmap" && platform == TargetPlatform::WindowsX86_64;
    let requested_variant = if windows_colmap && requested_variant != Some("cpu") {
        let (variant, message) = colmap_gpu::windows_download(&manifest).await;
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("下载已取消".to_string());
        }
        on_log(format!("[ToolManager] COLMAP {message}"));
        Some(variant)
    } else {
        requested_variant
    };
    let (tool_entry, variant_key, spec) = manifest
        .resolve_variant(tool_name, &platform_key, requested_variant)
        .ok_or_else(|| {
            format!(
                "工具 {tool_name} 暂不支持当前平台 ({platform_key})"
            )
        })?;

    let variant_name = variant_key.to_string();
    let base_version = spec.version.clone().unwrap_or_else(|| tool_entry.version.clone());
    let spec = spec.clone();

    let (resolved_version, download_url, expected_sha256) = match spec.source_type {
        SourceType::DirectUrl => {
            let url = spec
                .url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("工具 {tool_name} ({platform_key}/{variant_name}) 缺少下载地址"))?
                .to_string();
            (base_version, url, spec.sha256.clone())
        }
        SourceType::GithubReleaseAsset => {
            let repo = spec
                .github_repo
                .as_deref()
                .ok_or_else(|| format!("工具 {tool_name} 缺少 githubRepo 配置"))?
                .to_string();
            let pattern = spec
                .asset_pattern
                .as_deref()
                .ok_or_else(|| format!("工具 {tool_name} 缺少 assetPattern 配置"))?
                .to_string();
            let exclude = spec.asset_exclude_pattern.clone();
            on_log(format!("[ToolManager] 正在查询 {repo} 最新版本 ({platform_key}/{variant_name}, 匹配 {pattern})..."));
            let asset = tokio::task::spawn_blocking(move || {
                resolve_github_release_asset(&repo, &pattern, exclude.as_deref())
            })
            .await
            .map_err(|e| format!("查询发布版本任务异常: {e}"))??;
            let ver = if base_version != "latest" && !base_version.is_empty() {
                base_version
            } else {
                asset.version
            };
            (ver, asset.download_url, spec.sha256.clone().or(asset.sha256))
        }
        SourceType::ManualOrSystem => {
            if let Some(url) = spec.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                (base_version, url.to_string(), spec.sha256.clone())
            } else {
                let hint = spec
                    .install_hint
                    .as_deref()
                    .unwrap_or("请手动安装并将可执行文件加入 PATH");
                return Err(format!(
                    "{} 在当前平台 ({platform_key}) 暂不支持一键自动下载：{hint}",
                    tool_name.to_uppercase()
                ));
            }
        }
    };

    let archive_fmt = spec.archive.ok_or_else(|| {
        format!("工具 {tool_name} ({platform_key}/{variant_name}) 未配置 archive 格式")
    })?;
    let archive_ext = match archive_fmt {
        ArchiveFormat::Zip => "zip",
        ArchiveFormat::TarGz => "tar.gz",
        ArchiveFormat::TarXz => "tar.xz",
    };

    let staging_root = writable_tools_dir.join(".staging");
    std::fs::create_dir_all(&staging_root)
        .map_err(|e| format!("创建工具暂存目录失败 ({}): {e}", staging_root.display()))?;
    let install_folder = windows_colmap.then(|| format!("{resolved_version}-{variant_name}"));
    let folder = install_folder.as_deref().unwrap_or(&resolved_version);
    let archive_path = staging_root.join(format!("{tool_name}-{folder}.{archive_ext}"));
    let extract_dir = staging_root.join(format!("{tool_name}-{folder}-extract"));
    let part_path = staging_root.join(format!("{tool_name}-{folder}.{archive_ext}.part"));

    let action_note = if archive_path.is_file() {
        "检查本地缓存安装包"
    } else if part_path.is_file() {
        "继续断点续传"
    } else {
        "开始下载"
    };
    on_log(format!(
        "[ToolManager] {action_note} {tool_name} ({resolved_version} · {platform_key}/{variant_name}) -> {}",
        archive_path.display()
    ));

    let dl_url = download_url.clone();
    let dl_dest = archive_path.clone();
    let dl_sha = expected_sha256.clone();
    let dl_cancel = cancel_flag.clone();
    let (prog_tx, mut prog_rx) = tokio::sync::mpsc::unbounded_channel::<(u64, Option<u64>)>();

    let dl_handle = tokio::task::spawn_blocking(move || {
        download_file_with_progress(
            &dl_url,
            &dl_dest,
            use_mirror,
            dl_sha.as_deref(),
            &dl_cancel,
            move |downloaded, total| {
                let _ = prog_tx.send((downloaded, total));
            },
        )
    });

    while let Some((downloaded, total)) = prog_rx.recv().await {
        let dl_mb = (downloaded as f64) / (1024.0 * 1024.0);
        let tot_mb = total.map(|t| (t as f64) / (1024.0 * 1024.0));
        let pct = match total {
            Some(t) if t > 0 => ((downloaded as f64 * 100.0) / t as f64).min(100.0),
            _ => 0.0,
        };
        on_progress(InstallProgressUpdate {
            phase: "downloading".to_string(),
            percent: (pct * 10.0).round() / 10.0,
            downloaded_mb: (dl_mb * 100.0).round() / 100.0,
            total_mb: tot_mb.map(|v| (v * 100.0).round() / 100.0),
        });
    }

    let actual_sha256 = dl_handle
        .await
        .map_err(|e| format!("下载线程异常: {e}"))??;

    if cancel_flag.load(Ordering::Relaxed) {
        return Err("下载已取消".to_string());
    }

    on_log(format!("[ToolManager] 安装包就绪且 SHA-256 校验通过 ({actual_sha256})，正在解压..."));
    on_progress(InstallProgressUpdate {
        phase: "extracting".to_string(),
        percent: 100.0,
        downloaded_mb: 0.0,
        total_mb: None,
    });

    extract_archive_safe(&archive_path, &extract_dir, archive_fmt).await?;

    cleanup_extracted_files(&extract_dir, &spec.cleanup_globs);
    ensure_unix_executable_permissions(&extract_dir, &spec.executable);

    let exe_rel = Path::new(&spec.executable);
    let verified_exe_rel = if extract_dir.join(exe_rel).is_file() {
        spec.executable.clone()
    } else {
        let names = default_binary_names(tool_name);
        let found = find_file_in_dir_order(&extract_dir, names, 4).ok_or_else(|| {
            format!(
                "解压完成但未找到目标可执行文件 ({})，请检查安装包结构",
                spec.executable
            )
        })?;
        found
            .strip_prefix(&extract_dir)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| spec.executable.clone())
    };

    let tool_base_dir = writable_tools_dir.join(tool_name);
    std::fs::create_dir_all(&tool_base_dir)
        .map_err(|e| format!("创建工具安装目录失败 ({}): {e}", tool_base_dir.display()))?;
    let final_version_dir = tool_base_dir.join(folder);
    if final_version_dir.exists() {
        std::fs::remove_dir_all(&final_version_dir)
            .map_err(|e| format!("清理旧版本目录失败 ({}): {e}", final_version_dir.display()))?;
    }
    if let Err(err) = downloader::move_dir_or_file_with_retry(&extract_dir, &final_version_dir) {
        return Err(format!("提交工具安装目录失败 ({}): {err}", final_version_dir.display()));
    }

    let active_record = ActiveToolRecord {
        version: resolved_version.clone(),
        variant: variant_name.clone(),
        sha256: Some(actual_sha256.clone()),
        executable_rel: verified_exe_rel.clone(),
        installed_at: chrono::Utc::now().to_rfc3339(),
        install_folder,
    };
    let active_json = serde_json::to_string_pretty(&active_record)
        .map_err(|e| format!("序列化 active.json 失败: {e}"))?;
    std::fs::write(tool_base_dir.join("active.json"), active_json)
        .map_err(|e| format!("写入 active.json 失败: {e}"))?;

    // Only clean up cached archive after extraction and final commit succeed.
    downloader::remove_cached_archive(&archive_path);

    on_progress(InstallProgressUpdate {
        phase: "done".to_string(),
        percent: 100.0,
        downloaded_mb: 0.0,
        total_mb: None,
    });

    Ok(InstallOutcome {
        tool_name: tool_name.to_string(),
        version: resolved_version,
        variant: variant_name,
        executable: final_version_dir.join(&verified_exe_rel),
        install_dir: final_version_dir,
        sha256: actual_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_platform_maps_expected_triplets() {
        assert_eq!(
            TargetPlatform::from_os_arch("windows", "x86_64").as_str(),
            "windows-x86_64"
        );
        assert_eq!(
            TargetPlatform::from_os_arch("linux", "x86_64").as_str(),
            "linux-x86_64"
        );
        assert_eq!(
            TargetPlatform::from_os_arch("macos", "x86_64").as_str(),
            "macos-x86_64"
        );
        assert_eq!(
            TargetPlatform::from_os_arch("macos", "aarch64").as_str(),
            "macos-aarch64"
        );
        assert!(!TargetPlatform::from_os_arch("freebsd", "x86_64").is_supported());
    }

    #[test]
    fn resolve_tool_prefers_writable_active_version_over_bundled() {
        let base = std::env::temp_dir().join(format!("3dgs_tm_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let writable = base.join("app_local/tools");
        let bundled = base.join("bundled/tools");

        let bin_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        let writable_ver = writable.join("ffmpeg/7.1/bin");
        let bundled_ver = bundled.join("ffmpeg/bin");
        std::fs::create_dir_all(&writable_ver).unwrap();
        std::fs::create_dir_all(&bundled_ver).unwrap();
        std::fs::write(writable_ver.join(bin_name), b"new").unwrap();
        std::fs::write(bundled_ver.join(bin_name), b"old").unwrap();

        let rec = ActiveToolRecord {
            version: "7.1".to_string(),
            variant: "default".to_string(),
            sha256: None,
            executable_rel: format!("bin/{bin_name}"),
            installed_at: "2026-01-01T00:00:00Z".to_string(),
            install_folder: None,
        };
        std::fs::write(
            writable.join("ffmpeg/active.json"),
            serde_json::to_string_pretty(&rec).unwrap(),
        )
        .unwrap();

        let resolved = resolve_tool("ffmpeg", &writable, &[bundled]).expect("must resolve ffmpeg");
        assert_eq!(resolved.source, "app_local");
        assert_eq!(resolved.version.as_deref(), Some("7.1"));
        assert!(resolved.executable.starts_with(&writable));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_colmap_uses_the_active_variant_folder_for_the_same_version() {
        let base = std::env::temp_dir().join(format!("3dgs_tm_colmap_{}", std::process::id()));
        let bin = if cfg!(windows) { "colmap.exe" } else { "colmap" };
        for folder in ["4.2.1", "4.2.1-cpu"] {
            let dir = base.join("colmap").join(folder).join("bin");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(bin), b"bin").unwrap();
        }
        let active = ActiveToolRecord {
            version: "4.2.1".into(),
            variant: "cpu".into(),
            sha256: None,
            executable_rel: format!("bin/{bin}"),
            installed_at: "2026-12-21T00:00:00Z".into(),
            install_folder: Some("4.2.1-cpu".into()),
        };
        std::fs::write(base.join("colmap/active.json"), serde_json::to_vec(&active).unwrap()).unwrap();
        let resolved = resolve_tool("colmap", &base, &[]).unwrap();
        assert_eq!(resolved.executable, base.join("colmap/4.2.1-cpu/bin").join(bin));
        assert_eq!(resolved.version.as_deref(), Some("4.2.1"));
        assert_eq!(resolved.active_record.unwrap().variant, "cpu");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_env_overrides_sets_qt_plugin_path_and_bin_path() {
        let base = std::env::temp_dir().join(format!("3dgs_tm_env_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("bin")).unwrap();
        std::fs::create_dir_all(base.join("plugins")).unwrap();
        let exe = base.join("bin/colmap.exe");
        std::fs::write(&exe, b"bin").unwrap();

        let resolved = ResolvedTool {
            executable: exe,
            root_dir: base.clone(),
            version: Some("3.12".to_string()),
            source: "app_local".to_string(),
            lib_dirs: vec![base.join("bin")],
            qt_plugin_dir: Some(base.join("plugins")),
            active_record: None,
        };
        let envs = resolved.build_env_overrides("colmap");
        assert!(envs.iter().any(|(k, v)| k == "PATH" && v.contains("bin")));
        assert!(envs
            .iter()
            .any(|(k, v)| k == "QT_PLUGIN_PATH" && v.contains("plugins")));

        let _ = std::fs::remove_dir_all(&base);
    }
}
