use super::manifest::{matches_asset, wildcard_match, ArchiveFormat};
use async_zip::base::read::stream::ZipFileReader;
use flate2::read::GzDecoder;
use liblzma::read::XzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tar::Archive;
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};

#[derive(Debug, Clone)]
pub struct ResolvedReleaseAsset {
    pub version: String,
    pub download_url: String,
    pub sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: Option<String>,
    assets: Vec<GithubAsset>,
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
}

fn build_http_agent(timeout_secs: u64) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build();
    ureq::Agent::new_with_config(config)
}

pub fn resolve_github_release_asset(
    repo: &str,
    asset_pattern: &str,
    exclude_pattern: Option<&str>,
) -> Result<ResolvedReleaseAsset, String> {
    let api_url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let agent = build_http_agent(30);
    let mut resp = agent
        .get(&api_url)
        .header("User-Agent", "3DGS-Studio/1.0")
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("查询 GitHub Release 失败 ({repo}): {e}"))?;

    let raw = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("读取 GitHub Release 响应失败 ({repo}): {e}"))?;
    let release: GithubRelease = serde_json::from_str(&raw)
        .map_err(|e| format!("解析 GitHub Release 元数据失败 ({repo}): {e}"))?;

    let asset = release
        .assets
        .into_iter()
        .find(|a| matches_asset(asset_pattern, exclude_pattern, &a.name))
        .ok_or_else(|| format!("未在 {repo} 最新版本中找到匹配 {asset_pattern} 的安装包"))?;

    let sha256 = asset
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() == 64);

    let version = release
        .tag_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("latest")
        .trim_start_matches('v')
        .to_string();

    Ok(ResolvedReleaseAsset {
        version,
        download_url: asset.browser_download_url,
        sha256,
    })
}

pub fn mirror_url_for(url: &str, use_mirror: bool) -> Option<String> {
    if use_mirror && url.starts_with("https://github.com/") {
        Some(format!("https://ghfast.top/{url}"))
    } else {
        None
    }
}

pub fn download_file_with_progress(
    url: &str,
    dest: &Path,
    use_mirror: bool,
    expected_sha256: Option<&str>,
    cancel_flag: &Arc<AtomicBool>,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<String, String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("创建下载缓存目录失败 ({}): {e}", parent.display()))?;
    }

    let attempt_urls: Vec<String> = match mirror_url_for(url, use_mirror) {
        Some(m) => vec![m, url.to_string()],
        None => vec![url.to_string()],
    };

    let mut last_err = String::new();
    for (idx, candidate_url) in attempt_urls.iter().enumerate() {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("下载已取消".to_string());
        }
        match stream_single_download(candidate_url, dest, cancel_flag, &mut on_progress) {
            Ok(actual_sha256) => {
                if let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
                    if !actual_sha256.eq_ignore_ascii_case(expected) {
                        let _ = std::fs::remove_file(dest);
                        return Err(format!(
                            "SHA-256 校验失败: 期望 {expected}，实际 {actual_sha256}"
                        ));
                    }
                }
                return Ok(actual_sha256);
            }
            Err(err) => {
                let _ = std::fs::remove_file(dest);
                if cancel_flag.load(Ordering::Relaxed) {
                    return Err(err);
                }
                last_err = err;
                if idx + 1 < attempt_urls.len() {
                    continue;
                }
            }
        }
    }

    Err(last_err)
}

fn stream_single_download(
    url: &str,
    dest: &Path,
    cancel_flag: &Arc<AtomicBool>,
    on_progress: &mut impl FnMut(u64, Option<u64>),
) -> Result<String, String> {
    let agent = build_http_agent(1800);
    let resp = agent
        .get(url)
        .header("User-Agent", "3DGS-Studio/1.0")
        .call()
        .map_err(|e| format!("请求下载地址失败 ({url}): {e}"))?;

    if let Some(ctype) = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
    {
        if ctype.to_ascii_lowercase().starts_with("text/html") {
            return Err(format!("下载地址返回了 HTML 页面而非安装包 ({url})"));
        }
    }

    let total_bytes: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0);

    let mut file = std::fs::File::create(dest)
        .map_err(|e| format!("创建临时下载文件失败 ({}): {e}", dest.display()))?;
    let mut reader = resp.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 128 * 1024];
    let mut downloaded = 0u64;
    let mut last_tick = Instant::now();

    loop {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("下载已取消".to_string());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("读取下载流失败: {e}"))?;
        if n == 0 {
            break;
        }
        use std::io::Write;
        file.write_all(&buf[..n])
            .map_err(|e| format!("写入下载文件失败: {e}"))?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        if last_tick.elapsed() >= Duration::from_millis(250) {
            on_progress(downloaded, total_bytes);
            last_tick = Instant::now();
        }
    }
    on_progress(downloaded, total_bytes);

    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Sanitize an archive entry path to prevent Zip-Slip / Tar-Slip traversal attacks.
pub fn sanitize_archive_rel_path(raw: &str) -> Result<Option<PathBuf>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let normalized = trimmed.replace('\\', "/");
    let has_drive = normalized
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic())
        && normalized.as_bytes().get(1) == Some(&b':');
    if has_drive || normalized.starts_with('/') {
        return Err(format!("压缩包包含绝对路径或盘符（安全拦截）: {raw}"));
    }
    let mut out = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("压缩包包含越界跳转路径（Zip Slip 拦截）: {raw}"));
            }
        }
    }
    if out.as_os_str().is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

pub async fn extract_archive_safe(
    archive_path: &Path,
    dest_dir: &Path,
    format: ArchiveFormat,
) -> Result<(), String> {
    if dest_dir.exists() {
        std::fs::remove_dir_all(dest_dir)
            .map_err(|e| format!("清理暂存解压目录失败 ({}): {e}", dest_dir.display()))?;
    }
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("创建暂存解压目录失败 ({}): {e}", dest_dir.display()))?;

    match format {
        ArchiveFormat::Zip => extract_zip_safe(archive_path, dest_dir).await?,
        ArchiveFormat::TarGz => {
            let ap = archive_path.to_path_buf();
            let dd = dest_dir.to_path_buf();
            tokio::task::spawn_blocking(move || extract_tar_gz_safe(&ap, &dd))
                .await
                .map_err(|e| format!("解压任务异常: {e}"))??;
        }
        ArchiveFormat::TarXz => {
            let ap = archive_path.to_path_buf();
            let dd = dest_dir.to_path_buf();
            tokio::task::spawn_blocking(move || extract_tar_xz_safe(&ap, &dd))
                .await
                .map_err(|e| format!("解压任务异常: {e}"))??;
        }
    }

    flatten_single_top_dir(dest_dir)?;
    Ok(())
}

async fn extract_zip_safe(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = tokio::fs::File::open(archive_path)
        .await
        .map_err(|e| format!("打开 ZIP 文件失败 ({}): {e}", archive_path.display()))?;
    let mut reader = tokio::io::BufReader::new(file);
    let mut zip_reader = ZipFileReader::new((&mut reader).compat());

    while let Some(mut entry) = zip_reader
        .next_with_entry()
        .await
        .map_err(|e| format!("读取 ZIP 条目失败: {e}"))?
    {
        let raw_name = entry
            .reader()
            .entry()
            .filename()
            .as_str()
            .map_err(|e| format!("ZIP 文件名编码无效: {e}"))?
            .to_string();
        let is_dir = raw_name.ends_with('/') || raw_name.ends_with('\\');
        if let Some(rel) = sanitize_archive_rel_path(&raw_name)? {
            let target = dest_dir.join(&rel);
            if is_dir {
                tokio::fs::create_dir_all(&target)
                    .await
                    .map_err(|e| format!("创建目录失败 ({}): {e}", target.display()))?;
            } else {
                if let Some(parent) = target.parent() {
                    tokio::fs::create_dir_all(parent)
                        .await
                        .map_err(|e| format!("创建父目录失败 ({}): {e}", parent.display()))?;
                }
                let mut out = tokio::fs::File::create(&target)
                    .await
                    .map_err(|e| format!("创建输出文件失败 ({}): {e}", target.display()))?;
                let mut entry_reader = entry.reader_mut().compat();
                tokio::io::copy(&mut entry_reader, &mut out)
                    .await
                    .map_err(|e| format!("解压文件失败 ({raw_name}): {e}"))?;
                #[cfg(unix)]
                if let Some(mode) = entry.reader().entry().unix_permissions() {
                    if mode != 0 {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = tokio::fs::set_permissions(
                            &target,
                            std::fs::Permissions::from_mode(mode as u32),
                        )
                        .await;
                    }
                }
            }
        }
        zip_reader = entry
            .skip()
            .await
            .map_err(|e| format!("推进 ZIP 流失败: {e}"))?;
    }
    Ok(())
}

fn extract_tar_gz_safe(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive_path)
        .map_err(|e| format!("打开 tar.gz 失败 ({}): {e}", archive_path.display()))?;
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    unpack_tar_safe(Archive::new(decoder), dest_dir)
}

fn extract_tar_xz_safe(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(archive_path)
        .map_err(|e| format!("打开 tar.xz 失败 ({}): {e}", archive_path.display()))?;
    let decoder = XzDecoder::new(std::io::BufReader::new(file));
    unpack_tar_safe(Archive::new(decoder), dest_dir)
}

fn unpack_tar_safe<R: Read>(mut archive: Archive<R>, dest_dir: &Path) -> Result<(), String> {
    let entries = archive
        .entries()
        .map_err(|e| format!("读取 tar 归档失败: {e}"))?;
    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("读取 tar 条目失败: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("读取 tar 路径失败: {e}"))?
            .to_string_lossy()
            .to_string();
        let Some(rel) = sanitize_archive_rel_path(&raw_path)? else {
            continue;
        };
        let target = dest_dir.join(&rel);
        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() {
            std::fs::create_dir_all(&target)
                .map_err(|e| format!("创建目录失败 ({}): {e}", target.display()))?;
        } else if entry_type.is_file() {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建父目录失败 ({}): {e}", parent.display()))?;
            }
            entry
                .unpack(&target)
                .map_err(|e| format!("解压文件失败 ({raw_path}): {e}"))?;
        } else if entry_type.is_symlink() {
            if let Ok(Some(link_target)) = entry.link_name() {
                let link_str = link_target.to_string_lossy().to_string();
                // Allow only relative symlinks that stay inside dest_dir.
                if sanitize_archive_rel_path(&link_str).is_ok() {
                    if let Some(parent) = target.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    #[cfg(unix)]
                    {
                        let _ = std::os::unix::fs::symlink(&link_target, &target);
                    }
                }
            }
        }
    }
    Ok(())
}

/// If an archive unpacked into a single wrapper folder (e.g. `ffmpeg-master-latest-win64-gpl/`),
/// lift its children directly into `dest_dir` so relative paths like `bin/ffmpeg` stay uniform.
fn flatten_single_top_dir(dest_dir: &Path) -> Result<(), String> {
    let entries: Vec<PathBuf> = std::fs::read_dir(dest_dir)
        .map_err(|e| format!("检查解压目录失败: {e}"))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    if entries.len() != 1 || !entries[0].is_dir() {
        return Ok(());
    }
    let wrapper = &entries[0];
    let temp_wrapper = dest_dir.join("__flatten_tmp__");
    if temp_wrapper.exists() {
        let _ = std::fs::remove_dir_all(&temp_wrapper);
    }
    std::fs::rename(wrapper, &temp_wrapper)
        .map_err(|e| format!("重命名顶层解压目录失败: {e}"))?;
    for child in std::fs::read_dir(&temp_wrapper)
        .map_err(|e| format!("读取顶层解压目录失败: {e}"))?
        .flatten()
    {
        let child_path = child.path();
        if let Some(name) = child_path.file_name() {
            std::fs::rename(&child_path, dest_dir.join(name))
                .map_err(|e| format!("展开解压文件失败: {e}"))?;
        }
    }
    let _ = std::fs::remove_dir_all(&temp_wrapper);
    Ok(())
}

pub fn cleanup_extracted_files(root: &Path, globs: &[String]) {
    if globs.is_empty() || !root.is_dir() {
        return;
    }
    fn walk(dir: &Path, globs: &[String]) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, globs);
                } else if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
                    if globs.iter().any(|g| wildcard_match(g, fname)) {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
    }
    walk(root, globs);
}

pub fn ensure_unix_executable_permissions(root: &Path, primary_rel: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let primary = root.join(primary_rel);
        if primary.is_file() {
            let _ = std::fs::set_permissions(&primary, std::fs::Permissions::from_mode(0o755));
        }
        let bin_dir = root.join("bin");
        if bin_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&bin_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
                    }
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (root, primary_rel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_archive_rel_path_blocks_zip_slip() {
        assert_eq!(
            sanitize_archive_rel_path("bin/ffmpeg.exe").unwrap(),
            Some(PathBuf::from("bin/ffmpeg.exe"))
        );
        assert!(sanitize_archive_rel_path("../evil").is_err());
        assert!(sanitize_archive_rel_path("a/../../evil").is_err());
        assert!(sanitize_archive_rel_path("/etc/passwd").is_err());
        assert!(sanitize_archive_rel_path(r"C:\Windows\System32\cmd.exe").is_err());
    }

    #[test]
    fn flatten_single_top_dir_unwraps_nested_root() {
        let base = std::env::temp_dir().join(format!("3dgs_flatten_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("ffmpeg-7.1/bin")).unwrap();
        std::fs::write(base.join("ffmpeg-7.1/bin/ffmpeg"), b"bin").unwrap();

        flatten_single_top_dir(&base).unwrap();
        assert!(base.join("bin/ffmpeg").is_file());
        assert!(!base.join("ffmpeg-7.1").exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
