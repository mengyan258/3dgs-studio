use super::manifest::{matches_asset, wildcard_match, ArchiveFormat};
use async_zip::base::read::stream::ZipFileReader;
use flate2::read::GzDecoder;
use liblzma::read::XzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tar::Archive;
use tokio::io::AsyncWriteExt;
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

fn build_download_agent(timeout_secs: u64) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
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

fn sidecar_path(dest: &Path, suffix: &str) -> PathBuf {
    let name = dest
        .file_name()
        .map(|n| format!("{}{suffix}", n.to_string_lossy()))
        .unwrap_or_else(|| format!("download{suffix}"));
    dest.with_file_name(name)
}

fn sha256_file_sync(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("打开校验文件失败 ({}): {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("读取校验文件失败 ({}): {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn check_cached_archive(
    dest: &Path,
    base_url: &str,
    expected_sha256: Option<&str>,
) -> Option<(String, u64)> {
    let meta = std::fs::metadata(dest).ok()?;
    let len = meta.len();
    if !meta.is_file() || len == 0 {
        return None;
    }
    let verified_path = sidecar_path(dest, ".verified");
    if let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(actual) = sha256_file_sync(dest) {
            if actual.eq_ignore_ascii_case(expected) {
                return Some((actual, len));
            }
        }
        let _ = std::fs::remove_file(dest);
        let _ = std::fs::remove_file(&verified_path);
        return None;
    }
    if let Ok(raw) = std::fs::read_to_string(&verified_path) {
        let mut lines = raw.lines();
        let saved_url = lines.next().unwrap_or("");
        let saved_len = lines.next().and_then(|s| s.trim().parse::<u64>().ok());
        let saved_sha = lines.next().map(str::trim).unwrap_or("");
        if saved_url == base_url && saved_len == Some(len) && saved_sha.len() == 64 {
            if let Ok(actual) = sha256_file_sync(dest) {
                if actual.eq_ignore_ascii_case(saved_sha) {
                    return Some((actual, len));
                }
            }
        }
    }
    let _ = std::fs::remove_file(dest);
    let _ = std::fs::remove_file(&verified_path);
    None
}

fn write_verified_receipt(dest: &Path, base_url: &str, len: u64, sha256: &str) {
    let verified_path = sidecar_path(dest, ".verified");
    let _ = std::fs::write(verified_path, format!("{base_url}\n{len}\n{sha256}"));
}

pub(crate) fn remove_cached_archive(dest: &Path) {
    let _ = std::fs::remove_file(dest);
    let _ = std::fs::remove_file(sidecar_path(dest, ".verified"));
}

fn parse_content_range(raw: &str) -> Option<(Option<u64>, Option<u64>)> {
    let rest = raw.trim().strip_prefix("bytes")?.trim();
    let (range_part, total_part) = rest.split_once('/')?;
    let total = if total_part.trim() == "*" {
        None
    } else {
        total_part.trim().parse::<u64>().ok()
    };
    let start = if range_part.trim() == "*" {
        None
    } else {
        let (s, _) = range_part.split_once('-')?;
        s.trim().parse::<u64>().ok()
    };
    Some((start, total))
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

    if let Some((cached_sha, cached_len)) = check_cached_archive(dest, url, expected_sha256) {
        on_progress(cached_len, Some(cached_len));
        return Ok(cached_sha);
    }

    let part_path = sidecar_path(dest, ".part");
    let meta_path = sidecar_path(dest, ".part.meta");

    let attempt_urls: Vec<String> = match mirror_url_for(url, use_mirror) {
        Some(m) => vec![m, url.to_string()],
        None => vec![url.to_string()],
    };

    let mut last_err = String::new();
    for (idx, candidate_url) in attempt_urls.iter().enumerate() {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("下载已取消".to_string());
        }
        match stream_resumable_download(
            url,
            candidate_url,
            &part_path,
            &meta_path,
            cancel_flag,
            &mut on_progress,
        ) {
            Ok((actual_sha256, len)) => {
                if let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
                    if !actual_sha256.eq_ignore_ascii_case(expected) {
                        let _ = std::fs::remove_file(&part_path);
                        let _ = std::fs::remove_file(&meta_path);
                        return Err(format!(
                            "SHA-256 校验失败: 期望 {expected}，实际 {actual_sha256}"
                        ));
                    }
                }
                move_dir_or_file_with_retry(&part_path, dest)
                    .map_err(|e| format!("提交下载安装包失败 ({}): {e}", dest.display()))?;
                let _ = std::fs::remove_file(&meta_path);
                write_verified_receipt(dest, url, len, &actual_sha256);
                return Ok(actual_sha256);
            }
            Err(err) => {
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

fn stream_resumable_download(
    base_url: &str,
    candidate_url: &str,
    part_path: &Path,
    meta_path: &Path,
    cancel_flag: &Arc<AtomicBool>,
    on_progress: &mut impl FnMut(u64, Option<u64>),
) -> Result<(String, u64), String> {
    let mut existing_len = std::fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
    let mut saved_etag = String::new();
    if existing_len > 0 {
        if let Ok(raw) = std::fs::read_to_string(meta_path) {
            let mut lines = raw.lines();
            let saved_url = lines.next().unwrap_or("");
            if saved_url == base_url {
                saved_etag = lines.next().unwrap_or("").trim().to_string();
            } else {
                existing_len = 0;
            }
        } else {
            existing_len = 0;
        }
    }

    let agent = build_download_agent(1800);
    let mut req = agent
        .get(candidate_url)
        .header("User-Agent", "3DGS-Studio/1.0");
    if existing_len > 0 {
        req = req.header("Range", &format!("bytes={existing_len}-"));
        if !saved_etag.is_empty() {
            req = req.header("If-Range", &saved_etag);
        }
    }
    let mut resp = req
        .call()
        .map_err(|e| format!("请求下载地址失败 ({candidate_url}): {e}"))?;

    let status = resp.status().as_u16();
    if status == 416 {
        let total = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range)
            .and_then(|(_, tot)| tot);
        if existing_len > 0 && total == Some(existing_len) {
            on_progress(existing_len, Some(existing_len));
            let sha = sha256_file_sync(part_path)?;
            return Ok((sha, existing_len));
        }
        // Local partial file is out of range (e.g. remote file shrank); reset and fetch from 0.
        let _ = std::fs::remove_file(part_path);
        let _ = std::fs::remove_file(meta_path);
        resp = agent
            .get(candidate_url)
            .header("User-Agent", "3DGS-Studio/1.0")
            .call()
            .map_err(|e| format!("重新请求下载地址失败 ({candidate_url}): {e}"))?;
    }

    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("下载失败 (HTTP {status}): {candidate_url}"));
    }

    if let Some(ctype) = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
    {
        if ctype.to_ascii_lowercase().starts_with("text/html") {
            return Err(format!(
                "下载地址返回了 HTML 页面而非安装包 ({candidate_url})"
            ));
        }
    }

    let content_length: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0);
    let resp_etag = resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let (mut file, mut downloaded, total_bytes) = if status == 206 && existing_len > 0 {
        let cr = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range);
        if let Some((Some(start), total)) = cr {
            if start == existing_len {
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .append(true)
                    .open(part_path)
                    .map_err(|e| format!("追加断点续传文件失败 ({}): {e}", part_path.display()))?;
                (
                    f,
                    existing_len,
                    total.or_else(|| content_length.map(|n| existing_len + n)),
                )
            } else {
                let f = std::fs::File::create(part_path)
                    .map_err(|e| format!("创建临时下载文件失败 ({}): {e}", part_path.display()))?;
                (f, 0u64, total.or(content_length))
            }
        } else {
            let f = std::fs::File::create(part_path)
                .map_err(|e| format!("创建临时下载文件失败 ({}): {e}", part_path.display()))?;
            (f, 0u64, content_length)
        }
    } else {
        let f = std::fs::File::create(part_path)
            .map_err(|e| format!("创建临时下载文件失败 ({}): {e}", part_path.display()))?;
        (f, 0u64, content_length)
    };

    let _ = std::fs::write(meta_path, format!("{base_url}\n{resp_etag}"));

    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 128 * 1024];
    let mut last_tick = Instant::now();
    if downloaded > 0 {
        on_progress(downloaded, total_bytes);
    }

    loop {
        if cancel_flag.load(Ordering::Relaxed) {
            use std::io::Write;
            let _ = file.flush();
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
        downloaded += n as u64;
        if last_tick.elapsed() >= Duration::from_millis(250) {
            on_progress(downloaded, total_bytes);
            last_tick = Instant::now();
        }
    }
    {
        use std::io::Write;
        file.flush()
            .map_err(|e| format!("刷新下载缓存失败: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("落盘下载文件失败: {e}"))?;
    }
    drop(file);
    on_progress(downloaded, total_bytes);

    if let Some(expected_total) = total_bytes {
        if downloaded != expected_total {
            return Err(format!(
                "下载连接提前中断（已下载 {downloaded} / {expected_total} 字节），下次可从断点继续"
            ));
        }
    }

    let sha = sha256_file_sync(part_path)?;
    Ok((sha, downloaded))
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
                out.flush()
                    .await
                    .map_err(|e| format!("刷新输出文件失败 ({raw_name}): {e}"))?;
                out.shutdown()
                    .await
                    .map_err(|e| format!("关闭输出文件失败 ({raw_name}): {e}"))?;
                drop(out);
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

fn is_transient_windows_lock(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

/// Move a file or directory with short retries for transient Windows Defender / indexer locks,
/// falling back to recursive copy + best-effort cleanup when directory rename is blocked.
pub(crate) fn move_dir_or_file_with_retry(src: &Path, dst: &Path) -> std::io::Result<()> {
    let mut last_err = None;
    for attempt in 0..12u64 {
        match std::fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_windows_lock(&err) => {
                last_err = Some(err);
                std::thread::sleep(Duration::from_millis(40 * (attempt + 1)));
            }
            Err(err) => return Err(err),
        }
    }
    if src.is_dir() {
        copy_dir_recursive(src, dst)?;
        let _ = std::fs::remove_dir_all(src);
        return Ok(());
    }
    if src.is_file() {
        std::fs::copy(src, dst)?;
        let _ = std::fs::remove_file(src);
        return Ok(());
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::new(ErrorKind::PermissionDenied, "rename failed")))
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
    let wrapper_name = wrapper.file_name();
    let has_colliding_child = std::fs::read_dir(wrapper)
        .map_err(|e| format!("读取顶层解压目录失败: {e}"))?
        .flatten()
        .any(|child| wrapper_name.is_some_and(|w| child.file_name() == w));

    let source_dir = if has_colliding_child {
        let temp_wrapper = dest_dir.join("__flatten_tmp__");
        if temp_wrapper.exists() {
            let _ = std::fs::remove_dir_all(&temp_wrapper);
        }
        move_dir_or_file_with_retry(wrapper, &temp_wrapper)
            .map_err(|e| format!("重命名顶层解压目录失败: {e}"))?;
        temp_wrapper
    } else {
        wrapper.clone()
    };

    for child in std::fs::read_dir(&source_dir)
        .map_err(|e| format!("读取顶层解压目录失败: {e}"))?
        .flatten()
    {
        let child_path = child.path();
        if let Some(name) = child_path.file_name() {
            move_dir_or_file_with_retry(&child_path, &dest_dir.join(name))
                .map_err(|e| format!("展开解压文件失败: {e}"))?;
        }
    }
    let _ = std::fs::remove_dir_all(&source_dir);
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

    #[test]
    fn parse_content_range_handles_standard_and_star_headers() {
        assert_eq!(parse_content_range("bytes 100-199/500"), Some((Some(100), Some(500))));
        assert_eq!(parse_content_range("bytes */500"), Some((None, Some(500))));
        assert_eq!(parse_content_range("bytes 0-9/*"), Some((Some(0), None)));
        assert_eq!(parse_content_range("invalid"), None);
    }

    #[test]
    fn download_file_resumes_with_http_range_and_reuses_verified_cache() {
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::atomic::AtomicUsize;

        let payload = b"0123456789";
        let expected_sha = format!("{:x}", Sha256::digest(payload));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = hits.clone();

        let server = std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut s = stream.unwrap();
                let mut req_buf = [0u8; 1024];
                let n = s.read(&mut req_buf).unwrap();
                let req_str = String::from_utf8_lossy(&req_buf[..n]).to_string();
                let count = hits_srv.fetch_add(1, Ordering::SeqCst);
                if count == 0 {
                    // Simulate truncated transfer after first 5 bytes.
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n";
                    s.write_all(hdr.as_bytes()).unwrap();
                    s.write_all(&payload[..5]).unwrap();
                } else {
                    assert!(req_str.to_ascii_lowercase().contains("range: bytes=5-"), "{req_str}");
                    let hdr = "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 5-9/10\r\nContent-Length: 5\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n";
                    s.write_all(hdr.as_bytes()).unwrap();
                    s.write_all(&payload[5..]).unwrap();
                }
            }
        });

        let base = std::env::temp_dir().join(format!("3dgs_resume_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dest = base.join("archive.zip");
        let url = format!("http://{addr}/archive.zip");
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. First attempt drops at 5/10 bytes, preserving .part for resume.
        let first = download_file_with_progress(&url, &dest, false, Some(&expected_sha), &cancel, |_, _| {});
        assert!(first.is_err());
        assert!(!dest.exists());
        assert_eq!(std::fs::metadata(sidecar_path(&dest, ".part")).unwrap().len(), 5);

        // 2. Second attempt resumes from byte 5 via Range and commits dest.
        let sha1 = download_file_with_progress(&url, &dest, false, Some(&expected_sha), &cancel, |_, _| {}).unwrap();
        assert_eq!(sha1, expected_sha);
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        assert!(!sidecar_path(&dest, ".part").exists());

        // 3. Third attempt reuses verified cached archive without hitting server.
        let sha2 = download_file_with_progress(&url, &dest, false, None, &cancel, |_, _| {}).unwrap();
        assert_eq!(sha2, expected_sha);
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        server.join().unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }
}
