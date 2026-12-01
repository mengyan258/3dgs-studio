use crate::env_detector::find_tool_executable;
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router,
};
use serde::Deserialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tower_http::cors::{Any, CorsLayer};

#[derive(Deserialize)]
struct FileQuery {
    path: String,
}

#[derive(Deserialize)]
struct ThumbQuery {
    path: String,
    w: Option<u32>,
    v: Option<String>,
}

#[derive(Deserialize)]
struct DatasetZipQuery {
    dir: String,
}

#[derive(Deserialize)]
struct SavePlyQuery {
    path: String,
}

const ALLOWED_EXTENSIONS: &[&str] = &[
    "ply", "splat", "ksplat", "spz", "yml", "yaml", "json", "jpg", "jpeg", "png", "webp", "tif",
    "tiff",
];

const ALLOWED_IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "tif", "tiff"];

static THUMB_SEMAPHORE: OnceLock<Semaphore> = OnceLock::new();
static CACHED_FFMPEG: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn thumb_semaphore() -> &'static Semaphore {
    THUMB_SEMAPHORE.get_or_init(|| Semaphore::new(4))
}

fn get_ffmpeg_exe() -> Option<PathBuf> {
    let lock = CACHED_FFMPEG.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some(p) = guard.as_ref() {
            if p.is_file() {
                return Some(p.clone());
            }
        }
    }
    let names: &[&str] = if cfg!(windows) {
        &["ffmpeg.exe"]
    } else {
        &["ffmpeg"]
    };
    let found = find_tool_executable(names);
    if let Some(ref p) = found {
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(p.clone());
        }
    }
    found
}

fn mime_for_ext(ext: &str) -> &'static str {
    match ext {
        "json" => "application/json",
        "yml" | "yaml" => "text/yaml; charset=utf-8",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        "tif" | "tiff" => "image/tiff",
        _ => "application/octet-stream",
    }
}

fn file_ext_lower(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

fn mtime_secs_and_nanos(meta: &std::fs::Metadata) -> (u64, u128) {
    let dur = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or(Duration::ZERO);
    (dur.as_secs(), dur.as_nanos())
}

fn build_etag(meta: &std::fs::Metadata) -> String {
    let (_, nanos) = mtime_secs_and_nanos(meta);
    format!("\"{:x}-{:x}\"", meta.len(), nanos)
}

fn fnv1a_64(input: &str) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in input.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn is_extracted_frame_path(path: &Path) -> bool {
    let comps: Vec<String> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(|s| s.to_ascii_lowercase()))
        .collect();
    comps.windows(2).any(|w| w[0] == "assets" && w[1] == "extracted")
}

fn apply_common_headers(resp: &mut Response, content_type: &'static str, etag: Option<&str>, cache_control: &'static str) {
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(cache_control),
    );
    if let Some(tag) = etag {
        if let Ok(val) = HeaderValue::from_str(tag) {
            headers.insert(header::ETAG, val);
        }
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("cross-origin"),
    );
}

fn check_not_modified(req_headers: &HeaderMap, etag: &str) -> bool {
    req_headers
        .get(header::IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(|val| val == etag || val == "*")
        .unwrap_or(false)
}

async fn serve_path_with_headers(
    req_headers: &HeaderMap,
    path: &Path,
    content_type: &'static str,
    cache_control: &'static str,
) -> Response {
    let meta = match tokio::fs::metadata(path).await {
        Ok(m) => m,
        Err(err) => {
            return (
                StatusCode::NOT_FOUND,
                format!("Failed to stat file {}: {err}", path.display()),
            )
                .into_response();
        }
    };
    let etag = build_etag(&meta);
    if check_not_modified(req_headers, &etag) {
        let mut resp = StatusCode::NOT_MODIFIED.into_response();
        apply_common_headers(&mut resp, content_type, Some(&etag), cache_control);
        return resp;
    }

    match tokio::fs::read(path).await {
        Ok(bytes) => {
            let mut resp = Response::new(axum::body::Body::from(bytes));
            apply_common_headers(&mut resp, content_type, Some(&etag), cache_control);
            resp
        }
        Err(err) => (
            StatusCode::NOT_FOUND,
            format!("Failed to read file {}: {err}", path.display()),
        )
            .into_response(),
    }
}

async fn serve_file(req_headers: HeaderMap, Query(query): Query<FileQuery>) -> Response {
    let path = PathBuf::from(&query.path);
    let ext = file_ext_lower(&path);

    if !ALLOWED_EXTENSIONS.contains(&ext.as_str()) {
        return (StatusCode::FORBIDDEN, "Unsupported file extension").into_response();
    }

    serve_path_with_headers(&req_headers, &path, mime_for_ext(&ext), "no-cache").await
}

fn is_fresh_sibling_thumb(thumb_meta: &std::fs::Metadata, orig_meta: &std::fs::Metadata) -> bool {
    if thumb_meta.len() == 0 {
        return false;
    }
    let orig_mtime = orig_meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    let thumb_mtime = thumb_meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    // Allow 2s tolerance because FFmpeg writes full frame and thumb simultaneously.
    thumb_mtime + Duration::from_secs(2) >= orig_mtime
}

async fn generate_thumb_with_ffmpeg(
    ffmpeg: &Path,
    src_path: &Path,
    dest_path: &Path,
    width: u32,
) -> bool {
    let Some(parent) = dest_path.parent() else {
        return false;
    };
    if tokio::fs::create_dir_all(parent).await.is_err() {
        return false;
    }

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".thumb_{}_{}.tmp.jpg",
        std::process::id(),
        seq
    );
    let tmp_path = parent.join(tmp_name);
    let vf = format!("scale='trunc(min({width},iw)/2)*2':-2");

    let mut cmd = tokio::process::Command::new(ffmpeg);
    cmd.arg("-nostdin")
        .arg("-y")
        .arg("-i")
        .arg(src_path)
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg(&vf)
        .arg("-q:v")
        .arg("6")
        .arg("-f")
        .arg("image2")
        .arg("-update")
        .arg("1")
        .arg(&tmp_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let ok = match cmd.status().await {
        Ok(status) => status.success(),
        Err(_) => false,
    };

    if !ok {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return false;
    }

    match tokio::fs::metadata(&tmp_path).await {
        Ok(meta) if meta.len() > 0 => {
            if tokio::fs::rename(&tmp_path, dest_path).await.is_err() {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return dest_path.is_file();
            }
            true
        }
        _ => {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            false
        }
    }
}

async fn serve_thumb(req_headers: HeaderMap, Query(query): Query<ThumbQuery>) -> Response {
    let src_path = PathBuf::from(&query.path);
    let ext = file_ext_lower(&src_path);

    if !ALLOWED_IMAGE_EXTENSIONS.contains(&ext.as_str()) {
        return (StatusCode::FORBIDDEN, "Unsupported image extension").into_response();
    }

    let orig_meta = match tokio::fs::metadata(&src_path).await {
        Ok(m) if m.is_file() => m,
        Ok(_) => return (StatusCode::NOT_FOUND, "Not a file").into_response(),
        Err(err) => {
            return (
                StatusCode::NOT_FOUND,
                format!("Failed to stat image {}: {err}", src_path.display()),
            )
                .into_response();
        }
    };

    let width = query.w.unwrap_or(400).clamp(160, 640);
    let cache_control = if query.v.as_deref().is_some_and(|v| !v.is_empty()) {
        "public, max-age=31536000, immutable"
    } else {
        "public, max-age=3600"
    };

    // If original image is already tiny (<= 120 KiB), serve directly without transcoding.
    if orig_meta.len() <= 120 * 1024 {
        return serve_path_with_headers(&req_headers, &src_path, mime_for_ext(&ext), cache_control)
            .await;
    }

    // 1. Check sibling pre-generated thumbnail (<parent>/thumbs/<file_name>) when width <= 420.
    let sibling_thumb = if width <= 420 {
        src_path
            .parent()
            .and_then(|p| src_path.file_name().map(|f| p.join("thumbs").join(f)))
    } else {
        None
    };

    if let Some(ref sib) = sibling_thumb {
        if let Ok(sib_meta) = tokio::fs::metadata(sib).await {
            if is_fresh_sibling_thumb(&sib_meta, &orig_meta) {
                return serve_path_with_headers(&req_headers, sib, "image/jpeg", cache_control)
                    .await;
            }
        }
    }

    // 2. Determine persistent/temp cache path for on-demand thumbnail generation.
    let cache_path = if let (true, Some(sib)) = (is_extracted_frame_path(&src_path), &sibling_thumb)
    {
        sib.clone()
    } else {
        let (mtime_secs, _) = mtime_secs_and_nanos(&orig_meta);
        let hash = fnv1a_64(&query.path);
        std::env::temp_dir()
            .join("3dgs_studio_thumbs")
            .join(format!("{hash:016x}_{width}_{}_{mtime_secs}.jpg", orig_meta.len()))
    };

    if let Ok(cache_meta) = tokio::fs::metadata(&cache_path).await {
        if is_fresh_sibling_thumb(&cache_meta, &orig_meta) {
            return serve_path_with_headers(&req_headers, &cache_path, "image/jpeg", cache_control)
                .await;
        }
    }

    // 3. On-demand thumbnail generation via FFmpeg (bounded concurrency), with fallback to original.
    if let Some(ffmpeg) = get_ffmpeg_exe() {
        let _permit = thumb_semaphore().acquire().await;
        let ready = if let Ok(cache_meta) = tokio::fs::metadata(&cache_path).await {
            is_fresh_sibling_thumb(&cache_meta, &orig_meta)
        } else {
            false
        };
        if ready || generate_thumb_with_ffmpeg(&ffmpeg, &src_path, &cache_path, width).await {
            return serve_path_with_headers(&req_headers, &cache_path, "image/jpeg", cache_control)
                .await;
        }
    }

    serve_path_with_headers(&req_headers, &src_path, mime_for_ext(&ext), cache_control).await
}

fn collect_dataset_files(base: &Path, current: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let entries = std::fs::read_dir(current)
        .map_err(|e| format!("Failed to read dataset directory {}: {e}", current.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Failed to read dir entry: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            collect_dataset_files(base, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| format!("Failed to compute relative path: {e}"))?;
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            out.push((rel_str, path));
        }
    }
    Ok(())
}

fn build_stored_dataset_zip(dataset_dir: &Path) -> Result<Vec<u8>, String> {
    if !dataset_dir.is_dir() {
        return Err(format!("Dataset directory not found: {}", dataset_dir.display()));
    }
    let has_images = dataset_dir.join("images").is_dir();
    let has_geo = dataset_dir.join("sparse").is_dir() || dataset_dir.join("transforms.json").is_file();
    if !has_images || !has_geo {
        return Err("Directory is not a valid 3DGS dataset (missing images or sparse/transforms.json)".to_string());
    }

    let mut files = Vec::new();
    for sub in ["images", "sparse", "masks"] {
        let sub_dir = dataset_dir.join(sub);
        if sub_dir.is_dir() {
            collect_dataset_files(dataset_dir, &sub_dir, &mut files)?;
        }
    }
    for root_file in ["transforms.json", "args.txt", "init.ply"] {
        let fp = dataset_dir.join(root_file);
        if fp.is_file() {
            files.push((root_file.to_string(), fp));
        }
    }

    let mut buf = std::io::Cursor::new(Vec::<u8>::new());
    {
        let mut writer = zip::ZipWriter::new(&mut buf);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .large_file(true);
        for (rel_path, abs_path) in files {
            writer
                .start_file(&rel_path, options)
                .map_err(|e| format!("Zip start_file error ({rel_path}): {e}"))?;
            let bytes = std::fs::read(&abs_path)
                .map_err(|e| format!("Failed reading {}: {e}", abs_path.display()))?;
            writer
                .write_all(&bytes)
                .map_err(|e| format!("Zip write error ({rel_path}): {e}"))?;
        }
        writer
            .finish()
            .map_err(|e| format!("Zip finish error: {e}"))?;
    }
    Ok(buf.into_inner())
}

async fn serve_dataset_zip(Query(query): Query<DatasetZipQuery>) -> Response {
    let dir = PathBuf::from(&query.dir);
    match tokio::task::spawn_blocking(move || build_stored_dataset_zip(&dir)).await {
        Ok(Ok(bytes)) => {
            let mut resp = Response::new(axum::body::Body::from(bytes));
            apply_common_headers(&mut resp, "application/zip", None, "no-store");
            resp.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"dataset.zip\""),
            );
            resp
        }
        Ok(Err(msg)) => (StatusCode::BAD_REQUEST, msg).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("Task join error: {err}")).into_response(),
    }
}

async fn save_ply_upload(Query(query): Query<SavePlyQuery>, body: Bytes) -> Response {
    let dest_path = PathBuf::from(&query.path);
    if file_ext_lower(&dest_path) != "ply" {
        return (StatusCode::FORBIDDEN, "Only .ply destination paths are allowed").into_response();
    }
    if body.is_empty() {
        return (StatusCode::BAD_REQUEST, "Empty PLY payload").into_response();
    }
    let Some(parent) = dest_path.parent() else {
        return (StatusCode::BAD_REQUEST, "Invalid destination path").into_response();
    };
    if let Err(err) = tokio::fs::create_dir_all(parent).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to create directory {}: {err}", parent.display()),
        )
            .into_response();
    }

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".tmp_ply_{}_{}.ply", std::process::id(), seq));
    if let Err(err) = tokio::fs::write(&tmp_path, &body).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to write temp PLY: {err}"),
        )
            .into_response();
    }
    if dest_path.exists() {
        let _ = tokio::fs::remove_file(&dest_path).await;
    }
    if let Err(err) = tokio::fs::rename(&tmp_path, &dest_path).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Failed to finalize PLY {}: {err}", dest_path.display()),
        )
            .into_response();
    }

    let payload = serde_json::json!({
        "path": dest_path.to_string_lossy().to_string(),
        "bytes": body.len(),
    })
    .to_string();
    let mut resp = Response::new(axum::body::Body::from(payload));
    apply_common_headers(&mut resp, "application/json", None, "no-store");
    resp
}

pub async fn start_static_server() -> Result<u16, String> {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/file", get(serve_file))
        .route("/thumb", get(serve_thumb))
        .route("/dataset.zip", get(serve_dataset_zip))
        .route(
            "/save-ply",
            post(save_ply_upload).layer(DefaultBodyLimit::max(1024 * 1024 * 1024)),
        )
        .layer(cors);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("Failed to bind static file server: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to get local addr: {e}"))?
        .port();

    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("Static file server error: {e}");
        }
    });

    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn test_build_stored_dataset_zip_includes_images_sparse_and_masks() {
        let base = std::env::temp_dir().join(format!(
            "3dgs_zip_test_{}",
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("images")).unwrap();
        std::fs::create_dir_all(base.join("sparse/0")).unwrap();
        std::fs::create_dir_all(base.join("masks")).unwrap();
        std::fs::write(base.join("images/frame_001.jpg"), b"jpgbytes").unwrap();
        std::fs::write(base.join("sparse/0/cameras.bin"), b"cambin").unwrap();
        std::fs::write(base.join("masks/frame_001.png"), b"pngmask").unwrap();

        let bytes = build_stored_dataset_zip(&base).unwrap();
        assert!(bytes.starts_with(b"PK"));

        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
        let mut names = Vec::new();
        for i in 0..archive.len() {
            let mut f = archive.by_index(i).unwrap();
            names.push(f.name().to_string());
            let mut content = Vec::new();
            f.read_to_end(&mut content).unwrap();
            assert!(!content.is_empty());
        }
        assert!(names.contains(&"images/frame_001.jpg".to_string()));
        assert!(names.contains(&"sparse/0/cameras.bin".to_string()));
        assert!(names.contains(&"masks/frame_001.png".to_string()));

        let _ = std::fs::remove_dir_all(&base);
    }
}
