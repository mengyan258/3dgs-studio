use axum::{
    extract::Query,
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use serde::Deserialize;
use std::path::PathBuf;
use tokio::net::TcpListener;
use tower_http::cors::{Any, CorsLayer};

#[derive(Deserialize)]
struct FileQuery {
    path: String,
}

const ALLOWED_EXTENSIONS: &[&str] = &[
    "ply", "splat", "ksplat", "spz", "yml", "yaml", "json", "jpg", "jpeg", "png", "webp", "tif",
    "tiff",
];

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

async fn serve_file(Query(query): Query<FileQuery>) -> Response {
    let path = PathBuf::from(&query.path);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if !ALLOWED_EXTENSIONS.contains(&ext.as_str()) {
        return (StatusCode::FORBIDDEN, "Unsupported file extension").into_response();
    }

    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut resp = Response::new(axum::body::Body::from(bytes));
            let headers = resp.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(mime_for_ext(&ext)),
            );
            headers.insert(
                header::ACCESS_CONTROL_ALLOW_ORIGIN,
                HeaderValue::from_static("*"),
            );
            headers.insert(
                header::HeaderName::from_static("cross-origin-resource-policy"),
                HeaderValue::from_static("cross-origin"),
            );
            resp
        }
        Err(err) => (
            StatusCode::NOT_FOUND,
            format!("Failed to read file {}: {err}", path.display()),
        )
            .into_response(),
    }
}

pub async fn start_static_server() -> Result<u16, String> {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/file", get(serve_file))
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
