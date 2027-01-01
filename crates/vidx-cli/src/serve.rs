//! `vidx serve`: local web viewer for one output directory.

use anyhow::{Context, bail};
use axum::body::Body;
use axum::extract::{Path as UrlPath, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use std::io::SeekFrom;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::net::TcpListener;
use tokio_util::io::ReaderStream;
use vidx_output::{ViewerData, render_viewer};

/// Serve `out_dir` on the loopback interface until interrupted.
pub async fn serve(out_dir: &Path, port: u16, open: bool) -> anyhow::Result<()> {
    // Fail before binding when there is nothing to show.
    let data = ViewerData::load(out_dir)?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
        .await
        .with_context(|| format!("cannot listen on port {port} (try --port)"))?;
    let url = format!("http://{}/", listener.local_addr()?);
    println!("Serving {} ({} chunks)", data.video_id, data.chunks.len());
    println!("Viewer: {url}");
    println!("Press Ctrl-C to stop");
    if open && let Err(err) = open_browser(&url) {
        eprintln!("warning: could not open a browser: {err}");
    }
    axum::serve(listener, router(out_dir.to_path_buf())).await?;
    Ok(())
}

fn router(out_dir: PathBuf) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/data", get(data))
        .route("/api/images/{*path}", get(image))
        .route("/api/video", get(video))
        .layer(middleware::from_fn(require_loopback_host))
        .with_state(Arc::new(out_dir))
}

type OutDir = State<Arc<PathBuf>>;

/// A web page can point its own domain at 127.0.0.1 and read the responses (DNS rebinding);
/// such requests still carry that domain in `Host`.
async fn require_loopback_host(request: Request, next: Next) -> Response {
    let is_loopback = request
        .headers()
        .get(header::HOST)
        .and_then(|host| host.to_str().ok())
        .is_some_and(|host| {
            let name = host
                .rsplit_once(':')
                .filter(|(_, port)| port.bytes().all(|byte| byte.is_ascii_digit()))
                .map_or(host, |(name, _)| name);
            matches!(name, "localhost" | "127.0.0.1" | "[::1]")
        });
    if !is_loopback {
        return (StatusCode::FORBIDDEN, "only local access is allowed").into_response();
    }
    let mut response = next.run(request).await;
    response.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

async fn index(State(out_dir): OutDir) -> Result<Html<String>, ApiError> {
    Ok(Html(render_viewer(&ViewerData::load(&out_dir)?)?))
}

/// Read per request, so the page follows a re-run after a reload.
async fn data(State(out_dir): OutDir) -> Result<Json<ViewerData>, ApiError> {
    Ok(Json(ViewerData::load(&out_dir)?))
}

async fn image(
    State(out_dir): OutDir,
    UrlPath(path): UrlPath<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let Some(file) = confined_image(&out_dir, &path) else {
        return Ok((StatusCode::NOT_FOUND, "no such image").into_response());
    };
    serve_file(&file, &headers).await
}

async fn video(State(out_dir): OutDir, headers: HeaderMap) -> Result<Response, ApiError> {
    let source = PathBuf::from(ViewerData::load(&out_dir)?.source_path);
    if !source.is_file() {
        return Ok((
            StatusCode::NOT_FOUND,
            "the source video is no longer at its recorded path",
        )
            .into_response());
    }
    serve_file(&source, &headers).await
}

/// Resolve a requested image, refusing anything outside `<out_dir>/images`.
fn confined_image(out_dir: &Path, requested: &str) -> Option<PathBuf> {
    let root = out_dir.join("images").canonicalize().ok()?;
    let file = out_dir.join(requested).canonicalize().ok()?;
    (file.starts_with(&root) && file.is_file()).then_some(file)
}

/// Which part of a file a `Range` header asks for.
#[derive(Debug, PartialEq, Eq)]
enum RangeRequest {
    Full,
    /// Inclusive byte positions.
    Partial(u64, u64),
    Unsatisfiable,
}

/// Parse a single byte range. Malformed or multi-part ranges may be ignored (RFC 9110).
fn parse_range(header: Option<&str>, len: u64) -> RangeRequest {
    let Some((first, last)) = header
        .and_then(|value| value.trim().strip_prefix("bytes="))
        .and_then(|range| range.split_once('-'))
    else {
        return RangeRequest::Full;
    };
    let (start, end) = match (first.trim(), last.trim()) {
        ("", suffix) => match suffix.parse::<u64>() {
            Ok(0) => return RangeRequest::Unsatisfiable,
            Ok(count) => (len.saturating_sub(count), u64::MAX),
            Err(_) => return RangeRequest::Full,
        },
        (first, "") => match first.parse() {
            Ok(start) => (start, u64::MAX),
            Err(_) => return RangeRequest::Full,
        },
        (first, last) => match (first.parse::<u64>(), last.parse::<u64>()) {
            (Ok(start), Ok(end)) if start <= end => (start, end),
            _ => return RangeRequest::Full,
        },
    };
    if start >= len {
        return RangeRequest::Unsatisfiable;
    }
    RangeRequest::Partial(start, end.min(len - 1))
}

/// Stream a file, honoring `Range` (browsers need it to seek in a video).
async fn serve_file(path: &Path, headers: &HeaderMap) -> Result<Response, ApiError> {
    let mut file = tokio::fs::File::open(path).await?;
    let len = file.metadata().await?.len();
    let range = headers
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok());
    let builder = Response::builder()
        .header(header::CONTENT_TYPE, media_type(path))
        .header(header::ACCEPT_RANGES, "bytes");

    let response = match parse_range(range, len) {
        RangeRequest::Full => builder
            .header(header::CONTENT_LENGTH, len)
            .body(Body::from_stream(ReaderStream::new(file))),
        RangeRequest::Partial(start, end) => {
            let count = end - start + 1;
            file.seek(SeekFrom::Start(start)).await?;
            builder
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::CONTENT_LENGTH, count)
                .header(header::CONTENT_RANGE, format!("bytes {start}-{end}/{len}"))
                .body(Body::from_stream(ReaderStream::new(file.take(count))))
        }
        RangeRequest::Unsatisfiable => builder
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header(header::CONTENT_RANGE, format!("bytes */{len}"))
            .body(Body::empty()),
    };
    Ok(response?)
}

fn media_type(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        _ => "application/octet-stream",
    }
}

/// Any failure to produce a response.
struct ApiError(anyhow::Error);

impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(err: E) -> Self {
        Self(err.into())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (StatusCode::INTERNAL_SERVER_ERROR, self.0.to_string()).into_response()
    }
}

fn open_browser(url: &str) -> anyhow::Result<()> {
    let mut command = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(target_os = "windows") {
        let mut command = std::process::Command::new("cmd");
        command.args(["/C", "start", ""]);
        command
    } else {
        std::process::Command::new("xdg-open")
    };
    let status = command.arg(url).status()?;
    if !status.success() {
        bail!("exited with {status}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{sample_chunk, write_output};
    use axum::body::to_bytes;
    use tower::ServiceExt;

    async fn request(out_dir: &Path, uri: &str, headers: &[(&str, &str)]) -> Response {
        let mut request = Request::builder().uri(uri);
        if !headers.iter().any(|(name, _)| *name == "host") {
            request = request.header("host", "127.0.0.1:3456");
        }
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        router(out_dir.to_path_buf())
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
    }

    async fn body(response: Response) -> Vec<u8> {
        to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec()
    }

    /// Output directory with one chunk whose "video" is 1000 known bytes.
    fn fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("source.mp4");
        std::fs::write(&video, (0..1000).map(|i| i as u8).collect::<Vec<_>>()).unwrap();
        let mut chunk = sample_chunk();
        chunk.source_path = video.to_string_lossy().to_string();
        write_output(dir.path(), &[chunk]);
        dir
    }

    #[tokio::test]
    async fn test_api_data_returns_chunks() {
        let dir = fixture();
        let response = request(dir.path(), "/api/data", &[]).await;
        assert_eq!(response.status(), StatusCode::OK);
        let data: ViewerData = serde_json::from_slice(&body(response).await).unwrap();
        assert_eq!(data.video_id, "demo");
        assert_eq!(data.chunks[0].grounded_steps.len(), 1);

        let page = body(request(dir.path(), "/", &[]).await).await;
        assert!(String::from_utf8(page).unwrap().contains("<video"));
    }

    #[tokio::test]
    async fn test_api_video_range_returns_206_with_requested_bytes() {
        let dir = fixture();
        let response = request(dir.path(), "/api/video", &[("range", "bytes=100-199")]).await;
        assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(response.headers()["content-range"], "bytes 100-199/1000");
        assert_eq!(response.headers()["content-length"], "100");
        assert_eq!(response.headers()["content-type"], "video/mp4");
        assert_eq!(body(response).await, (100..200).collect::<Vec<u8>>());

        let full = request(dir.path(), "/api/video", &[]).await;
        assert_eq!(full.status(), StatusCode::OK);
        assert_eq!(full.headers()["accept-ranges"], "bytes");
        assert_eq!(body(full).await.len(), 1000);

        let past_end = request(dir.path(), "/api/video", &[("range", "bytes=1000-")]).await;
        assert_eq!(past_end.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(past_end.headers()["content-range"], "bytes */1000");
    }

    #[test]
    fn test_parse_range_forms() {
        use RangeRequest::{Full, Partial, Unsatisfiable};
        for (header, expected) in [
            ("bytes=0-", Partial(0, 99)),
            ("bytes=10-500", Partial(10, 99)),
            ("bytes=-10", Partial(90, 99)),
            ("bytes=-500", Partial(0, 99)),
            ("bytes=-0", Unsatisfiable),
            ("bytes=100-", Unsatisfiable),
            ("bytes=5-2", Full),
            ("bytes=0-1,5-6", Full),
            ("items=0-1", Full),
        ] {
            assert_eq!(parse_range(Some(header), 100), expected, "{header}");
        }
        assert_eq!(parse_range(None, 100), Full);
        assert_eq!(parse_range(Some("bytes=0-"), 0), Unsatisfiable);
    }

    #[tokio::test]
    async fn test_api_images_serves_only_the_images_directory() {
        let dir = fixture();
        let found = request(dir.path(), "/api/images/images/demo/frame_000.jpg", &[]).await;
        assert_eq!(found.status(), StatusCode::OK);
        assert_eq!(found.headers()["content-type"], "image/jpeg");

        for path in [
            "source.mp4",
            "images/../source.mp4",
            "images/%2e%2e/source.mp4",
            "%2Fetc%2Fhosts",
            "images/demo/missing.jpg",
        ] {
            let response = request(dir.path(), &format!("/api/images/{path}"), &[]).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        }
    }

    #[tokio::test]
    async fn test_foreign_host_header_is_rejected() {
        let dir = fixture();
        for (host, status) in [
            ("evil.example:3456", StatusCode::FORBIDDEN),
            ("127.0.0.1.evil.example", StatusCode::FORBIDDEN),
            ("localhost:3456", StatusCode::OK),
            ("[::1]:3456", StatusCode::OK),
        ] {
            let response = request(dir.path(), "/api/data", &[("host", host)]).await;
            assert_eq!(response.status(), status, "{host}");
        }
    }
}
