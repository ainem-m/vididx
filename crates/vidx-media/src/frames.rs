use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use vidx_core::VidxError;

/// Settings for full-resolution frame extraction.
#[derive(Debug, Clone)]
pub struct FrameExtractOptions {
    /// Frames wider than this are Lanczos-downscaled (aspect ratio preserved).
    pub max_width: u32,
    /// ffmpeg MJPEG `-q:v` (2 = best, 31 = worst). 3 keeps small UI text crisp for OCR.
    pub jpeg_qscale: u8,
    /// Maximum concurrent ffmpeg processes.
    pub concurrency: usize,
}

impl Default for FrameExtractOptions {
    fn default() -> Self {
        Self {
            max_width: 1600,
            jpeg_qscale: 3,
            concurrency: 4,
        }
    }
}

/// Extract frames from a video at specified timestamps, with bounded concurrency.
///
/// Returned paths are in the same order as `seconds`. In a fresh output directory, a
/// missing file means the seek went past the last video frame.
pub async fn extract_frames(
    ffmpeg_path: &str,
    mp4_path: &Path,
    seconds: &[f64],
    out_dir: &Path,
    options: &FrameExtractOptions,
) -> Result<Vec<PathBuf>, VidxError> {
    if !is_tool_available(ffmpeg_path).await {
        return Err(VidxError::ToolNotFound(format!(
            "ffmpeg not found at: {}",
            ffmpeg_path
        )));
    }

    tokio::fs::create_dir_all(out_dir)
        .await
        .map_err(|e| VidxError::Media(format!("Failed to create output directory: {}", e)))?;

    let semaphore = Arc::new(Semaphore::new(options.concurrency.max(1)));
    let mut tasks = JoinSet::new();
    for (index, &sec) in seconds.iter().enumerate() {
        let semaphore = semaphore.clone();
        let ffmpeg_path = ffmpeg_path.to_string();
        let mp4_path = mp4_path.to_path_buf();
        let output_path = out_dir.join(format!("frame_{:03}.jpg", index));
        let options = options.clone();
        tasks.spawn(async move {
            let _permit = semaphore
                .acquire_owned()
                .await
                .map_err(|_| VidxError::Media("frame extraction limiter closed".to_string()))?;
            extract_single_frame(&ffmpeg_path, &mp4_path, sec, &output_path, &options)
                .await
                .map(|path| (index, path))
        });
    }

    let mut results = vec![PathBuf::new(); seconds.len()];
    while let Some(joined) = tasks.join_next().await {
        let (index, path) =
            joined.map_err(|e| VidxError::Media(format!("Task join error: {}", e)))??;
        results[index] = path;
    }
    Ok(results)
}

/// ffmpeg filter that caps width at `max_width` using Lanczos, keeping an even height.
pub fn scale_filter(max_width: u32) -> String {
    format!("scale='min(iw,{max_width})':-2:flags=lanczos")
}

async fn extract_single_frame(
    ffmpeg_path: &str,
    mp4_path: &Path,
    seconds: f64,
    output_path: &Path,
    options: &FrameExtractOptions,
) -> Result<PathBuf, VidxError> {
    let output = Command::new(ffmpeg_path)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .arg("-ss")
        .arg(format!("{:.3}", seconds.max(0.0)))
        .arg("-i")
        .arg(mp4_path)
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        // With no frame after the seek, ffmpeg 8 may otherwise try to open MJPEG
        // with limited-range YUV and fail before it can report a clean EOF.
        .arg(format!(
            "{},format=pix_fmts=yuvj420p|yuvj422p|yuvj444p",
            scale_filter(options.max_width.max(16))
        ))
        .arg("-q:v")
        .arg(options.jpeg_qscale.clamp(2, 31).to_string())
        .arg("-y")
        .arg(output_path)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| VidxError::Media(format!("ffmpeg frame extraction failed: {}", e)))?;

    if !output.status.success() {
        return Err(VidxError::Media(format!(
            "ffmpeg frame extraction failed at {}s: {}",
            seconds,
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    Ok(output_path.to_path_buf())
}

async fn is_tool_available(tool_path: &str) -> bool {
    Command::new(tool_path)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .map(|status| status.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scale_filter_caps_width_with_lanczos() {
        assert_eq!(scale_filter(1600), "scale='min(iw,1600)':-2:flags=lanczos");
    }

    #[tokio::test]
    async fn test_extract_frames_nonexistent_ffmpeg() {
        let temp_dir = tempfile::tempdir().unwrap();
        let result = extract_frames(
            "nonexistent_ffmpeg",
            Path::new("/tmp/video.mp4"),
            &[0.0, 5.0],
            temp_dir.path(),
            &FrameExtractOptions::default(),
        )
        .await;

        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_extract_frames_downscales_and_preserves_order() {
        if !is_tool_available("ffmpeg").await {
            eprintln!("ffmpeg not installed; skipping");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("wide.mp4");
        let status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg("color=c=gray:s=1920x1080:r=5:d=2")
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-y"])
            .arg(&video)
            .status()
            .await
            .unwrap();
        assert!(status.success());

        let options = FrameExtractOptions {
            max_width: 640,
            jpeg_qscale: 3,
            concurrency: 2,
        };
        let out = dir.path().join("frames");
        let paths = extract_frames("ffmpeg", &video, &[1.5, 0.2, 1.0], &out, &options)
            .await
            .unwrap();

        assert_eq!(paths.len(), 3);
        assert!(paths[0].ends_with("frame_000.jpg"));
        assert!(paths[2].ends_with("frame_002.jpg"));
        let bytes = std::fs::read(&paths[1]).unwrap();
        let (width, height) = jpeg_dimensions(&bytes).expect("JPEG SOF marker");
        assert_eq!((width, height), (640, 360));
    }

    /// Read width/height from the first JPEG SOF marker.
    fn jpeg_dimensions(bytes: &[u8]) -> Option<(u16, u16)> {
        let mut i = 2;
        while i + 9 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = bytes[i + 1];
            let len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if (0xC0..=0xC3).contains(&marker) {
                let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]);
                let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]);
                return Some((w, h));
            }
            i += 2 + len;
        }
        None
    }

    #[tokio::test]
    async fn test_time_after_the_last_frame_yields_no_file_instead_of_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("short.mp4");
        let encoded = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc=s=64x64:r=10:d=1"])
            .args(["-f", "lavfi", "-i", "sine=duration=5"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&video)
            .status();
        if matches!(&encoded, Err(err) if err.kind() == std::io::ErrorKind::NotFound) {
            eprintln!("skipped: install ffmpeg to encode the test video");
            return;
        }
        assert!(
            encoded.unwrap().success(),
            "ffmpeg failed to encode the test video"
        );

        let files = extract_frames(
            "ffmpeg",
            &video,
            &[0.5, 4.0],
            &dir.path().join("frames"),
            &FrameExtractOptions::default(),
        )
        .await
        .unwrap();

        assert!(files[0].is_file());
        assert!(!files[1].exists());
    }
}
