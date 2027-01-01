use std::path::Path;
use std::process::Command;

use vidx_core::VidxError;

/// Extract the first embedded subtitle stream as WebVTT.
pub async fn extract_embedded_subtitle(
    ffmpeg_path: &str,
    mp4_path: &Path,
    output_vtt_path: &Path,
) -> Result<(), VidxError> {
    if !is_tool_available(ffmpeg_path).await {
        return Err(VidxError::ToolNotFound(format!(
            "ffmpeg not found at: {}",
            ffmpeg_path
        )));
    }

    if let Some(parent) = output_vtt_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| VidxError::Media(format!("Failed to create output directory: {}", e)))?;
    }

    let output = Command::new(ffmpeg_path)
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(mp4_path)
        .arg("-map")
        .arg("0:s:0")
        .arg("-f")
        .arg("webvtt")
        .arg("-y")
        .arg(output_vtt_path)
        .output()
        .map_err(|e| VidxError::Media(format!("ffmpeg execution failed: {}", e)))?;

    if !output.status.success() {
        return Err(VidxError::Media(format!(
            "embedded subtitle extraction failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    Ok(())
}

async fn is_tool_available(tool_path: &str) -> bool {
    Command::new(tool_path)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_extract_embedded_subtitle_nonexistent_ffmpeg() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("subtitle.vtt");

        let result = extract_embedded_subtitle(
            "nonexistent_ffmpeg",
            Path::new("/tmp/video.mp4"),
            &output_path,
        )
        .await;

        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }
}
