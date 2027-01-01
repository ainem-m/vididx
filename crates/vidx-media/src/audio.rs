use std::path::Path;
use std::process::Command;

use vidx_core::VidxError;

/// Extract audio from video and convert to 16kHz mono WAV.
///
/// Position in the WAV equals time in the video: silence is written where the audio track
/// starts late or has gaps, since transcript times are matched against screenshots.
pub async fn extract_audio(
    ffmpeg_path: &str,
    mp4_path: &Path,
    output_wav_path: &Path,
) -> Result<(), VidxError> {
    // Check if ffmpeg exists
    if !is_tool_available(ffmpeg_path).await {
        return Err(VidxError::ToolNotFound(format!(
            "ffmpeg not found at: {}",
            ffmpeg_path
        )));
    }

    // Create parent directory if needed
    if let Some(parent) = output_wav_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| VidxError::Media(format!("Failed to create output directory: {}", e)))?;
    }

    // Run ffmpeg to extract and resample audio
    let output = Command::new(ffmpeg_path)
        .arg("-i")
        .arg(mp4_path)
        .args(["-af", "aresample=async=1:first_pts=0"])
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg("16000")
        .arg("-y")
        .arg(output_wav_path)
        .output()
        .map_err(|e| VidxError::Media(format!("ffmpeg execution failed: {}", e)))?;

    if !output.status.success() {
        return Err(VidxError::Media(format!(
            "ffmpeg audio extraction failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    Ok(())
}

/// Check if a tool is available on the system.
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

    #[test]
    fn test_is_tool_not_available() {
        // This test just verifies the function doesn't crash on a nonexistent tool
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(is_tool_available("nonexistent_tool_xyz_123"));
        assert!(!result);
    }

    #[tokio::test]
    async fn test_extract_audio_nonexistent_ffmpeg() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("output.wav");

        let result = extract_audio(
            "nonexistent_ffmpeg",
            Path::new("/tmp/video.mp4"),
            &output_path,
        )
        .await;

        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_extract_audio_keeps_a_late_start_on_the_video_timeline() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("late.mp4");
        let encoded = Command::new("ffmpeg")
            .args(["-v", "error", "-y"])
            .args(["-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=4"])
            .args(["-itsoffset", "2", "-f", "lavfi", "-i", "sine=duration=2"])
            .args(["-map", "0:v", "-map", "1:a", "-pix_fmt", "yuv420p"])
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
        let wav = dir.path().join("audio.wav");

        extract_audio("ffmpeg", &video, &wav).await.unwrap();

        let bytes = std::fs::read(&wav).unwrap();
        let data = bytes.windows(4).position(|id| id == b"data").unwrap() + 8;
        let samples = bytes[data..]
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect::<Vec<_>>();
        let first_sound = samples.iter().position(|s| s.abs() > 200).unwrap() as f64 / 16_000.0;
        assert!((first_sound - 2.0).abs() < 0.1, "{first_sound}");
        let duration = samples.len() as f64 / 16_000.0;
        assert!((duration - 4.0).abs() < 0.1, "{duration}");
    }
}
