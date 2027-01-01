//! Keyframe timestamps without decoding the frames in between.

use std::path::Path;
use tokio::process::Command;
use vidx_core::VidxError;

/// List keyframe times (absolute source seconds) in `[start_sec, end_sec]`.
///
/// `-skip_frame nokey` makes the decoder drop every other frame, so this is much cheaper
/// than a full scan; the price is that keyframes fall where the encoder put them.
pub async fn list_keyframes(
    ffmpeg_path: &str,
    video_path: &Path,
    start_sec: f64,
    end_sec: f64,
) -> Result<Vec<f64>, VidxError> {
    let mut command = Command::new(ffmpeg_path);
    command.args(["-hide_banner", "-nostdin", "-skip_frame", "nokey"]);
    if start_sec > 0.0 {
        command.arg("-ss").arg(format!("{start_sec:.3}"));
    }
    let output = command
        .arg("-i")
        .arg(video_path)
        .arg("-t")
        .arg(format!("{:.3}", (end_sec - start_sec).max(0.0)))
        .args(["-an", "-vf", "showinfo", "-fps_mode", "passthrough"])
        .args(["-f", "null", "-"])
        .output()
        .await
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                VidxError::ToolNotFound(format!("ffmpeg not found at: {ffmpeg_path}"))
            } else {
                VidxError::Media(format!("failed to start ffmpeg keyframe scan: {e}"))
            }
        })?;
    let log = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(VidxError::Media(format!(
            "ffmpeg keyframe scan failed: {}",
            log.lines().last().unwrap_or_default()
        )));
    }
    Ok(parse_showinfo_times(&log)
        .into_iter()
        // Input seeking restarts timestamps at zero.
        .map(|at_sec| at_sec + start_sec)
        .filter(|at_sec| (start_sec..=end_sec).contains(at_sec))
        .collect())
}

fn parse_showinfo_times(log: &str) -> Vec<f64> {
    log.lines()
        .filter(|line| line.contains("showinfo"))
        .filter_map(|line| line.split("pts_time:").nth(1))
        .filter_map(|rest| rest.split_whitespace().next()?.parse().ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_showinfo_times_ignores_other_lines() {
        let log = "Stream #0:0: Video\n\
            [Parsed_showinfo_0 @ 0x1] config in time_base: 1/12800\n\
            [Parsed_showinfo_0 @ 0x1] n:   0 pts:      0 pts_time:0       duration:512\n\
            [Parsed_showinfo_0 @ 0x1] n:   1 pts:  25600 pts_time:2.04    duration:512\n";
        assert_eq!(parse_showinfo_times(log), vec![0.0, 2.04]);
    }

    #[tokio::test]
    async fn test_list_keyframes_missing_ffmpeg_is_tool_not_found() {
        let result = list_keyframes("nonexistent_ffmpeg", Path::new("x.mp4"), 0.0, 1.0).await;
        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_list_keyframes_real_clip_with_offset() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("clip.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i"])
            .arg("testsrc=size=160x90:rate=10:duration=6")
            .args(["-g", "20", "-keyint_min", "20", "-sc_threshold", "0"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&clip)
            .status()
            .unwrap();
        assert!(made.success());

        let all = list_keyframes("ffmpeg", &clip, 0.0, 6.0).await.unwrap();
        assert_eq!(all.len(), 3, "{all:?}");
        let tail = list_keyframes("ffmpeg", &clip, 3.0, 6.0).await.unwrap();
        assert!(
            tail.iter().any(|at_sec| (at_sec - 4.0).abs() < 0.15),
            "{tail:?}"
        );
    }
}
