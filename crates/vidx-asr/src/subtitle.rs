use std::path::{Path, PathBuf};

use vidx_core::{TranscriptSegment, TranscriptTimeline, VidxError};

#[derive(Debug, Clone)]
pub struct SidecarTranscript {
    pub path: PathBuf,
    pub format: String,
    pub timeline: TranscriptTimeline,
}

/// Load a sidecar subtitle next to the source video, preferring SRT over VTT.
pub fn load_sidecar_transcript(video_path: &Path) -> Result<Option<SidecarTranscript>, VidxError> {
    for extension in ["srt", "vtt"] {
        let candidate = video_path.with_extension(extension);
        if !candidate.exists() {
            continue;
        }

        let body = std::fs::read_to_string(&candidate)?;
        let timeline = match extension {
            "srt" => parse_srt(&body)?,
            "vtt" => parse_vtt(&body)?,
            _ => unreachable!("extension list is fixed"),
        };

        return Ok(Some(SidecarTranscript {
            path: candidate,
            format: extension.to_string(),
            timeline,
        }));
    }

    Ok(None)
}

pub fn parse_srt(input: &str) -> Result<TranscriptTimeline, VidxError> {
    parse_subtitle_blocks(input)
}

pub fn parse_vtt(input: &str) -> Result<TranscriptTimeline, VidxError> {
    parse_subtitle_blocks(input)
}

fn parse_subtitle_blocks(input: &str) -> Result<TranscriptTimeline, VidxError> {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut segments = Vec::new();

    for block in normalized.split("\n\n") {
        let lines = block
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .filter(|line| !line.starts_with("WEBVTT"))
            .filter(|line| !line.starts_with("NOTE"))
            .collect::<Vec<_>>();
        let Some((time_idx, time_line)) = lines
            .iter()
            .enumerate()
            .find(|(_, line)| line.contains("-->"))
        else {
            continue;
        };

        let (start_sec, end_sec) = parse_cue_timing(time_line)?;
        if end_sec <= start_sec {
            continue;
        }

        let text = lines[time_idx + 1..]
            .iter()
            .map(|line| strip_subtitle_markup(line))
            .map(|line| line.trim().to_string())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() {
            continue;
        }

        segments.push(TranscriptSegment {
            start_sec,
            end_sec,
            text,
            speaker: None,
            confidence: None,
        });
    }

    Ok(TranscriptTimeline { segments })
}

fn parse_cue_timing(line: &str) -> Result<(f64, f64), VidxError> {
    let parts = line.split("-->").collect::<Vec<_>>();
    if parts.len() != 2 {
        return Err(VidxError::Asr(format!(
            "invalid subtitle cue timing: {line}"
        )));
    }

    let start = parse_timestamp(parts[0].trim())?;
    let end_token = parts[1]
        .split_whitespace()
        .next()
        .unwrap_or(parts[1])
        .trim();
    let end = parse_timestamp(end_token)?;
    Ok((start, end))
}

fn parse_timestamp(value: &str) -> Result<f64, VidxError> {
    let normalized = value.replace(',', ".");
    let mut parts = normalized.split('.').collect::<Vec<_>>();
    let millis = if parts.len() > 1 {
        let fraction = parts
            .pop()
            .unwrap_or_default()
            .chars()
            .take(3)
            .collect::<String>();
        format!("{fraction:0<3}").parse::<u32>().unwrap_or(0)
    } else {
        0
    };
    let time = parts.first().copied().unwrap_or_default();
    let units = time
        .split(':')
        .map(|part| part.parse::<u32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| VidxError::Asr(format!("invalid subtitle timestamp: {value}")))?;

    let seconds = match units.as_slice() {
        [minutes, seconds] => (*minutes as f64 * 60.0) + *seconds as f64,
        [hours, minutes, seconds] => {
            (*hours as f64 * 3600.0) + (*minutes as f64 * 60.0) + *seconds as f64
        }
        _ => {
            return Err(VidxError::Asr(format!(
                "invalid subtitle timestamp: {value}"
            )));
        }
    };

    Ok(seconds + millis as f64 / 1000.0)
}

fn strip_subtitle_markup(line: &str) -> String {
    let mut output = String::new();
    let mut in_tag = false;

    for ch in line.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => output.push(ch),
            _ => {}
        }
    }

    output
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_srt() {
        let timeline = parse_srt(
            r#"1
00:00:01,000 --> 00:00:02,500
Hello <i>world</i>

2
00:00:03,000 --> 00:00:04,000
Settings &amp; files
"#,
        )
        .unwrap();

        assert_eq!(timeline.segments.len(), 2);
        assert_eq!(timeline.segments[0].start_sec, 1.0);
        assert_eq!(timeline.segments[0].end_sec, 2.5);
        assert_eq!(timeline.segments[0].text, "Hello world");
        assert_eq!(timeline.segments[1].text, "Settings & files");
    }

    #[test]
    fn test_parse_vtt_with_cue_settings() {
        let timeline = parse_vtt(
            r#"WEBVTT

00:01.000 --> 00:02.250 align:start position:0%
Open menu

00:03.000 --> 00:04.000
Click save
"#,
        )
        .unwrap();

        assert_eq!(timeline.segments.len(), 2);
        assert_eq!(timeline.segments[0].start_sec, 1.0);
        assert_eq!(timeline.segments[0].end_sec, 2.25);
        assert_eq!(timeline.segments[1].text, "Click save");
    }

    #[test]
    fn test_load_sidecar_transcript_prefers_srt() {
        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let srt_path = temp_dir.path().join("sample.srt");
        let vtt_path = temp_dir.path().join("sample.vtt");

        std::fs::write(&video_path, b"video").unwrap();
        std::fs::write(&srt_path, "1\n00:00:01,000 --> 00:00:02,000\nfrom srt\n").unwrap();
        std::fs::write(&vtt_path, "WEBVTT\n\n00:01.000 --> 00:02.000\nfrom vtt\n").unwrap();

        let sidecar = load_sidecar_transcript(&video_path)
            .unwrap()
            .expect("sidecar");

        assert_eq!(sidecar.path, srt_path);
        assert_eq!(sidecar.format, "srt");
        assert_eq!(sidecar.timeline.segments[0].text, "from srt");
    }
}
