//! Human- and agent-readable Markdown.

use std::path::Path;
use vidx_core::{Chunk, GroundedStep, VidxError};

use crate::output::create_parent;

/// Write chunks to a Markdown file with one section per chunk and one entry per step.
pub fn write_markdown(
    chunks: &[Chunk],
    video_id: &str,
    output_path: &Path,
) -> Result<(), VidxError> {
    create_parent(output_path)?;
    std::fs::write(output_path, render_markdown(chunks, video_id))?;
    Ok(())
}

fn render_markdown(chunks: &[Chunk], video_id: &str) -> String {
    let mut lines = vec![
        format!("# Video Analysis: {video_id}"),
        String::new(),
        "## Contents".to_string(),
        String::new(),
    ];
    for (index, chunk) in chunks.iter().enumerate() {
        lines.push(format!(
            "{}. [{}](#chunk-{}) - {}",
            index + 1,
            inline(&chunk.title),
            index + 1,
            format_timestamp(chunk.start_sec)
        ));
    }
    lines.extend([String::new(), "---".to_string(), String::new()]);

    for (index, chunk) in chunks.iter().enumerate() {
        lines.push(format!("<a id=\"chunk-{}\"></a>", index + 1));
        lines.push(String::new());
        lines.push(format!(
            "## {} - {} ({}–{})",
            index + 1,
            inline(&chunk.title),
            format_timestamp(chunk.start_sec),
            format_timestamp(chunk.end_sec)
        ));
        lines.push(String::new());
        if !chunk.speaker_info.is_empty() {
            let badges = chunk.speaker_info.iter().map(|name| speaker_badge(name));
            lines.push(format!(
                "**Speakers:** {}",
                badges.collect::<Vec<_>>().join(" ")
            ));
            lines.push(String::new());
        }
        lines.push(format!("**Summary:** {}", chunk.summary));
        lines.push(String::new());
        if !chunk.keywords.is_empty() {
            lines.push(format!("**Keywords:** {}", chunk.keywords.join(", ")));
            lines.push(String::new());
        }

        if chunk.grounded_steps.is_empty() {
            if !chunk.transcript.trim().is_empty() {
                lines.push("**Transcript:**".to_string());
                lines.push(String::new());
                lines.push(quote(&chunk.transcript));
                lines.push(String::new());
            }
            for image in &chunk.image_refs {
                let alt = format!("Screen at {}", format_timestamp(image.at_sec));
                lines.push(markdown_image(&alt, &image.path));
                lines.push(String::new());
            }
        } else {
            lines.push("### Steps".to_string());
            lines.push(String::new());
            for step in &chunk.grounded_steps {
                lines.push(render_step(step));
            }
        }
        lines.extend(["---".to_string(), String::new()]);
    }
    lines.join("\n")
}

/// Render one grounded step: speech, its screenshot, and why the two belong together.
pub fn render_step(step: &GroundedStep) -> String {
    let speaker = step
        .speaker
        .as_deref()
        .map(|name| format!(" {}", speaker_badge(name)))
        .unwrap_or_default();
    let mut lines = vec![
        format!(
            "**{}. [{}–{}]**{speaker} {}",
            step.step_index + 1,
            format_timestamp(step.start_sec),
            format_timestamp(step.end_sec),
            inline(&step.transcript)
        ),
        String::new(),
    ];
    if let Some(path) = step.image_path.as_deref() {
        let at = format_timestamp(step.frame_at_sec.unwrap_or(step.start_sec));
        lines.push(markdown_image(
            &format!("Step {} at {at}", step.step_index + 1),
            path,
        ));
        lines.push(String::new());
        let cues = if step.deictic_cues.is_empty() {
            String::new()
        } else {
            let cues = step.deictic_cues.iter().map(|cue| format!("`{cue}`"));
            format!(", cues: {}", cues.collect::<Vec<_>>().join(" "))
        };
        lines.push(format!(
            "- Screen at {at}, match {:.2}{cues}",
            step.grounding_score
        ));
    }
    if let Some(text) = step.ocr_snippet.as_deref() {
        lines.push(format!("- Screen text: {}", inline(text)));
    }
    if let Some(caption) = step.visual_caption.as_deref() {
        lines.push(format!("- Caption: {}", inline(caption)));
    }
    lines.push(String::new());
    lines.join("\n")
}

/// Speaker label in inline code, the closest thing to a badge plain Markdown has.
pub fn speaker_badge(name: &str) -> String {
    format!("`{}`", name.replace('`', "'"))
}

/// Markdown image link; the angle brackets keep paths with spaces or parentheses intact.
pub fn markdown_image(alt: &str, path: &str) -> String {
    let plain = !path.contains([' ', '(', ')', '<', '>']);
    if plain {
        format!("![{alt}]({path})")
    } else {
        format!(
            "![{alt}](<{}>)",
            path.replace('<', "%3C").replace('>', "%3E")
        )
    }
}

/// Spoken and on-screen text on one line, with characters that would change the structure of
/// the document escaped.
fn inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
    {
        if matches!(c, '[' | ']' | '<' | '*' | '`' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn quote(text: &str) -> String {
    text.lines()
        .map(|line| format!("> {}", inline(line)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_timestamp(seconds: f64) -> String {
    let total_secs = seconds as u32;
    let hours = total_secs / 3600;
    let minutes = (total_secs % 3600) / 60;
    let secs = total_secs % 60;

    if hours > 0 {
        format!("{}:{:02}:{:02}", hours, minutes, secs)
    } else {
        format!("{}:{:02}", minutes, secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::sample_chunk;

    #[test]
    fn test_format_timestamp_seconds() {
        assert_eq!(format_timestamp(30.5), "0:30");
    }

    #[test]
    fn test_format_timestamp_minutes() {
        assert_eq!(format_timestamp(125.0), "2:05");
    }

    #[test]
    fn test_format_timestamp_hours() {
        assert_eq!(format_timestamp(3661.0), "1:01:01");
    }

    #[test]
    fn test_write_markdown_renders_grounded_steps() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("output.md");

        write_markdown(&[sample_chunk()], "test_video", &output_path).unwrap();

        let content = std::fs::read_to_string(&output_path).unwrap();
        for expected in [
            "# Video Analysis: test_video",
            "1. [設定を開く](#chunk-1) - 0:00",
            "<a id=\"chunk-1\"></a>",
            "**Speakers:** `speaker_0`",
            "**1. [0:02–0:05]** `speaker_0` ここをクリックします",
            "![Step 1 at 0:06](images/demo/frame_001.jpg)",
            "- Screen at 0:06, match 0.82, cues: `ここ` `クリック`",
            "- Screen text: 設定 / 保存",
            "- Caption: The settings dialog is open.",
        ] {
            assert!(content.contains(expected), "missing {expected}\n{content}");
        }
    }

    #[test]
    fn test_markdown_without_steps_keeps_transcript_and_images() {
        let mut chunk = sample_chunk();
        chunk.grounded_steps.clear();
        let content = render_markdown(&[chunk], "v");
        assert!(content.contains("> ここをクリックします"));
        assert!(content.contains("![Screen at 0:06](images/demo/frame_001.jpg)"));
    }

    #[test]
    fn test_markdown_escapes_structure_and_quotes_odd_paths() {
        assert_eq!(inline("a [b]\n*c* `d`"), "a \\[b\\] \\*c\\* \\`d\\`");
        assert_eq!(
            markdown_image("x", "images/my video (1)/f.jpg"),
            "![x](<images/my video (1)/f.jpg>)"
        );
    }
}
