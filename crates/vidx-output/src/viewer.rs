//! Interactive viewer: one self-contained HTML page with the chunks embedded as JSON.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use vidx_core::{Chunk, VidxError};

use crate::output::{OutputIndex, read_chunks_jsonl};

const TEMPLATE: &str = include_str!("viewer.html");
const DATA_PLACEHOLDER: &str = "__VIDX_DATA__";

/// File name of the generated viewer inside an output directory.
pub const VIEWER_FILE: &str = "viewer.html";

/// Everything the viewer shows. Also the body of `GET /api/data`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewerData {
    pub video_id: String,
    pub duration_sec: f64,
    pub source_path: String,
    pub chunks: Vec<Chunk>,
}

impl ViewerData {
    /// Collect viewer data from chunks produced by one run.
    pub fn new(video_id: &str, duration_sec: f64, source_path: &str, chunks: Vec<Chunk>) -> Self {
        Self {
            video_id: video_id.to_string(),
            duration_sec,
            source_path: source_path.to_string(),
            chunks,
        }
    }

    /// Load viewer data from an output directory through its `*.index.json`.
    pub fn load(out_dir: &Path) -> Result<Self, VidxError> {
        let index_path = find_index(out_dir)?;
        let index: OutputIndex = serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
        let chunks = read_chunks_jsonl(&out_dir.join(&index.chunks_file))?;
        let source_path = chunks
            .first()
            .map(|chunk| chunk.source_path.clone())
            .unwrap_or_default();
        Ok(Self {
            video_id: index.video_id,
            duration_sec: index.total_duration_sec,
            source_path,
            chunks,
        })
    }
}

/// The single `*.index.json` of an output directory.
fn find_index(out_dir: &Path) -> Result<PathBuf, VidxError> {
    let mut found = std::fs::read_dir(out_dir)
        .map_err(|e| VidxError::Config(format!("cannot read {}: {e}", out_dir.display())))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".index.json"))
        })
        .collect::<Vec<_>>();
    found.sort();
    match found.as_slice() {
        [path] => Ok(path.clone()),
        [] => Err(VidxError::Config(format!(
            "{} has no *.index.json; run `vidx process` to completion first",
            out_dir.display()
        ))),
        _ => Err(VidxError::Config(format!(
            "{} holds several videos ({}); use one output directory per video",
            out_dir.display(),
            found
                .iter()
                .filter_map(|path| path.file_name()?.to_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// Render the viewer page with `data` embedded, so it also works as a local file.
pub fn render_viewer(data: &ViewerData) -> Result<String, VidxError> {
    // Transcripts and OCR are untrusted: without this, "</script>" in them would end the
    // data block and run whatever follows.
    let json = serde_json::to_string(data)?.replace('<', "\\u003c");
    Ok(TEMPLATE.replacen(DATA_PLACEHOLDER, &json, 1))
}

/// Write the viewer page to `<out_dir>/viewer.html`.
pub fn write_viewer(data: &ViewerData, out_dir: &Path) -> Result<(), VidxError> {
    std::fs::create_dir_all(out_dir)?;
    std::fs::write(out_dir.join(VIEWER_FILE), render_viewer(data)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::sample_chunk;
    use crate::output::{write_chunks_jsonl, write_index};

    #[test]
    fn test_render_viewer_embeds_data_without_script_injection() {
        let mut chunk = sample_chunk();
        chunk.transcript = "</script><script>alert(1)</script>".to_string();
        let data = ViewerData::new("demo", 60.0, "/v/demo.mp4", vec![chunk]);

        let html = render_viewer(&data).unwrap();

        assert!(!html.contains("<script>alert(1)"));
        assert!(!html.contains(DATA_PLACEHOLDER));
        let json = html
            .split("id=\"vidx-data\">")
            .nth(1)
            .and_then(|rest| rest.split("</script>").next())
            .unwrap();
        let parsed: ViewerData = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.chunks[0].transcript, data.chunks[0].transcript);
        assert_eq!(parsed.chunks[0].grounded_steps.len(), 1);
    }

    #[test]
    fn test_viewer_data_load_roundtrip_and_missing_index() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            ViewerData::load(dir.path())
                .unwrap_err()
                .to_string()
                .contains("no *.index.json")
        );

        write_chunks_jsonl(&[sample_chunk()], &dir.path().join("demo.chunks.jsonl")).unwrap();
        write_index(
            &OutputIndex {
                video_id: "demo".to_string(),
                total_chunks: 1,
                total_duration_sec: 60.0,
                chunks_file: "demo.chunks.jsonl".to_string(),
                markdown_file: "demo.md".to_string(),
                report_file: None,
                viewer_file: Some(VIEWER_FILE.to_string()),
            },
            &dir.path().join("demo.index.json"),
        )
        .unwrap();
        let data = ViewerData::load(dir.path()).unwrap();
        assert_eq!(data.video_id, "demo");
        assert_eq!(data.source_path, "/videos/demo.mp4");
        assert_eq!(data.chunks.len(), 1);
    }
}
