use serde::{Deserialize, Serialize};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Write};
use std::path::Path;
use vidx_core::{Chunk, VidxError};

/// Processing report, next to the results of every video.
pub const REPORT_FILE: &str = "report.md";

/// Name of the chunk document of `video_id`, which must not replace [`REPORT_FILE`]. File
/// systems may ignore case.
pub fn markdown_file_name(video_id: &str) -> String {
    let name = format!("{video_id}.md");
    if name.eq_ignore_ascii_case(REPORT_FILE) {
        format!("{video_id}.chunks.md")
    } else {
        name
    }
}

/// Entry point to the files of one processed video.
#[derive(Debug, Serialize, Deserialize)]
pub struct OutputIndex {
    pub video_id: String,
    pub total_chunks: usize,
    pub total_duration_sec: f64,
    pub chunks_file: String,
    pub markdown_file: String,
    #[serde(default)]
    pub report_file: Option<String>,
    /// Interactive viewer page, relative to the output directory.
    #[serde(default)]
    pub viewer_file: Option<String>,
}

/// Write chunks to a JSONL file (one JSON object per line).
pub fn write_chunks_jsonl(chunks: &[Chunk], output_path: &Path) -> Result<(), VidxError> {
    create_parent(output_path)?;
    let mut writer = BufWriter::new(File::create(output_path)?);
    for chunk in chunks {
        serde_json::to_writer(&mut writer, chunk)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Read chunks back from a JSONL file; blank lines are ignored.
pub fn read_chunks_jsonl(path: &Path) -> Result<Vec<Chunk>, VidxError> {
    std::fs::read_to_string(path)
        .map_err(|e| VidxError::Config(format!("cannot read {}: {e}", path.display())))?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(VidxError::Serde))
        .collect()
}

/// Write an index JSON file.
pub fn write_index(index: &OutputIndex, output_path: &Path) -> Result<(), VidxError> {
    create_parent(output_path)?;
    std::fs::write(output_path, serde_json::to_string_pretty(index)?)?;
    Ok(())
}

pub(crate) fn create_parent(path: &Path) -> Result<(), VidxError> {
    if let Some(parent) = path.parent() {
        create_dir_all(parent)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::sample_chunk;

    #[test]
    fn test_write_chunks_jsonl_roundtrip() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("nested/chunks.jsonl");

        write_chunks_jsonl(&[sample_chunk(), sample_chunk()], &output_path).unwrap();

        let content = std::fs::read_to_string(&output_path).unwrap();
        assert_eq!(content.lines().count(), 2);
        let chunks = read_chunks_jsonl(&output_path).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].title, sample_chunk().title);
    }

    #[test]
    fn test_write_index() {
        let temp_dir = tempfile::tempdir().unwrap();
        let output_path = temp_dir.path().join("index.json");

        let index = OutputIndex {
            video_id: "test_video".to_string(),
            total_chunks: 1,
            total_duration_sec: 50.0,
            chunks_file: "chunks.jsonl".to_string(),
            markdown_file: "output.md".to_string(),
            report_file: None,
            viewer_file: Some("viewer.html".to_string()),
        };

        write_index(&index, &output_path).unwrap();

        let content = std::fs::read_to_string(&output_path).unwrap();
        assert!(content.contains("test_video"));
        assert!(content.contains("viewer.html"));
    }

    #[test]
    fn test_index_without_viewer_field_still_deserializes() {
        let index: OutputIndex = serde_json::from_str(
            r#"{"video_id":"v","total_chunks":0,"total_duration_sec":1.0,
                "chunks_file":"a","markdown_file":"b"}"#,
        )
        .unwrap();
        assert_eq!(index.viewer_file, None);
    }
}
