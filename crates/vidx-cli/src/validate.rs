//! `vidx validate`: check a chunks JSONL file against schema v2 and its images on disk.

use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use vidx_core::{Chunk, SCHEMA_VERSION};

/// Rounding allowance when comparing derived times.
const TIME_TOLERANCE_SEC: f64 = 0.01;

/// Result of checking one file.
#[derive(Debug, Default)]
pub struct ValidationReport {
    pub valid_chunks: usize,
    pub invalid_chunks: usize,
    /// Problems with their line number.
    pub errors: Vec<String>,
}

/// `Chunk` fills in a missing version, which would hide files written before versioning.
#[derive(Deserialize)]
struct VersionField {
    schema_version: Option<String>,
}

fn parse_chunk(line: &str) -> Result<Chunk, String> {
    let chunk = serde_json::from_str::<Chunk>(line).map_err(|err| err.to_string())?;
    match serde_json::from_str::<VersionField>(line) {
        Ok(VersionField {
            schema_version: Some(_),
        }) => Ok(chunk),
        _ => Err("schema_version is missing".to_string()),
    }
}

/// Check every line of `path`. Relative image paths are resolved against its directory.
pub fn validate_jsonl(path: &Path) -> anyhow::Result<ValidationReport> {
    let content = std::fs::read_to_string(path)?;
    let base_dir = path.parent().unwrap_or(Path::new(""));
    let mut report = ValidationReport::default();
    let mut context = FileContext::default();

    for (index, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let problems = match parse_chunk(line) {
            Ok(chunk) => context.check(&chunk, base_dir),
            Err(err) => vec![format!("not a valid chunk: {err}")],
        };
        if problems.is_empty() {
            report.valid_chunks += 1;
        } else {
            report.invalid_chunks += 1;
            report.errors.extend(
                problems
                    .into_iter()
                    .map(|problem| format!("line {}: {problem}", index + 1)),
            );
        }
    }
    if report.valid_chunks + report.invalid_chunks == 0 {
        report.errors.push("file contains no chunks".to_string());
    }
    Ok(report)
}

/// What earlier lines established.
#[derive(Default)]
struct FileContext {
    chunk_ids: HashSet<String>,
    last_start_sec: f64,
    last_frame_sec: f64,
}

impl FileContext {
    fn check(&mut self, chunk: &Chunk, base_dir: &Path) -> Vec<String> {
        let mut problems = Vec::new();
        if chunk.schema_version != SCHEMA_VERSION {
            problems.push(format!(
                "schema_version is '{}', expected '{SCHEMA_VERSION}'",
                chunk.schema_version
            ));
        }
        if chunk.chunk_id.trim().is_empty() || chunk.video_id.trim().is_empty() {
            problems.push("chunk_id and video_id must not be empty".to_string());
        }
        if !self.chunk_ids.insert(chunk.chunk_id.clone()) {
            problems.push(format!("duplicate chunk_id '{}'", chunk.chunk_id));
        }
        self.check_times(chunk, &mut problems);
        self.check_steps(chunk, &mut problems);
        check_images(chunk, base_dir, &mut problems);
        problems
    }

    fn check_times(&mut self, chunk: &Chunk, problems: &mut Vec<String>) {
        if let Some(problem) = range_problem(chunk.start_sec, chunk.end_sec) {
            problems.push(problem);
            return;
        }
        let duration_sec = chunk.end_sec - chunk.start_sec;
        if (chunk.duration_sec - duration_sec).abs() > TIME_TOLERANCE_SEC {
            problems.push(format!(
                "duration_sec is {}, but start_sec..end_sec spans {duration_sec}",
                chunk.duration_sec
            ));
        }
        if chunk.start_sec < self.last_start_sec {
            problems.push("starts before the previous chunk".to_string());
        }
        self.last_start_sec = chunk.start_sec;
    }

    fn check_steps(&mut self, chunk: &Chunk, problems: &mut Vec<String>) {
        for (index, step) in chunk.grounded_steps.iter().enumerate() {
            if step.step_index != index {
                problems.push(format!(
                    "grounded_steps[{index}] has step_index {}",
                    step.step_index
                ));
            }
            if let Some(problem) = range_problem(step.start_sec, step.end_sec) {
                problems.push(format!("grounded_steps[{index}]: {problem}"));
            }
            if let Some(at_sec) = step.frame_at_sec {
                if at_sec < self.last_frame_sec {
                    problems.push(format!(
                        "grounded_steps[{index}] shows an earlier frame than the step before"
                    ));
                }
                self.last_frame_sec = at_sec;
            }
        }
    }
}

fn range_problem(start_sec: f64, end_sec: f64) -> Option<String> {
    if start_sec < 0.0 {
        return Some(format!("start_sec is negative ({start_sec})"));
    }
    (end_sec <= start_sec)
        .then(|| format!("start_sec ({start_sec}) must be less than end_sec ({end_sec})"))
}

fn check_images(chunk: &Chunk, base_dir: &Path, problems: &mut Vec<String>) {
    let paths = chunk
        .image_refs
        .iter()
        .map(|image| image.path.as_str())
        .collect::<Vec<_>>();
    for path in &paths {
        // `join` keeps absolute paths as they are.
        let file: PathBuf = base_dir.join(path);
        if !file.is_file() {
            problems.push(format!("image not found: {path}"));
        }
    }
    for step in &chunk.grounded_steps {
        if let Some(path) = &step.image_path
            && !paths.contains(&path.as_str())
        {
            problems.push(format!(
                "step {} uses an image missing from image_refs: {path}",
                step.step_index
            ));
        }
    }
    if chunk.modality_flags.has_visual == paths.is_empty() {
        problems.push("modality_flags.has_visual does not match image_refs".to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{sample_chunk, write_output};

    fn validate(chunks: &[Chunk]) -> ValidationReport {
        let dir = tempfile::tempdir().unwrap();
        validate_jsonl(&write_output(dir.path(), chunks)).unwrap()
    }

    fn broken(change: impl FnOnce(&mut Chunk)) -> String {
        let mut chunk = sample_chunk();
        change(&mut chunk);
        let report = validate(&[chunk]);
        assert_eq!(report.valid_chunks, 0);
        report.errors.join("\n")
    }

    #[test]
    fn test_validate_accepts_schema_v2_chunk() {
        let report = validate(&[sample_chunk()]);
        assert_eq!(report.errors, Vec::<String>::new());
        assert_eq!(report.valid_chunks, 1);
    }

    #[test]
    fn test_validate_rejects_inconsistent_chunks() {
        for (errors, expected) in [
            (broken(|c| c.end_sec = c.start_sec), "must be less than"),
            (
                broken(|c| c.schema_version = "1.0".to_string()),
                "schema_version",
            ),
            (
                broken(|c| c.image_refs[0].path = "images/gone.jpg".to_string()),
                "image not found: images/gone.jpg",
            ),
            (
                broken(|c| c.grounded_steps[0].step_index = 4),
                "step_index 4",
            ),
            (broken(|c| c.duration_sec = 1.0), "duration_sec"),
            (
                broken(|c| c.modality_flags.has_visual = false),
                "has_visual",
            ),
        ] {
            assert!(errors.contains(expected), "{expected}: {errors}");
        }
    }

    #[test]
    fn test_validate_rejects_missing_schema_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_output(dir.path(), &[sample_chunk()]);
        let line = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, line.replace("\"schema_version\":\"2.0\",", "")).unwrap();
        let report = validate_jsonl(&path).unwrap();
        assert!(report.errors[0].contains("schema_version is missing"));
    }

    #[test]
    fn test_validate_rejects_duplicates_and_disorder() {
        let mut second = sample_chunk();
        second.start_sec -= 1.0;
        second.duration_sec += 1.0;
        let report = validate(&[sample_chunk(), second]);
        assert_eq!((report.valid_chunks, report.invalid_chunks), (1, 1));
        let errors = report.errors.join("\n");
        assert!(errors.contains("line 2: duplicate chunk_id"));
        assert!(errors.contains("starts before the previous chunk"));
    }

    #[test]
    fn test_validate_rejects_json_that_is_not_a_chunk_and_empty_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.jsonl");
        std::fs::write(&path, "{\"hello\": 1}\nnot json\n").unwrap();
        assert_eq!(validate_jsonl(&path).unwrap().invalid_chunks, 2);
        std::fs::write(&path, "\n").unwrap();
        assert_eq!(
            validate_jsonl(&path).unwrap().errors,
            vec!["file contains no chunks"]
        );
    }
}
