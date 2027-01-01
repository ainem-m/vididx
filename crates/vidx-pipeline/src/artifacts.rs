//! Typed contents of the `stageN_*.json` files handed from stage to stage.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use vidx_core::{
    AnnotatedChunk, FrameDetail, FrameKind, FrameVisualMeta, GroundedStep, SemanticChunk,
    SpeakerTurn, TimeRange, TranscriptTimeline, VidxError,
};
use vidx_vision::OcrOutcome;

/// Focused part of the source in absolute seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProcessingRange {
    pub start_sec: f64,
    pub end_sec: f64,
}

impl ProcessingRange {
    pub fn duration_sec(self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }

    /// Apply `--start` / `--end` to a video of `duration_sec`.
    pub fn resolve(range: Option<TimeRange>, duration_sec: f64) -> Result<Self, VidxError> {
        let start_sec = range.map(|range| range.start_sec).unwrap_or(0.0);
        let end_sec = range
            .and_then(|range| range.end_sec)
            .unwrap_or(duration_sec)
            .min(duration_sec);

        if start_sec < 0.0 {
            return Err(VidxError::Config(
                "--start must be non-negative".to_string(),
            ));
        }
        if duration_sec > 0.0 && start_sec >= duration_sec {
            return Err(VidxError::Config(format!(
                "--start {:.1}s is past end of video ({:.1}s)",
                start_sec, duration_sec
            )));
        }
        if end_sec <= start_sec {
            return Err(VidxError::Config(
                "--end must be greater than --start".to_string(),
            ));
        }

        Ok(Self { start_sec, end_sec })
    }
}

/// How `path` is written into artifacts: relative to `out_dir` if it lies below it, so that
/// the directory can be moved; otherwise unchanged. `out_dir.join()` resolves both forms.
pub(crate) fn stored_path(out_dir: &Path, path: &Path) -> String {
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    match absolute(path).strip_prefix(absolute(out_dir)) {
        Ok(relative) => relative
            .components()
            .filter_map(|component| match component {
                Component::Normal(name) => Some(name.to_string_lossy()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/"),
        Err(_) => path.to_string_lossy().to_string(),
    }
}

/// `message` with the location of `out_dir` replaced by `.`, for errors that quote a path.
/// Like [`stored_path`], this keeps artifacts valid after the directory was moved, and free of
/// details about the machine.
pub(crate) fn relative_message(out_dir: &Path, message: &str) -> String {
    let normalized = |path: PathBuf| path.components().collect::<PathBuf>();
    let mut prefixes = [
        std::path::absolute(out_dir).ok(),
        std::fs::canonicalize(out_dir).ok(),
        // A relative path reveals nothing, and a name like `out` occurs in ordinary words.
        out_dir.is_absolute().then(|| out_dir.to_path_buf()),
    ]
    .into_iter()
    .flatten()
    .map(normalized)
    .filter(|path| path.file_name().is_some())
    .map(|path| path.to_string_lossy().to_string())
    .collect::<Vec<_>>();
    // `/private/tmp/out` before `/tmp/out`, which it contains.
    prefixes.sort_by_key(|prefix| std::cmp::Reverse(prefix.len()));
    prefixes.dedup();
    prefixes.iter().fold(message.to_string(), |text, prefix| {
        replace_path(&text, prefix, ".")
    })
}

/// Replace `path` in `text` where it is not just part of a longer name.
fn replace_path(text: &str, path: &str, replacement: &str) -> String {
    let in_name = |c: char| c.is_alphanumeric() || matches!(c, '-' | '_');
    let mut result = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(path) {
        let (before, after) = (&rest[..start], &rest[start + path.len()..]);
        let mut following = after.chars();
        let continues = match following.next() {
            // A dot may end the sentence or start an extension.
            Some('.') => following.next().is_some_and(in_name),
            Some(c) => in_name(c),
            None => false,
        };
        let preceding = before.chars().next_back().or(result.chars().next_back());
        let is_suffix = preceding.is_some_and(|c| in_name(c) || c == '.');
        result.push_str(before);
        result.push_str(if continues || is_suffix {
            path
        } else {
            replacement
        });
        rest = after;
    }
    result.push_str(rest);
    result
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AudioStageArtifact {
    pub extracted: bool,
    /// Relative to the output directory.
    pub wav_path: String,
}

/// What happened to speaker labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DiarizationStatus {
    /// Disabled, or nothing to label.
    #[default]
    Off,
    /// Labels came with the transcript (multitalker ASR).
    FromTranscript,
    Applied,
    /// Attempted and failed; the transcript is unlabelled and a warning says why.
    Failed,
}

/// Transcript of the whole source, independent of any focus range.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TranscriptStageArtifact {
    pub timeline: TranscriptTimeline,
    pub source: String,
    /// Relative to the output directory for files below it (extracted audio or subtitles).
    pub source_path: Option<String>,
    pub unavailable_reason: Option<String>,
    pub degraded: bool,
    pub warnings: Vec<String>,
    #[serde(default)]
    pub diarization: DiarizationStatus,
    #[serde(default)]
    pub speaker_turns: Vec<SpeakerTurn>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameArtifact {
    /// Path relative to the output directory.
    pub path: String,
    pub at_sec: f64,
    pub kind: FrameKind,
    pub analyzed: bool,
    /// Content hash of the image. Extracted files are always named `frame_NNN.jpg`, so the
    /// path alone does not tell whether a caption belongs to the image that is there now.
    #[serde(default)]
    pub image_hash: String,
    #[serde(flatten, default)]
    pub meta: FrameVisualMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameStageArtifact {
    pub frames: Vec<FrameArtifact>,
    pub selection: FrameSelectionReport,
    /// When the screen started changing into each settled state, including states whose
    /// frame was later dropped by the budget.
    #[serde(default)]
    pub transitions: Vec<f64>,
    /// Why frames carry no OCR text although OCR is enabled.
    #[serde(default)]
    pub ocr_error: Option<String>,
    /// How the OCR texts came about; `None` if OCR is disabled or never worked.
    #[serde(default)]
    pub ocr: Option<OcrOutcome>,
}

impl FrameStageArtifact {
    /// Whether OCR texts are missing or come from a fallback backend.
    pub fn ocr_degraded(&self) -> bool {
        self.ocr_error.is_some() || self.ocr.as_ref().is_some_and(OcrOutcome::is_degraded)
    }

    /// What went wrong with OCR, for the report.
    pub fn ocr_warnings(&self) -> Vec<String> {
        let unavailable = self
            .ocr_error
            .iter()
            .map(|error| format!("OCR unavailable: {error}"));
        let fallback = self.ocr.iter().flat_map(|ocr| {
            ocr.fallback_warnings
                .iter()
                .map(|warning| format!("OCR used {}: {warning}", ocr.backend_used))
        });
        unavailable.chain(fallback).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameSelectionReport {
    pub detail: FrameDetail,
    pub engine: String,
    pub focus_start_sec: f64,
    pub focus_end_sec: f64,
    pub pinned_count: usize,
    pub dropped_cue_count: usize,
    pub candidate_count: usize,
    pub selected_count: usize,
    pub deduped_count: usize,
    pub capped_count: usize,
    pub max_frames: Option<usize>,
    pub dedup_method: String,
    pub fallback: bool,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SemanticStageArtifact {
    pub chunks: Vec<SemanticChunk>,
    /// LLM provider name, or `heuristic`.
    pub engine: String,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnnotateStageArtifact {
    pub chunks: Vec<AnnotatedChunk>,
    /// LLM provider name, or `heuristic`.
    pub engine: String,
    pub warnings: Vec<String>,
}

/// Captions of selected frames, addressed by frame path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CaptionStageArtifact {
    /// Caption backend that was used (`none` when disabled or unavailable).
    pub adapter: String,
    pub captions: Vec<FrameCaption>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameCaption {
    pub path: String,
    pub caption: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct GroundStageArtifact {
    /// All frames with OCR, caption and grounding metadata.
    pub frames: Vec<FrameArtifact>,
    pub chunks: Vec<ChunkSteps>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChunkSteps {
    pub chunk_id: String,
    pub steps: Vec<GroundedStep>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stored_path_is_relative_only_below_the_output_directory() {
        let out = Path::new("/data/out");
        assert_eq!(
            stored_path(out, Path::new("/data/out/audio/audio.wav")),
            "audio/audio.wav"
        );
        assert_eq!(
            stored_path(out, Path::new("/data/clip.srt")),
            "/data/clip.srt"
        );
        assert_eq!(
            stored_path(Path::new("out"), Path::new("out/audio/audio.wav")),
            "audio/audio.wav"
        );
        for path in ["/data/out/a.json", "/data/clip.srt"] {
            assert_eq!(out.join(stored_path(out, Path::new(path))), Path::new(path));
        }
    }

    #[test]
    fn test_relative_message_hides_only_the_output_directory() {
        let out = Path::new("/data/out/");
        for (message, expected) in [
            (
                "cannot read /data/out/a.wav: denied",
                "cannot read ./a.wav: denied",
            ),
            ("'/data/out' is full", "'.' is full"),
            ("no space in /data/out.", "no space in .."),
            ("/data/out/a and /data/out/b", "./a and ./b"),
            ("/data/out2/a /data/out.mp4", "/data/out2/a /data/out.mp4"),
            ("/mnt/data/out/a", "/mnt/data/out/a"),
            ("timed out", "timed out"),
        ] {
            assert_eq!(relative_message(out, message), expected);
        }
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(
            relative_message(
                Path::new("out"),
                &format!("timeout: {}/out/a", cwd.display())
            ),
            "timeout: ./a"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_relative_message_hides_the_canonical_path_too() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().canonicalize().unwrap().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let message = format!("{}/a {}/b", real.display(), link.display());
        assert_eq!(relative_message(&link, &message), "./a ./b");
    }
}
