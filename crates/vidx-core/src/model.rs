use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Current JSONL chunk schema version.
pub const SCHEMA_VERSION: &str = "2.0";

fn default_schema_version() -> String {
    SCHEMA_VERSION.to_string()
}

/// Content type classification for chunks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContentType {
    ScreenRecording,
    Slide,
    Conversation,
    Lecture,
    #[default]
    Unknown,
}

/// Kind of extracted frame.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FrameKind {
    Periodic,
    SceneChange,
    FirstFrame,
    Keyframe,
    Uniform,
    TimestampCue,
    /// Frame captured once the UI stopped changing after a transition burst.
    SettledUiChange,
    /// Last stable frame observed right before a transition burst started.
    PreTransition,
}

/// Visual and grounding metadata attached to an extracted frame or image reference.
///
/// Every field is optional so that records written by older schema versions still
/// deserialize, and unset fields are omitted from JSON output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameVisualMeta {
    /// Laplacian-variance sharpness of the chosen frame (higher is crisper).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sharpness_score: Option<f64>,
    /// Magnitude of the localized visual change that produced this frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub change_score: Option<f64>,
    /// Delay between the start of the transition burst and the chosen settle frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settle_delay_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual_caption: Option<String>,
    /// Combined speech-to-frame grounding score in `[0, 1]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grounding_score: Option<f64>,
    /// Utterance text this frame was grounded to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_utterance: Option<String>,
    /// Deictic cue (e.g. "click here", "ここを") that anchored the grounding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_cue: Option<String>,
}

/// Per-signal contributions to a [`GroundedStep`] grounding score.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundingBreakdown {
    pub temporal_proximity: f64,
    pub deictic_alignment: f64,
    pub ocr_overlap: f64,
    pub visual_change: f64,
    pub sharpness: f64,
    /// Overlap with the frame's VLM caption; 0 when the frame has none.
    pub caption_overlap: f64,
}

/// An instruction step whose speech is grounded to the frame that best shows it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroundedStep {
    pub step_index: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub transcript: String,
    pub deictic_cues: Vec<String>,
    pub image_path: Option<String>,
    pub frame_at_sec: Option<f64>,
    pub grounding_score: f64,
    pub grounding_breakdown: GroundingBreakdown,
    pub ocr_snippet: Option<String>,
    pub visual_caption: Option<String>,
    /// Diarized speaker label (`speaker_0`, ...) of this step's speech.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Flags indicating presence of different modalities in a chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModalityFlags {
    pub has_speech: bool,
    pub has_ocr: bool,
    pub has_visual: bool,
}

/// Reference to an extracted frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRef {
    pub path: String,
    pub at_sec: f64,
    pub kind: FrameKind,
    pub analyzed: bool,
    #[serde(flatten, default)]
    pub meta: FrameVisualMeta,
}

/// Source jump reference for navigation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceJumpRef {
    #[serde(rename = "type")]
    pub ref_type: String,
    pub start_sec: f64,
}

/// Processing metadata for a chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingMeta {
    pub segmentation_rationale: Option<String>,
    #[serde(default)]
    pub viewing_intent: Option<String>,
    #[serde(default)]
    pub transcript_source: Option<String>,
    #[serde(default)]
    pub transcript_unavailable_reason: Option<String>,
    pub asr_adapter: String,
    pub vlm_adapter: String,
    pub generated_at: DateTime<Utc>,
}

/// Main output chunk structure (JSONL record).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    pub video_id: String,
    pub source_type: String,
    pub source_path: String,
    pub source_hash: String,
    pub chunk_id: String,
    pub parent_segment_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_tc: String,
    pub end_tc: String,
    pub duration_sec: f64,
    pub content_type: ContentType,
    pub speaker_info: Vec<String>,
    pub title: String,
    pub summary: String,
    pub transcript: String,
    pub ocr_text: Option<String>,
    pub visual_caption: Option<String>,
    pub keywords: Vec<String>,
    pub embedding_text: String,
    pub image_refs: Vec<ImageRef>,
    pub source_jump_ref: SourceJumpRef,
    pub modality_flags: ModalityFlags,
    pub processing_meta: ProcessingMeta,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grounded_steps: Vec<GroundedStep>,
}

/// Single word (or CJK token group) with its own timing inside a transcript segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptWord {
    pub word: String,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub confidence: Option<f32>,
    /// Diarized speaker label (`speaker_0`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Single segment from transcript with timing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub speaker: Option<String>,
    pub confidence: Option<f32>,
    /// Word-level timings when the ASR backend provides them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<TranscriptWord>,
    /// Original ASR text before hallucination filtering rewrote `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_text: Option<String>,
}

impl TranscriptSegment {
    /// Build a segment without word timings.
    pub fn new(start_sec: f64, end_sec: f64, text: impl Into<String>) -> Self {
        Self {
            start_sec,
            end_sec,
            text: text.into(),
            speaker: None,
            confidence: None,
            words: Vec::new(),
            raw_text: None,
        }
    }
}

/// Complete transcript timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptTimeline {
    pub segments: Vec<TranscriptSegment>,
}

/// Interval in which one diarized speaker talks; segments of different speakers may overlap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerSegment {
    /// Stable label (`speaker_0`, `speaker_1`, ...), numbered by first appearance.
    pub speaker: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Moment the floor passes from one speaker to another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub at_sec: f64,
    pub from_speaker: String,
    pub to_speaker: String,
}

/// Detected silence interval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SilenceInterval {
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Detected scene change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneChange {
    pub at_sec: f64,
    pub score: f64,
}

/// Optional absolute source-time processing range.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct TimeRange {
    pub start_sec: f64,
    pub end_sec: Option<f64>,
}

/// Media probe information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaProbe {
    pub duration_sec: f64,
    pub fps: f64,
    pub resolution: (u32, u32),
    pub has_video: bool,
    pub has_audio: bool,
}

/// Coarse segment (粗分割).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoarseSegment {
    pub index: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub transcript_text: String,
}

/// Semantic chunk from meaning-based segmentation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticChunk {
    pub start_sec: f64,
    pub end_sec: f64,
    pub transcript_text: String,
    pub rationale: String,
}

/// Normalized chunk after post-processing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizedChunk {
    pub chunk_id: String,
    pub parent_segment_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub transcript_text: String,
}

/// Extracted frame with metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedFrame {
    pub path: PathBuf,
    pub at_sec: f64,
    pub kind: FrameKind,
    pub chunk_id: String,
    pub analyze: bool,
    #[serde(flatten, default)]
    pub meta: FrameVisualMeta,
}

/// Analysis result for a single frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameAnalysis {
    pub frame_path: PathBuf,
    pub ocr_text: Option<String>,
    pub visual_caption: Option<String>,
}

/// Annotated chunk with title, summary, keywords.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatedChunk {
    pub chunk_id: String,
    pub parent_segment_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub transcript_text: String,
    pub title: String,
    pub summary: String,
    pub keywords: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_roundtrip_serialize() {
        let chunk = Chunk {
            schema_version: SCHEMA_VERSION.to_string(),
            video_id: "vid_001".to_string(),
            source_type: "local_mp4".to_string(),
            source_path: "/videos/sample.mp4".to_string(),
            source_hash: "sha256:abc123".to_string(),
            chunk_id: "vid_001_chunk_0001".to_string(),
            parent_segment_id: "vid_001_seg_0001".to_string(),
            start_sec: 0.0,
            end_sec: 60.0,
            start_tc: "00:00:00.000".to_string(),
            end_tc: "00:01:00.000".to_string(),
            duration_sec: 60.0,
            content_type: ContentType::ScreenRecording,
            speaker_info: vec!["speaker_a".to_string()],
            title: "Test chunk".to_string(),
            summary: "Test summary".to_string(),
            transcript: "Test transcript".to_string(),
            ocr_text: Some("Test OCR".to_string()),
            visual_caption: Some("Test caption".to_string()),
            keywords: vec!["test".to_string()],
            embedding_text: "embedding".to_string(),
            image_refs: vec![],
            source_jump_ref: SourceJumpRef {
                ref_type: "local".to_string(),
                start_sec: 0.0,
            },
            modality_flags: ModalityFlags {
                has_speech: true,
                has_ocr: true,
                has_visual: true,
            },
            processing_meta: ProcessingMeta {
                segmentation_rationale: Some("test".to_string()),
                viewing_intent: None,
                transcript_source: None,
                transcript_unavailable_reason: None,
                asr_adapter: "whisper_cpp".to_string(),
                vlm_adapter: "claude".to_string(),
                generated_at: Utc::now(),
            },
            grounded_steps: vec![GroundedStep {
                step_index: 0,
                start_sec: 1.0,
                end_sec: 4.0,
                transcript: "Click here".to_string(),
                deictic_cues: vec!["here".to_string()],
                image_path: Some("images/f.jpg".to_string()),
                frame_at_sec: Some(2.5),
                grounding_score: 0.8,
                grounding_breakdown: GroundingBreakdown::default(),
                ocr_snippet: None,
                visual_caption: None,
                speaker: Some("speaker_1".to_string()),
            }],
        };

        let json = serde_json::to_string(&chunk).expect("serialize");
        let deserialized: Chunk = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(chunk.chunk_id, deserialized.chunk_id);
        assert_eq!(chunk.title, deserialized.title);
        assert_eq!(chunk.content_type, deserialized.content_type);
        assert_eq!(chunk.grounded_steps, deserialized.grounded_steps);
        assert_eq!(deserialized.schema_version, "2.0");
    }

    #[test]
    fn test_chunk_missing_v2_fields_deserializes_with_defaults() {
        let mut value = serde_json::json!({
            "video_id": "v", "source_type": "local_mp4", "source_path": "/v.mp4",
            "source_hash": "sha256:x", "chunk_id": "c", "parent_segment_id": "s",
            "start_sec": 0.0, "end_sec": 1.0, "start_tc": "a", "end_tc": "b",
            "duration_sec": 1.0, "content_type": "unknown", "speaker_info": [],
            "title": "t", "summary": "s", "transcript": "x", "ocr_text": null,
            "visual_caption": null, "keywords": [], "embedding_text": "e",
            "image_refs": [{"path": "f.jpg", "at_sec": 1.0, "kind": "periodic", "analyzed": true}],
            "source_jump_ref": {"type": "local", "start_sec": 0.0},
            "modality_flags": {"has_speech": true, "has_ocr": false, "has_visual": false},
            "processing_meta": {"segmentation_rationale": null, "asr_adapter": "a",
                "vlm_adapter": "b", "generated_at": "2026-01-01T00:00:00Z"}
        });
        let chunk: Chunk = serde_json::from_value(value.clone()).expect("v1 record");
        assert_eq!(chunk.schema_version, SCHEMA_VERSION);
        assert!(chunk.grounded_steps.is_empty());
        assert_eq!(chunk.image_refs[0].meta, FrameVisualMeta::default());

        value["image_refs"][0]["sharpness_score"] = serde_json::json!(42.5);
        value["image_refs"][0]["matched_cue"] = serde_json::json!("ここ");
        let chunk: Chunk = serde_json::from_value(value).expect("v2 record");
        assert_eq!(chunk.image_refs[0].meta.sharpness_score, Some(42.5));
        assert_eq!(
            chunk.image_refs[0].meta.matched_cue.as_deref(),
            Some("ここ")
        );
    }

    #[test]
    fn test_image_ref_serialization_omits_unset_visual_meta() {
        let image = ImageRef {
            path: "f.jpg".to_string(),
            at_sec: 1.0,
            kind: FrameKind::SettledUiChange,
            analyzed: true,
            meta: FrameVisualMeta {
                change_score: Some(12.0),
                ..FrameVisualMeta::default()
            },
        };
        let json = serde_json::to_value(&image).unwrap();
        assert_eq!(json["kind"], "settled_ui_change");
        assert_eq!(json["change_score"], 12.0);
        assert!(json.get("ocr_text").is_none());
    }

    #[test]
    fn test_transcript_segment_words_roundtrip_and_default() {
        let mut segment = TranscriptSegment::new(0.0, 1.0, "hi there");
        segment.words = vec![TranscriptWord {
            word: "hi".to_string(),
            start_sec: 0.0,
            end_sec: 0.4,
            confidence: Some(0.9),
            speaker: None,
        }];
        let json = serde_json::to_string(&segment).unwrap();
        let back: TranscriptSegment = serde_json::from_str(&json).unwrap();
        assert_eq!(back.words, segment.words);

        let legacy: TranscriptSegment = serde_json::from_str(
            r#"{"start_sec":0.0,"end_sec":1.0,"text":"x","speaker":null,"confidence":null}"#,
        )
        .unwrap();
        assert!(legacy.words.is_empty());
        assert!(legacy.raw_text.is_none());
    }

    #[test]
    fn test_word_and_step_speaker_is_omitted_when_unset() {
        let legacy: TranscriptWord =
            serde_json::from_str(r#"{"word":"hi","start_sec":0.0,"end_sec":0.4}"#).unwrap();
        assert_eq!(legacy.speaker, None);
        assert!(
            serde_json::to_value(&legacy)
                .unwrap()
                .get("speaker")
                .is_none()
        );
        assert!(
            serde_json::to_value(GroundedStep::default())
                .unwrap()
                .get("speaker")
                .is_none()
        );

        let labelled = TranscriptWord {
            speaker: Some("speaker_0".to_string()),
            ..legacy
        };
        assert_eq!(
            serde_json::to_value(&labelled).unwrap()["speaker"],
            "speaker_0"
        );
    }

    #[test]
    fn test_content_type_snake_case() {
        let ct = ContentType::ScreenRecording;
        let json = serde_json::to_string(&ct).unwrap();
        assert_eq!(json, "\"screen_recording\"");

        let ct2 = ContentType::Lecture;
        let json2 = serde_json::to_string(&ct2).unwrap();
        assert_eq!(json2, "\"lecture\"");
    }

    #[test]
    fn test_frame_kind_snake_case() {
        let fk = FrameKind::SceneChange;
        let json = serde_json::to_string(&fk).unwrap();
        assert_eq!(json, "\"scene_change\"");

        let fk2 = FrameKind::Periodic;
        let json2 = serde_json::to_string(&fk2).unwrap();
        assert_eq!(json2, "\"periodic\"");

        let fk3 = FrameKind::TimestampCue;
        let json3 = serde_json::to_string(&fk3).unwrap();
        assert_eq!(json3, "\"timestamp_cue\"");

        assert_eq!(
            serde_json::to_string(&FrameKind::PreTransition).unwrap(),
            "\"pre_transition\""
        );
    }

    #[test]
    fn test_content_type_default() {
        let ct = ContentType::default();
        assert_eq!(ct, ContentType::Unknown);
    }
}
