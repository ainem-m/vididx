//! Build output chunks from stage artifacts.

use chrono::Utc;
use std::collections::HashSet;
use vidx_core::{
    AnnotatedChunk, Chunk, CoarseSegment, ContentType, GroundedStep, ImageRef, ModalityFlags,
    NormalizedChunk, ProcessingMeta, SCHEMA_VERSION, SemanticChunk, SourceJumpRef,
    TranscriptTimeline,
};

use crate::artifacts::{
    FrameArtifact, GroundStageArtifact, ProcessingRange, TranscriptStageArtifact,
};
use crate::stage::JobContext;

/// Everything chunks are made of.
pub(crate) struct ChunkInputs<'a> {
    pub source_path: &'a str,
    pub source_hash: &'a str,
    pub annotated: &'a [AnnotatedChunk],
    pub semantic: &'a [SemanticChunk],
    pub grounding: &'a GroundStageArtifact,
    pub transcript_stage: &'a TranscriptStageArtifact,
    /// Transcript of the focus range.
    pub transcript: &'a TranscriptTimeline,
    pub vlm_adapter: &'a str,
}

/// Clip normalized chunks to the focus range and give them ids, parents and exact text.
pub(crate) fn finalize_chunks(
    chunks: Vec<NormalizedChunk>,
    coarse: &[CoarseSegment],
    transcript: &TranscriptTimeline,
    range: ProcessingRange,
    video_id: &str,
) -> Vec<NormalizedChunk> {
    chunks
        .into_iter()
        .filter_map(|chunk| {
            let start_sec = chunk.start_sec.max(range.start_sec);
            let end_sec = chunk.end_sec.min(range.end_sec);
            (end_sec > start_sec).then_some((start_sec, end_sec))
        })
        .enumerate()
        .map(|(index, (start_sec, end_sec))| {
            let middle = (start_sec + end_sec) / 2.0;
            let parent = coarse
                .iter()
                .find(|segment| (segment.start_sec..segment.end_sec).contains(&middle))
                .map_or(0, |segment| segment.index);
            NormalizedChunk {
                chunk_id: format!("{video_id}_chunk_{index:04}"),
                parent_segment_id: format!("{video_id}_seg_{parent:04}"),
                start_sec,
                end_sec,
                transcript_text: transcript.text_in_range(start_sec, end_sec),
            }
        })
        .collect()
}

/// Frames captured during `[start_sec, end_sec)`; the last chunk also owns its end.
pub(crate) fn frames_in_range(
    frames: &[FrameArtifact],
    start_sec: f64,
    end_sec: f64,
    is_last: bool,
) -> impl Iterator<Item = &FrameArtifact> {
    frames.iter().filter(move |frame| {
        frame.at_sec >= start_sec
            && (frame.at_sec < end_sec || (is_last && frame.at_sec <= end_sec))
    })
}

/// Distinct OCR text of `frames`, one entry per line.
pub(crate) fn collect_ocr_text<'a>(
    frames: impl Iterator<Item = &'a FrameArtifact>,
) -> Option<String> {
    join_distinct(
        frames.filter_map(|frame| frame.meta.ocr_text.as_deref()),
        "\n",
    )
}

/// Assemble the output records.
pub(crate) fn build_chunks(ctx: &JobContext, inputs: &ChunkInputs<'_>) -> Vec<Chunk> {
    let count = inputs.annotated.len();
    inputs
        .annotated
        .iter()
        .enumerate()
        .map(|(index, chunk)| build_chunk(ctx, inputs, chunk, index + 1 == count))
        .collect()
}

fn build_chunk(
    ctx: &JobContext,
    inputs: &ChunkInputs<'_>,
    chunk: &AnnotatedChunk,
    is_last: bool,
) -> Chunk {
    let steps = inputs
        .grounding
        .chunks
        .iter()
        .find(|entry| entry.chunk_id == chunk.chunk_id)
        .map(|entry| entry.steps.clone())
        .unwrap_or_default();
    let frames = chunk_frames(&inputs.grounding.frames, chunk, &steps, is_last);

    let ocr_text = collect_ocr_text(frames.iter().copied());
    let visual_caption = join_distinct(
        frames
            .iter()
            .filter_map(|frame| frame.meta.visual_caption.as_deref()),
        " ",
    );
    let embedding_text = build_embedding_text(
        &chunk.title,
        &chunk.summary,
        &chunk.transcript_text,
        ocr_text.as_deref(),
        visual_caption.as_deref(),
    );
    let image_refs = frames
        .iter()
        .map(|frame| ImageRef {
            path: frame.path.clone(),
            at_sec: frame.at_sec,
            kind: frame.kind.clone(),
            analyzed: frame.analyzed,
            meta: frame.meta.clone(),
        })
        .collect::<Vec<_>>();

    Chunk {
        schema_version: SCHEMA_VERSION.to_string(),
        video_id: ctx.video_id.clone(),
        source_type: "local_mp4".to_string(),
        source_path: inputs.source_path.to_string(),
        source_hash: inputs.source_hash.to_string(),
        chunk_id: chunk.chunk_id.clone(),
        parent_segment_id: chunk.parent_segment_id.clone(),
        start_sec: chunk.start_sec,
        end_sec: chunk.end_sec,
        start_tc: format_timecode(chunk.start_sec),
        end_tc: format_timecode(chunk.end_sec),
        duration_sec: (chunk.end_sec - chunk.start_sec).max(0.0),
        content_type: ContentType::ScreenRecording,
        speaker_info: speakers_in_range(inputs.transcript, chunk.start_sec, chunk.end_sec),
        title: chunk.title.clone(),
        summary: chunk.summary.clone(),
        transcript: chunk.transcript_text.clone(),
        keywords: chunk.keywords.clone(),
        embedding_text,
        source_jump_ref: SourceJumpRef {
            ref_type: "local".to_string(),
            start_sec: chunk.start_sec,
        },
        modality_flags: ModalityFlags {
            has_speech: !chunk.transcript_text.trim().is_empty(),
            has_ocr: ocr_text.is_some(),
            has_visual: !image_refs.is_empty(),
        },
        ocr_text,
        visual_caption,
        image_refs,
        processing_meta: ProcessingMeta {
            segmentation_rationale: segmentation_rationale(inputs.semantic, chunk),
            viewing_intent: ctx.viewing_intent.clone(),
            transcript_source: Some(inputs.transcript_stage.source.clone()),
            transcript_unavailable_reason: inputs.transcript_stage.unavailable_reason.clone(),
            asr_adapter: inputs
                .transcript_stage
                .source
                .strip_prefix("asr_")
                .unwrap_or(ctx.config.asr.adapter.as_str())
                .to_string(),
            vlm_adapter: inputs.vlm_adapter.to_string(),
            generated_at: Utc::now(),
        },
        grounded_steps: steps,
    }
}

/// Frames captured during the chunk plus those its steps refer to, in time order. A step may
/// show a screen that settled shortly after the chunk, or one still visible from before.
fn chunk_frames<'a>(
    frames: &'a [FrameArtifact],
    chunk: &AnnotatedChunk,
    steps: &[GroundedStep],
    is_last: bool,
) -> Vec<&'a FrameArtifact> {
    let grounded = steps
        .iter()
        .filter_map(|step| step.image_path.as_deref())
        .collect::<HashSet<_>>();
    let own = frames_in_range(frames, chunk.start_sec, chunk.end_sec, is_last)
        .map(|frame| frame.path.as_str())
        .collect::<HashSet<_>>();
    frames
        .iter()
        .filter(|frame| own.contains(frame.path.as_str()) || grounded.contains(frame.path.as_str()))
        .collect()
}

/// Speakers heard in a range, in order of appearance.
fn speakers_in_range(transcript: &TranscriptTimeline, start_sec: f64, end_sec: f64) -> Vec<String> {
    let mut speakers: Vec<String> = Vec::new();
    for segment in transcript.slice(start_sec, end_sec).segments {
        if let Some(speaker) = segment.speaker
            && !speakers.contains(&speaker)
        {
            speakers.push(speaker);
        }
    }
    speakers
}

/// Rationale of the semantic chunk that covers most of this (possibly merged) chunk.
fn segmentation_rationale(semantic: &[SemanticChunk], chunk: &AnnotatedChunk) -> Option<String> {
    let overlap = |other: &SemanticChunk| {
        other.end_sec.min(chunk.end_sec) - other.start_sec.max(chunk.start_sec)
    };
    semantic
        .iter()
        .filter(|other| overlap(other) > 0.0)
        .max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
        .map(|other| other.rationale.clone())
}

fn build_embedding_text(
    title: &str,
    summary: &str,
    transcript: &str,
    ocr_text: Option<&str>,
    visual_caption: Option<&str>,
) -> String {
    [
        Some(title.trim()),
        Some(summary.trim()),
        Some(transcript.trim()),
        ocr_text.map(str::trim),
        visual_caption.map(str::trim),
    ]
    .into_iter()
    .flatten()
    .filter(|part| !part.is_empty())
    .collect::<Vec<_>>()
    .join("\n\n")
}

fn join_distinct<'a>(texts: impl Iterator<Item = &'a str>, separator: &str) -> Option<String> {
    let mut seen = HashSet::new();
    let parts = texts
        .map(str::trim)
        .filter(|text| !text.is_empty() && seen.insert(*text))
        .collect::<Vec<_>>();
    (!parts.is_empty()).then(|| parts.join(separator))
}

/// `HH:MM:SS.mmm`.
pub(crate) fn format_timecode(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let millis = total_ms % 1000;

    format!("{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifacts::{ChunkSteps, DiarizationStatus};
    use crate::testing::{job_context, offline_config};
    use std::path::PathBuf;
    use vidx_core::{FrameKind, FrameVisualMeta, TranscriptSegment};

    fn frame(path: &str, at_sec: f64, ocr: Option<&str>, caption: Option<&str>) -> FrameArtifact {
        FrameArtifact {
            path: path.to_string(),
            at_sec,
            kind: FrameKind::SceneChange,
            analyzed: true,
            image_hash: String::new(),
            meta: FrameVisualMeta {
                ocr_text: ocr.map(str::to_string),
                visual_caption: caption.map(str::to_string),
                sharpness_score: Some(120.0),
                ..FrameVisualMeta::default()
            },
        }
    }

    fn annotated(index: usize, start_sec: f64, end_sec: f64) -> AnnotatedChunk {
        AnnotatedChunk {
            chunk_id: format!("test_video_chunk_{index:04}"),
            parent_segment_id: "test_video_seg_0000".to_string(),
            start_sec,
            end_sec,
            transcript_text: "transcript".to_string(),
            title: "title".to_string(),
            summary: "summary".to_string(),
            keywords: vec!["keyword".to_string()],
        }
    }

    #[test]
    fn test_build_chunks_includes_visual_analysis_speakers_and_steps() {
        let ctx = job_context(
            PathBuf::from("/tmp/test.mp4"),
            PathBuf::from("/tmp/out"),
            offline_config(),
        );
        let mut segment = TranscriptSegment::new(1.0, 4.0, "transcript");
        segment.speaker = Some("speaker_1".to_string());
        let transcript = TranscriptTimeline {
            segments: vec![segment],
        };
        let transcript_stage = TranscriptStageArtifact {
            timeline: transcript.clone(),
            source: "sidecar_srt".to_string(),
            source_path: None,
            unavailable_reason: None,
            degraded: false,
            warnings: Vec::new(),
            diarization: DiarizationStatus::Applied,
            speaker_turns: Vec::new(),
        };
        let grounding = GroundStageArtifact {
            frames: vec![
                frame(
                    "frame0.jpg",
                    5.0,
                    Some("Save Project"),
                    Some("Settings dialog"),
                ),
                frame("frame1.jpg", 12.0, None, None),
                frame("frame2.jpg", 31.0, Some("Next page"), None),
            ],
            chunks: vec![ChunkSteps {
                chunk_id: "test_video_chunk_0000".to_string(),
                steps: vec![GroundedStep {
                    image_path: Some("frame2.jpg".to_string()),
                    ..GroundedStep::default()
                }],
            }],
        };
        let semantic = vec![SemanticChunk {
            start_sec: 0.0,
            end_sec: 30.0,
            transcript_text: String::new(),
            rationale: "heuristic: silence".to_string(),
        }];

        let chunks = build_chunks(
            &ctx,
            &ChunkInputs {
                source_path: "/tmp/test.mp4",
                source_hash: "sha256:src",
                annotated: &[annotated(0, 0.0, 30.0), annotated(1, 30.0, 31.0)],
                semantic: &semantic,
                grounding: &grounding,
                transcript_stage: &transcript_stage,
                transcript: &transcript,
                vlm_adapter: "none",
            },
        );

        assert_eq!(chunks.len(), 2);
        let first = &chunks[0];
        assert_eq!(first.schema_version, SCHEMA_VERSION);
        assert_eq!(
            first
                .image_refs
                .iter()
                .map(|image| image.path.as_str())
                .collect::<Vec<_>>(),
            vec!["frame0.jpg", "frame1.jpg", "frame2.jpg"],
            "a grounded frame past the chunk end is referenced too"
        );
        assert_eq!(first.image_refs[0].meta.sharpness_score, Some(120.0));
        assert_eq!(first.processing_meta.vlm_adapter, "none");
        assert_eq!(first.ocr_text.as_deref(), Some("Save Project\nNext page"));
        assert_eq!(first.visual_caption.as_deref(), Some("Settings dialog"));
        assert!(first.modality_flags.has_ocr && first.modality_flags.has_visual);
        assert!(first.embedding_text.contains("Save Project"));
        assert!(first.embedding_text.contains("Settings dialog"));
        assert_eq!(first.speaker_info, vec!["speaker_1"]);
        assert_eq!(first.grounded_steps.len(), 1);
        assert_eq!(first.processing_meta.viewing_intent, None);
        assert_eq!(
            first.processing_meta.segmentation_rationale.as_deref(),
            Some("heuristic: silence")
        );
        assert_eq!(
            first.processing_meta.transcript_source.as_deref(),
            Some("sidecar_srt")
        );
        assert_eq!(chunks[1].image_refs.len(), 1, "the last chunk owns its end");
        assert!(chunks[1].speaker_info.is_empty());
    }

    #[test]
    fn test_finalize_chunks_clips_to_range_and_links_parents() {
        let chunk = |start_sec: f64, end_sec: f64| NormalizedChunk {
            chunk_id: String::new(),
            parent_segment_id: String::new(),
            start_sec,
            end_sec,
            transcript_text: String::new(),
        };
        let coarse = |index: usize, start_sec: f64, end_sec: f64| CoarseSegment {
            index,
            start_sec,
            end_sec,
            transcript_text: String::new(),
        };
        let chunks = finalize_chunks(
            vec![chunk(0.0, 30.0), chunk(30.0, 60.0), chunk(60.0, 95.0)],
            &[coarse(0, 0.0, 60.0), coarse(1, 60.0, 95.0)],
            &TranscriptTimeline {
                segments: vec![TranscriptSegment::new(40.0, 50.0, "speech")],
            },
            ProcessingRange {
                start_sec: 35.0,
                end_sec: 90.0,
            },
            "v",
        );
        assert_eq!(chunks.len(), 2);
        assert_eq!((chunks[0].start_sec, chunks[1].end_sec), (35.0, 90.0));
        assert_eq!(chunks[0].chunk_id, "v_chunk_0000");
        assert_eq!(chunks[0].transcript_text, "speech");
        assert_eq!(chunks[1].parent_segment_id, "v_seg_0001");
    }

    #[test]
    fn test_build_embedding_text_skips_empty_parts() {
        let text = build_embedding_text("title", "", "body", None, None);
        assert_eq!(text, "title\n\nbody");
    }

    #[test]
    fn test_format_timecode() {
        assert_eq!(format_timecode(3661.5), "01:01:01.500");
    }
}
