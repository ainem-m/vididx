//! `report.md`: one document that tells an agent (or human) what was found and how far to
//! trust it.

use vidx_core::{Chunk, FrameKind, TranscriptTimeline};
use vidx_output::{render_step, speaker_badge};

use crate::artifacts::{
    DiarizationStatus, FrameArtifact, FrameStageArtifact, ProcessingRange, TranscriptStageArtifact,
};
use crate::assemble::format_timecode;
use crate::cache::{ASR, FRAMES, STAGES};
use crate::stage::JobContext;
use crate::transcript::DIARIZATION_WARNING;

/// Everything the report mentions.
pub(crate) struct ReportInputs<'a> {
    pub duration_sec: f64,
    pub range: ProcessingRange,
    pub frame_stage: &'a FrameStageArtifact,
    /// Frames with all metadata gathered since selection.
    pub frames: &'a [FrameArtifact],
    pub transcript_stage: &'a TranscriptStageArtifact,
    /// Transcript of the focus range.
    pub transcript: &'a TranscriptTimeline,
    pub chunks: &'a [Chunk],
    pub segmentation_engine: &'a str,
    pub annotation_engine: &'a str,
    pub caption_adapter: &'a str,
    /// Degradations of OCR, captioning, segmentation and annotation.
    pub warnings: &'a [String],
    /// Stages the manifest lists as finished on a fallback.
    pub degraded_stages: &'a [String],
}

impl ReportInputs<'_> {
    /// Stages whose result is not what the primary path would have given, in order.
    ///
    /// The artifacts are consulted too, because manifests of earlier versions do not mark
    /// stages that are only partly degraded (OCR, speaker labels).
    fn all_degraded_stages(&self) -> Vec<&'static str> {
        let frames = self.frame_stage;
        let transcript = self.transcript_stage;
        STAGES
            .iter()
            .enumerate()
            .filter(|(index, name)| {
                self.degraded_stages.iter().any(|stage| stage == *name)
                    || (*index == FRAMES && (frames.selection.fallback || frames.ocr_degraded()))
                    || (*index == ASR
                        && (transcript.degraded
                            || transcript.diarization == DiarizationStatus::Failed))
            })
            .map(|(_, name)| *name)
            .collect()
    }
}

/// Render the report.
pub(crate) fn render_report(ctx: &JobContext, inputs: &ReportInputs<'_>) -> String {
    let mut lines = vec![format!("# vidx report: {}", ctx.video_id), String::new()];
    push_summary(&mut lines, ctx, inputs);
    push_grounded_steps(&mut lines, inputs.chunks);
    push_frames(&mut lines, inputs.frames);
    push_transcript(&mut lines, inputs.transcript);
    push_chunks(&mut lines, inputs.chunks);
    lines.push(String::new());
    lines.join("\n")
}

fn push_summary(lines: &mut Vec<String>, ctx: &JobContext, inputs: &ReportInputs<'_>) {
    let ReportInputs {
        frame_stage,
        transcript_stage,
        range,
        ..
    } = inputs;
    let selection = &frame_stage.selection;
    let degraded_stages = inputs.all_degraded_stages();
    let steps = inputs
        .chunks
        .iter()
        .flat_map(|chunk| &chunk.grounded_steps)
        .collect::<Vec<_>>();
    let with_frame = steps
        .iter()
        .filter(|step| step.image_path.is_some())
        .count();

    lines.extend([
        format!("- Source: `{}`", ctx.source_path.display()),
        format!("- Duration: {}", format_timecode(inputs.duration_sec)),
        format!(
            "- Focus range: {} -> {} ({:.1}s)",
            format_timecode(range.start_sec),
            format_timecode(range.end_sec),
            range.duration_sec()
        ),
        format!("- Detail: {}", selection.detail),
        format!("- Engine: {}", selection.engine),
        format!(
            "- Frames: {} selected from {} candidates ({} deduped, {} capped)",
            selection.selected_count,
            selection.candidate_count,
            selection.deduped_count,
            selection.capped_count
        ),
        format!(
            "- Cue frames: {} pinned, {} dropped (outside the range or after the last frame)",
            selection.pinned_count, selection.dropped_cue_count
        ),
        format!(
            "- Processing path: {}",
            if degraded_stages.is_empty() {
                "primary"
            } else {
                "degraded"
            }
        ),
        format!(
            "- Transcript segments: {}",
            inputs.transcript.segments.len()
        ),
        format!("- Transcript source: {}", transcript_stage.source),
        format!("- Chunks: {}", inputs.chunks.len()),
        format!(
            "- Grounded steps: {with_frame} of {} have a screenshot",
            steps.len()
        ),
        format!("- Segmentation: {}", inputs.segmentation_engine),
        format!("- Annotation: {}", inputs.annotation_engine),
        format!("- Captions: {}", inputs.caption_adapter),
        "- Image paths are relative to the directory of this file".to_string(),
    ]);

    if !degraded_stages.is_empty() {
        lines.push(format!("- Degraded stages: {}", degraded_stages.join(", ")));
    }
    if let Some(path) = transcript_stage.source_path.as_deref() {
        lines.push(format!("- Transcript source path: `{path}`"));
    }
    if let Some(reason) = transcript_stage.unavailable_reason.as_deref() {
        lines.push(format!("- Transcript unavailable reason: {reason}"));
    }
    lines.push(format!(
        "- Transcript path: {}",
        if transcript_stage.degraded {
            "degraded"
        } else {
            "primary"
        }
    ));
    // On the primary path the remaining warnings only say which subtitle sources were absent.
    lines.extend(
        transcript_stage
            .warnings
            .iter()
            .filter(|warning| transcript_stage.degraded || warning.starts_with(DIARIZATION_WARNING))
            .map(|warning| format!("- Transcript warning: {warning}")),
    );

    let mut speakers: Vec<&str> = Vec::new();
    for speaker in inputs.chunks.iter().flat_map(|chunk| &chunk.speaker_info) {
        if !speakers.contains(&speaker.as_str()) {
            speakers.push(speaker);
        }
    }
    lines.push(format!(
        "- Speakers: {}",
        match transcript_stage.diarization {
            DiarizationStatus::Off => "not labelled".to_string(),
            DiarizationStatus::Failed => "not labelled (diarization failed)".to_string(),
            DiarizationStatus::Applied | DiarizationStatus::FromTranscript => speakers
                .iter()
                .map(|name| speaker_badge(name))
                .collect::<Vec<_>>()
                .join(" "),
        }
    ));

    if let Some(intent) = ctx
        .viewing_intent
        .as_deref()
        .filter(|intent| !intent.trim().is_empty())
    {
        lines.push(format!("- Viewing intent: {}", intent.trim()));
    }
    lines.extend(
        selection
            .warning
            .iter()
            .chain(inputs.warnings)
            .map(|warning| format!("- Warning: {warning}")),
    );
}

fn push_grounded_steps(lines: &mut Vec<String>, chunks: &[Chunk]) {
    lines.extend([String::new(), "## Steps".to_string(), String::new()]);
    if chunks.iter().all(|chunk| chunk.grounded_steps.is_empty()) {
        lines.push("_No speech to ground._".to_string());
        return;
    }
    for chunk in chunks
        .iter()
        .filter(|chunk| !chunk.grounded_steps.is_empty())
    {
        lines.push(format!("### {}: {}", chunk.chunk_id, chunk.title));
        lines.push(String::new());
        lines.extend(chunk.grounded_steps.iter().map(render_step));
    }
}

fn push_frames(lines: &mut Vec<String>, frames: &[FrameArtifact]) {
    lines.extend([String::new(), "## Frames".to_string(), String::new()]);
    if frames.is_empty() {
        lines.push("_No frames selected._".to_string());
    }
    for frame in frames {
        let mut details = vec![
            format!("t={}", format_timecode(frame.at_sec)),
            format!("reason={}", kind_label(&frame.kind)),
        ];
        if let Some(change) = frame.meta.change_score {
            details.push(format!("change={change:.1}"));
        }
        if let Some(sharpness) = frame.meta.sharpness_score {
            details.push(format!("sharpness={sharpness:.0}"));
        }
        if let Some(delay) = frame.meta.settle_delay_ms {
            details.push(format!("settled_after={delay}ms"));
        }
        if let Some(score) = frame.meta.grounding_score {
            details.push(format!("match={score:.2}"));
        }
        lines.push(format!("- `{}` ({})", frame.path, details.join(", ")));
    }
}

fn push_transcript(lines: &mut Vec<String>, transcript: &TranscriptTimeline) {
    lines.extend([String::new(), "## Transcript".to_string(), String::new()]);
    if transcript.segments.is_empty() {
        lines.push("_No transcript segments available._".to_string());
    }
    for segment in &transcript.segments {
        let speaker = segment
            .speaker
            .as_deref()
            .map(|name| format!("{} ", speaker_badge(name)))
            .unwrap_or_default();
        lines.push(format!(
            "- [{} -> {}] {speaker}{}",
            format_timecode(segment.start_sec),
            format_timecode(segment.end_sec),
            segment.text
        ));
    }
}

fn push_chunks(lines: &mut Vec<String>, chunks: &[Chunk]) {
    lines.extend([String::new(), "## Chunks".to_string(), String::new()]);
    if chunks.is_empty() {
        lines.push("_No chunks generated._".to_string());
    }
    for chunk in chunks {
        lines.push(format!(
            "- {} ({} -> {}): {}",
            chunk.chunk_id,
            format_timecode(chunk.start_sec),
            format_timecode(chunk.end_sec),
            chunk.title
        ));
    }
}

fn kind_label(kind: &FrameKind) -> &'static str {
    match kind {
        FrameKind::Periodic => "periodic",
        FrameKind::SceneChange => "scene-change",
        FrameKind::FirstFrame => "first-frame",
        FrameKind::Keyframe => "keyframe",
        FrameKind::Uniform => "uniform",
        FrameKind::TimestampCue => "timestamp-cue",
        FrameKind::SettledUiChange => "settled-ui-change",
        FrameKind::PreTransition => "pre-transition",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifacts::FrameSelectionReport;
    use crate::testing::{job_context, offline_config};
    use std::path::PathBuf;
    use vidx_core::{FrameDetail, FrameVisualMeta, GroundedStep, TranscriptSegment};

    fn frame_stage() -> FrameStageArtifact {
        FrameStageArtifact {
            frames: Vec::new(),
            selection: selection(),
            transitions: Vec::new(),
            ocr_error: None,
            ocr: None,
        }
    }

    fn selection() -> FrameSelectionReport {
        FrameSelectionReport {
            detail: FrameDetail::Efficient,
            engine: "keyframe".to_string(),
            focus_start_sec: 10.0,
            focus_end_sec: 40.0,
            pinned_count: 1,
            dropped_cue_count: 0,
            candidate_count: 5,
            selected_count: 2,
            deduped_count: 2,
            capped_count: 1,
            max_frames: Some(2),
            dedup_method: "luma_delta_or_dhash".to_string(),
            fallback: true,
            warning: Some("settle-frame scan failed".to_string()),
        }
    }

    fn frame(path: &str, at_sec: f64, kind: FrameKind) -> FrameArtifact {
        FrameArtifact {
            path: path.to_string(),
            at_sec,
            kind,
            analyzed: false,
            image_hash: String::new(),
            meta: FrameVisualMeta {
                change_score: Some(33.3),
                ..FrameVisualMeta::default()
            },
        }
    }

    fn chunk() -> Chunk {
        serde_json::from_value(serde_json::json!({
            "video_id": "test_video", "source_type": "local_mp4", "source_path": "/v.mp4",
            "source_hash": "sha256:x", "chunk_id": "test_video_chunk_0000",
            "parent_segment_id": "test_video_seg_0000", "start_sec": 10.0, "end_sec": 40.0,
            "start_tc": "a", "end_tc": "b", "duration_sec": 30.0, "content_type": "unknown",
            "speaker_info": ["speaker_0"], "title": "Settings flow", "summary": "s",
            "transcript": "open settings", "ocr_text": null, "visual_caption": null,
            "keywords": [], "embedding_text": "e", "image_refs": [],
            "source_jump_ref": {"type": "local", "start_sec": 10.0},
            "modality_flags": {"has_speech": true, "has_ocr": false, "has_visual": false},
            "processing_meta": {"segmentation_rationale": null, "asr_adapter": "a",
                "vlm_adapter": "b", "generated_at": "2026-01-01T00:00:00Z"}
        }))
        .unwrap()
    }

    fn transcript_stage(diarization: DiarizationStatus) -> TranscriptStageArtifact {
        TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "sidecar_srt".to_string(),
            source_path: Some("/tmp/test.srt".to_string()),
            unavailable_reason: None,
            degraded: false,
            warnings: Vec::new(),
            diarization,
            speaker_turns: Vec::new(),
        }
    }

    fn inputs<'a>(
        frame_stage: &'a FrameStageArtifact,
        transcript_stage: &'a TranscriptStageArtifact,
        transcript: &'a TranscriptTimeline,
    ) -> ReportInputs<'a> {
        ReportInputs {
            duration_sec: 60.0,
            range: ProcessingRange {
                start_sec: 10.0,
                end_sec: 40.0,
            },
            frame_stage,
            frames: &[],
            transcript_stage,
            transcript,
            chunks: &[],
            segmentation_engine: "heuristic",
            annotation_engine: "heuristic",
            caption_adapter: "none",
            warnings: &[],
            degraded_stages: &[],
        }
    }

    fn context() -> JobContext {
        job_context(
            PathBuf::from("/tmp/test.mp4"),
            PathBuf::from("/tmp/out"),
            offline_config(),
        )
    }

    #[test]
    fn test_render_report_includes_agent_readable_context() {
        let mut ctx = context();
        ctx.viewing_intent = Some("find the UI break".to_string());
        let frame_stage = frame_stage();
        let stage = transcript_stage(DiarizationStatus::Applied);
        let mut segment = TranscriptSegment::new(10.0, 20.0, "open settings");
        segment.speaker = Some("speaker_0".to_string());
        let transcript = TranscriptTimeline {
            segments: vec![segment],
        };
        let mut chunk = chunk();
        chunk.grounded_steps = vec![GroundedStep {
            start_sec: 10.0,
            end_sec: 20.0,
            transcript: "open settings".to_string(),
            image_path: Some("images/test_video/frame_001.jpg".to_string()),
            frame_at_sec: Some(21.0),
            grounding_score: 0.9,
            speaker: Some("speaker_0".to_string()),
            ..GroundedStep::default()
        }];
        let warnings = ["annotation used offline heuristics: no LLM".to_string()];

        let report = render_report(
            &ctx,
            &ReportInputs {
                frames: &[
                    frame(
                        "images/test_video/frame_000.jpg",
                        12.0,
                        FrameKind::TimestampCue,
                    ),
                    frame(
                        "images/test_video/frame_001.jpg",
                        21.0,
                        FrameKind::SettledUiChange,
                    ),
                ],
                chunks: &[chunk],
                warnings: &warnings,
                ..inputs(&frame_stage, &stage, &transcript)
            },
        );

        for expected in [
            "# vidx report: test_video",
            "- Viewing intent: find the UI break",
            "- Frames: 2 selected from 5 candidates (2 deduped, 1 capped)",
            "- Cue frames: 1 pinned, 0 dropped (outside the range or after the last frame)",
            "- Processing path: degraded",
            "- Transcript source: sidecar_srt",
            "- Transcript source path: `/tmp/test.srt`",
            "- Transcript path: primary",
            "- Speakers: `speaker_0`",
            "- Grounded steps: 1 of 1 have a screenshot",
            "- Warning: settle-frame scan failed",
            "- Warning: annotation used offline heuristics: no LLM",
            "- `images/test_video/frame_000.jpg` (t=00:00:12.000, reason=timestamp-cue",
            "change=33.3",
            "![Step 1 at 0:21](images/test_video/frame_001.jpg)",
            "[00:00:10.000 -> 00:00:20.000] `speaker_0` open settings",
            "test_video_chunk_0000 (00:00:10.000 -> 00:00:40.000): Settings flow",
        ] {
            assert!(report.contains(expected), "missing {expected}\n{report}");
        }
    }

    #[test]
    fn test_render_report_includes_transcript_unavailable_reason() {
        let frame_stage = frame_stage();
        let stage = TranscriptStageArtifact {
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some("asr_tool_missing: whisper-cli not found".to_string()),
            degraded: true,
            warnings: vec!["embedded subtitle unavailable".to_string()],
            ..transcript_stage(DiarizationStatus::Off)
        };
        let transcript = TranscriptTimeline { segments: vec![] };

        let report = render_report(&context(), &inputs(&frame_stage, &stage, &transcript));

        assert!(report.contains("- Transcript source: none"));
        assert!(
            report.contains(
                "- Transcript unavailable reason: asr_tool_missing: whisper-cli not found"
            )
        );
        assert!(report.contains("- Transcript path: degraded"));
        assert!(report.contains("- Transcript warning: embedded subtitle unavailable"));
        assert!(report.contains("- Speakers: not labelled"));
    }

    #[test]
    fn test_render_report_shows_diarization_failure_on_primary_path() {
        let frame_stage = frame_stage();
        let stage = TranscriptStageArtifact {
            warnings: vec![
                "embedded subtitle unavailable".to_string(),
                format!("{DIARIZATION_WARNING}: model missing"),
            ],
            ..transcript_stage(DiarizationStatus::Failed)
        };
        let transcript = TranscriptTimeline { segments: vec![] };
        let report = render_report(&context(), &inputs(&frame_stage, &stage, &transcript));
        assert!(report.contains("model missing"));
        assert!(!report.contains("embedded subtitle unavailable"));
    }

    #[test]
    fn test_processing_path_covers_every_stage() {
        let mut healthy = frame_stage();
        healthy.selection.fallback = false;
        let good = transcript_stage(DiarizationStatus::Applied);
        let transcript = TranscriptTimeline { segments: vec![] };
        let render = |frames: &FrameStageArtifact,
                      stage: &TranscriptStageArtifact,
                      degraded_stages: &[String]| {
            render_report(
                &context(),
                &ReportInputs {
                    degraded_stages,
                    ..inputs(frames, stage, &transcript)
                },
            )
        };

        let report = render(&healthy, &good, &[]);
        assert!(report.contains("- Processing path: primary"));
        assert!(!report.contains("Degraded stages"));

        let no_ocr = FrameStageArtifact {
            ocr_error: Some("no backend".to_string()),
            ..healthy.clone()
        };
        let other_ocr = FrameStageArtifact {
            ocr: Some(vidx_vision::OcrOutcome {
                backend_used: "tesseract".to_string(),
                fallback_warnings: vec!["apple_vision: no swiftc".to_string()],
                failed_images: 0,
            }),
            ..healthy.clone()
        };
        let slow_asr = TranscriptStageArtifact {
            degraded: true,
            ..good.clone()
        };
        let unlabelled = transcript_stage(DiarizationStatus::Failed);
        let annotate = ["stage9_annotate".to_string()];
        for (report, stages) in [
            (render(&frame_stage(), &good, &[]), "stage5_frames"),
            (render(&no_ocr, &good, &[]), "stage5_frames"),
            (render(&other_ocr, &good, &[]), "stage5_frames"),
            (render(&healthy, &slow_asr, &[]), "stage2_asr"),
            (render(&healthy, &unlabelled, &[]), "stage2_asr"),
            (render(&healthy, &good, &annotate), "stage9_annotate"),
            (
                render(&no_ocr, &slow_asr, &annotate),
                "stage2_asr, stage5_frames, stage9_annotate",
            ),
        ] {
            assert!(report.contains("- Processing path: degraded"), "{stages}");
            assert!(
                report.contains(&format!("- Degraded stages: {stages}\n")),
                "{report}"
            );
        }
    }
}
