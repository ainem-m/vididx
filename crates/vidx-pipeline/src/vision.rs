//! OCR, VLM captions, and grounding of speech to the selected frames.

use std::collections::HashMap;
use std::path::PathBuf;
use vidx_core::{NormalizedChunk, TranscriptTimeline, VlmAdapterKind};
use vidx_segment::{CandidateFrame, ground_utterances, split_utterances};
use vidx_vision::{build_ocr_adapter, resolve_vlm_adapter};

use crate::artifacts::{
    CaptionStageArtifact, ChunkSteps, FrameArtifact, FrameCaption, FrameStageArtifact,
    GroundStageArtifact, relative_message,
};
use crate::cache::StageOutput;
use crate::frames::select_caption_frames;
use crate::stage::JobContext;

/// Shortest step; words of zero length do occur in ASR output.
const MIN_STEP_SEC: f64 = 0.01;

/// Fill `ocr_text` of every frame and record how that went.
///
/// When repeated because of an earlier problem, texts are only replaced by a run that works.
pub(crate) async fn run_ocr(ctx: &JobContext, stage: &mut FrameStageArtifact) {
    let vision = &ctx.config.vision;
    if stage.frames.is_empty() {
        return;
    }
    let Some(adapter) = build_ocr_adapter(vision.ocr_adapter, &vision.tesseract_path) else {
        return;
    };
    let languages = vision
        .ocr_languages
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let paths = stage
        .frames
        .iter()
        .map(|frame| ctx.out_dir.join(&frame.path))
        .collect::<Vec<PathBuf>>();
    match adapter.extract_batch(&paths, &languages).await {
        Ok(batch) => {
            for (frame, text) in stage.frames.iter_mut().zip(batch.texts) {
                frame.meta.ocr_text = non_empty(&text);
            }
            let mut outcome = batch.outcome;
            outcome.fallback_warnings = ctx.storable(outcome.fallback_warnings);
            for warning in &outcome.fallback_warnings {
                eprintln!("warning: OCR used {}: {warning}", outcome.backend_used);
            }
            stage.ocr = Some(outcome);
            stage.ocr_error = None;
        }
        Err(err) => {
            eprintln!("warning: OCR unavailable: {err}");
            if stage.ocr.is_none() {
                stage.ocr_error = Some(relative_message(&ctx.out_dir, &err.to_string()));
            }
        }
    }
}

/// Caption the most telling frames of each chunk, one at a time.
///
/// Runs after speech models are gone; a local VLM needs the GPU memory they used.
pub(crate) async fn caption_frames(
    ctx: &JobContext,
    frames: &[FrameArtifact],
    chunks: &[NormalizedChunk],
) -> StageOutput<CaptionStageArtifact> {
    let none = |degraded: bool, warnings: Vec<String>| StageOutput {
        value: CaptionStageArtifact {
            adapter: "none".to_string(),
            captions: Vec::new(),
            warnings,
        },
        degraded,
    };
    if frames.is_empty() {
        return none(false, Vec::new());
    }
    let adapter = match resolve_vlm_adapter(&ctx.config.vision, &ctx.config.secrets).await {
        Ok(Some(adapter)) => adapter,
        // `auto` without a server serving the model: check again next time.
        Ok(None) => {
            return none(
                ctx.config.vision.vlm_adapter != VlmAdapterKind::None,
                Vec::new(),
            );
        }
        Err(err) => {
            let warning = format!("VLM captioning unavailable: {err}");
            eprintln!("warning: {warning}");
            return none(true, ctx.storable(vec![warning]));
        }
    };

    let ranges = chunks
        .iter()
        .map(|chunk| (chunk.start_sec, chunk.end_sec))
        .collect::<Vec<_>>();
    let mut captions = Vec::new();
    let mut warnings = Vec::new();
    for index in select_caption_frames(frames, &ranges, ctx.config.vision.vlm_max_per_chunk) {
        let path = &frames[index].path;
        match adapter.caption(&ctx.out_dir.join(path)).await {
            Ok(text) => captions.extend(non_empty(&text).map(|caption| FrameCaption {
                path: path.clone(),
                caption,
            })),
            Err(err) => {
                let warning = format!("caption failed for {path}: {err}");
                eprintln!("warning: {warning}");
                warnings.push(warning);
            }
        }
    }
    StageOutput {
        degraded: !warnings.is_empty(),
        value: CaptionStageArtifact {
            adapter: adapter.name().to_string(),
            captions,
            warnings: ctx.storable(warnings),
        },
    }
}

/// Ground the speech of all chunks in one pass, so that frames advance monotonically across
/// chunk boundaries too, and hand every chunk its own steps.
pub(crate) fn ground_chunks(
    chunks: &[NormalizedChunk],
    transcript: &TranscriptTimeline,
    frames: Vec<FrameArtifact>,
    captions: &[FrameCaption],
) -> GroundStageArtifact {
    let captions = captions
        .iter()
        .map(|caption| (caption.path.as_str(), caption.caption.as_str()))
        .collect::<HashMap<_, _>>();
    let candidates = frames
        .iter()
        .map(|frame| {
            let mut meta = frame.meta.clone();
            meta.visual_caption = captions.get(frame.path.as_str()).map(|c| c.to_string());
            CandidateFrame {
                path: frame.path.clone(),
                at_sec: frame.at_sec,
                kind: frame.kind.clone(),
                meta,
            }
        })
        .collect::<Vec<_>>();

    // Utterances are cut per chunk so that no step belongs to two chunks.
    let mut utterances = Vec::new();
    let counts = chunks
        .iter()
        .map(|chunk| {
            let spans = split_utterances(&transcript.slice(chunk.start_sec, chunk.end_sec));
            let count = spans.len();
            utterances.extend(spans);
            count
        })
        .collect::<Vec<_>>();

    let grounded = ground_utterances(&utterances, &candidates);
    let mut steps = grounded.steps.into_iter();
    let chunks = chunks
        .iter()
        .zip(counts)
        .map(|(chunk, count)| ChunkSteps {
            chunk_id: chunk.chunk_id.clone(),
            steps: steps
                .by_ref()
                .take(count)
                .enumerate()
                .map(|(step_index, mut step)| {
                    // A word is owned by its midpoint and may stick out of the chunk.
                    step.step_index = step_index;
                    step.end_sec = step
                        .end_sec
                        .max(step.start_sec + MIN_STEP_SEC)
                        .clamp(chunk.start_sec, chunk.end_sec);
                    step.start_sec = step
                        .start_sec
                        .max(chunk.start_sec)
                        .min(step.end_sec - MIN_STEP_SEC);
                    step
                })
                .collect(),
        })
        .collect();
    GroundStageArtifact {
        frames: frames
            .into_iter()
            .zip(grounded.frame_meta)
            .map(|(frame, meta)| FrameArtifact { meta, ..frame })
            .collect(),
        chunks,
    }
}

fn non_empty(text: &str) -> Option<String> {
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{job_context, offline_config};
    use vidx_core::{FrameDetail, FrameKind, FrameVisualMeta, OcrAdapterKind, TranscriptSegment};
    use vidx_vision::OcrOutcome;

    use crate::artifacts::FrameSelectionReport;

    fn frame(path: &str, at_sec: f64) -> FrameArtifact {
        FrameArtifact {
            path: path.to_string(),
            at_sec,
            kind: FrameKind::SettledUiChange,
            analyzed: true,
            image_hash: String::new(),
            meta: FrameVisualMeta::default(),
        }
    }

    fn stage(frames: Vec<FrameArtifact>) -> FrameStageArtifact {
        FrameStageArtifact {
            selection: FrameSelectionReport {
                detail: FrameDetail::Balanced,
                engine: "settle_scan".to_string(),
                focus_start_sec: 0.0,
                focus_end_sec: 10.0,
                pinned_count: 0,
                dropped_cue_count: 0,
                candidate_count: frames.len(),
                selected_count: frames.len(),
                deduped_count: 0,
                capped_count: 0,
                max_frames: None,
                dedup_method: "none".to_string(),
                fallback: false,
                warning: None,
            },
            frames,
            transitions: Vec::new(),
            ocr_error: None,
            ocr: None,
        }
    }

    fn chunk(index: usize, start_sec: f64, end_sec: f64) -> NormalizedChunk {
        NormalizedChunk {
            chunk_id: format!("v_chunk_{index:04}"),
            parent_segment_id: String::new(),
            start_sec,
            end_sec,
            transcript_text: String::new(),
        }
    }

    #[tokio::test]
    async fn test_disabled_ocr_and_vlm_leave_frames_untouched() {
        let ctx = job_context(
            PathBuf::from("/tmp/test.mp4"),
            PathBuf::from("/tmp/out"),
            offline_config(),
        );
        let mut stage = stage(vec![frame("nonexistent.jpg", 1.0)]);

        run_ocr(&ctx, &mut stage).await;
        let captions = caption_frames(&ctx, &stage.frames, &[chunk(0, 0.0, 10.0)]).await;

        assert!(!stage.ocr_degraded());
        assert!(stage.frames[0].meta.ocr_text.is_none());
        assert_eq!(captions.value.adapter, "none");
        assert!(!captions.degraded);
    }

    #[tokio::test]
    async fn test_missing_ocr_backend_is_reported() {
        let mut config = offline_config();
        config.vision.ocr_adapter = OcrAdapterKind::Tesseract;
        config.vision.tesseract_path = "nonexistent_tesseract".to_string();
        let ctx = job_context(PathBuf::from("a.mp4"), PathBuf::from("/tmp/out"), config);
        let mut stage = stage(vec![frame("a.jpg", 1.0)]);
        run_ocr(&ctx, &mut stage).await;
        assert!(stage.ocr_degraded());
        assert!(stage.ocr_warnings()[0].contains("nonexistent_tesseract"));

        // A retry that fails outright does not cost the texts of an earlier fallback.
        stage.ocr_error = None;
        stage.ocr = Some(OcrOutcome {
            backend_used: "tesseract".to_string(),
            fallback_warnings: vec!["apple_vision: hangs".to_string()],
            failed_images: 0,
        });
        stage.frames[0].meta.ocr_text = Some("Save".to_string());
        run_ocr(&ctx, &mut stage).await;
        assert_eq!(stage.frames[0].meta.ocr_text.as_deref(), Some("Save"));
        assert_eq!(
            stage.ocr_warnings(),
            ["OCR used tesseract: apple_vision: hangs"]
        );
    }

    #[test]
    fn test_ground_chunks_numbers_and_clamps_steps_per_chunk() {
        let transcript = TranscriptTimeline {
            segments: vec![
                TranscriptSegment::new(1.0, 5.0, "Click settings."),
                TranscriptSegment::new(8.0, 11.0, "Now it opens."),
                TranscriptSegment::new(12.0, 16.0, "Press save."),
            ],
        };
        let artifact = ground_chunks(
            &[chunk(0, 0.0, 10.0), chunk(1, 10.0, 20.0)],
            &transcript,
            vec![frame("a.jpg", 2.5), frame("b.jpg", 13.5)],
            &[FrameCaption {
                path: "b.jpg".to_string(),
                caption: "Save dialog".to_string(),
            }],
        );

        assert_eq!(artifact.chunks[0].steps.len(), 2);
        assert_eq!(artifact.chunks[0].steps[1].end_sec, 10.0);
        let last = &artifact.chunks[1].steps[0];
        assert_eq!(last.step_index, 0);
        assert_eq!(last.image_path.as_deref(), Some("b.jpg"));
        assert_eq!(last.visual_caption.as_deref(), Some("Save dialog"));
        assert_eq!(
            artifact.frames[1].meta.visual_caption.as_deref(),
            Some("Save dialog")
        );
        assert!(artifact.frames[1].meta.grounding_score.is_some());
    }
}
