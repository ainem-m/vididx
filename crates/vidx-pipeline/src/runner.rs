use chrono::Utc;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::stage::JobContext;
use vidx_asr::{AsrAdapter, WhisperCppAdapter};
use vidx_core::{
    AnnotatedChunk, Chunk, ContentType, FrameDetail, FrameKind, ImageRef, ModalityFlags,
    NormalizedChunk, ProcessingMeta, SceneChange, SemanticChunk, SourceJumpRef, TranscriptTimeline,
    VidxError,
};
use vidx_llm::AnthropicClient;
use vidx_media::{detect_scene_changes, detect_silence, extract_audio, extract_frames, probe};
use vidx_output::{OutputIndex, write_index, write_markdown};
use vidx_segment::{annotate_chunk, coarse_segment, normalize};
use vidx_vision::{
    ClaudeVlmAdapter, OcrAdapter, TesseractAdapter, VlmCaptionAdapter, dhash_from_path,
    hamming_distance, luma_thumb_from_path, mean_abs_delta,
};

const FRAME_DELTA_DEDUP_THRESHOLD: f64 = 2.0;

const STAGES: &[&str] = &[
    "stage0_probe",
    "stage1_audio",
    "stage2_asr",
    "stage3_silence",
    "stage4_scene",
    "stage5_frames",
    "stage6_coarse",
    "stage7_semantic",
    "stage8_normalize",
    "stage9_annotate",
];

#[derive(Debug, Serialize)]
struct FrameArtifact {
    path: String,
    at_sec: f64,
    kind: FrameKind,
    analyzed: bool,
    ocr_text: Option<String>,
    visual_caption: Option<String>,
}

#[derive(Debug, Serialize)]
struct FrameStageArtifact {
    frames: Vec<FrameArtifact>,
    selection: FrameSelectionReport,
}

#[derive(Debug, Serialize)]
struct FrameSelectionReport {
    detail: FrameDetail,
    engine: String,
    candidate_count: usize,
    selected_count: usize,
    deduped_count: usize,
    capped_count: usize,
    max_frames: Option<usize>,
    dedup_method: String,
    fallback: bool,
    warning: Option<String>,
}

#[derive(Debug, Clone)]
struct FrameRequest {
    at_sec: f64,
    kind: FrameKind,
}

#[derive(Debug)]
struct FrameCandidate {
    path: String,
    at_sec: f64,
    kind: FrameKind,
    dhash: Option<u64>,
    luma_thumb: Option<Vec<u8>>,
}

/// Run a pipeline for processing a video.
pub async fn run_pipeline(ctx: JobContext) -> Result<(), VidxError> {
    std::fs::create_dir_all(&ctx.out_dir)?;

    let input_hash = {
        let manifest = ctx.manifest.lock().await;
        format!("{}:{}", manifest.source_hash, manifest.config_hash)
    };

    let media_probe = run_stage(&ctx, STAGES[0], &input_hash, async {
        let result = probe(&ctx.config.media.ffprobe_path, &ctx.source_path).await?;
        Ok((ctx.out_dir.join("stage0_probe.json"), result))
    })
    .await?;

    let audio_path = ctx.out_dir.join("audio").join("audio.wav");
    let stage1_payload = run_stage(&ctx, STAGES[1], &input_hash, async {
        if media_probe.has_audio {
            extract_audio(&ctx.config.media.ffmpeg_path, &ctx.source_path, &audio_path).await?;
        }

        #[derive(Serialize)]
        struct AudioStage {
            extracted: bool,
            wav_path: String,
        }

        Ok((
            ctx.out_dir.join("stage1_audio.json"),
            AudioStage {
                extracted: media_probe.has_audio,
                wav_path: audio_path.to_string_lossy().to_string(),
            },
        ))
    })
    .await?;
    let _ = stage1_payload;

    let transcript = run_stage(&ctx, STAGES[2], &input_hash, async {
        let timeline = transcribe_or_empty(&ctx, &audio_path, media_probe.has_audio).await;
        Ok((ctx.out_dir.join("stage2_asr.json"), timeline))
    })
    .await?;

    let silence = run_stage(&ctx, STAGES[3], &input_hash, async {
        let intervals = if media_probe.has_audio {
            detect_silence(&ctx.config.media.ffmpeg_path, &ctx.source_path, -35.0, 0.5).await?
        } else {
            Vec::new()
        };
        Ok((ctx.out_dir.join("stage3_silence.json"), intervals))
    })
    .await?;

    let scenes = run_stage(&ctx, STAGES[4], &input_hash, async {
        let changes = if media_probe.has_video {
            detect_scene_changes(
                &ctx.config.media.ffmpeg_path,
                &ctx.source_path,
                ctx.config.frames.scene_change_threshold as f32,
            )
            .await?
        } else {
            Vec::new()
        };
        Ok((ctx.out_dir.join("stage4_scene.json"), changes))
    })
    .await?;

    let frame_stage = run_stage(&ctx, STAGES[5], &input_hash, async {
        let detail = ctx.config.frames.detail;
        let budget = ctx
            .config
            .frames
            .frame_budget_for_duration(media_probe.duration_sec);
        let stage = if !media_probe.has_video {
            FrameStageArtifact {
                frames: Vec::new(),
                selection: FrameSelectionReport {
                    detail,
                    engine: "none".to_string(),
                    candidate_count: 0,
                    selected_count: 0,
                    deduped_count: 0,
                    capped_count: 0,
                    max_frames: budget,
                    dedup_method: "none".to_string(),
                    fallback: true,
                    warning: Some("video stream not available".to_string()),
                },
            }
        } else if detail == FrameDetail::Transcript {
            FrameStageArtifact {
                frames: Vec::new(),
                selection: FrameSelectionReport {
                    detail,
                    engine: "transcript_only".to_string(),
                    candidate_count: 0,
                    selected_count: 0,
                    deduped_count: 0,
                    capped_count: 0,
                    max_frames: budget,
                    dedup_method: "none".to_string(),
                    fallback: false,
                    warning: Some("frame extraction skipped by transcript detail".to_string()),
                },
            }
        } else {
            let requests = build_frame_requests(
                media_probe.duration_sec,
                &scenes,
                ctx.config.frames.periodic_interval_sec,
            );
            let out_dir = ctx.out_dir.join("images").join(&ctx.video_id);
            let stamps = requests
                .iter()
                .map(|request| request.at_sec)
                .collect::<Vec<_>>();
            let paths = extract_frames(
                &ctx.config.media.ffmpeg_path,
                &ctx.source_path,
                &stamps,
                &out_dir,
                85,
            )
            .await?;
            let candidates = paths
                .into_iter()
                .zip(requests.into_iter())
                .map(|(path, request)| FrameCandidate {
                    path: path.to_string_lossy().to_string(),
                    at_sec: request.at_sec,
                    kind: request.kind,
                    dhash: dhash_from_path(&path).ok(),
                    luma_thumb: luma_thumb_from_path(&path).ok(),
                })
                .collect::<Vec<_>>();

            select_frame_candidates(
                candidates,
                budget,
                FRAME_DELTA_DEDUP_THRESHOLD,
                ctx.config.frames.dhash_distance_threshold,
                detail,
                frame_engine_for_detail(detail).to_string(),
                frame_warning_for_detail(detail, media_probe.duration_sec),
            )
        };
        Ok((ctx.out_dir.join("stage5_frames.json"), stage))
    })
    .await?;

    let coarse = run_stage(&ctx, STAGES[6], &input_hash, async {
        let coarse = coarse_segment(
            media_probe.duration_sec,
            &transcript,
            &silence,
            &scenes,
            ctx.config.segment.coarse.max_duration_sec,
            ctx.config.segment.coarse.snap_window_sec,
        )?;
        Ok((ctx.out_dir.join("stage6_coarse.json"), coarse))
    })
    .await?;

    let semantic = run_stage(&ctx, STAGES[7], &input_hash, async {
        let semantic = coarse
            .iter()
            .flat_map(|segment| {
                heuristic_semantic_chunks(
                    segment.start_sec,
                    segment.end_sec,
                    &transcript,
                    ctx.config.segment.semantic.target_min_sec,
                    ctx.config.segment.semantic.target_max_sec,
                )
            })
            .collect::<Vec<_>>();
        Ok((ctx.out_dir.join("stage7_semantic.json"), semantic))
    })
    .await?;

    let normalized = run_stage(&ctx, STAGES[8], &input_hash, async {
        let normalized = normalize(
            semantic,
            ctx.config.segment.semantic.hard_min_sec,
            ctx.config.segment.semantic.hard_max_sec,
            &ctx.video_id,
        );
        Ok((ctx.out_dir.join("stage8_normalize.json"), normalized))
    })
    .await?;

    let frame_artifacts = enrich_frame_artifacts(&ctx, frame_stage.frames, &normalized).await;

    let annotated = run_stage(&ctx, STAGES[9], &input_hash, async {
        let llm_client = anthropic_client_from_env(&ctx);
        let mut annotated = Vec::with_capacity(normalized.len());
        for chunk in &normalized {
            let item = match llm_client.as_ref() {
                Some(client) => annotate_chunk(client, chunk)
                    .await
                    .unwrap_or_else(|_| fallback_annotate(chunk)),
                None => fallback_annotate(chunk),
            };
            annotated.push(item);
        }
        Ok((ctx.out_dir.join("stage9_annotate.json"), annotated))
    })
    .await?;

    let (source_path, source_hash) = {
        let manifest = ctx.manifest.lock().await;
        (manifest.source_path.clone(), manifest.source_hash.clone())
    };

    let chunks = build_chunks(
        &ctx,
        &source_path,
        &source_hash,
        &annotated,
        &frame_artifacts,
        media_probe.has_audio,
    );
    write_chunks_jsonl(
        &chunks,
        &ctx.out_dir.join(format!("{}.chunks.jsonl", ctx.video_id)),
    )?;

    write_markdown(
        &annotated,
        &ctx.video_id,
        &ctx.out_dir.join(format!("{}.md", ctx.video_id)),
    )
    .await?;

    write_index(
        &OutputIndex {
            video_id: ctx.video_id.clone(),
            total_chunks: chunks.len(),
            total_duration_sec: media_probe.duration_sec,
            chunks_file: format!("{}.chunks.jsonl", ctx.video_id),
            markdown_file: format!("{}.md", ctx.video_id),
        },
        &ctx.out_dir.join(format!("{}.index.json", ctx.video_id)),
    )
    .await?;

    let manifest_path = ctx.out_dir.join("manifest.json");
    let manifest = ctx.manifest.lock().await;
    manifest.save(&manifest_path).map_err(stage_error_to_vidx)?;

    Ok(())
}

async fn run_stage<T, F>(
    ctx: &JobContext,
    stage_name: &'static str,
    input_hash: &str,
    f: F,
) -> Result<T, VidxError>
where
    T: Serialize,
    F: std::future::Future<Output = Result<(PathBuf, T), VidxError>>,
{
    {
        let mut manifest = ctx.manifest.lock().await;
        manifest.mark_running(stage_name, input_hash);
        manifest
            .save(&ctx.out_dir.join("manifest.json"))
            .map_err(stage_error_to_vidx)?;
    }

    match f.await {
        Ok((path, value)) => {
            write_json_pretty(&path, &value)?;
            let mut manifest = ctx.manifest.lock().await;
            manifest.mark_done(stage_name, &path.to_string_lossy());
            manifest
                .save(&ctx.out_dir.join("manifest.json"))
                .map_err(stage_error_to_vidx)?;
            eprintln!("✓ {}", stage_name);
            Ok(value)
        }
        Err(err) => {
            let mut manifest = ctx.manifest.lock().await;
            manifest.mark_failed(stage_name);
            manifest
                .save(&ctx.out_dir.join("manifest.json"))
                .map_err(stage_error_to_vidx)?;
            eprintln!("✗ {} - {}", stage_name, err);
            Err(err)
        }
    }
}

async fn transcribe_or_empty(
    ctx: &JobContext,
    audio_path: &Path,
    has_audio: bool,
) -> TranscriptTimeline {
    if !has_audio || !audio_path.exists() {
        return TranscriptTimeline { segments: vec![] };
    }

    let adapter = WhisperCppAdapter::new(
        &ctx.config.asr.whisper_cpp.binary_path,
        &ctx.config.asr.whisper_cpp.model_path,
        ctx.config.asr.whisper_cpp.threads,
        &ctx.config.asr.language,
    );

    match adapter.transcribe(audio_path).await {
        Ok(timeline) => timeline,
        Err(err) => {
            eprintln!("! ASR fallback to empty transcript: {}", err);
            TranscriptTimeline { segments: vec![] }
        }
    }
}

fn build_frame_requests(
    duration_sec: f64,
    scenes: &[SceneChange],
    periodic_interval_sec: f64,
) -> Vec<FrameRequest> {
    if duration_sec <= 0.0 {
        return Vec::new();
    }

    let safe_end = if duration_sec > 0.5 {
        duration_sec - 0.5
    } else {
        duration_sec
    };
    let mut requests = Vec::new();
    push_frame_request(&mut requests, 0.0, FrameKind::FirstFrame, safe_end);
    push_frame_request(
        &mut requests,
        (duration_sec / 2.0).min(safe_end),
        FrameKind::Periodic,
        safe_end,
    );

    if periodic_interval_sec > 0.0 {
        let mut t = periodic_interval_sec;
        while t < safe_end {
            push_frame_request(&mut requests, t, FrameKind::Periodic, safe_end);
            t += periodic_interval_sec;
        }
    }

    for scene in scenes {
        if scene.at_sec > 0.0 && scene.at_sec < safe_end {
            push_frame_request(
                &mut requests,
                scene.at_sec,
                FrameKind::SceneChange,
                safe_end,
            );
        }
    }

    requests.sort_by(|a, b| a.at_sec.partial_cmp(&b.at_sec).unwrap_or(Ordering::Equal));
    requests
}

fn push_frame_request(
    requests: &mut Vec<FrameRequest>,
    at_sec: f64,
    kind: FrameKind,
    safe_end: f64,
) {
    let at_sec = at_sec.clamp(0.0, safe_end);
    if let Some(existing) = requests
        .iter_mut()
        .find(|request| (request.at_sec - at_sec).abs() < 0.25)
    {
        if frame_kind_priority(&kind) > frame_kind_priority(&existing.kind) {
            existing.kind = kind;
            existing.at_sec = at_sec;
        }
        return;
    }

    requests.push(FrameRequest { at_sec, kind });
}

fn frame_kind_priority(kind: &FrameKind) -> u8 {
    match kind {
        FrameKind::TimestampCue => 5,
        FrameKind::SceneChange => 4,
        FrameKind::Keyframe => 3,
        FrameKind::FirstFrame => 2,
        FrameKind::Periodic | FrameKind::Uniform => 1,
    }
}

fn frame_engine_for_detail(detail: FrameDetail) -> &'static str {
    match detail {
        FrameDetail::Transcript => "transcript_only",
        FrameDetail::Efficient => "periodic_scene_keyframe_pending",
        FrameDetail::Balanced => "periodic_scene",
        FrameDetail::Complete => "periodic_scene_uncapped",
    }
}

fn frame_warning_for_detail(detail: FrameDetail, duration_sec: f64) -> Option<String> {
    match detail {
        FrameDetail::Efficient => Some(
            "efficient detail currently uses periodic+scene candidates until keyframe extraction lands"
                .to_string(),
        ),
        FrameDetail::Balanced if duration_sec > 600.0 => Some(format!(
            "balanced detail is sparse for long videos ({:.1}s); use a focused range or complete detail for denser coverage",
            duration_sec
        )),
        FrameDetail::Complete if duration_sec > 600.0 => Some(
            "complete detail is uncapped and may produce many image artifacts".to_string(),
        ),
        _ => None,
    }
}

fn heuristic_semantic_chunks(
    start_sec: f64,
    end_sec: f64,
    transcript: &TranscriptTimeline,
    target_min_sec: f64,
    target_max_sec: f64,
) -> Vec<SemanticChunk> {
    let duration = (end_sec - start_sec).max(0.0);
    if duration <= 0.0 {
        return Vec::new();
    }

    let target = ((target_min_sec + target_max_sec) / 2.0).max(1.0);
    let count = (duration / target).ceil().max(1.0) as usize;
    let width = duration / count as f64;

    (0..count)
        .map(|idx| {
            let chunk_start = start_sec + width * idx as f64;
            let chunk_end = if idx + 1 == count {
                end_sec
            } else {
                start_sec + width * (idx + 1) as f64
            };

            SemanticChunk {
                start_sec: chunk_start,
                end_sec: chunk_end,
                transcript_text: transcript_text_for_range(transcript, chunk_start, chunk_end),
                rationale: if transcript.segments.is_empty() {
                    "time-based split without transcript".to_string()
                } else {
                    "time-based split within coarse segment".to_string()
                },
            }
        })
        .collect()
}

fn transcript_text_for_range(
    transcript: &TranscriptTimeline,
    start_sec: f64,
    end_sec: f64,
) -> String {
    transcript
        .segments
        .iter()
        .filter(|segment| segment.end_sec > start_sec && segment.start_sec < end_sec)
        .map(|segment| segment.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn fallback_annotate(chunk: &NormalizedChunk) -> AnnotatedChunk {
    let transcript = chunk.transcript_text.trim();
    let title = if transcript.is_empty() {
        format!(
            "Segment {} ({})",
            chunk.chunk_id,
            format_time_range(chunk.start_sec, chunk.end_sec)
        )
    } else {
        let mut words = transcript
            .split_whitespace()
            .take(8)
            .collect::<Vec<_>>()
            .join(" ");
        if words.len() > 60 {
            words.truncate(60);
        }
        words
    };

    let summary = if transcript.is_empty() {
        "No transcript available. Chunk generated from timing and visual boundaries.".to_string()
    } else {
        summarize_text(transcript, 180)
    };

    let keywords = extract_keywords(transcript, &title);

    AnnotatedChunk {
        chunk_id: chunk.chunk_id.clone(),
        parent_segment_id: chunk.parent_segment_id.clone(),
        start_sec: chunk.start_sec,
        end_sec: chunk.end_sec,
        transcript_text: chunk.transcript_text.clone(),
        title,
        summary,
        keywords,
    }
}

fn summarize_text(text: &str, limit: usize) -> String {
    let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let char_count = compact.chars().count();
    if char_count <= limit {
        compact
    } else {
        let prefix = compact
            .chars()
            .take(limit.saturating_sub(3))
            .collect::<String>();
        format!("{prefix}...")
    }
}

fn extract_keywords(transcript: &str, title: &str) -> Vec<String> {
    let mut keywords = title
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .chain(transcript.split(|c: char| !c.is_alphanumeric() && c != '_'))
        .filter_map(|word| {
            let normalized = word.trim().to_lowercase();
            if normalized.len() >= 4 {
                Some(normalized)
            } else {
                None
            }
        })
        .filter(|word| {
            !matches!(
                word.as_str(),
                "this" | "that" | "with" | "from" | "chunk" | "segment"
            )
        })
        .collect::<Vec<_>>();

    keywords.sort();
    keywords.dedup();
    keywords.truncate(8);

    if keywords.is_empty() {
        vec!["video".to_string()]
    } else {
        keywords
    }
}

fn build_chunks(
    ctx: &JobContext,
    source_path: &str,
    source_hash: &str,
    annotated: &[AnnotatedChunk],
    frame_artifacts: &[FrameArtifact],
    has_audio: bool,
) -> Vec<Chunk> {
    annotated
        .iter()
        .map(|chunk| {
            let image_refs = frame_artifacts
                .iter()
                .filter(|frame| frame.at_sec >= chunk.start_sec && frame.at_sec <= chunk.end_sec)
                .map(|frame| ImageRef {
                    path: frame.path.clone(),
                    at_sec: frame.at_sec,
                    kind: frame.kind.clone(),
                    analyzed: frame.analyzed,
                })
                .collect::<Vec<_>>();

            let (ocr_text, visual_caption) =
                collect_chunk_visual_data(chunk.start_sec, chunk.end_sec, frame_artifacts);
            let has_ocr = ocr_text.is_some();
            let has_visual = !image_refs.is_empty();
            let embedding_text = build_embedding_text(
                &chunk.title,
                &chunk.summary,
                &chunk.transcript_text,
                ocr_text.as_deref(),
                visual_caption.as_deref(),
            );

            Chunk {
                schema_version: "1.0".to_string(),
                video_id: ctx.video_id.clone(),
                source_type: "local_mp4".to_string(),
                source_path: source_path.to_string(),
                source_hash: source_hash.to_string(),
                chunk_id: chunk.chunk_id.clone(),
                parent_segment_id: chunk.parent_segment_id.clone(),
                start_sec: chunk.start_sec,
                end_sec: chunk.end_sec,
                start_tc: format_timecode(chunk.start_sec),
                end_tc: format_timecode(chunk.end_sec),
                duration_sec: (chunk.end_sec - chunk.start_sec).max(0.0),
                content_type: ContentType::ScreenRecording,
                speaker_info: vec![],
                title: chunk.title.clone(),
                summary: chunk.summary.clone(),
                transcript: chunk.transcript_text.clone(),
                ocr_text,
                visual_caption,
                keywords: chunk.keywords.clone(),
                embedding_text,
                image_refs,
                source_jump_ref: SourceJumpRef {
                    ref_type: "local".to_string(),
                    start_sec: chunk.start_sec,
                },
                modality_flags: ModalityFlags {
                    has_speech: has_audio && !chunk.transcript_text.trim().is_empty(),
                    has_ocr,
                    has_visual,
                },
                processing_meta: ProcessingMeta {
                    segmentation_rationale: Some(
                        "coarse+time-based semantic segmentation".to_string(),
                    ),
                    asr_adapter: ctx.config.asr.adapter.clone(),
                    vlm_adapter: ctx.config.vision.caption.adapter.clone(),
                    generated_at: Utc::now(),
                },
            }
        })
        .collect()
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

fn collect_chunk_visual_data(
    start_sec: f64,
    end_sec: f64,
    frame_artifacts: &[FrameArtifact],
) -> (Option<String>, Option<String>) {
    let mut ocr_parts = Vec::new();
    let mut caption_parts = Vec::new();
    let mut seen_ocr = HashSet::new();
    let mut seen_caption = HashSet::new();

    for frame in frame_artifacts
        .iter()
        .filter(|frame| frame.at_sec >= start_sec && frame.at_sec <= end_sec)
    {
        if let Some(text) = frame.ocr_text.as_deref() {
            let normalized = text.trim();
            if !normalized.is_empty() && seen_ocr.insert(normalized.to_string()) {
                ocr_parts.push(normalized.to_string());
            }
        }

        if let Some(text) = frame.visual_caption.as_deref() {
            let normalized = text.trim();
            if !normalized.is_empty() && seen_caption.insert(normalized.to_string()) {
                caption_parts.push(normalized.to_string());
            }
        }
    }

    let ocr_text = (!ocr_parts.is_empty()).then(|| ocr_parts.join("\n"));
    let visual_caption = (!caption_parts.is_empty()).then(|| caption_parts.join(" "));
    (ocr_text, visual_caption)
}

fn select_frame_candidates(
    candidates: Vec<FrameCandidate>,
    max_frames: Option<usize>,
    delta_threshold: f64,
    distance_threshold: usize,
    detail: FrameDetail,
    engine: String,
    warning: Option<String>,
) -> FrameStageArtifact {
    let candidate_count = candidates.len();
    if candidate_count == 0 || max_frames == Some(0) {
        delete_candidate_files(&candidates);
        return FrameStageArtifact {
            frames: Vec::new(),
            selection: FrameSelectionReport {
                detail,
                engine,
                candidate_count,
                selected_count: 0,
                deduped_count: candidate_count,
                capped_count: 0,
                max_frames,
                dedup_method: "luma_delta_or_dhash".to_string(),
                fallback: false,
                warning,
            },
        };
    }

    let deduped = dedupe_frame_candidates(candidates, delta_threshold, distance_threshold);
    let deduped_count = candidate_count.saturating_sub(deduped.len());
    let selected = cap_frame_candidates(deduped, max_frames);
    let capped_count = candidate_count
        .saturating_sub(deduped_count)
        .saturating_sub(selected.len());
    let frames = selected
        .iter()
        .map(|candidate| FrameArtifact {
            path: candidate.path.clone(),
            at_sec: candidate.at_sec,
            kind: candidate.kind.clone(),
            analyzed: true,
            ocr_text: None,
            visual_caption: None,
        })
        .collect::<Vec<_>>();

    FrameStageArtifact {
        frames,
        selection: FrameSelectionReport {
            detail,
            engine,
            candidate_count,
            selected_count: selected.len(),
            deduped_count,
            capped_count,
            max_frames,
            dedup_method: "luma_delta_or_dhash".to_string(),
            fallback: false,
            warning,
        },
    }
}

fn dedupe_frame_candidates(
    candidates: Vec<FrameCandidate>,
    delta_threshold: f64,
    distance_threshold: usize,
) -> Vec<FrameCandidate> {
    let mut kept = Vec::new();
    let mut last_luma_thumb: Option<Vec<u8>> = None;
    let mut last_dhash: Option<u64> = None;

    for candidate in candidates {
        let duplicate_by_delta = candidate
            .luma_thumb
            .as_ref()
            .zip(last_luma_thumb.as_ref())
            .is_some_and(|(thumb, previous)| mean_abs_delta(thumb, previous) <= delta_threshold);
        let duplicate_by_hash = candidate
            .dhash
            .zip(last_dhash)
            .is_some_and(|(hash, previous)| hamming_distance(hash, previous) <= distance_threshold);

        if duplicate_by_delta || duplicate_by_hash {
            delete_candidate_file(&candidate);
            continue;
        }

        if let Some(thumb) = candidate.luma_thumb.as_ref() {
            last_luma_thumb = Some(thumb.clone());
        }
        if candidate.dhash.is_some() {
            last_dhash = candidate.dhash;
        }
        kept.push(candidate);
    }

    kept
}

fn cap_frame_candidates(
    candidates: Vec<FrameCandidate>,
    max_frames: Option<usize>,
) -> Vec<FrameCandidate> {
    let Some(max_frames) = max_frames else {
        return candidates;
    };
    if candidates.len() <= max_frames {
        return candidates;
    }

    let keep_indices = even_sample_indices(candidates.len(), max_frames);
    let mut selected = Vec::with_capacity(keep_indices.len());
    for (index, candidate) in candidates.into_iter().enumerate() {
        if keep_indices.contains(&index) {
            selected.push(candidate);
        } else {
            delete_candidate_file(&candidate);
        }
    }

    selected
}

fn even_sample_indices(count: usize, n: usize) -> Vec<usize> {
    if count == 0 || n == 0 {
        return Vec::new();
    }
    if n >= count {
        return (0..count).collect();
    }
    if n == 1 {
        return vec![0];
    }

    let last = count - 1;
    (0..n)
        .map(|idx| (idx * last + (n - 1) / 2) / (n - 1))
        .collect()
}

fn delete_candidate_files(candidates: &[FrameCandidate]) {
    for candidate in candidates {
        delete_candidate_file(candidate);
    }
}

fn delete_candidate_file(candidate: &FrameCandidate) {
    let _ = std::fs::remove_file(&candidate.path);
}

async fn enrich_frame_artifacts(
    ctx: &JobContext,
    mut frames: Vec<FrameArtifact>,
    chunks: &[NormalizedChunk],
) -> Vec<FrameArtifact> {
    if frames.is_empty() {
        return frames;
    }

    let ocr_adapter = TesseractAdapter::new(ocr_binary_path(ctx));
    let ocr_languages = ctx
        .config
        .vision
        .ocr
        .languages
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();

    for frame in &mut frames {
        frame.ocr_text = ocr_adapter
            .extract_text(Path::new(&frame.path), &ocr_languages)
            .await
            .ok()
            .and_then(|text| {
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            });
    }

    if let Some(vlm_adapter) = claude_vlm_from_env(ctx) {
        let selected =
            select_caption_frame_indices(&frames, chunks, ctx.config.vision.caption.max_per_chunk);
        for index in selected {
            if let Some(frame) = frames.get_mut(index) {
                frame.visual_caption = vlm_adapter
                    .caption(Path::new(&frame.path))
                    .await
                    .ok()
                    .and_then(|text| {
                        let trimmed = text.trim();
                        (!trimmed.is_empty()).then(|| trimmed.to_string())
                    });
            }
        }
    }

    frames
}

fn ocr_binary_path(ctx: &JobContext) -> &str {
    &ctx.config.vision.ocr.adapter
}

fn select_caption_frame_indices(
    frames: &[FrameArtifact],
    chunks: &[NormalizedChunk],
    max_per_chunk: usize,
) -> Vec<usize> {
    if max_per_chunk == 0 {
        return Vec::new();
    }

    let mut selected = Vec::new();

    for chunk in chunks {
        let mut indices = frames
            .iter()
            .enumerate()
            .filter(|(_, frame)| frame.at_sec >= chunk.start_sec && frame.at_sec <= chunk.end_sec)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();

        indices.sort_by(|left, right| {
            let left_frame = &frames[*left];
            let right_frame = &frames[*right];
            match (
                left_frame.kind == FrameKind::SceneChange,
                right_frame.kind == FrameKind::SceneChange,
            ) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => left_frame
                    .at_sec
                    .partial_cmp(&right_frame.at_sec)
                    .unwrap_or(Ordering::Equal),
            }
        });

        selected.extend(indices.into_iter().take(max_per_chunk));
    }

    selected.sort_unstable();
    selected.dedup();
    selected
}

fn anthropic_client_from_env(ctx: &JobContext) -> Option<AnthropicClient> {
    std::env::var("ANTHROPIC_API_KEY").ok().and_then(|api_key| {
        let trimmed = api_key.trim();
        (!trimmed.is_empty()).then(|| {
            AnthropicClient::new(
                trimmed,
                &ctx.config.llm.model,
                ctx.config.llm.max_concurrency,
            )
        })
    })
}

fn claude_vlm_from_env(ctx: &JobContext) -> Option<ClaudeVlmAdapter> {
    std::env::var("ANTHROPIC_API_KEY").ok().and_then(|api_key| {
        let trimmed = api_key.trim();
        (!trimmed.is_empty())
            .then(|| ClaudeVlmAdapter::new(trimmed, &ctx.config.vision.caption.model))
    })
}

fn format_time_range(start_sec: f64, end_sec: f64) -> String {
    format!(
        "{}-{}",
        format_timecode(start_sec),
        format_timecode(end_sec)
    )
}

fn format_timecode(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let millis = total_ms % 1000;

    format!("{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
}

fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), VidxError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(value)?;
    std::fs::write(path, json)?;
    Ok(())
}

fn write_chunks_jsonl(chunks: &[Chunk], path: &Path) -> Result<(), VidxError> {
    use std::io::Write;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let file = std::fs::File::create(path)?;
    let mut writer = std::io::BufWriter::new(file);
    for chunk in chunks {
        serde_json::to_writer(&mut writer, chunk)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn stage_error_to_vidx(err: crate::stage::StageError) -> VidxError {
    VidxError::Config(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Manifest;
    use vidx_core::Config;
    use vidx_core::TranscriptSegment;

    #[test]
    fn test_build_frame_requests_bounds_without_cap() {
        let scenes = vec![
            SceneChange {
                at_sec: 10.0,
                score: 0.0,
            },
            SceneChange {
                at_sec: 50.0,
                score: 0.0,
            },
        ];
        let requests = build_frame_requests(60.0, &scenes, 20.0);

        assert!(!requests.is_empty());
        assert!(
            requests
                .iter()
                .all(|request| request.at_sec >= 0.0 && request.at_sec <= 60.0)
        );
        assert!(
            requests
                .iter()
                .any(|request| request.kind == FrameKind::SceneChange)
        );
        assert!(
            requests.len() > 5,
            "candidate generation must not apply frame caps"
        );
    }

    fn frame_candidate(at_sec: f64, luma: Option<Vec<u8>>) -> FrameCandidate {
        FrameCandidate {
            path: format!("/tmp/nonexistent_frame_{at_sec:.1}.jpg"),
            at_sec,
            kind: FrameKind::SceneChange,
            dhash: None,
            luma_thumb: luma,
        }
    }

    #[test]
    fn test_even_sample_indices_preserves_first_and_last() {
        assert_eq!(even_sample_indices(10, 4), vec![0, 3, 6, 9]);
        assert_eq!(even_sample_indices(10, 1), vec![0]);
        assert_eq!(even_sample_indices(3, 5), vec![0, 1, 2]);
    }

    #[test]
    fn test_select_frame_candidates_dedupes_before_cap() {
        let candidates = vec![
            frame_candidate(0.0, Some(vec![0, 0, 0, 0])),
            frame_candidate(1.0, Some(vec![0, 0, 0, 0])),
            frame_candidate(2.0, Some(vec![255, 255, 255, 255])),
            frame_candidate(3.0, Some(vec![255, 255, 255, 255])),
            frame_candidate(4.0, Some(vec![0, 0, 0, 0])),
        ];

        let artifact = select_frame_candidates(
            candidates,
            Some(10),
            2.0,
            0,
            FrameDetail::Balanced,
            "periodic_scene".to_string(),
            None,
        );

        assert_eq!(artifact.selection.candidate_count, 5);
        assert_eq!(artifact.selection.deduped_count, 2);
        assert_eq!(artifact.selection.capped_count, 0);
        assert_eq!(artifact.frames.len(), 3);
        assert_eq!(
            artifact
                .frames
                .iter()
                .map(|frame| frame.at_sec)
                .collect::<Vec<_>>(),
            vec![0.0, 2.0, 4.0]
        );
    }

    #[test]
    fn test_select_frame_candidates_caps_after_dedup_and_spans_tail() {
        let candidates = (0..12)
            .map(|idx| frame_candidate(idx as f64, Some(vec![idx as u8; 4])))
            .collect::<Vec<_>>();

        let artifact = select_frame_candidates(
            candidates,
            Some(5),
            0.0,
            0,
            FrameDetail::Balanced,
            "periodic_scene".to_string(),
            None,
        );

        assert_eq!(artifact.selection.candidate_count, 12);
        assert_eq!(artifact.selection.selected_count, 5);
        assert_eq!(artifact.selection.capped_count, 7);
        assert_eq!(artifact.frames.first().unwrap().at_sec, 0.0);
        assert_eq!(artifact.frames.last().unwrap().at_sec, 11.0);
        assert_eq!(
            artifact
                .frames
                .iter()
                .map(|frame| frame.at_sec)
                .collect::<Vec<_>>(),
            vec![0.0, 3.0, 6.0, 8.0, 11.0]
        );
    }

    #[test]
    fn test_efficient_detail_reports_keyframe_pending_fallback() {
        let warning = frame_warning_for_detail(FrameDetail::Efficient, 30.0)
            .expect("efficient fallback warning");
        assert!(warning.contains("keyframe extraction"));
        assert_eq!(
            frame_engine_for_detail(FrameDetail::Efficient),
            "periodic_scene_keyframe_pending"
        );
    }

    #[test]
    fn test_heuristic_semantic_chunks_cover_interval() {
        let timeline = TranscriptTimeline {
            segments: vec![TranscriptSegment {
                start_sec: 0.0,
                end_sec: 180.0,
                text: "text".to_string(),
                speaker: None,
                confidence: None,
            }],
        };
        let chunks = heuristic_semantic_chunks(0.0, 180.0, &timeline, 30.0, 90.0);
        assert!(!chunks.is_empty());
        assert_eq!(chunks.first().unwrap().start_sec, 0.0);
        assert_eq!(chunks.last().unwrap().end_sec, 180.0);
    }

    #[test]
    fn test_build_embedding_text_skips_empty_parts() {
        let text = build_embedding_text("title", "", "body", None, None);
        assert_eq!(text, "title\n\nbody");
    }

    #[test]
    fn test_heuristic_semantic_chunks_split_transcript_by_timeline() {
        let timeline = TranscriptTimeline {
            segments: vec![
                TranscriptSegment {
                    start_sec: 0.0,
                    end_sec: 10.0,
                    text: "intro".to_string(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptSegment {
                    start_sec: 10.0,
                    end_sec: 20.0,
                    text: "details".to_string(),
                    speaker: None,
                    confidence: None,
                },
            ],
        };

        let chunks = heuristic_semantic_chunks(0.0, 20.0, &timeline, 10.0, 10.0);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].transcript_text, "intro");
        assert_eq!(chunks[1].transcript_text, "details");
    }

    #[test]
    fn test_build_chunks_includes_visual_analysis() {
        let config = Config::default();
        let manifest = Manifest::new("test_video", "/tmp/test.mp4", "sha256:src", "sha256:cfg");
        let ctx = JobContext {
            video_id: "test_video".to_string(),
            source_path: PathBuf::from("/tmp/test.mp4"),
            out_dir: PathBuf::from("/tmp/out"),
            config,
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        };
        let annotated = vec![AnnotatedChunk {
            chunk_id: "test_video_chunk_0000".to_string(),
            parent_segment_id: String::new(),
            start_sec: 0.0,
            end_sec: 30.0,
            transcript_text: "transcript".to_string(),
            title: "title".to_string(),
            summary: "summary".to_string(),
            keywords: vec!["keyword".to_string()],
        }];
        let frames = vec![
            FrameArtifact {
                path: "frame0.jpg".to_string(),
                at_sec: 5.0,
                kind: FrameKind::SceneChange,
                analyzed: true,
                ocr_text: Some("Save Project".to_string()),
                visual_caption: Some("Settings dialog".to_string()),
            },
            FrameArtifact {
                path: "frame1.jpg".to_string(),
                at_sec: 12.0,
                kind: FrameKind::Periodic,
                analyzed: false,
                ocr_text: None,
                visual_caption: None,
            },
        ];

        let chunks = build_chunks(
            &ctx,
            "/tmp/test.mp4",
            "sha256:src",
            &annotated,
            &frames,
            true,
        );

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].ocr_text.as_deref(), Some("Save Project"));
        assert_eq!(chunks[0].visual_caption.as_deref(), Some("Settings dialog"));
        assert!(chunks[0].modality_flags.has_ocr);
        assert!(chunks[0].image_refs[0].analyzed);
        assert!(chunks[0].embedding_text.contains("Save Project"));
        assert!(chunks[0].embedding_text.contains("Settings dialog"));
    }

    #[test]
    fn test_ocr_binary_path_uses_configured_adapter() {
        let mut config = Config::default();
        config.vision.ocr.adapter = "custom-tesseract".to_string();
        let manifest = Manifest::new("test_video", "/tmp/test.mp4", "sha256:src", "sha256:cfg");
        let ctx = JobContext {
            video_id: "test_video".to_string(),
            source_path: PathBuf::from("/tmp/test.mp4"),
            out_dir: PathBuf::from("/tmp/out"),
            config,
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        };

        assert_eq!(ocr_binary_path(&ctx), "custom-tesseract");
    }
}
