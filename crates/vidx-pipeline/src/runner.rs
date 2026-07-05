use chrono::Utc;
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::stage::JobContext;
use vidx_asr::{AsrAdapter, WhisperCppAdapter, load_sidecar_transcript, parse_vtt};
use vidx_core::{
    AnnotatedChunk, Chunk, ContentType, FrameDetail, FrameKind, ImageRef, ModalityFlags,
    NormalizedChunk, ProcessingMeta, SceneChange, SemanticChunk, SourceJumpRef, TimeRange,
    TranscriptTimeline, VidxError,
};
use vidx_llm::AnthropicClient;
use vidx_media::{
    detect_scene_changes, detect_silence, extract_audio, extract_embedded_subtitle, extract_frames,
    probe,
};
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

#[derive(Debug, Clone, Serialize)]
struct TranscriptStageArtifact {
    timeline: TranscriptTimeline,
    source: String,
    source_path: Option<String>,
    unavailable_reason: Option<String>,
    degraded: bool,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct FrameSelectionReport {
    detail: FrameDetail,
    engine: String,
    focus_start_sec: f64,
    focus_end_sec: f64,
    pinned_count: usize,
    dropped_cue_count: usize,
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
struct FrameRequestPlan {
    requests: Vec<FrameRequest>,
    pinned_count: usize,
    dropped_cue_count: usize,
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
        format!(
            "{}:{}:range={:?}:cues={:?}",
            manifest.source_hash, manifest.config_hash, ctx.time_range, ctx.cue_timestamps
        )
    };

    let media_probe = run_stage(&ctx, STAGES[0], &input_hash, async {
        let result = probe(&ctx.config.media.ffprobe_path, &ctx.source_path).await?;
        Ok((ctx.out_dir.join("stage0_probe.json"), result))
    })
    .await?;
    let processing_range = resolve_processing_range(ctx.time_range, media_probe.duration_sec)?;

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

    let transcript_stage = run_stage(&ctx, STAGES[2], &input_hash, async {
        let mut artifact = resolve_transcript_stage(&ctx, &audio_path, media_probe.has_audio).await;
        artifact.timeline = filter_transcript_timeline(artifact.timeline, processing_range);
        Ok((ctx.out_dir.join("stage2_asr.json"), artifact))
    })
    .await?;
    let transcript = transcript_stage.timeline.clone();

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
        let mut budget = ctx
            .config
            .frames
            .frame_budget_for_duration(processing_range.duration_sec());
        let stage = if !media_probe.has_video {
            FrameStageArtifact {
                frames: Vec::new(),
                selection: FrameSelectionReport {
                    detail,
                    engine: "none".to_string(),
                    focus_start_sec: processing_range.start_sec,
                    focus_end_sec: processing_range.end_sec,
                    pinned_count: 0,
                    dropped_cue_count: 0,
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
        } else if detail == FrameDetail::Transcript && ctx.cue_timestamps.is_empty() {
            FrameStageArtifact {
                frames: Vec::new(),
                selection: FrameSelectionReport {
                    detail,
                    engine: "transcript_only".to_string(),
                    focus_start_sec: processing_range.start_sec,
                    focus_end_sec: processing_range.end_sec,
                    pinned_count: 0,
                    dropped_cue_count: 0,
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
            let request_plan = build_frame_requests(
                processing_range,
                &scenes,
                ctx.config.frames.periodic_interval_sec,
                detail != FrameDetail::Transcript,
                &ctx.cue_timestamps,
            );
            if let Some(max_frames) = budget.as_mut() {
                *max_frames = (*max_frames).max(request_plan.pinned_count);
            }
            let out_dir = ctx.out_dir.join("images").join(&ctx.video_id);
            let stamps = request_plan
                .requests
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
                .zip(request_plan.requests.into_iter())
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
                processing_range,
                request_plan.pinned_count,
                request_plan.dropped_cue_count,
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
        let normalized = apply_focus_to_normalized_chunks(
            normalized,
            &transcript,
            processing_range,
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
        &transcript_stage,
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

    write_agent_report(
        &ctx,
        media_probe.duration_sec,
        processing_range,
        &frame_stage.selection,
        &frame_artifacts,
        &transcript_stage,
        &transcript,
        &annotated,
    )?;

    write_index(
        &OutputIndex {
            video_id: ctx.video_id.clone(),
            total_chunks: chunks.len(),
            total_duration_sec: media_probe.duration_sec,
            chunks_file: format!("{}.chunks.jsonl", ctx.video_id),
            markdown_file: format!("{}.md", ctx.video_id),
            report_file: Some("report.md".to_string()),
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

async fn resolve_transcript_stage(
    ctx: &JobContext,
    audio_path: &Path,
    has_audio: bool,
) -> TranscriptStageArtifact {
    let mut warnings = Vec::new();

    match load_sidecar_transcript(&ctx.source_path) {
        Ok(Some(sidecar)) if !sidecar.timeline.segments.is_empty() => {
            return TranscriptStageArtifact {
                timeline: sidecar.timeline,
                source: format!("sidecar_{}", sidecar.format),
                source_path: Some(sidecar.path.to_string_lossy().to_string()),
                unavailable_reason: None,
                degraded: false,
                warnings,
            };
        }
        Ok(Some(sidecar)) => warnings.push(format!(
            "sidecar_{} contained no transcript cues: {}",
            sidecar.format,
            sidecar.path.display()
        )),
        Ok(None) => {}
        Err(err) => warnings.push(format!("sidecar subtitle parse/read failed: {err}")),
    }

    let embedded_path = ctx.out_dir.join("transcript_embedded.vtt");
    match extract_embedded_subtitle(
        &ctx.config.media.ffmpeg_path,
        &ctx.source_path,
        &embedded_path,
    )
    .await
    {
        Ok(()) => match std::fs::read_to_string(&embedded_path)
            .map_err(VidxError::from)
            .and_then(|body| parse_vtt(&body))
        {
            Ok(timeline) if !timeline.segments.is_empty() => {
                return TranscriptStageArtifact {
                    timeline,
                    source: "embedded_vtt".to_string(),
                    source_path: Some(embedded_path.to_string_lossy().to_string()),
                    unavailable_reason: None,
                    degraded: false,
                    warnings,
                };
            }
            Ok(_) => {
                warnings.push("embedded subtitle stream contained no transcript cues".to_string())
            }
            Err(err) => warnings.push(format!("embedded subtitle parse/read failed: {err}")),
        },
        Err(err) => warnings.push(format!("embedded subtitle unavailable: {err}")),
    }

    if !has_audio {
        return TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some("no_audio".to_string()),
            degraded: true,
            warnings,
        };
    }

    if !audio_path.exists() {
        return TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some("audio_extract_missing".to_string()),
            degraded: true,
            warnings,
        };
    }

    let adapter = WhisperCppAdapter::new(
        &ctx.config.asr.whisper_cpp.binary_path,
        &ctx.config.asr.whisper_cpp.model_path,
        ctx.config.asr.whisper_cpp.threads,
        &ctx.config.asr.language,
    );

    match adapter.transcribe(audio_path).await {
        Ok(timeline) if !timeline.segments.is_empty() => TranscriptStageArtifact {
            timeline,
            source: "asr_whisper_cpp".to_string(),
            source_path: Some(audio_path.to_string_lossy().to_string()),
            unavailable_reason: None,
            degraded: false,
            warnings,
        },
        Ok(timeline) => TranscriptStageArtifact {
            timeline,
            source: "asr_whisper_cpp".to_string(),
            source_path: Some(audio_path.to_string_lossy().to_string()),
            unavailable_reason: Some("asr_returned_empty_transcript".to_string()),
            degraded: true,
            warnings,
        },
        Err(VidxError::ToolNotFound(message)) => TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some(format!("asr_tool_missing: {message}")),
            degraded: true,
            warnings,
        },
        Err(err) => TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some(format!("asr_failed: {err}")),
            degraded: true,
            warnings,
        },
    }
}

fn build_frame_requests(
    range: ProcessingRange,
    scenes: &[SceneChange],
    periodic_interval_sec: f64,
    include_detail_candidates: bool,
    cue_timestamps: &[f64],
) -> FrameRequestPlan {
    if range.duration_sec() <= 0.0 {
        return FrameRequestPlan {
            requests: Vec::new(),
            pinned_count: 0,
            dropped_cue_count: cue_timestamps.len(),
        };
    }

    let safe_end = if range.end_sec - range.start_sec > 0.5 {
        range.end_sec - 0.5
    } else {
        range.end_sec
    };
    let mut requests = Vec::new();

    if include_detail_candidates {
        push_frame_request(
            &mut requests,
            range.start_sec,
            FrameKind::FirstFrame,
            range.start_sec,
            safe_end,
        );
        push_frame_request(
            &mut requests,
            ((range.start_sec + range.end_sec) / 2.0).min(safe_end),
            FrameKind::Periodic,
            range.start_sec,
            safe_end,
        );

        if periodic_interval_sec > 0.0 {
            let mut t = range.start_sec + periodic_interval_sec;
            while t < safe_end {
                push_frame_request(
                    &mut requests,
                    t,
                    FrameKind::Periodic,
                    range.start_sec,
                    safe_end,
                );
                t += periodic_interval_sec;
            }
        }

        for scene in scenes {
            if scene.at_sec >= range.start_sec && scene.at_sec <= range.end_sec {
                push_frame_request(
                    &mut requests,
                    scene.at_sec,
                    FrameKind::SceneChange,
                    range.start_sec,
                    safe_end,
                );
            }
        }
    }

    let mut dropped_cue_count = 0;
    for timestamp in cue_timestamps {
        if *timestamp >= range.start_sec && *timestamp <= range.end_sec {
            push_frame_request(
                &mut requests,
                *timestamp,
                FrameKind::TimestampCue,
                range.start_sec,
                safe_end,
            );
        } else {
            dropped_cue_count += 1;
        }
    }

    requests.sort_by(|a, b| a.at_sec.partial_cmp(&b.at_sec).unwrap_or(Ordering::Equal));
    let pinned_count = requests
        .iter()
        .filter(|request| request.kind == FrameKind::TimestampCue)
        .count();

    FrameRequestPlan {
        requests,
        pinned_count,
        dropped_cue_count,
    }
}

fn push_frame_request(
    requests: &mut Vec<FrameRequest>,
    at_sec: f64,
    kind: FrameKind,
    safe_start: f64,
    safe_end: f64,
) {
    let at_sec = at_sec.clamp(safe_start, safe_end);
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

#[derive(Debug, Clone, Copy)]
struct ProcessingRange {
    start_sec: f64,
    end_sec: f64,
}

impl ProcessingRange {
    fn duration_sec(self) -> f64 {
        (self.end_sec - self.start_sec).max(0.0)
    }
}

fn resolve_processing_range(
    range: Option<TimeRange>,
    duration_sec: f64,
) -> Result<ProcessingRange, VidxError> {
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

    Ok(ProcessingRange { start_sec, end_sec })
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

fn filter_transcript_timeline(
    timeline: TranscriptTimeline,
    range: ProcessingRange,
) -> TranscriptTimeline {
    TranscriptTimeline {
        segments: timeline
            .segments
            .into_iter()
            .filter_map(|mut segment| {
                let start_sec = segment.start_sec.max(range.start_sec);
                let end_sec = segment.end_sec.min(range.end_sec);
                if end_sec <= start_sec {
                    return None;
                }
                segment.start_sec = start_sec;
                segment.end_sec = end_sec;
                Some(segment)
            })
            .collect(),
    }
}

fn apply_focus_to_normalized_chunks(
    chunks: Vec<NormalizedChunk>,
    transcript: &TranscriptTimeline,
    range: ProcessingRange,
    video_id: &str,
) -> Vec<NormalizedChunk> {
    let focused = chunks
        .into_iter()
        .filter_map(|chunk| {
            let start_sec = chunk.start_sec.max(range.start_sec);
            let end_sec = chunk.end_sec.min(range.end_sec);
            (end_sec > start_sec).then(|| NormalizedChunk {
                chunk_id: chunk.chunk_id,
                parent_segment_id: chunk.parent_segment_id,
                start_sec,
                end_sec,
                transcript_text: transcript_text_for_range(transcript, start_sec, end_sec),
            })
        })
        .collect::<Vec<_>>();

    focused
        .into_iter()
        .enumerate()
        .map(|(idx, mut chunk)| {
            chunk.chunk_id = format!("{video_id}_chunk_{idx:04}");
            chunk
        })
        .collect()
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
    transcript_stage: &TranscriptStageArtifact,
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
                    has_speech: !chunk.transcript_text.trim().is_empty(),
                    has_ocr,
                    has_visual,
                },
                processing_meta: ProcessingMeta {
                    segmentation_rationale: Some(
                        "coarse+time-based semantic segmentation".to_string(),
                    ),
                    viewing_intent: ctx.viewing_intent.clone(),
                    transcript_source: Some(transcript_stage.source.clone()),
                    transcript_unavailable_reason: transcript_stage.unavailable_reason.clone(),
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
    range: ProcessingRange,
    pinned_count: usize,
    dropped_cue_count: usize,
) -> FrameStageArtifact {
    let candidate_count = candidates.len();
    if candidate_count == 0 || max_frames == Some(0) {
        delete_candidate_files(&candidates);
        return FrameStageArtifact {
            frames: Vec::new(),
            selection: FrameSelectionReport {
                detail,
                engine,
                focus_start_sec: range.start_sec,
                focus_end_sec: range.end_sec,
                pinned_count,
                dropped_cue_count,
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
            focus_start_sec: range.start_sec,
            focus_end_sec: range.end_sec,
            pinned_count,
            dropped_cue_count,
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
        if candidate.kind == FrameKind::TimestampCue {
            if let Some(thumb) = candidate.luma_thumb.as_ref() {
                last_luma_thumb = Some(thumb.clone());
            }
            if candidate.dhash.is_some() {
                last_dhash = candidate.dhash;
            }
            kept.push(candidate);
            continue;
        }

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

    let pinned_indices = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            (candidate.kind == FrameKind::TimestampCue).then_some(index)
        })
        .collect::<Vec<_>>();
    let remaining_budget = max_frames.saturating_sub(pinned_indices.len());
    let selectable_indices = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| {
            (candidate.kind != FrameKind::TimestampCue).then_some(index)
        })
        .collect::<Vec<_>>();
    let sampled_selectable = even_sample_indices(selectable_indices.len(), remaining_budget)
        .into_iter()
        .map(|index| selectable_indices[index]);
    let mut keep_indices = pinned_indices
        .into_iter()
        .chain(sampled_selectable)
        .collect::<Vec<_>>();
    keep_indices.sort_unstable();
    keep_indices.dedup();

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

fn write_agent_report(
    ctx: &JobContext,
    duration_sec: f64,
    range: ProcessingRange,
    selection: &FrameSelectionReport,
    frames: &[FrameArtifact],
    transcript_stage: &TranscriptStageArtifact,
    transcript: &TranscriptTimeline,
    chunks: &[AnnotatedChunk],
) -> Result<(), VidxError> {
    let report = render_agent_report(
        ctx,
        duration_sec,
        range,
        selection,
        frames,
        transcript_stage,
        transcript,
        chunks,
    );
    std::fs::write(ctx.out_dir.join("report.md"), report)?;
    Ok(())
}

fn render_agent_report(
    ctx: &JobContext,
    duration_sec: f64,
    range: ProcessingRange,
    selection: &FrameSelectionReport,
    frames: &[FrameArtifact],
    transcript_stage: &TranscriptStageArtifact,
    transcript: &TranscriptTimeline,
    chunks: &[AnnotatedChunk],
) -> String {
    let mut lines = vec![
        format!("# vidx report: {}", ctx.video_id),
        String::new(),
        format!("- Source: `{}`", ctx.source_path.display()),
        format!("- Duration: {}", format_timecode(duration_sec)),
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
            "- Cue frames: {} pinned, {} dropped outside range",
            selection.pinned_count, selection.dropped_cue_count
        ),
        format!(
            "- Processing path: {}",
            if selection.fallback {
                "degraded"
            } else {
                "primary"
            }
        ),
        format!("- Transcript segments: {}", transcript.segments.len()),
        format!("- Transcript source: {}", transcript_stage.source),
        format!("- Chunks: {}", chunks.len()),
    ];

    if let Some(path) = transcript_stage.source_path.as_deref() {
        lines.push(format!("- Transcript source path: `{path}`"));
    }
    if let Some(reason) = transcript_stage.unavailable_reason.as_deref() {
        lines.push(format!("- Transcript unavailable reason: {reason}"));
    }
    if transcript_stage.degraded {
        lines.push("- Transcript path: degraded".to_string());
        for warning in &transcript_stage.warnings {
            lines.push(format!("- Transcript warning: {warning}"));
        }
    } else {
        lines.push("- Transcript path: primary".to_string());
    }

    if let Some(intent) = ctx
        .viewing_intent
        .as_deref()
        .filter(|intent| !intent.trim().is_empty())
    {
        lines.push(format!("- Viewing intent: {}", intent.trim()));
    }
    if let Some(warning) = selection.warning.as_deref() {
        lines.push(format!("- Warning: {}", warning));
    }

    lines.extend([String::new(), "## Frames".to_string(), String::new()]);
    if frames.is_empty() {
        lines.push("_No frames selected._".to_string());
    } else {
        for frame in frames {
            lines.push(format!(
                "- `{}` (t={}, reason={})",
                frame.path,
                format_timecode(frame.at_sec),
                frame.kind_string()
            ));
        }
    }

    lines.extend([String::new(), "## Transcript".to_string(), String::new()]);
    if transcript.segments.is_empty() {
        lines.push("_No transcript segments available._".to_string());
    } else {
        for segment in &transcript.segments {
            lines.push(format!(
                "- [{} -> {}] {}",
                format_timecode(segment.start_sec),
                format_timecode(segment.end_sec),
                segment.text
            ));
        }
    }

    lines.extend([String::new(), "## Chunks".to_string(), String::new()]);
    if chunks.is_empty() {
        lines.push("_No chunks generated._".to_string());
    } else {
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

    lines.push(String::new());
    lines.join("\n")
}

impl FrameArtifact {
    fn kind_string(&self) -> &'static str {
        match &self.kind {
            FrameKind::Periodic => "periodic",
            FrameKind::SceneChange => "scene-change",
            FrameKind::FirstFrame => "first-frame",
            FrameKind::Keyframe => "keyframe",
            FrameKind::Uniform => "uniform",
            FrameKind::TimestampCue => "timestamp-cue",
        }
    }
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

    fn empty_transcript_stage(source: &str) -> TranscriptStageArtifact {
        TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: source.to_string(),
            source_path: None,
            unavailable_reason: None,
            degraded: false,
            warnings: Vec::new(),
        }
    }

    fn test_job_context(source_path: PathBuf, out_dir: PathBuf, mut config: Config) -> JobContext {
        config.media.ffmpeg_path = "nonexistent_ffmpeg".to_string();
        let manifest = Manifest::new(
            "test_video",
            &source_path.to_string_lossy(),
            "sha256:src",
            "sha256:cfg",
        );
        JobContext {
            video_id: "test_video".to_string(),
            source_path,
            out_dir,
            config,
            time_range: None,
            cue_timestamps: Vec::new(),
            viewing_intent: None,
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        }
    }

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
        let plan = build_frame_requests(
            ProcessingRange {
                start_sec: 0.0,
                end_sec: 60.0,
            },
            &scenes,
            20.0,
            true,
            &[],
        );

        assert!(!plan.requests.is_empty());
        assert!(
            plan.requests
                .iter()
                .all(|request| request.at_sec >= 0.0 && request.at_sec <= 60.0)
        );
        assert!(
            plan.requests
                .iter()
                .any(|request| request.kind == FrameKind::SceneChange)
        );
        assert!(
            plan.requests.len() > 5,
            "candidate generation must not apply frame caps"
        );
    }

    #[test]
    fn test_build_frame_requests_applies_focus_and_cue_pins() {
        let scenes = vec![
            SceneChange {
                at_sec: 10.0,
                score: 0.0,
            },
            SceneChange {
                at_sec: 30.0,
                score: 0.0,
            },
        ];
        let plan = build_frame_requests(
            ProcessingRange {
                start_sec: 20.0,
                end_sec: 40.0,
            },
            &scenes,
            10.0,
            true,
            &[15.0, 25.0, 45.0],
        );

        assert!(
            plan.requests
                .iter()
                .all(|request| request.at_sec >= 20.0 && request.at_sec <= 40.0)
        );
        assert!(
            plan.requests
                .iter()
                .any(|request| request.kind == FrameKind::SceneChange && request.at_sec == 30.0)
        );
        assert!(
            plan.requests
                .iter()
                .any(|request| request.kind == FrameKind::TimestampCue && request.at_sec == 25.0)
        );
        assert_eq!(plan.pinned_count, 1);
        assert_eq!(plan.dropped_cue_count, 2);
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

    fn test_range() -> ProcessingRange {
        ProcessingRange {
            start_sec: 0.0,
            end_sec: 60.0,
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
            test_range(),
            0,
            0,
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
            test_range(),
            0,
            0,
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
    fn test_select_frame_candidates_preserves_timestamp_cues_over_cap() {
        let mut candidates = (0..8)
            .map(|idx| frame_candidate(idx as f64, Some(vec![idx as u8; 4])))
            .collect::<Vec<_>>();
        candidates[3].kind = FrameKind::TimestampCue;
        candidates[6].kind = FrameKind::TimestampCue;

        let artifact = select_frame_candidates(
            candidates,
            Some(3),
            0.0,
            0,
            FrameDetail::Balanced,
            "periodic_scene".to_string(),
            None,
            ProcessingRange {
                start_sec: 0.0,
                end_sec: 8.0,
            },
            2,
            0,
        );

        let timestamps = artifact
            .frames
            .iter()
            .map(|frame| frame.at_sec)
            .collect::<Vec<_>>();
        assert!(timestamps.contains(&3.0));
        assert!(timestamps.contains(&6.0));
        assert_eq!(artifact.selection.pinned_count, 2);
    }

    #[test]
    fn test_filter_transcript_timeline_clamps_to_focus_range() {
        let timeline = TranscriptTimeline {
            segments: vec![
                TranscriptSegment {
                    start_sec: 0.0,
                    end_sec: 10.0,
                    text: "before".to_string(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptSegment {
                    start_sec: 20.0,
                    end_sec: 30.0,
                    text: "inside".to_string(),
                    speaker: None,
                    confidence: None,
                },
                TranscriptSegment {
                    start_sec: 35.0,
                    end_sec: 50.0,
                    text: "overlap".to_string(),
                    speaker: None,
                    confidence: None,
                },
            ],
        };

        let filtered = filter_transcript_timeline(
            timeline,
            ProcessingRange {
                start_sec: 25.0,
                end_sec: 40.0,
            },
        );

        assert_eq!(filtered.segments.len(), 2);
        assert_eq!(filtered.segments[0].start_sec, 25.0);
        assert_eq!(filtered.segments[0].end_sec, 30.0);
        assert_eq!(filtered.segments[1].start_sec, 35.0);
        assert_eq!(filtered.segments[1].end_sec, 40.0);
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

    #[tokio::test]
    async fn test_resolve_transcript_stage_prefers_sidecar_without_asr() {
        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let sidecar_path = temp_dir.path().join("sample.srt");
        let audio_path = temp_dir.path().join("missing.wav");
        std::fs::write(&video_path, b"video").unwrap();
        std::fs::write(
            &sidecar_path,
            "1\n00:00:01,000 --> 00:00:02,000\nfrom sidecar\n",
        )
        .unwrap();

        let mut config = Config::default();
        config.asr.whisper_cpp.binary_path = "nonexistent_whisper".to_string();
        let ctx = test_job_context(video_path, temp_dir.path().to_path_buf(), config);

        let artifact = resolve_transcript_stage(&ctx, &audio_path, true).await;

        assert_eq!(artifact.source, "sidecar_srt");
        assert_eq!(
            artifact.source_path.as_deref(),
            Some(sidecar_path.to_str().unwrap())
        );
        assert_eq!(artifact.unavailable_reason, None);
        assert!(!artifact.degraded);
        assert_eq!(artifact.timeline.segments[0].text, "from sidecar");
    }

    #[tokio::test]
    async fn test_resolve_transcript_stage_reports_no_audio() {
        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let audio_path = temp_dir.path().join("missing.wav");
        std::fs::write(&video_path, b"video").unwrap();
        let ctx = test_job_context(video_path, temp_dir.path().to_path_buf(), Config::default());

        let artifact = resolve_transcript_stage(&ctx, &audio_path, false).await;

        assert_eq!(artifact.source, "none");
        assert_eq!(artifact.unavailable_reason.as_deref(), Some("no_audio"));
        assert!(artifact.degraded);
        assert!(artifact.timeline.segments.is_empty());
    }

    #[tokio::test]
    async fn test_resolve_transcript_stage_reports_asr_tool_missing() {
        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let audio_path = temp_dir.path().join("audio.wav");
        std::fs::write(&video_path, b"video").unwrap();
        std::fs::write(&audio_path, b"audio").unwrap();
        let mut config = Config::default();
        config.asr.whisper_cpp.binary_path = "nonexistent_whisper".to_string();
        let ctx = test_job_context(video_path, temp_dir.path().to_path_buf(), config);

        let artifact = resolve_transcript_stage(&ctx, &audio_path, true).await;

        assert_eq!(artifact.source, "none");
        assert!(
            artifact
                .unavailable_reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("asr_tool_missing:"))
        );
        assert!(artifact.degraded);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_resolve_transcript_stage_reports_asr_failure() {
        use std::os::unix::fs::PermissionsExt;

        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let audio_path = temp_dir.path().join("audio.wav");
        let script_path = temp_dir.path().join("fake-whisper");
        std::fs::write(&video_path, b"video").unwrap();
        std::fs::write(&audio_path, b"audio").unwrap();
        std::fs::write(
            &script_path,
            "#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then exit 0; fi\necho boom >&2\nexit 2\n",
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script_path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script_path, permissions).unwrap();

        let mut config = Config::default();
        config.asr.whisper_cpp.binary_path = script_path.to_string_lossy().to_string();
        let ctx = test_job_context(video_path, temp_dir.path().to_path_buf(), config);

        let artifact = resolve_transcript_stage(&ctx, &audio_path, true).await;

        assert_eq!(artifact.source, "none");
        assert!(
            artifact
                .unavailable_reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("asr_failed:"))
        );
        assert!(artifact.degraded);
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
            time_range: None,
            cue_timestamps: Vec::new(),
            viewing_intent: None,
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
            &empty_transcript_stage("sidecar_srt"),
        );

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].ocr_text.as_deref(), Some("Save Project"));
        assert_eq!(chunks[0].visual_caption.as_deref(), Some("Settings dialog"));
        assert!(chunks[0].modality_flags.has_ocr);
        assert!(chunks[0].image_refs[0].analyzed);
        assert!(chunks[0].embedding_text.contains("Save Project"));
        assert!(chunks[0].embedding_text.contains("Settings dialog"));
        assert_eq!(chunks[0].processing_meta.viewing_intent, None);
        assert_eq!(
            chunks[0].processing_meta.transcript_source.as_deref(),
            Some("sidecar_srt")
        );
    }

    #[test]
    fn test_render_agent_report_includes_agent_readable_context() {
        let config = Config::default();
        let manifest = Manifest::new("test_video", "/tmp/test.mp4", "sha256:src", "sha256:cfg");
        let ctx = JobContext {
            video_id: "test_video".to_string(),
            source_path: PathBuf::from("/tmp/test.mp4"),
            out_dir: PathBuf::from("/tmp/out"),
            config,
            time_range: Some(TimeRange {
                start_sec: 10.0,
                end_sec: Some(40.0),
            }),
            cue_timestamps: vec![12.0],
            viewing_intent: Some("find the UI break".to_string()),
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        };
        let selection = FrameSelectionReport {
            detail: FrameDetail::Efficient,
            engine: "periodic_scene_keyframe_pending".to_string(),
            focus_start_sec: 10.0,
            focus_end_sec: 40.0,
            pinned_count: 1,
            dropped_cue_count: 0,
            candidate_count: 5,
            selected_count: 2,
            deduped_count: 2,
            capped_count: 1,
            max_frames: Some(2),
            dedup_method: "dhash_luma_delta".to_string(),
            fallback: true,
            warning: Some("keyframe extraction is not implemented yet".to_string()),
        };
        let frames = vec![
            FrameArtifact {
                path: "images/test_video/frame_0001.jpg".to_string(),
                at_sec: 12.0,
                kind: FrameKind::TimestampCue,
                analyzed: false,
                ocr_text: None,
                visual_caption: None,
            },
            FrameArtifact {
                path: "images/test_video/frame_0002.jpg".to_string(),
                at_sec: 30.0,
                kind: FrameKind::SceneChange,
                analyzed: false,
                ocr_text: None,
                visual_caption: None,
            },
        ];
        let transcript = TranscriptTimeline {
            segments: vec![TranscriptSegment {
                start_sec: 10.0,
                end_sec: 20.0,
                text: "open settings".to_string(),
                speaker: None,
                confidence: None,
            }],
        };
        let transcript_stage = TranscriptStageArtifact {
            timeline: transcript.clone(),
            source: "sidecar_srt".to_string(),
            source_path: Some("/tmp/test.srt".to_string()),
            unavailable_reason: None,
            degraded: false,
            warnings: Vec::new(),
        };
        let chunks = vec![AnnotatedChunk {
            chunk_id: "test_video_chunk_0000".to_string(),
            parent_segment_id: "test_video_seg_0000".to_string(),
            start_sec: 10.0,
            end_sec: 40.0,
            transcript_text: "open settings".to_string(),
            title: "Settings flow".to_string(),
            summary: "User opens settings".to_string(),
            keywords: vec!["settings".to_string()],
        }];

        let report = render_agent_report(
            &ctx,
            60.0,
            ProcessingRange {
                start_sec: 10.0,
                end_sec: 40.0,
            },
            &selection,
            &frames,
            &transcript_stage,
            &transcript,
            &chunks,
        );

        assert!(report.contains("# vidx report: test_video"));
        assert!(report.contains("- Viewing intent: find the UI break"));
        assert!(report.contains("- Frames: 2 selected from 5 candidates (2 deduped, 1 capped)"));
        assert!(report.contains("- Cue frames: 1 pinned, 0 dropped outside range"));
        assert!(report.contains("- Processing path: degraded"));
        assert!(report.contains("- Transcript source: sidecar_srt"));
        assert!(report.contains("- Transcript source path: `/tmp/test.srt`"));
        assert!(report.contains("- Transcript path: primary"));
        assert!(report.contains("- Warning: keyframe extraction is not implemented yet"));
        assert!(report.contains("`images/test_video/frame_0001.jpg`"));
        assert!(report.contains("reason=timestamp-cue"));
        assert!(report.contains("[00:00:10.000 -> 00:00:20.000] open settings"));
        assert!(
            report.contains("test_video_chunk_0000 (00:00:10.000 -> 00:00:40.000): Settings flow")
        );
    }

    #[test]
    fn test_render_agent_report_includes_transcript_unavailable_reason() {
        let config = Config::default();
        let manifest = Manifest::new("test_video", "/tmp/test.mp4", "sha256:src", "sha256:cfg");
        let ctx = JobContext {
            video_id: "test_video".to_string(),
            source_path: PathBuf::from("/tmp/test.mp4"),
            out_dir: PathBuf::from("/tmp/out"),
            config,
            time_range: None,
            cue_timestamps: Vec::new(),
            viewing_intent: None,
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        };
        let selection = FrameSelectionReport {
            detail: FrameDetail::Transcript,
            engine: "transcript_only".to_string(),
            focus_start_sec: 0.0,
            focus_end_sec: 10.0,
            pinned_count: 0,
            dropped_cue_count: 0,
            candidate_count: 0,
            selected_count: 0,
            deduped_count: 0,
            capped_count: 0,
            max_frames: Some(0),
            dedup_method: "none".to_string(),
            fallback: false,
            warning: None,
        };
        let transcript_stage = TranscriptStageArtifact {
            timeline: TranscriptTimeline { segments: vec![] },
            source: "none".to_string(),
            source_path: None,
            unavailable_reason: Some("asr_tool_missing: whisper-cli not found".to_string()),
            degraded: true,
            warnings: vec!["embedded subtitle unavailable".to_string()],
        };

        let report = render_agent_report(
            &ctx,
            10.0,
            ProcessingRange {
                start_sec: 0.0,
                end_sec: 10.0,
            },
            &selection,
            &[],
            &transcript_stage,
            &TranscriptTimeline { segments: vec![] },
            &[],
        );

        assert!(report.contains("- Transcript source: none"));
        assert!(
            report.contains(
                "- Transcript unavailable reason: asr_tool_missing: whisper-cli not found"
            )
        );
        assert!(report.contains("- Transcript path: degraded"));
        assert!(report.contains("- Transcript warning: embedded subtitle unavailable"));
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
            time_range: None,
            cue_timestamps: Vec::new(),
            viewing_intent: None,
            manifest: std::sync::Arc::new(tokio::sync::Mutex::new(manifest)),
        };

        assert_eq!(ocr_binary_path(&ctx), "custom-tesseract");
    }
}
