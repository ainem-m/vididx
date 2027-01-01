//! Runs all stages in order and writes the output files.

use std::path::Path;
use vidx_asr::{load_sidecar_transcript, speaker_turns};
use vidx_core::{CoarseSegment, MediaProbe, VidxError};
use vidx_media::{detect_scene_changes, detect_silence, extract_audio, probe};
use vidx_output::{
    OutputIndex, REPORT_FILE, VIEWER_FILE, ViewerData, markdown_file_name, write_chunks_jsonl,
    write_index, write_markdown, write_viewer,
};
use vidx_segment::{BoundarySignals, coarse_segment, normalize, split_wordless_segments};

use crate::artifacts::{
    AudioStageArtifact, DiarizationStatus, FrameStageArtifact, ProcessingRange,
    TranscriptStageArtifact, stored_path,
};
use crate::assemble::{
    ChunkInputs, build_chunks, collect_ocr_text, finalize_chunks, frames_in_range,
};
use crate::cache::{
    ANNOTATE, ASR, AUDIO, CAPTION, COARSE, FRAMES, GROUND, NORMALIZE, PROBE, SCENE, SEMANTIC,
    SILENCE, StageOutput, check_stage_range, mark_degraded, rewrite_artifact, run_stage,
    stops_after,
};
use crate::frames::{frames_are_intact, prune_generations, select_frames};
use crate::language::{LazyLlm, annotate, segment_semantically};
use crate::report::{ReportInputs, render_report};
use crate::stage::JobContext;
use crate::transcript::{
    asr_should_be_retried, filter_transcript_timeline, label_speakers, resolve_transcript_stage,
    storable,
};
use crate::vision::{caption_frames, ground_chunks, run_ocr};

const SILENCE_THRESHOLD_DB: f32 = -35.0;
const SILENCE_MIN_SEC: f32 = 0.5;

/// Process a video end to end, reusing the artifacts of earlier runs where still valid.
pub async fn run_pipeline(ctx: JobContext) -> Result<(), VidxError> {
    check_stage_range(&ctx)?;
    std::fs::create_dir_all(&ctx.out_dir)?;
    let config = &ctx.config;
    let ffmpeg = &config.media.ffmpeg_path;

    let media: MediaProbe = run_stage(&ctx, PROBE, (), |_| true, async {
        probe(&config.media.ffprobe_path, &ctx.source_path)
            .await
            .map(StageOutput::done)
    })
    .await?
    .value;
    let range = ProcessingRange::resolve(ctx.time_range, media.duration_sec)?;
    if stops_after(&ctx, PROBE).await {
        return Ok(());
    }

    let audio_path = ctx.out_dir.join("audio").join("audio.wav");
    let audio: AudioStageArtifact = run_stage(
        &ctx,
        AUDIO,
        media.has_audio,
        |artifact: &AudioStageArtifact| {
            !artifact.extracted || ctx.out_dir.join(&artifact.wav_path).is_file()
        },
        async {
            if media.has_audio {
                extract_audio(ffmpeg, &ctx.source_path, &audio_path).await?;
            }
            Ok(StageOutput::done(AudioStageArtifact {
                extracted: media.has_audio,
                wav_path: stored_path(&ctx.out_dir, &audio_path),
            }))
        },
    )
    .await?
    .value;
    let audio_path = ctx.out_dir.join(&audio.wav_path);
    if stops_after(&ctx, AUDIO).await {
        return Ok(());
    }

    let transcript_stage = transcribe(&ctx, &audio_path, media.has_audio).await?;
    if stops_after(&ctx, ASR).await {
        return Ok(());
    }

    let mut signal_warnings = Vec::new();
    let silences = run_stage(&ctx, SILENCE, media.has_audio, |_| true, async {
        if !media.has_audio {
            return Ok(StageOutput::done(Vec::new()));
        }
        boundary_signal(
            detect_silence(
                ffmpeg,
                &ctx.source_path,
                SILENCE_THRESHOLD_DB,
                SILENCE_MIN_SEC,
            )
            .await,
            &mut signal_warnings,
        )
    })
    .await?
    .value;
    if stops_after(&ctx, SILENCE).await {
        return Ok(());
    }

    let scene_threshold = config.frames.scene_change_threshold;
    let scenes = run_stage(
        &ctx,
        SCENE,
        (media.has_video, scene_threshold),
        |_| true,
        async {
            if !media.has_video {
                return Ok(StageOutput::done(Vec::new()));
            }
            boundary_signal(
                detect_scene_changes(ffmpeg, &ctx.source_path, scene_threshold as f32).await,
                &mut signal_warnings,
            )
        },
    )
    .await?
    .value;
    if stops_after(&ctx, SCENE).await {
        return Ok(());
    }

    let frame_inputs = (
        media.has_video,
        &config.frames,
        (
            config.vision.scan_fps,
            config.vision.settle_window_sec,
            config.vision.dedup_window,
            config.vision.max_width,
        ),
        (
            config.vision.ocr_adapter,
            &config.vision.ocr_languages,
            &config.vision.tesseract_path,
        ),
        range,
        &scenes,
    );
    let frame_run = run_stage(
        &ctx,
        FRAMES,
        frame_inputs,
        |stage: &FrameStageArtifact| frames_are_intact(stage, &ctx.out_dir),
        async {
            let mut stage =
                select_frames(&ctx, range, &scenes, media.has_video.then_some(media.fps)).await?;
            run_ocr(&ctx, &mut stage).await;
            Ok(StageOutput {
                // A failed scan may succeed next time; a missing video stream will not appear.
                degraded: media.has_video && stage.selection.fallback,
                value: stage,
            })
        },
    )
    .await?;
    let mut frame_stage = frame_run.value;
    if may_update(&ctx, FRAMES) {
        // OCR may work by now; the frames themselves need not be redone for that.
        if frame_run.cached && frame_stage.ocr_degraded() {
            run_ocr(&ctx, &mut frame_stage).await;
            rewrite_artifact(&ctx, FRAMES, &frame_stage).await?;
        }
        mark_degraded(&ctx, FRAMES, frame_stage.ocr_degraded()).await?;
    }
    if stops_after(&ctx, FRAMES).await {
        return Ok(());
    }

    let transcript =
        filter_transcript_timeline(&split_wordless_segments(&transcript_stage.timeline), range);
    let turns = speaker_turns(&transcript.segments);
    let signals = BoundarySignals {
        silences: &silences,
        scene_changes: &scenes,
        speaker_turns: &turns,
        visual_transitions: &frame_stage.transitions,
    };
    let signal_inputs = (&silences, &scenes, &turns, &frame_stage.transitions);

    let coarse: Vec<CoarseSegment> = run_stage(
        &ctx,
        COARSE,
        (&config.segment.coarse, range, &transcript, signal_inputs),
        |_| true,
        async {
            let segments = coarse_segment(
                media.duration_sec,
                &transcript,
                &signals,
                config.segment.coarse.max_duration_sec,
                config.segment.coarse.snap_window_sec,
            )?;
            Ok(StageOutput::done(clip_segments(segments, range)))
        },
    )
    .await?
    .value;
    if stops_after(&ctx, COARSE).await {
        return Ok(());
    }

    let llm = LazyLlm::default();
    let semantic = run_stage(
        &ctx,
        SEMANTIC,
        (
            &config.segment.semantic,
            &config.llm,
            &coarse,
            &transcript,
            signal_inputs,
        ),
        |_| true,
        async { Ok(segment_semantically(&ctx, &llm, &coarse, &transcript, &signals).await) },
    )
    .await?
    .value;
    if stops_after(&ctx, SEMANTIC).await {
        return Ok(());
    }

    let limits = (
        config.segment.semantic.hard_min_sec,
        config.segment.semantic.hard_max_sec,
    );
    let normalized = run_stage(
        &ctx,
        NORMALIZE,
        (limits, range, &coarse, &semantic.chunks, &transcript),
        |_| true,
        async {
            let chunks = normalize(semantic.chunks.clone(), limits.0, limits.1, &ctx.video_id);
            Ok(StageOutput::done(finalize_chunks(
                chunks,
                &coarse,
                &transcript,
                range,
                &ctx.video_id,
            )))
        },
    )
    .await?
    .value;
    if stops_after(&ctx, NORMALIZE).await {
        return Ok(());
    }

    let ocr_texts = normalized
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            collect_ocr_text(frames_in_range(
                &frame_stage.frames,
                chunk.start_sec,
                chunk.end_sec,
                index + 1 == normalized.len(),
            ))
        })
        .collect::<Vec<_>>();
    let annotated = run_stage(
        &ctx,
        ANNOTATE,
        (&config.llm, &ctx.viewing_intent, &normalized, &ocr_texts),
        |_| true,
        async { Ok(annotate(&ctx, &llm, &normalized, &ocr_texts).await) },
    )
    .await?
    .value;
    if stops_after(&ctx, ANNOTATE).await {
        return Ok(());
    }

    let captions = run_stage(
        &ctx,
        CAPTION,
        (
            config.vision.vlm_adapter,
            &config.vision.vlm_base_url,
            &config.vision.vlm_model,
            config.vision.vlm_max_per_chunk,
            &frame_stage.frames,
            &normalized,
        ),
        |_| true,
        async { Ok(caption_frames(&ctx, &frame_stage.frames, &normalized).await) },
    )
    .await?
    .value;
    if stops_after(&ctx, CAPTION).await {
        return Ok(());
    }

    let grounding = run_stage(
        &ctx,
        GROUND,
        (
            &frame_stage.frames,
            &captions.captions,
            &normalized,
            &transcript,
        ),
        |_| true,
        async {
            Ok(StageOutput::done(ground_chunks(
                &normalized,
                &transcript,
                frame_stage.frames.clone(),
                &captions.captions,
            )))
        },
    )
    .await?
    .value;

    let (source_path, source_hash, degraded_stages) = {
        let manifest = ctx.manifest.lock().await;
        (
            manifest.source_path.clone(),
            manifest.source_hash.clone(),
            manifest
                .degraded_stages()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        )
    };
    let chunks = build_chunks(
        &ctx,
        &ChunkInputs {
            source_path: &source_path,
            source_hash: &source_hash,
            annotated: &annotated.chunks,
            semantic: &semantic.chunks,
            grounding: &grounding,
            transcript_stage: &transcript_stage,
            transcript: &transcript,
            vlm_adapter: &captions.adapter,
        },
    );

    let warnings = ctx
        .storable(signal_warnings)
        .into_iter()
        .chain(frame_stage.ocr_warnings())
        .chain(semantic.warnings)
        .chain(annotated.warnings)
        .chain(captions.warnings)
        .collect::<Vec<_>>();
    let report = render_report(
        &ctx,
        &ReportInputs {
            duration_sec: media.duration_sec,
            range,
            frame_stage: &frame_stage,
            frames: &grounding.frames,
            transcript_stage: &transcript_stage,
            transcript: &transcript,
            chunks: &chunks,
            segmentation_engine: &semantic.engine,
            annotation_engine: &annotated.engine,
            caption_adapter: &captions.adapter,
            warnings: &warnings,
            degraded_stages: &degraded_stages,
        },
    );

    let index = OutputIndex {
        video_id: ctx.video_id.clone(),
        total_chunks: chunks.len(),
        total_duration_sec: media.duration_sec,
        chunks_file: format!("{}.chunks.jsonl", ctx.video_id),
        markdown_file: markdown_file_name(&ctx.video_id),
        report_file: Some(REPORT_FILE.to_string()),
        viewer_file: Some(VIEWER_FILE.to_string()),
    };
    let index_file = format!("{}.index.json", ctx.video_id);
    let outputs = [
        index.chunks_file.as_str(),
        &index.markdown_file,
        REPORT_FILE,
        VIEWER_FILE,
        &index_file,
    ];
    publish(&ctx.out_dir, &outputs, |dir| {
        write_chunks_jsonl(&chunks, &dir.join(&index.chunks_file))?;
        write_markdown(&chunks, &ctx.video_id, &dir.join(&index.markdown_file))?;
        std::fs::write(dir.join(REPORT_FILE), report)?;
        write_viewer(
            &ViewerData::new(&ctx.video_id, media.duration_sec, &source_path, chunks),
            dir,
        )?;
        write_index(&index, &dir.join(&index_file))
    })?;
    // Only now does nothing refer to the images of earlier runs any more.
    if let Err(err) = prune_generations(&ctx.out_dir, &ctx.video_id, &frame_stage.frames) {
        eprintln!("warning: could not delete the images of earlier runs: {err}");
    }
    Ok(())
}

/// Write `files` with `write` into a staging directory, then move them to `out_dir`.
///
/// Running out of disk space or being interrupted while writing leaves the previous results
/// as they were, and no file is ever seen half written.
fn publish(
    out_dir: &Path,
    files: &[&str],
    write: impl FnOnce(&Path) -> Result<(), VidxError>,
) -> Result<(), VidxError> {
    let staging = tempfile::Builder::new()
        .prefix(".publish-")
        .tempdir_in(out_dir)?;
    write(staging.path())?;
    // Catch collisions before replacing even the first file. Each rename stays on
    // one filesystem, with the index last so it never names an unfinished file.
    for file in files {
        let target = out_dir.join(file);
        match std::fs::symlink_metadata(&target) {
            Ok(meta) if !meta.is_file() => {
                return Err(VidxError::Config(format!(
                    "not a regular output file: {}",
                    target.display()
                )));
            }
            Err(err) if err.kind() != std::io::ErrorKind::NotFound => return Err(err.into()),
            _ => {}
        }
    }
    for file in files {
        std::fs::rename(staging.path().join(file), out_dir.join(file))?;
    }
    Ok(())
}

/// Result of a stage that only suggests chunk boundaries: the video can be processed without
/// it, but the failure is reported and retried.
fn boundary_signal<T>(
    detected: Result<Vec<T>, VidxError>,
    warnings: &mut Vec<String>,
) -> Result<StageOutput<Vec<T>>, VidxError> {
    match detected {
        Ok(value) => Ok(StageOutput::done(value)),
        Err(VidxError::Media(problem)) => {
            eprintln!("warning: {problem}; continuing without it");
            warnings.push(problem);
            Ok(StageOutput {
                value: Vec::new(),
                degraded: true,
            })
        }
        Err(err) => Err(err),
    }
}

/// Transcribe and label speakers. Both models are gone when this returns.
async fn transcribe(
    ctx: &JobContext,
    audio_path: &Path,
    has_audio: bool,
) -> Result<TranscriptStageArtifact, VidxError> {
    // Part of the key, so that adding or editing a subtitle file takes effect.
    let sidecar = load_sidecar_transcript(&ctx.source_path)
        .ok()
        .flatten()
        .map(|sidecar| sidecar.timeline);
    let run = run_stage(
        ctx,
        ASR,
        (&ctx.config.asr, has_audio, sidecar),
        |_| true,
        async {
            let artifact = resolve_transcript_stage(ctx, audio_path, has_audio).await;
            let artifact = storable(ctx, label_speakers(ctx, audio_path, artifact).await);
            Ok(StageOutput {
                degraded: asr_should_be_retried(&artifact),
                value: artifact,
            })
        },
    )
    .await?;
    let mut artifact = run.value;
    if may_update(ctx, ASR) {
        // Retry labelling alone; transcribing again would cost far more.
        if run.cached && artifact.diarization == DiarizationStatus::Failed {
            artifact = storable(ctx, label_speakers(ctx, audio_path, artifact).await);
            rewrite_artifact(ctx, ASR, &artifact).await?;
        }
        let degraded = artifact.degraded || artifact.diarization == DiarizationStatus::Failed;
        mark_degraded(ctx, ASR, degraded).await?;
    }
    Ok(artifact)
}

/// `--from` promises that earlier stages stay as they are.
fn may_update(ctx: &JobContext, index: usize) -> bool {
    ctx.from_stage.is_none_or(|from| index >= from)
}

fn clip_segments(segments: Vec<CoarseSegment>, range: ProcessingRange) -> Vec<CoarseSegment> {
    segments
        .into_iter()
        .map(|segment| CoarseSegment {
            start_sec: segment.start_sec.max(range.start_sec),
            end_sec: segment.end_sec.min(range.end_sec),
            ..segment
        })
        .filter(|segment| segment.end_sec > segment.start_sec)
        .enumerate()
        .map(|(index, segment)| CoarseSegment { index, ..segment })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{job_context, offline_config};
    use std::process::Command;
    use vidx_core::{Chunk, FrameDetail, TimeRange};
    use vidx_output::read_chunks_jsonl;

    /// 24 s of three differently coloured 8 s screens with sound, and matching subtitles.
    fn synthetic_video(dir: &Path) -> Option<std::path::PathBuf> {
        let video = dir.join("clip.mp4");
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=10:d=8"])
            .args(["-f", "lavfi", "-i", "color=c=white:s=320x240:r=10:d=8"])
            .args(["-f", "lavfi", "-i", "smptebars=s=320x240:r=10:d=8"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=24"])
            .args(["-filter_complex", "[0][1][2]concat=n=3:v=1[v]"])
            .args(["-map", "[v]", "-map", "3:a", "-pix_fmt", "yuv420p"])
            .arg(&video)
            .status();
        if matches!(&status, Err(err) if err.kind() == std::io::ErrorKind::NotFound) {
            return None;
        }
        assert!(
            status.unwrap().success(),
            "ffmpeg failed to encode the test video"
        );
        std::fs::write(
            dir.join("clip.srt"),
            "1\n00:00:01,000 --> 00:00:05,000\nまず、この画面を見てください。\n\n\
             2\n00:00:07,000 --> 00:00:10,000\nここで保存ボタンをクリックします。\n\n\
             3\n00:00:17,000 --> 00:00:23,900\nFinally, the result appears here.\n",
        )
        .unwrap();
        Some(video)
    }

    fn context(dir: &Path, video: std::path::PathBuf) -> JobContext {
        job_context(video, dir.join("out"), offline_config())
    }

    fn chunks(ctx: &JobContext) -> Vec<Chunk> {
        read_chunks_jsonl(&ctx.out_dir.join("test_video.chunks.jsonl")).unwrap()
    }

    fn modified(ctx: &JobContext, name: &str) -> std::time::SystemTime {
        std::fs::metadata(ctx.out_dir.join(name))
            .unwrap()
            .modified()
            .unwrap()
    }

    #[test]
    fn test_clip_segments_drops_outside_and_renumbers() {
        let segment = |index: usize, start_sec: f64, end_sec: f64| CoarseSegment {
            index,
            start_sec,
            end_sec,
            transcript_text: String::new(),
        };
        let clipped = clip_segments(
            vec![segment(0, 0.0, 10.0), segment(1, 10.0, 20.0)],
            ProcessingRange {
                start_sec: 12.0,
                end_sec: 18.0,
            },
        );
        assert_eq!(clipped.len(), 1);
        assert_eq!(
            (clipped[0].index, clipped[0].start_sec, clipped[0].end_sec),
            (0, 12.0, 18.0)
        );
    }

    #[tokio::test]
    async fn test_run_pipeline_grounds_speech_and_writes_all_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();

        for name in [
            "test_video.md",
            "report.md",
            "viewer.html",
            "test_video.index.json",
        ] {
            assert!(ctx.out_dir.join(name).is_file(), "{name}");
        }
        let chunks = chunks(&ctx);
        let duration = chunks.last().unwrap().end_sec;
        assert!(duration <= 24.2);
        assert!(chunks.iter().all(|chunk| chunk.modality_flags.has_visual));
        for image in chunks.iter().flat_map(|chunk| &chunk.image_refs) {
            assert!(ctx.out_dir.join(&image.path).is_file(), "{}", image.path);
        }

        let steps = chunks
            .iter()
            .flat_map(|chunk| &chunk.grounded_steps)
            .collect::<Vec<_>>();
        assert_eq!(steps.len(), 3);
        // The click is announced at 7 s; the screen it leads to appears at 8 s.
        let click = steps
            .iter()
            .find(|step| step.transcript.contains("クリック"))
            .unwrap();
        assert!(click.frame_at_sec.unwrap() >= 8.0, "{click:?}");
        assert!(!click.deictic_cues.is_empty());
    }

    #[tokio::test]
    async fn test_run_pipeline_second_run_hits_cache_and_settings_invalidate_selectively() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();
        let frames_before = modified(&ctx, "stage5_frames.json");
        let semantic_before = modified(&ctx, "stage7_semantic.json");
        let first = chunks(&ctx);

        run_pipeline(ctx.clone()).await.unwrap();
        assert_eq!(modified(&ctx, "stage5_frames.json"), frames_before);
        assert_eq!(modified(&ctx, "stage7_semantic.json"), semantic_before);
        assert_eq!(chunks(&ctx)[0].transcript, first[0].transcript);

        ctx.config.segment.semantic.target_max_sec += 1.0;
        run_pipeline(ctx.clone()).await.unwrap();
        assert_eq!(modified(&ctx, "stage5_frames.json"), frames_before);
        assert_ne!(modified(&ctx, "stage7_semantic.json"), semantic_before);

        std::fs::write(
            dir.path().join("clip.srt"),
            "1\n00:00:01,000 --> 00:00:05,000\nedited subtitle\n",
        )
        .unwrap();
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(chunks(&ctx)[0].transcript.contains("edited subtitle"));
    }

    #[tokio::test]
    async fn test_run_pipeline_honors_to_and_from_stage() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        ctx.to_stage = Some(SCENE);
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(ctx.out_dir.join("stage4_scene.json").is_file());
        assert!(!ctx.out_dir.join("stage5_frames.json").exists());
        assert!(!ctx.out_dir.join("report.md").exists());

        ctx.to_stage = None;
        ctx.from_stage = Some(SEMANTIC);
        let error = run_pipeline(ctx.clone()).await.unwrap_err();
        assert!(error.to_string().contains("--from needs a finished"));

        let scene_before = modified(&ctx, "stage4_scene.json");
        ctx.from_stage = Some(FRAMES);
        run_pipeline(ctx.clone()).await.unwrap();
        assert_eq!(modified(&ctx, "stage4_scene.json"), scene_before);
        assert!(!chunks(&ctx).is_empty());
    }

    #[tokio::test]
    async fn test_run_pipeline_focus_range_and_details_stay_within_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        for detail in [
            FrameDetail::Transcript,
            FrameDetail::Efficient,
            FrameDetail::Complete,
        ] {
            let mut ctx = context(dir.path(), video.clone());
            ctx.config.frames.detail = detail;
            ctx.time_range = Some(TimeRange {
                start_sec: 6.0,
                end_sec: Some(20.0),
            });
            ctx.cue_timestamps = vec![12.0, 23.0];
            run_pipeline(ctx.clone()).await.unwrap();

            let chunks = chunks(&ctx);
            assert_eq!(chunks[0].start_sec, 6.0);
            assert_eq!(chunks.last().unwrap().end_sec, 20.0);
            let images = chunks
                .iter()
                .flat_map(|chunk| &chunk.image_refs)
                .collect::<Vec<_>>();
            assert!(images.iter().any(|image| image.at_sec == 12.0));
            assert!(
                images
                    .iter()
                    .all(|image| (6.0..=20.0).contains(&image.at_sec))
            );
            for step in chunks.iter().flat_map(|chunk| &chunk.grounded_steps) {
                assert!(step.start_sec >= 6.0 && step.end_sec <= 20.0);
                assert!(step.start_sec < step.end_sec);
            }
        }
    }

    #[tokio::test]
    async fn test_partial_frame_rerun_never_mixes_old_results_with_new_images() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();
        let caption_before = modified(&ctx, "stage10_caption.json");

        // Same frames at the same times, so only the image contents change.
        ctx.config.vision.max_width = 160;
        ctx.from_stage = Some(FRAMES);
        ctx.to_stage = Some(FRAMES);
        run_pipeline(ctx.clone()).await.unwrap();

        ctx.to_stage = None;
        ctx.from_stage = Some(GROUND);
        let error = run_pipeline(ctx.clone()).await.unwrap_err().to_string();
        assert!(error.contains("made from older results"), "{error}");
        assert_eq!(modified(&ctx, "stage10_caption.json"), caption_before);

        ctx.from_stage = None;
        run_pipeline(ctx.clone()).await.unwrap();
        assert_ne!(modified(&ctx, "stage10_caption.json"), caption_before);
    }

    /// Paths of all images that the viewer and the chunks refer to.
    fn published_images(ctx: &JobContext) -> Vec<std::path::PathBuf> {
        let viewer = std::fs::read_to_string(ctx.out_dir.join("viewer.html")).unwrap();
        let chunks = chunks(ctx);
        let images = chunks
            .iter()
            .flat_map(|chunk| &chunk.image_refs)
            .inspect(|image| assert!(viewer.contains(&image.path), "{}", image.path))
            .map(|image| ctx.out_dir.join(&image.path))
            .collect::<Vec<_>>();
        assert!(!images.is_empty());
        images
    }

    #[tokio::test]
    async fn test_partial_frame_rerun_keeps_published_images_until_outputs_are_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();
        let old = published_images(&ctx)
            .into_iter()
            .map(|path| (std::fs::read(&path).unwrap(), path))
            .collect::<Vec<_>>();
        let generations = || {
            std::fs::read_dir(ctx.out_dir.join("images/test_video"))
                .unwrap()
                .count()
        };
        assert_eq!(generations(), 1);

        let mut partial = ctx.clone();
        partial.config.vision.max_width = 160;
        partial.from_stage = Some(FRAMES);
        partial.to_stage = Some(FRAMES);
        run_pipeline(partial).await.unwrap();
        assert_eq!(generations(), 2);
        for (content, path) in &old {
            assert_eq!(&std::fs::read(path).unwrap(), content);
        }

        ctx.config.vision.max_width = 160;
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(old.iter().all(|(_, path)| !path.exists()));
        assert!(published_images(&ctx).iter().all(|path| path.is_file()));
        let count = std::fs::read_dir(ctx.out_dir.join("images/test_video"))
            .unwrap()
            .count();
        assert_eq!(count, 1);
    }

    /// Tesseract that fails on the first image it is given, and works once `fixed` exists.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_partial_ocr_failure_is_degraded_in_manifest_and_report_and_retried_alone() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let tesseract = dir.path().join("tesseract");
        std::fs::write(
            &tesseract,
            format!(
                "#!/bin/sh\ncase \"$1\" in --version) exit 0 ;; --list-langs) echo eng; exit 0 ;; esac\n\
                 cd '{}'\n\
                 if [ ! -e fixed ] && [ ! -e failed ]; then\n\
                 touch failed; echo \"bad image in $PWD/out/images\" >&2; exit 1; fi\n\
                 echo Settings\n",
                dir.path().display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&tesseract, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut ctx = context(dir.path(), video);
        ctx.config.vision.ocr_adapter = vidx_core::OcrAdapterKind::Tesseract;
        ctx.config.vision.tesseract_path = tesseract.to_string_lossy().to_string();
        run_pipeline(ctx.clone()).await.unwrap();

        assert!(ctx.manifest.lock().await.stages["stage5_frames"].degraded);
        let read = |name: &str| std::fs::read_to_string(ctx.out_dir.join(name)).unwrap();
        let report = read("report.md");
        assert!(
            report.contains("- Degraded stages: stage5_frames"),
            "{report}"
        );
        assert!(report.contains("tesseract failed for 1 of"), "{report}");
        let artifact = read("stage5_frames.json");
        assert!(artifact.contains("\"failed_images\": 1"), "{artifact}");
        assert!(artifact.contains("bad image in ./images"), "{artifact}");
        assert!(!artifact.contains(&*ctx.out_dir.to_string_lossy()));

        let image = published_images(&ctx).remove(0);
        let extracted = std::fs::metadata(&image).unwrap().modified().unwrap();
        std::fs::write(dir.path().join("fixed"), "").unwrap();
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(!ctx.manifest.lock().await.stages["stage5_frames"].degraded);
        assert!(read("report.md").contains("- Processing path: primary"));
        assert!(read("stage5_frames.json").contains("\"failed_images\": 0"));
        assert_eq!(
            std::fs::metadata(&image).unwrap().modified().unwrap(),
            extracted,
            "frames are not extracted again"
        );
    }

    #[tokio::test]
    async fn test_moved_output_directory_stays_cached_and_holds_no_absolute_paths() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();
        let out = ctx.out_dir.to_string_lossy().to_string();
        for entry in std::fs::read_dir(&ctx.out_dir).unwrap().flatten() {
            if entry.path().extension().is_some_and(|ext| ext == "json") {
                let text = std::fs::read_to_string(entry.path()).unwrap();
                assert!(!text.contains(&out), "{}", entry.path().display());
            }
        }
        let audio = std::fs::read_to_string(ctx.out_dir.join("stage1_audio.json")).unwrap();
        assert!(audio.contains("\"audio/audio.wav\""), "{audio}");

        let before = modified(&ctx, "stage1_audio.json");
        let moved = dir.path().join("moved");
        std::fs::rename(&ctx.out_dir, &moved).unwrap();
        ctx.out_dir = moved;
        run_pipeline(ctx.clone()).await.unwrap();
        assert_eq!(modified(&ctx, "stage1_audio.json"), before);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_failed_scan_is_reported_degraded_and_retried() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        // Only the settle-frame scan asks for raw video.
        let ffmpeg = dir.path().join("ffmpeg-without-scan");
        std::fs::write(
            &ffmpeg,
            format!(
                "#!/bin/sh\ncase \"$*\" in *rawvideo*) head -c {} /dev/zero; echo 'incomplete scan' >&2; exit 1 ;; esac\n\
                 exec ffmpeg \"$@\"\n",
                vidx_media::visual_scan::SCAN_WIDTH * vidx_media::visual_scan::SCAN_HEIGHT
            ),
        )
        .unwrap();
        std::fs::set_permissions(&ffmpeg, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut ctx = context(dir.path(), video);
        let report =
            |ctx: &JobContext| std::fs::read_to_string(ctx.out_dir.join("report.md")).unwrap();

        let working = ctx.config.media.ffmpeg_path.clone();
        ctx.config.media.ffmpeg_path = ffmpeg.to_string_lossy().to_string();
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(ctx.manifest.lock().await.stages["stage5_frames"].degraded);
        let text = report(&ctx);
        assert!(text.contains("- Processing path: degraded"), "{text}");
        assert!(text.contains("- Degraded stages: stage5_frames"), "{text}");
        assert!(text.contains("settle-frame scan failed"), "{text}");
        assert!(text.contains("incomplete scan"), "{text}");

        // Nothing but the cause of the failure changed, and that is not part of the key.
        ctx.config.media.ffmpeg_path = working;
        run_pipeline(ctx.clone()).await.unwrap();
        assert!(!ctx.manifest.lock().await.stages["stage5_frames"].degraded);
        let text = report(&ctx);
        assert!(text.contains("- Processing path: primary"), "{text}");
        assert!(text.contains("- Engine: settle_scan"), "{text}");
    }

    #[tokio::test]
    async fn test_video_named_report_keeps_its_chunk_document() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        ctx.video_id = "Report".to_string();

        run_pipeline(ctx.clone()).await.unwrap();

        let read = |name: &str| std::fs::read_to_string(ctx.out_dir.join(name)).unwrap();
        let index: OutputIndex = serde_json::from_str(&read("Report.index.json")).unwrap();
        assert!(read(&index.markdown_file).starts_with("# Video Analysis: Report"));
        assert!(read("report.md").contains("- Processing path:"));
    }

    #[test]
    fn test_publication_preserves_unrelated_directories() {
        let dir = tempfile::tempdir().unwrap();
        let other = dir.path().join(".publish");
        std::fs::create_dir(&other).unwrap();
        std::fs::write(other.join("keep"), "mine").unwrap();
        publish(dir.path(), &["a"], |staging| {
            std::fs::write(staging.join("a"), "new")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(other.join("keep")).unwrap(), b"mine");
    }

    #[test]
    fn test_publication_leaves_old_outputs_if_a_later_target_is_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("a");
        std::fs::write(&first, "previous").unwrap();
        std::fs::create_dir(dir.path().join("b")).unwrap();
        let result = publish(dir.path(), &["a", "b"], |staging| {
            std::fs::write(staging.join("a"), "new")?;
            std::fs::write(staging.join("b"), "new")?;
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(first).unwrap(), b"previous");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_outputs_are_replaced_as_whole_files() {
        use std::io::Read;

        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let ctx = context(dir.path(), video);
        run_pipeline(ctx.clone()).await.unwrap();
        let names = [
            "test_video.chunks.jsonl",
            "test_video.md",
            "report.md",
            "viewer.html",
            "test_video.index.json",
        ];
        let before = names.map(|name| {
            let path = ctx.out_dir.join(name);
            (
                std::fs::read(&path).unwrap(),
                std::fs::File::open(path).unwrap(),
            )
        });

        std::fs::write(
            dir.path().join("clip.srt"),
            "1\n00:00:01,000 --> 00:00:05,000\nedited subtitle\n",
        )
        .unwrap();
        run_pipeline(ctx.clone()).await.unwrap();

        // Whoever is still reading the previous files sees them unchanged and complete.
        for (content, mut file) in before {
            let mut now = Vec::new();
            file.read_to_end(&mut now).unwrap();
            assert!(now == content);
        }
        assert!(!std::fs::read_dir(&ctx.out_dir).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".publish")
        }));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_failed_detection_degrades_the_run_and_is_retried() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: ffmpeg not available");
            return;
        };
        let mut ctx = context(dir.path(), video);
        let broken = dir.path().join("ffmpeg");
        std::fs::write(
            &broken,
            "#!/bin/sh\ncase \"$*\" in *silencedetect*|*showinfo*) echo 'broken stream' >&2; exit 1 ;; esac\n\
             exec ffmpeg \"$@\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&broken, std::fs::Permissions::from_mode(0o755)).unwrap();
        ctx.config.media.ffmpeg_path = broken.to_string_lossy().to_string();
        run_pipeline(ctx.clone()).await.unwrap();

        let report = || std::fs::read_to_string(ctx.out_dir.join("report.md")).unwrap();
        assert!(report().contains("- Processing path: degraded"));
        assert!(report().contains("stage3_silence") && report().contains("stage4_scene"));
        assert!(report().contains("broken stream"));

        ctx.config.media.ffmpeg_path = "ffmpeg".to_string();
        run_pipeline(ctx.clone()).await.unwrap();
        let report = std::fs::read_to_string(ctx.out_dir.join("report.md")).unwrap();
        assert!(report.contains("- Processing path: primary"), "{report}");
    }

    #[tokio::test]
    async fn test_unavailable_end_cue_reports_the_replacement_time() {
        let dir = tempfile::tempdir().unwrap();
        let Some(video) = synthetic_video(dir.path()) else {
            eprintln!("skipped: needs ffmpeg to encode a 10 fps sample");
            return;
        };
        let mut ctx = context(dir.path(), video);
        ctx.config.frames.detail = FrameDetail::Transcript;
        ctx.cue_timestamps = vec![23.8, 24.0];
        run_pipeline(ctx.clone()).await.unwrap();

        let stage: FrameStageArtifact =
            serde_json::from_slice(&std::fs::read(ctx.out_dir.join("stage5_frames.json")).unwrap())
                .unwrap();
        let times = stage
            .frames
            .iter()
            .map(|frame| frame.at_sec)
            .collect::<Vec<_>>();
        assert_eq!(times, [23.8, 23.9]);
        assert!(stage.selection.fallback);
        let report = std::fs::read_to_string(ctx.out_dir.join("report.md")).unwrap();
        assert!(report.contains("Processing path: degraded"), "{report}");
        assert!(
            report.contains("no frame at 24.000s, used 23.900s"),
            "{report}"
        );
    }

    #[tokio::test]
    async fn test_sound_that_outlasts_the_picture_does_not_stop_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("clip.mp4");
        let encoded = Command::new("ffmpeg")
            .args(["-v", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=10:d=4"])
            .args(["-f", "lavfi", "-i", "sine=duration=40"])
            .args(["-pix_fmt", "yuv420p"])
            .arg(&video)
            .status();
        if matches!(&encoded, Err(err) if err.kind() == std::io::ErrorKind::NotFound) {
            eprintln!("skipped: install ffmpeg to encode the test video");
            return;
        }
        assert!(
            encoded.unwrap().success(),
            "ffmpeg failed to encode the test video"
        );
        std::fs::write(
            dir.path().join("clip.srt"),
            "1\n00:00:01,000 --> 00:00:03,000\nOpen the menu.\n",
        )
        .unwrap();
        let mut ctx = context(dir.path(), video);
        ctx.cue_timestamps = vec![2.0, 30.0];

        run_pipeline(ctx.clone()).await.unwrap();

        assert!(chunks(&ctx)[0].modality_flags.has_visual);
        let report = std::fs::read_to_string(ctx.out_dir.join("report.md")).unwrap();
        assert!(
            report.contains("- Cue frames: 1 pinned, 1 dropped"),
            "{report}"
        );
    }
}
