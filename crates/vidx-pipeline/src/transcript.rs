//! Transcript acquisition (subtitles, then ASR) and speaker labelling.

use std::path::Path;
use vidx_asr::{
    AsrAdapter, SpeakerDiarizer, attribute_speakers, load_sidecar_transcript, parse_vtt,
    select_asr_adapter, select_diarizer, speaker_turns,
};
use vidx_core::{TranscriptSegment, TranscriptTimeline, VidxError};
use vidx_media::extract_embedded_subtitle;

use crate::artifacts::{
    DiarizationStatus, ProcessingRange, TranscriptStageArtifact, relative_message, stored_path,
};
use crate::stage::JobContext;

/// Prefix of warnings about speaker labelling.
pub(crate) const DIARIZATION_WARNING: &str = "speaker diarization unavailable";

/// Produce the transcript of the whole source: sidecar file, embedded subtitles, or ASR.
///
/// The ASR model is dropped when this returns, before diarization or any VLM/LLM loads, so
/// the models never share an 8 GB GPU.
pub(crate) async fn resolve_transcript_stage(
    ctx: &JobContext,
    audio_path: &Path,
    has_audio: bool,
) -> TranscriptStageArtifact {
    let mut warnings = Vec::new();

    match load_sidecar_transcript(&ctx.source_path) {
        Ok(Some(sidecar)) if !sidecar.timeline.segments.is_empty() => {
            return available(
                sidecar.timeline,
                format!("sidecar_{}", sidecar.format),
                stored_path(&ctx.out_dir, &sidecar.path),
                warnings,
            );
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
                return available(
                    timeline,
                    "embedded_vtt".to_string(),
                    stored_path(&ctx.out_dir, &embedded_path),
                    warnings,
                );
            }
            Ok(_) => {
                warnings.push("embedded subtitle stream contained no transcript cues".to_string())
            }
            Err(err) => warnings.push(format!("embedded subtitle parse/read failed: {err}")),
        },
        Err(err) => warnings.push(format!("embedded subtitle unavailable: {err}")),
    }

    if !has_audio {
        return unavailable("no_audio".to_string(), warnings);
    }
    if !audio_path.exists() {
        return unavailable("audio_extract_missing".to_string(), warnings);
    }

    let selected = match select_asr_adapter(&ctx.config.asr, &ctx.config.secrets).await {
        Ok(selected) => selected,
        Err(err) => return asr_unavailable(err, warnings),
    };
    let source = format!("asr_{}", selected.kind.as_str());
    transcribe(ctx, selected.adapter.as_ref(), source, audio_path, warnings).await
}

async fn transcribe(
    ctx: &JobContext,
    adapter: &dyn AsrAdapter,
    source: String,
    audio_path: &Path,
    mut warnings: Vec<String>,
) -> TranscriptStageArtifact {
    let timeline = match adapter.transcribe(audio_path).await {
        Ok(timeline) => timeline,
        Err(err) => return asr_unavailable(err, warnings),
    };
    let problems = adapter.take_warnings();
    let empty = timeline.segments.is_empty();
    let degraded = empty || !problems.is_empty();
    warnings.extend(problems);
    TranscriptStageArtifact {
        unavailable_reason: empty.then(|| "asr_returned_empty_transcript".to_string()),
        degraded,
        ..available(
            timeline,
            source,
            stored_path(&ctx.out_dir, audio_path),
            warnings,
        )
    }
}

fn asr_unavailable(err: VidxError, warnings: Vec<String>) -> TranscriptStageArtifact {
    let reason = match err {
        VidxError::ToolNotFound(message) => format!("asr_tool_missing: {message}"),
        err => format!("asr_failed: {err}"),
    };
    unavailable(reason, warnings)
}

fn available(
    timeline: TranscriptTimeline,
    source: String,
    source_path: String,
    warnings: Vec<String>,
) -> TranscriptStageArtifact {
    TranscriptStageArtifact {
        timeline,
        source,
        source_path: Some(source_path),
        unavailable_reason: None,
        degraded: false,
        warnings,
        diarization: DiarizationStatus::Off,
        speaker_turns: Vec::new(),
    }
}

fn unavailable(reason: String, warnings: Vec<String>) -> TranscriptStageArtifact {
    TranscriptStageArtifact {
        timeline: TranscriptTimeline { segments: vec![] },
        source: "none".to_string(),
        source_path: None,
        unavailable_reason: Some(reason),
        degraded: true,
        warnings,
        diarization: DiarizationStatus::Off,
        speaker_turns: Vec::new(),
    }
}

/// `artifact` as it may be stored: no message tells where the output directory is.
pub(crate) fn storable(
    ctx: &JobContext,
    artifact: TranscriptStageArtifact,
) -> TranscriptStageArtifact {
    TranscriptStageArtifact {
        unavailable_reason: artifact
            .unavailable_reason
            .map(|reason| relative_message(&ctx.out_dir, &reason)),
        warnings: ctx.storable(artifact.warnings),
        ..artifact
    }
}

/// Whether an earlier transcript failed for a reason that may have been fixed since.
///
/// A transcript computed on the CPU because the GPU failed is complete. It counts as
/// degraded in the report, but repeating hours of work on every run would be worse.
pub(crate) fn asr_should_be_retried(artifact: &TranscriptStageArtifact) -> bool {
    artifact
        .unavailable_reason
        .as_deref()
        .is_some_and(|reason| {
            reason.starts_with("asr_tool_missing")
                || reason.starts_with("asr_failed")
                || reason == "audio_extract_missing"
        })
}

/// Label speakers if `asr.diarize` is on and the transcript has none yet.
///
/// Failure never costs the transcript: it stays unlabelled and a warning records why.
pub(crate) async fn label_speakers(
    ctx: &JobContext,
    audio_path: &Path,
    artifact: TranscriptStageArtifact,
) -> TranscriptStageArtifact {
    let has_speech = !artifact.timeline.segments.is_empty();
    if has_speakers(&artifact.timeline) {
        return TranscriptStageArtifact {
            speaker_turns: speaker_turns(&artifact.timeline.segments),
            diarization: DiarizationStatus::FromTranscript,
            ..artifact
        };
    }
    if !ctx.config.asr.diarize || !has_speech || !audio_path.exists() {
        return artifact;
    }
    match select_diarizer(&ctx.config.asr).await {
        Ok(Some(diarizer)) => apply_diarizer(diarizer.as_ref(), audio_path, artifact).await,
        Ok(None) => artifact,
        Err(err) => diarization_failed(artifact, &err),
    }
}

async fn apply_diarizer(
    diarizer: &dyn SpeakerDiarizer,
    audio_path: &Path,
    mut artifact: TranscriptStageArtifact,
) -> TranscriptStageArtifact {
    match diarizer.diarize(audio_path).await {
        Ok(segments) => {
            artifact
                .warnings
                .retain(|warning| !warning.starts_with(DIARIZATION_WARNING));
            let problems = diarizer.take_warnings();
            artifact.degraded |= !problems.is_empty();
            artifact.warnings.extend(
                problems
                    .into_iter()
                    .map(|problem| format!("speaker diarization: {problem}")),
            );
            let (timeline, turns) = attribute_speakers(artifact.timeline, &segments);
            TranscriptStageArtifact {
                timeline,
                speaker_turns: turns,
                diarization: DiarizationStatus::Applied,
                ..artifact
            }
        }
        Err(err) => diarization_failed(artifact, &err),
    }
}

fn diarization_failed(
    mut artifact: TranscriptStageArtifact,
    err: &VidxError,
) -> TranscriptStageArtifact {
    let warning = format!("{DIARIZATION_WARNING}: {err}");
    eprintln!("warning: {warning}");
    artifact
        .warnings
        .retain(|warning| !warning.starts_with(DIARIZATION_WARNING));
    artifact.warnings.push(warning);
    artifact.diarization = DiarizationStatus::Failed;
    artifact
}

fn has_speakers(timeline: &TranscriptTimeline) -> bool {
    timeline.segments.iter().any(|segment| {
        segment.speaker.is_some() || segment.words.iter().any(|word| word.speaker.is_some())
    })
}

/// Restrict a transcript to `range`; no segment or word extends past it.
pub(crate) fn filter_transcript_timeline(
    timeline: &TranscriptTimeline,
    range: ProcessingRange,
) -> TranscriptTimeline {
    TranscriptTimeline {
        segments: timeline
            .segments
            .iter()
            .filter_map(|segment| segment.clip_to(range.start_sec, range.end_sec))
            .map(|segment| clamp_segment(segment, range))
            .filter(|segment| segment.end_sec > segment.start_sec)
            .collect(),
    }
}

/// ASR timings can overshoot the end of the file by a fraction of a second.
fn clamp_segment(mut segment: TranscriptSegment, range: ProcessingRange) -> TranscriptSegment {
    let clamp = |at_sec: f64| at_sec.clamp(range.start_sec, range.end_sec);
    segment.start_sec = clamp(segment.start_sec);
    segment.end_sec = clamp(segment.end_sec);
    for word in &mut segment.words {
        word.start_sec = clamp(word.start_sec);
        word.end_sec = clamp(word.end_sec);
    }
    segment
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{job_context, offline_config};
    use async_trait::async_trait;
    use std::path::PathBuf;
    use vidx_asr::GPU_FALLBACK_WARNING;
    use vidx_core::{AsrAdapterKind, Config, SpeakerSegment, TranscriptWord};

    fn context(source: PathBuf, out_dir: &Path, mut config: Config) -> JobContext {
        config.media.ffmpeg_path = "nonexistent_ffmpeg".to_string();
        job_context(source, out_dir.to_path_buf(), config)
    }

    fn timeline(segments: Vec<TranscriptSegment>) -> TranscriptTimeline {
        TranscriptTimeline { segments }
    }

    #[test]
    fn test_filter_transcript_timeline_clamps_to_focus_range() {
        let timeline = timeline(vec![
            TranscriptSegment::new(0.0, 10.0, "before"),
            TranscriptSegment::new(20.0, 30.0, "inside"),
            TranscriptSegment::new(35.0, 50.0, "overlap"),
        ]);

        let filtered = filter_transcript_timeline(
            &timeline,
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
    fn test_filter_transcript_timeline_clamps_words_past_media_end() {
        let mut segment = TranscriptSegment::new(8.0, 10.6, "almost done");
        segment.words = [("almost", 8.0, 9.0), ("done", 9.2, 10.6)]
            .map(|(word, start_sec, end_sec)| TranscriptWord {
                word: word.to_string(),
                start_sec,
                end_sec,
                confidence: None,
                speaker: None,
            })
            .to_vec();
        let filtered = filter_transcript_timeline(
            &timeline(vec![segment]),
            ProcessingRange {
                start_sec: 0.0,
                end_sec: 10.0,
            },
        );
        assert_eq!(filtered.segments[0].end_sec, 10.0);
        assert_eq!(filtered.segments[0].words[1].end_sec, 10.0);
        assert_eq!(filtered.segments[0].text, "almost done");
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
        let ctx = context(video_path, temp_dir.path(), offline_config());

        let artifact = resolve_transcript_stage(&ctx, &audio_path, true).await;

        assert_eq!(artifact.source, "sidecar_srt");
        assert_eq!(artifact.source_path.as_deref(), Some("sample.srt"));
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
        let ctx = context(video_path, temp_dir.path(), offline_config());

        let artifact = resolve_transcript_stage(&ctx, &audio_path, false).await;

        assert_eq!(artifact.source, "none");
        assert_eq!(artifact.unavailable_reason.as_deref(), Some("no_audio"));
        assert!(artifact.degraded);
        assert!(!asr_should_be_retried(&artifact));
        assert!(artifact.timeline.segments.is_empty());
    }

    #[tokio::test]
    async fn test_resolve_transcript_stage_reports_asr_tool_missing() {
        let temp_dir = tempfile::tempdir().unwrap();
        let video_path = temp_dir.path().join("sample.mp4");
        let audio_path = temp_dir.path().join("audio.wav");
        std::fs::write(&video_path, b"video").unwrap();
        std::fs::write(&audio_path, b"audio").unwrap();
        let mut config = offline_config();
        config.asr.adapter = AsrAdapterKind::WhisperCpp;
        config.asr.whisper_cpp.binary_path = "nonexistent_whisper".to_string();
        let ctx = context(video_path, temp_dir.path(), config);

        let artifact = resolve_transcript_stage(&ctx, &audio_path, true).await;

        assert_eq!(artifact.source, "none");
        assert!(
            artifact
                .unavailable_reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("asr_tool_missing:"))
        );
        assert!(artifact.degraded);
        assert!(asr_should_be_retried(&artifact));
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

        let mut config = offline_config();
        config.asr.adapter = AsrAdapterKind::WhisperCpp;
        config.asr.whisper_cpp.binary_path = script_path.to_string_lossy().to_string();
        let ctx = context(video_path, temp_dir.path(), config);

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

    struct FakeDiarizer(Option<Vec<SpeakerSegment>>);

    #[async_trait]
    impl SpeakerDiarizer for FakeDiarizer {
        async fn diarize(&self, _wav_path: &Path) -> Result<Vec<SpeakerSegment>, VidxError> {
            self.0
                .clone()
                .ok_or_else(|| VidxError::Asr("out of memory".to_string()))
        }
    }

    fn transcript(segments: Vec<TranscriptSegment>) -> TranscriptStageArtifact {
        available(
            timeline(segments),
            "asr_cohere".to_string(),
            "audio/audio.wav".to_string(),
            Vec::new(),
        )
    }

    fn dialogue() -> TranscriptStageArtifact {
        transcript(vec![
            TranscriptSegment::new(0.0, 4.0, "question"),
            TranscriptSegment::new(5.0, 9.0, "answer"),
        ])
    }

    fn speaking(speaker: &str, start_sec: f64, end_sec: f64) -> SpeakerSegment {
        SpeakerSegment {
            speaker: speaker.to_string(),
            start_sec,
            end_sec,
        }
    }

    #[tokio::test]
    async fn test_apply_diarizer_labels_segments_and_turns() {
        let diarizer = FakeDiarizer(Some(vec![
            speaking("speaker_0", 0.0, 4.5),
            speaking("speaker_1", 4.8, 9.0),
        ]));
        let artifact = apply_diarizer(&diarizer, Path::new("a.wav"), dialogue()).await;
        assert_eq!(artifact.diarization, DiarizationStatus::Applied);
        assert_eq!(artifact.speaker_turns.len(), 1);
        assert_eq!(artifact.speaker_turns[0].at_sec, 5.0);
        assert_eq!(
            artifact.timeline.segments[1].speaker.as_deref(),
            Some("speaker_1")
        );
    }

    #[tokio::test]
    async fn test_apply_diarizer_failure_keeps_transcript_and_recovers_later() {
        let failed = apply_diarizer(&FakeDiarizer(None), Path::new("a.wav"), dialogue()).await;
        assert_eq!(failed.diarization, DiarizationStatus::Failed);
        assert_eq!(failed.timeline.segments.len(), 2);
        assert!(!failed.degraded);
        assert!(failed.warnings[0].starts_with(DIARIZATION_WARNING));

        let diarizer = FakeDiarizer(Some(vec![speaking("speaker_0", 0.0, 9.0)]));
        let recovered = apply_diarizer(&diarizer, Path::new("a.wav"), failed).await;
        assert_eq!(recovered.diarization, DiarizationStatus::Applied);
        assert!(recovered.warnings.is_empty());
    }

    #[tokio::test]
    async fn test_label_speakers_missing_model_without_download_warns_and_continues() {
        let temp_dir = tempfile::tempdir().unwrap();
        let audio_path = temp_dir.path().join("audio.wav");
        std::fs::write(&audio_path, b"audio").unwrap();
        let mut config = offline_config();
        config.asr.diarize = true;
        config.asr.diarize_model = "/nonexistent/diarizer.onnx".to_string();
        let ctx = context(PathBuf::from("a.mp4"), temp_dir.path(), config);

        let artifact = label_speakers(&ctx, &audio_path, dialogue()).await;

        assert_eq!(artifact.diarization, DiarizationStatus::Failed);
        assert_eq!(artifact.timeline.segments[0].text, "question");
        assert!(artifact.warnings[0].contains("diarizer.onnx"));
    }

    #[tokio::test]
    async fn test_label_speakers_keeps_labels_from_multitalker_asr() {
        let temp_dir = tempfile::tempdir().unwrap();
        let mut config = offline_config();
        config.asr.diarize = true;
        config.asr.diarize_model = "/nonexistent/diarizer.onnx".to_string();
        let ctx = context(PathBuf::from("a.mp4"), temp_dir.path(), config);
        let mut labelled = dialogue();
        for (index, segment) in labelled.timeline.segments.iter_mut().enumerate() {
            segment.speaker = Some(format!("speaker_{index}"));
        }

        let artifact = label_speakers(&ctx, Path::new("a.wav"), labelled).await;

        assert_eq!(artifact.diarization, DiarizationStatus::FromTranscript);
        assert_eq!(artifact.speaker_turns.len(), 1);
        assert!(artifact.warnings.is_empty());
    }

    #[tokio::test]
    async fn test_storable_hides_the_output_directory_in_warnings_and_reason() {
        let temp_dir = tempfile::tempdir().unwrap();
        let out_dir = temp_dir.path().join("out");
        std::fs::create_dir(&out_dir).unwrap();
        let canonical = out_dir.canonicalize().unwrap();
        let ctx = context(PathBuf::from("a.mp4"), &out_dir, offline_config());
        let artifact = unavailable(
            format!("asr_failed: cannot read {}/audio.wav", out_dir.display()),
            vec![format!("ffmpeg: {}/t.vtt: denied", canonical.display())],
        );
        let stored = storable(&ctx, artifact);
        assert_eq!(
            stored.unavailable_reason.as_deref(),
            Some("asr_failed: cannot read ./audio.wav")
        );
        assert_eq!(stored.warnings, ["ffmpeg: ./t.vtt: denied"]);
    }

    /// Engine whose GPU failed, as the ONNX adapters report it.
    struct CpuFallback;

    fn fallback_warning() -> Vec<String> {
        vec![format!("{GPU_FALLBACK_WARNING} (Cuda: out of memory)")]
    }

    #[async_trait]
    impl AsrAdapter for CpuFallback {
        async fn transcribe(&self, _wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
            Ok(dialogue().timeline)
        }

        fn take_warnings(&self) -> Vec<String> {
            fallback_warning()
        }
    }

    #[async_trait]
    impl SpeakerDiarizer for CpuFallback {
        async fn diarize(&self, _wav_path: &Path) -> Result<Vec<SpeakerSegment>, VidxError> {
            Ok(vec![speaking("speaker_0", 0.0, 9.0)])
        }

        fn take_warnings(&self) -> Vec<String> {
            fallback_warning()
        }
    }

    #[tokio::test]
    async fn test_gpu_fallback_of_asr_is_recorded_but_not_retried() {
        let ctx = context(
            PathBuf::from("/v/a.mp4"),
            Path::new("/data/out"),
            offline_config(),
        );
        let artifact = transcribe(
            &ctx,
            &CpuFallback,
            "asr_cohere".to_string(),
            Path::new("/data/out/audio/audio.wav"),
            vec!["embedded subtitle unavailable".to_string()],
        )
        .await;
        assert_eq!(artifact.source_path.as_deref(), Some("audio/audio.wav"));
        assert_eq!(artifact.timeline.segments.len(), 2);
        assert_eq!(artifact.warnings.len(), 2);
        assert!(artifact.warnings[1].contains("out of memory"));
        assert!(artifact.degraded);
        assert!(!asr_should_be_retried(&artifact));
    }

    #[tokio::test]
    async fn test_gpu_fallback_of_diarization_is_recorded() {
        let artifact = apply_diarizer(&CpuFallback, Path::new("a.wav"), dialogue()).await;
        assert_eq!(artifact.diarization, DiarizationStatus::Applied);
        assert!(artifact.degraded);
        assert!(artifact.warnings[0].contains(GPU_FALLBACK_WARNING));
    }
}
