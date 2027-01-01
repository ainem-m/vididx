//! In-process Cohere Transcribe 2.0 (ONNX Runtime via `parakeet-rs`).

use async_trait::async_trait;
use parakeet_rs::{CohereASR, TimestampMode, TranscriptMode};
use std::path::{Path, PathBuf};

use vidx_core::{TranscriptTimeline, VidxError};

use crate::adapter::{AsrAdapter, WarningLog};
use crate::hallucination::filter_hallucinations;
use crate::onnx::{InferenceRun, run_with_fallback};
use crate::vad::speech_windows;
use crate::wav::{WHISPER_SAMPLE_RATE, read_wav_mono_16k};
use crate::words::build_sentences;

/// The model takes at most 30 s before it starts cutting the audio itself.
const MAX_WINDOW_SEC: f64 = 30.0;

/// Languages Cohere Transcribe 2.0 was trained on.
pub const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Settings for [`CohereTranscribeAdapter`].
#[derive(Debug, Clone)]
pub struct CohereOptions {
    /// Directory with the encoder/decoder/alignment graphs and tokenizers.
    pub model_dir: PathBuf,
    /// ISO-639-1 code or `auto`.
    pub language: String,
    /// `Clean` drops fillers and repeats, `Verbatim` keeps them.
    pub transcript_mode: TranscriptMode,
    pub use_gpu: bool,
    /// CPU threads; `0` picks a value from available parallelism.
    pub threads: usize,
    pub vad_enabled: bool,
    pub word_timestamps: bool,
    pub hallucination_filter: bool,
}

/// Cohere Transcribe running inside the vidx process.
///
/// Sessions live only for the duration of one `transcribe` call, so their VRAM is free for
/// diarization and VLM stages on an 8 GB GPU.
pub struct CohereTranscribeAdapter {
    options: CohereOptions,
    warnings: WarningLog,
}

impl CohereTranscribeAdapter {
    /// Create an adapter for an existing model directory.
    pub fn new(options: CohereOptions) -> Self {
        Self {
            options,
            warnings: WarningLog::default(),
        }
    }
}

#[async_trait]
impl AsrAdapter for CohereTranscribeAdapter {
    async fn transcribe(&self, wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
        if !self.options.model_dir.is_dir() {
            return Err(VidxError::ToolNotFound(format!(
                "Cohere Transcribe model directory not found: {}",
                self.options.model_dir.display()
            )));
        }
        let options = self.options.clone();
        let wav_path = wav_path.to_path_buf();
        let run = tokio::task::spawn_blocking(move || transcribe_blocking(&options, &wav_path))
            .await
            .map_err(|e| VidxError::Asr(format!("Cohere Transcribe worker panicked: {e}")))??;
        self.warnings.extend(run.warning);
        Ok(run.value)
    }

    fn take_warnings(&self) -> Vec<String> {
        self.warnings.take()
    }
}

fn transcribe_blocking(
    options: &CohereOptions,
    wav_path: &Path,
) -> Result<InferenceRun<TranscriptTimeline>, VidxError> {
    let samples = read_wav_mono_16k(wav_path)?;
    let windows = speech_windows(
        &samples,
        WHISPER_SAMPLE_RATE,
        options.vad_enabled,
        MAX_WINDOW_SEC,
    );
    if windows.is_empty() {
        return Ok(InferenceRun {
            value: TranscriptTimeline { segments: vec![] },
            warning: None,
        });
    }

    let language = Some(options.language.trim()).filter(|l| !l.is_empty() && *l != "auto");
    let timestamps = if options.word_timestamps {
        TimestampMode::Words
    } else {
        TimestampMode::Sentences
    };
    let run = run_with_fallback(options.use_gpu, options.threads, |config| {
        let mut model = CohereASR::from_pretrained(&options.model_dir, Some(config))?;
        let results = windows
            .iter()
            .map(|window| {
                let range = window.sample_range(WHISPER_SAMPLE_RATE, samples.len());
                model.transcribe(
                    &samples[range],
                    language,
                    options.transcript_mode,
                    Some(timestamps),
                )
            })
            .collect::<parakeet_rs::Result<Vec<_>>>();
        // Release the sessions (up to ~3.5 GB of VRAM) before any later stage runs.
        drop(model);
        results
    })?;

    let segments = windows
        .iter()
        .zip(run.value)
        .flat_map(|(window, result)| {
            build_sentences(
                &result.text,
                &result.tokens,
                window.start_sec..window.end_sec,
                options.word_timestamps,
            )
        })
        .collect();
    let segments = if options.hallucination_filter {
        filter_hallucinations(segments)
    } else {
        segments
    };
    Ok(InferenceRun {
        value: TranscriptTimeline { segments },
        warning: run.warning,
    })
}

/// Parse `asr.transcript_mode`.
pub fn parse_transcript_mode(value: &str) -> Result<TranscriptMode, VidxError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "clean" => Ok(TranscriptMode::Clean),
        "verbatim" => Ok(TranscriptMode::Verbatim),
        other => Err(VidxError::Config(format!(
            "invalid asr.transcript_mode '{other}' (expected clean or verbatim)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::encode_wav_16k;

    fn adapter(model_dir: &Path) -> CohereTranscribeAdapter {
        CohereTranscribeAdapter::new(CohereOptions {
            model_dir: model_dir.to_path_buf(),
            language: "ja".to_string(),
            transcript_mode: TranscriptMode::Clean,
            use_gpu: false,
            threads: 1,
            vad_enabled: true,
            word_timestamps: true,
            hallucination_filter: true,
        })
    }

    #[tokio::test]
    async fn test_cohere_missing_model_dir_is_tool_not_found() {
        let result = adapter(Path::new("/nonexistent/cohere"))
            .transcribe(Path::new("/tmp/a.wav"))
            .await;
        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_cohere_silence_returns_empty_without_loading_model() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("silence.wav");
        std::fs::write(&wav, encode_wav_16k(&vec![0.0; 32_000]).unwrap()).unwrap();

        // The directory holds no model: loading it would fail.
        let timeline = adapter(dir.path()).transcribe(&wav).await.unwrap();

        assert!(timeline.segments.is_empty());
    }

    #[tokio::test]
    async fn test_cohere_incomplete_model_dir_is_asr_error() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        std::fs::write(&wav, encode_wav_16k(&vec![0.1; 16_000]).unwrap()).unwrap();
        let mut adapter = adapter(dir.path());
        adapter.options.vad_enabled = false;

        let err = adapter.transcribe(&wav).await.unwrap_err();

        assert!(err.to_string().contains("tokenizer.json"), "{err}");
    }

    #[test]
    fn test_parse_transcript_mode() {
        assert_eq!(
            parse_transcript_mode("clean").unwrap(),
            TranscriptMode::Clean
        );
        assert_eq!(
            parse_transcript_mode(" Verbatim ").unwrap(),
            TranscriptMode::Verbatim
        );
        assert!(matches!(
            parse_transcript_mode("tidy"),
            Err(VidxError::Config(_))
        ));
    }
}
