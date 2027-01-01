//! In-process NVIDIA Parakeet TDT (ONNX Runtime via `parakeet-rs`), plain or multitalker.

use async_trait::async_trait;
use parakeet_rs::{
    MultitalkerTDT, ParakeetTDT, SpeakerUtterance, TimedToken, TimestampMode, Transcriber,
    TranscriptionResult,
};
use std::path::{Path, PathBuf};

use vidx_core::{TranscriptSegment, TranscriptTimeline, VidxError};

use crate::adapter::{AsrAdapter, WarningLog};
use crate::diarize::{DiarizationOptions, load_sortformer, speaker_label};
use crate::hallucination::filter_hallucinations;
use crate::onnx::{InferenceRun, run_with_fallback};
use crate::vad::{CompactSpeech, SpeechIsland, speech_windows};
use crate::wav::{WHISPER_SAMPLE_RATE, read_wav_mono_16k};
use crate::words::build_sentences;

/// Longest window the encoder takes in one piece by default.
const MAX_WINDOW_SEC: f64 = 60.0;

/// Languages Parakeet TDT 0.6B v3 was trained on.
pub const PARAKEET_TDT_LANGUAGES: &[&str] = &[
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
];

/// Settings for [`ParakeetTdtAdapter`].
#[derive(Debug, Clone)]
pub struct ParakeetTdtOptions {
    /// Directory with `encoder-model.onnx`, `decoder_joint-model.onnx`, and `vocab.txt`.
    pub model_dir: PathBuf,
    /// Terms the decoder is biased towards.
    pub glossary: Vec<String>,
    pub use_gpu: bool,
    /// CPU threads; `0` picks a value from available parallelism.
    pub threads: usize,
    pub vad_enabled: bool,
    pub word_timestamps: bool,
    pub hallucination_filter: bool,
    /// Set for the multitalker export: transcribes each diarized speaker separately, which
    /// keeps overlapping speech apart.
    pub multitalker: Option<DiarizationOptions>,
}

/// Parakeet TDT running inside the vidx process.
///
/// Sessions live only for the duration of one `transcribe` call, so their VRAM is free for
/// later stages.
pub struct ParakeetTdtAdapter {
    options: ParakeetTdtOptions,
    warnings: WarningLog,
}

impl ParakeetTdtAdapter {
    /// Create an adapter for an existing model directory.
    pub fn new(options: ParakeetTdtOptions) -> Self {
        Self {
            options,
            warnings: WarningLog::default(),
        }
    }
}

#[async_trait]
impl AsrAdapter for ParakeetTdtAdapter {
    async fn transcribe(&self, wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
        if !self.options.model_dir.is_dir() {
            return Err(VidxError::ToolNotFound(format!(
                "Parakeet TDT model directory not found: {}",
                self.options.model_dir.display()
            )));
        }
        if let Some(diarization) = &self.options.multitalker {
            diarization.ensure_model_exists()?;
        }
        let options = self.options.clone();
        let wav_path = wav_path.to_path_buf();
        let run = tokio::task::spawn_blocking(move || transcribe_blocking(&options, &wav_path))
            .await
            .map_err(|e| VidxError::Asr(format!("Parakeet TDT worker panicked: {e}")))??;
        self.warnings.extend(run.warning);
        Ok(run.value)
    }

    fn take_warnings(&self) -> Vec<String> {
        self.warnings.take()
    }
}

fn transcribe_blocking(
    options: &ParakeetTdtOptions,
    wav_path: &Path,
) -> Result<InferenceRun<TranscriptTimeline>, VidxError> {
    let samples = read_wav_mono_16k(wav_path)?;
    // Multitalker sees all speech at once and cuts it into chunks itself.
    let max_window_sec = if options.multitalker.is_some() {
        f64::INFINITY
    } else {
        MAX_WINDOW_SEC
    };
    let windows = speech_windows(
        &samples,
        WHISPER_SAMPLE_RATE,
        options.vad_enabled,
        max_window_sec,
    );
    if windows.is_empty() {
        return Ok(InferenceRun {
            value: TranscriptTimeline { segments: vec![] },
            warning: None,
        });
    }
    let hotwords = hotwords(&options.glossary);

    if let Some(diarization) = &options.multitalker {
        let speech = CompactSpeech::new(&samples, WHISPER_SAMPLE_RATE, &windows);
        let run = run_with_fallback(options.use_gpu, options.threads, |config| {
            let model = ParakeetTDT::from_pretrained(&options.model_dir, Some(config.clone()))?;
            let mut model = MultitalkerTDT::new(model, load_sortformer(diarization, config)?);
            if let Some((phrases, alpha)) = &hotwords {
                model.set_hotwords(phrases, *alpha);
            }
            let utterances = model.transcribe(&speech.samples, WHISPER_SAMPLE_RATE, 1);
            // Release both models' VRAM before any later stage runs.
            drop(model);
            utterances
        })?;
        let total_sec = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
        return Ok(InferenceRun {
            value: multitalker_timeline(&run.value, &speech, total_sec, options),
            warning: run.warning,
        });
    }

    let run = run_with_fallback(options.use_gpu, options.threads, |config| {
        let mut model = ParakeetTDT::from_pretrained(&options.model_dir, Some(config))?;
        if let Some((phrases, alpha)) = &hotwords {
            model.set_hotwords(phrases, *alpha);
        }
        let clips = windows
            .iter()
            .map(|window| samples[window.sample_range(WHISPER_SAMPLE_RATE, samples.len())].to_vec())
            .collect();
        let results = model
            .transcribe_batch(clips, WHISPER_SAMPLE_RATE, 1, Some(TimestampMode::Words))
            .into_iter()
            .collect::<parakeet_rs::Result<Vec<TranscriptionResult>>>();
        // Release the sessions' VRAM before any later stage runs.
        drop(model);
        results
    })?;
    Ok(InferenceRun {
        value: tdt_timeline(&windows, &run.value, options),
        warning: run.warning,
    })
}

/// Transcript of separately decoded windows.
fn tdt_timeline(
    windows: &[SpeechIsland],
    results: &[TranscriptionResult],
    options: &ParakeetTdtOptions,
) -> TranscriptTimeline {
    let segments = windows
        .iter()
        .zip(results)
        .flat_map(|(window, result)| {
            build_sentences(
                &result.text,
                &result.tokens,
                window.start_sec..window.end_sec,
                options.word_timestamps,
            )
        })
        .collect();
    finish(segments, options)
}

/// Transcript of utterances decoded from `speech`, in the time of the recording.
fn multitalker_timeline(
    utterances: &[SpeakerUtterance],
    speech: &CompactSpeech,
    total_sec: f64,
    options: &ParakeetTdtOptions,
) -> TranscriptTimeline {
    let utterances = utterances
        .iter()
        .map(|utterance| {
            let to_source = |start: f32, end: f32| {
                let (start, end) = speech.to_source(start as f64, end as f64);
                (start as f32, end as f32)
            };
            let (start, end) = to_source(utterance.start, utterance.end);
            let words = utterance
                .words
                .iter()
                .map(|word| {
                    let (start, end) = to_source(word.start, word.end);
                    TimedToken {
                        text: word.text.clone(),
                        start,
                        end,
                    }
                })
                .collect();
            SpeakerUtterance {
                start,
                end,
                words,
                ..utterance.clone()
            }
        })
        .collect::<Vec<_>>();
    finish(
        utterance_segments(&utterances, total_sec, options.word_timestamps),
        options,
    )
}

fn finish(segments: Vec<TranscriptSegment>, options: &ParakeetTdtOptions) -> TranscriptTimeline {
    TranscriptTimeline {
        segments: if options.hallucination_filter {
            filter_hallucinations(segments)
        } else {
            segments
        },
    }
}

/// Glossary terms and the boost strength `parakeet-rs` recommends for that many phrases.
fn hotwords(glossary: &[String]) -> Option<(Vec<&str>, f32)> {
    let phrases = glossary
        .iter()
        .map(|term| term.trim())
        .filter(|term| !term.is_empty())
        .collect::<Vec<_>>();
    let alpha = if phrases.len() <= 100 { 1.5 } else { 1.0 };
    (!phrases.is_empty()).then_some((phrases, alpha))
}

fn utterance_segments(
    utterances: &[SpeakerUtterance],
    total_sec: f64,
    keep_words: bool,
) -> Vec<TranscriptSegment> {
    let mut segments = utterances
        .iter()
        .flat_map(|utterance| {
            let speaker = speaker_label(utterance.speaker_id);
            build_sentences(
                &utterance.text,
                &utterance.words,
                0.0..total_sec,
                keep_words,
            )
            .into_iter()
            .map(move |mut segment| {
                for word in &mut segment.words {
                    word.speaker = Some(speaker.clone());
                }
                segment.speaker = Some(speaker.clone());
                segment
            })
        })
        .collect::<Vec<_>>();
    segments.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::encode_wav_16k;

    fn options(model_dir: &Path) -> ParakeetTdtOptions {
        ParakeetTdtOptions {
            model_dir: model_dir.to_path_buf(),
            glossary: vec![],
            use_gpu: false,
            threads: 1,
            vad_enabled: true,
            word_timestamps: true,
            hallucination_filter: true,
            multitalker: None,
        }
    }

    fn token(text: &str, start: f32, end: f32) -> TimedToken {
        TimedToken {
            text: text.to_string(),
            start,
            end,
        }
    }

    #[tokio::test]
    async fn test_tdt_missing_model_or_diarizer_is_tool_not_found() {
        let missing = ParakeetTdtAdapter::new(options(Path::new("/nonexistent/tdt")));
        assert!(matches!(
            missing.transcribe(Path::new("/tmp/a.wav")).await,
            Err(VidxError::ToolNotFound(_))
        ));

        let dir = tempfile::tempdir().unwrap();
        let multitalker = ParakeetTdtAdapter::new(ParakeetTdtOptions {
            multitalker: Some(DiarizationOptions {
                model_path: dir.path().join("missing.onnx"),
                onset: 0.55,
                offset: 0.45,
                use_gpu: false,
                threads: 1,
            }),
            ..options(dir.path())
        });
        assert!(matches!(
            multitalker.transcribe(Path::new("/tmp/a.wav")).await,
            Err(VidxError::ToolNotFound(_))
        ));
    }

    #[tokio::test]
    async fn test_tdt_silence_skips_model_and_broken_graph_is_asr_error() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("vocab.txt"), "<unk> 0\n▁a 1\n<blk> 2\n").unwrap();
        std::fs::write(dir.path().join("encoder-model.onnx"), b"broken").unwrap();
        std::fs::write(dir.path().join("decoder_joint-model.onnx"), b"broken").unwrap();
        let wav = dir.path().join("a.wav");

        std::fs::write(&wav, encode_wav_16k(&vec![0.0; 32_000]).unwrap()).unwrap();
        let adapter = ParakeetTdtAdapter::new(options(dir.path()));
        assert!(adapter.transcribe(&wav).await.unwrap().segments.is_empty());

        std::fs::write(&wav, encode_wav_16k(&vec![0.1; 16_000]).unwrap()).unwrap();
        let adapter = ParakeetTdtAdapter::new(ParakeetTdtOptions {
            vad_enabled: false,
            ..options(dir.path())
        });
        assert!(matches!(
            adapter.transcribe(&wav).await,
            Err(VidxError::Asr(_))
        ));
    }

    #[test]
    fn test_hotwords_skip_blanks_and_weaken_for_large_glossaries() {
        assert!(hotwords(&[" ".to_string()]).is_none());
        let small = ["Kubernetes ".to_string(), String::new()];
        assert_eq!(hotwords(&small), Some((vec!["Kubernetes"], 1.5)));
        let large = (0..150).map(|i| format!("term{i}")).collect::<Vec<_>>();
        assert_eq!(hotwords(&large).unwrap().1, 1.0);
    }

    #[test]
    fn test_utterance_segments_label_speakers_and_keep_overlap() {
        let utterances = [
            SpeakerUtterance {
                speaker_id: 0,
                start: 0.0,
                end: 3.0,
                text: "Hello there. Bye.".to_string(),
                words: vec![
                    token("Hello", 0.0, 0.5),
                    token("there", 0.5, 1.0),
                    token(".", 1.0, 1.0),
                    token("Bye", 2.5, 3.0),
                    token(".", 3.0, 3.0),
                ],
            },
            SpeakerUtterance {
                speaker_id: 1,
                start: 0.8,
                end: 1.4,
                text: "Right.".to_string(),
                words: vec![token("Right", 0.8, 1.4), token(".", 1.4, 1.4)],
            },
        ];

        let segments = utterance_segments(&utterances, 10.0, true);

        let summary = segments
            .iter()
            .map(|s| (s.speaker.as_deref().unwrap(), s.text.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            summary,
            [
                ("speaker_0", "Hello there."),
                ("speaker_1", "Right."),
                ("speaker_0", "Bye."),
            ]
        );
        assert!(segments[1].start_sec < segments[0].end_sec);
        assert_eq!(segments[1].words[0].speaker.as_deref(), Some("speaker_1"));
    }

    fn looping_result() -> TranscriptionResult {
        let words = ["go", "go", "go", "go", "save"];
        TranscriptionResult {
            text: words.join(" "),
            tokens: words
                .iter()
                .enumerate()
                .map(|(index, word)| token(word, index as f32, index as f32 + 0.5))
                .collect(),
        }
    }

    #[test]
    fn test_tdt_timeline_filters_hallucinations_only_when_enabled() {
        let windows = [
            SpeechIsland {
                start_sec: 10.0,
                end_sec: 15.0,
            },
            SpeechIsland {
                start_sec: 30.0,
                end_sec: 32.0,
            },
        ];
        let outro = TranscriptionResult {
            text: "Thanks for watching!".to_string(),
            tokens: vec![],
        };
        let results = [looping_result(), outro];
        let mut options = options(Path::new("/m"));

        let filtered = tdt_timeline(&windows, &results, &options).segments;
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].text, "go save");
        assert_eq!(filtered[0].words[1].start_sec, 14.0);

        options.hallucination_filter = false;
        let raw = tdt_timeline(&windows, &results, &options).segments;
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[0].words.len(), 5);
    }

    #[test]
    fn test_multitalker_timeline_restores_source_times_and_filters() {
        let island = |start_sec: f64, end_sec: f64| SpeechIsland { start_sec, end_sec };
        let samples = vec![0.1; 100 * WHISPER_SAMPLE_RATE as usize];
        // Speech at 20-26 s and 80-84 s becomes 0-6 s and 8-12 s of decoded audio.
        let speech = CompactSpeech::new(
            &samples,
            WHISPER_SAMPLE_RATE,
            &[island(20.0, 26.0), island(80.0, 84.0)],
        );
        assert_eq!(
            speech.samples.len(),
            12 * WHISPER_SAMPLE_RATE as usize,
            "the minute without speech is not decoded"
        );
        let looping = looping_result();
        let utterances = [
            SpeakerUtterance {
                speaker_id: 0,
                start: 0.0,
                end: 4.5,
                text: looping.text,
                words: looping.tokens,
            },
            SpeakerUtterance {
                speaker_id: 1,
                start: 8.5,
                end: 9.0,
                text: "Right.".to_string(),
                words: vec![token("Right", 8.5, 9.0), token(".", 9.0, 9.0)],
            },
            SpeakerUtterance {
                speaker_id: 0,
                start: 10.0,
                end: 11.0,
                text: "Thanks for watching.".to_string(),
                words: vec![],
            },
        ];
        let mut options = options(Path::new("/m"));

        let segments = multitalker_timeline(&utterances, &speech, 100.0, &options).segments;

        let summary = segments
            .iter()
            .map(|s| (s.speaker.as_deref().unwrap(), s.text.as_str(), s.start_sec))
            .collect::<Vec<_>>();
        assert_eq!(
            summary,
            [
                ("speaker_0", "go save", 20.0),
                ("speaker_1", "Right.", 80.5)
            ]
        );
        assert_eq!(segments[0].words[1].start_sec, 24.0);

        options.hallucination_filter = false;
        let raw = multitalker_timeline(&utterances, &speech, 100.0, &options);
        assert_eq!(raw.segments.len(), 3);
    }

    #[tokio::test]
    async fn test_multitalker_silence_skips_both_models() {
        let dir = tempfile::tempdir().unwrap();
        let diarizer = dir.path().join("diarizer.onnx");
        std::fs::write(&diarizer, b"broken").unwrap();
        let wav = dir.path().join("a.wav");
        std::fs::write(&wav, encode_wav_16k(&vec![0.0; 32_000]).unwrap()).unwrap();
        let adapter = ParakeetTdtAdapter::new(ParakeetTdtOptions {
            multitalker: Some(DiarizationOptions {
                model_path: diarizer,
                onset: 0.55,
                offset: 0.45,
                use_gpu: false,
                threads: 1,
            }),
            ..options(dir.path())
        });
        assert!(adapter.transcribe(&wav).await.unwrap().segments.is_empty());
        assert!(adapter.take_warnings().is_empty());
    }
}
