//! In-process whisper.cpp ASR via `whisper-rs` (Metal on macOS; CUDA/Vulkan via features).

use async_trait::async_trait;
use std::path::{Path, PathBuf};

use vidx_core::{TranscriptSegment, TranscriptTimeline, TranscriptWord, VidxError};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::adapter::AsrAdapter;
use crate::hallucination::filter_hallucinations;
use crate::vad::{SpeechIsland, VadConfig, detect_speech_islands};
use crate::wav::{WHISPER_SAMPLE_RATE, read_wav_mono_16k};

/// Whisper decoder entropy threshold; higher-entropy (looping) decodes are retried.
const ENTROPY_THRESHOLD: f32 = 2.4;
/// whisper.cpp ignores input shorter than ~1 s, so short islands are zero-padded.
const MIN_WINDOW_SEC: f64 = 1.05;
/// Segments Whisper itself flags as non-speech with low token confidence are dropped.
const NO_SPEECH_DROP_PROB: f32 = 0.6;
const NO_SPEECH_MAX_CONFIDENCE: f32 = 0.5;

/// Settings for [`NativeWhisperAdapter`].
#[derive(Debug, Clone)]
pub struct NativeWhisperOptions {
    pub model_path: PathBuf,
    /// ISO-639-1 code or `auto`.
    pub language: String,
    pub use_gpu: bool,
    /// CPU threads; `0` picks a value from available parallelism.
    pub threads: usize,
    pub vad_enabled: bool,
    pub word_timestamps: bool,
    pub glossary: Vec<String>,
    pub hallucination_filter: bool,
}

/// Whisper running inside the vidx process.
///
/// The model is loaded per `transcribe` call and dropped before returning so the
/// VRAM (up to several GB) is free for a VLM in later pipeline stages.
pub struct NativeWhisperAdapter {
    options: NativeWhisperOptions,
}

impl NativeWhisperAdapter {
    /// Create an adapter for an existing GGML model file.
    pub fn new(options: NativeWhisperOptions) -> Self {
        Self { options }
    }
}

#[async_trait]
impl AsrAdapter for NativeWhisperAdapter {
    async fn transcribe(&self, wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
        if !self.options.model_path.is_file() {
            return Err(VidxError::ToolNotFound(format!(
                "whisper model file not found: {}",
                self.options.model_path.display()
            )));
        }
        let options = self.options.clone();
        let wav_path = wav_path.to_path_buf();
        tokio::task::spawn_blocking(move || transcribe_blocking(&options, &wav_path))
            .await
            .map_err(|e| VidxError::Asr(format!("whisper worker panicked: {e}")))?
    }
}

fn transcribe_blocking(
    options: &NativeWhisperOptions,
    wav_path: &Path,
) -> Result<TranscriptTimeline, VidxError> {
    let samples = read_wav_mono_16k(wav_path)?;
    let total_sec = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
    let islands = if options.vad_enabled {
        detect_speech_islands(&samples, WHISPER_SAMPLE_RATE, &VadConfig::default())
    } else {
        vec![SpeechIsland {
            start_sec: 0.0,
            end_sec: total_sec,
        }]
    };
    if islands.is_empty() || samples.is_empty() {
        return Ok(TranscriptTimeline { segments: vec![] });
    }

    whisper_rs::install_logging_hooks();
    let mut context_params = WhisperContextParameters::default();
    context_params.use_gpu(options.use_gpu);
    let model_path = options.model_path.to_string_lossy().to_string();
    let context = WhisperContext::new_with_params(&model_path, context_params)
        .map_err(|e| VidxError::Asr(format!("failed to load whisper model {model_path}: {e}")))?;
    let mut state = context
        .create_state()
        .map_err(|e| VidxError::Asr(format!("failed to create whisper state: {e}")))?;
    let token_eot = context.token_eot();

    let prompt = glossary_prompt(&options.glossary);
    let threads = effective_threads(options.threads);
    let mut segments = Vec::new();
    let mut buffer = Vec::new();

    for island in &islands {
        let range = island.sample_range(WHISPER_SAMPLE_RATE, samples.len());
        if range.is_empty() {
            continue;
        }
        buffer.clear();
        buffer.extend_from_slice(&samples[range]);
        let min_len = (MIN_WINDOW_SEC * WHISPER_SAMPLE_RATE as f64) as usize;
        if buffer.len() < min_len {
            buffer.resize(min_len, 0.0);
        }

        let params = full_params(options, prompt.as_deref(), threads);
        state
            .full(params, &buffer)
            .map_err(|e| VidxError::Asr(format!("whisper inference failed: {e}")))?;

        for segment in state.as_iter() {
            let tokens = (0..segment.n_tokens())
                .filter_map(|index| segment.get_token(index))
                .map(|token| {
                    let data = token.token_data();
                    RawToken {
                        bytes: token.to_bytes().map(<[u8]>::to_vec).unwrap_or_default(),
                        start_sec: data.t0 as f64 / 100.0,
                        end_sec: data.t1 as f64 / 100.0,
                        probability: data.p,
                        special: token.token_id() >= token_eot,
                    }
                })
                .collect::<Vec<_>>();
            let raw = RawSegment {
                text: segment
                    .to_str_lossy()
                    .map(|text| text.to_string())
                    .unwrap_or_default(),
                start_sec: segment.start_timestamp() as f64 / 100.0,
                end_sec: segment.end_timestamp() as f64 / 100.0,
                no_speech_prob: segment.no_speech_probability(),
                tokens,
            };
            if let Some(built) = build_segment(raw, island, options.word_timestamps) {
                segments.push(built);
            }
        }
    }

    // Free the model (and its GPU buffers) before returning.
    drop(state);
    drop(context);

    let segments = if options.hallucination_filter {
        filter_hallucinations(segments)
    } else {
        segments
    };
    Ok(TranscriptTimeline { segments })
}

fn full_params<'a>(
    options: &'a NativeWhisperOptions,
    prompt: Option<&str>,
    threads: usize,
) -> FullParams<'a, 'a> {
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    let language = options.language.trim();
    params.set_language(Some(if language.is_empty() {
        "auto"
    } else {
        language
    }));
    params.set_n_threads(threads as i32);
    params.set_temperature(0.0);
    params.set_entropy_thold(ENTROPY_THRESHOLD);
    // Islands are independent; carrying decoder context across them is how a single
    // hallucination propagates through the rest of a recording.
    params.set_no_context(true);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    params.set_token_timestamps(options.word_timestamps);
    params.set_split_on_word(true);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    if let Some(prompt) = prompt {
        params.set_initial_prompt(prompt);
    }
    params
}

/// Resolve a configured thread count, where `0` means "pick from available parallelism".
pub(crate) fn effective_threads(configured: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
}

/// Build the Whisper initial prompt from glossary terms (NUL bytes are stripped since
/// the prompt crosses the C boundary).
pub fn glossary_prompt(glossary: &[String]) -> Option<String> {
    let terms = glossary
        .iter()
        .map(|term| term.replace('\0', "").trim().to_string())
        .filter(|term| !term.is_empty())
        .collect::<Vec<_>>();
    (!terms.is_empty()).then(|| terms.join(", "))
}

/// Token as reported by whisper.cpp, with times relative to the decoded window.
#[derive(Debug, Clone)]
pub struct RawToken {
    pub bytes: Vec<u8>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub probability: f32,
    pub special: bool,
}

/// Segment as reported by whisper.cpp, with times relative to the decoded window.
#[derive(Debug, Clone)]
pub struct RawSegment {
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub no_speech_prob: f32,
    pub tokens: Vec<RawToken>,
}

/// Convert a window-relative whisper segment into an absolute transcript segment.
pub fn build_segment(
    raw: RawSegment,
    island: &SpeechIsland,
    with_words: bool,
) -> Option<TranscriptSegment> {
    let text = raw.text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    let text_tokens = raw
        .tokens
        .iter()
        .filter(|token| !token.special)
        .collect::<Vec<_>>();
    let confidence = (!text_tokens.is_empty())
        .then(|| text_tokens.iter().map(|t| t.probability).sum::<f32>() / text_tokens.len() as f32);
    if raw.no_speech_prob > NO_SPEECH_DROP_PROB
        && confidence.is_some_and(|c| c < NO_SPEECH_MAX_CONFIDENCE)
    {
        return None;
    }

    // Padding appended to short islands is silence; clamp everything to the island.
    let to_absolute = |t: f64| (island.start_sec + t.max(0.0)).min(island.end_sec);
    let start_sec = to_absolute(raw.start_sec);
    let end_sec = to_absolute(raw.end_sec).max(start_sec);

    let words = if with_words {
        aggregate_words(&raw.tokens)
            .into_iter()
            .map(|mut word| {
                word.start_sec = to_absolute(word.start_sec).clamp(start_sec, end_sec);
                word.end_sec = to_absolute(word.end_sec).clamp(word.start_sec, end_sec);
                word
            })
            .collect()
    } else {
        Vec::new()
    };

    Some(TranscriptSegment {
        start_sec,
        end_sec,
        text,
        speaker: None,
        confidence,
        words,
        raw_text: None,
    })
}

/// Group BPE tokens into words.
///
/// Tokens are first merged until their bytes form valid UTF-8 (CJK characters often
/// span several byte-level tokens). A new word starts at a leading space; CJK pieces
/// each form their own unit because the script has no spaces; ASCII punctuation
/// attaches to the preceding word.
pub fn aggregate_words(tokens: &[RawToken]) -> Vec<TranscriptWord> {
    let mut words: Vec<WordAcc> = Vec::new();
    let mut pending: Option<WordAcc> = None;

    for token in tokens.iter().filter(|t| !t.special && !t.bytes.is_empty()) {
        let piece = pending.get_or_insert_with(|| WordAcc::new(token.start_sec));
        piece.push(token);
        // Keep accumulating while the tail is an incomplete multi-byte sequence.
        if let Err(e) = std::str::from_utf8(&piece.bytes)
            && e.error_len().is_none()
        {
            continue;
        }
        if let Some(piece) = pending.take() {
            attach_piece(&mut words, piece);
        }
    }
    if let Some(piece) = pending.take() {
        attach_piece(&mut words, piece);
    }

    words.into_iter().filter_map(WordAcc::finish).collect()
}

fn attach_piece(words: &mut Vec<WordAcc>, piece: WordAcc) {
    let text = String::from_utf8_lossy(&piece.bytes).into_owned();
    let first = text.chars().next();
    let starts_new = match (words.last(), first) {
        (None, _) | (_, None) => true,
        (Some(last), Some(first)) => {
            let last_char = String::from_utf8_lossy(&last.bytes).chars().last();
            first.is_whitespace()
                || (!is_attaching_punct(first)
                    && (vidx_core::is_cjk(first) || last_char.is_some_and(vidx_core::is_cjk)))
        }
    };
    match words.last_mut() {
        Some(last) if !starts_new => last.absorb(piece),
        _ => words.push(piece),
    }
}

fn is_attaching_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '!'
            | '?'
            | ';'
            | ':'
            | '\''
            | '"'
            | ')'
            | '、'
            | '。'
            | '！'
            | '？'
            | '」'
            | '』'
            | '）'
    )
}

#[derive(Debug, Clone)]
struct WordAcc {
    bytes: Vec<u8>,
    start_sec: f64,
    end_sec: f64,
    probability_sum: f32,
    token_count: usize,
}

impl WordAcc {
    fn new(start_sec: f64) -> Self {
        Self {
            bytes: Vec::new(),
            start_sec,
            end_sec: start_sec,
            probability_sum: 0.0,
            token_count: 0,
        }
    }

    fn push(&mut self, token: &RawToken) {
        self.bytes.extend_from_slice(&token.bytes);
        self.end_sec = self.end_sec.max(token.end_sec);
        self.probability_sum += token.probability;
        self.token_count += 1;
    }

    fn absorb(&mut self, other: WordAcc) {
        self.bytes.extend_from_slice(&other.bytes);
        self.end_sec = self.end_sec.max(other.end_sec);
        self.probability_sum += other.probability_sum;
        self.token_count += other.token_count;
    }

    fn finish(self) -> Option<TranscriptWord> {
        let word = String::from_utf8_lossy(&self.bytes).trim().to_string();
        (!word.is_empty()).then(|| TranscriptWord {
            word,
            start_sec: self.start_sec,
            end_sec: self.end_sec.max(self.start_sec),
            confidence: (self.token_count > 0)
                .then(|| self.probability_sum / self.token_count as f32),
            speaker: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(text: &[u8], start: f64, end: f64) -> RawToken {
        RawToken {
            bytes: text.to_vec(),
            start_sec: start,
            end_sec: end,
            probability: 0.9,
            special: false,
        }
    }

    #[test]
    fn test_aggregate_words_splits_on_leading_space_and_attaches_punct() {
        let tokens = vec![
            RawToken {
                special: true,
                ..token(b"[_BEG_]", 0.0, 0.0)
            },
            token(b" Open", 0.0, 0.3),
            token(b" the", 0.3, 0.5),
            token(b" sett", 0.5, 0.8),
            token(b"ings", 0.8, 1.1),
            token(b".", 1.1, 1.2),
        ];

        let words = aggregate_words(&tokens);

        let texts = words.iter().map(|w| w.word.as_str()).collect::<Vec<_>>();
        assert_eq!(texts, vec!["Open", "the", "settings."]);
        assert_eq!(words[2].start_sec, 0.5);
        assert_eq!(words[2].end_sec, 1.2);
    }

    #[test]
    fn test_aggregate_words_merges_partial_utf8_tokens_into_cjk_units() {
        let kanji = "設定".as_bytes();
        let tokens = vec![
            token(&kanji[..2], 0.0, 0.1),
            token(&kanji[2..4], 0.1, 0.2),
            token(&kanji[4..], 0.2, 0.4),
            token("を".as_bytes(), 0.4, 0.5),
            token("。".as_bytes(), 0.5, 0.6),
        ];

        let words = aggregate_words(&tokens);

        let texts = words.iter().map(|w| w.word.as_str()).collect::<Vec<_>>();
        assert_eq!(texts, vec!["設定", "を。"]);
        assert_eq!(words[0].start_sec, 0.0);
        assert_eq!(words[0].end_sec, 0.4);
    }

    #[test]
    fn test_build_segment_offsets_by_island_and_clamps_padding() {
        let island = SpeechIsland {
            start_sec: 10.0,
            end_sec: 10.6,
        };
        let raw = RawSegment {
            text: " Hi there ".to_string(),
            start_sec: 0.0,
            end_sec: 1.0,
            no_speech_prob: 0.01,
            tokens: vec![token(b" Hi", 0.0, 0.2), token(b" there", 0.2, 0.9)],
        };

        let segment = build_segment(raw, &island, true).unwrap();

        assert_eq!(segment.text, "Hi there");
        assert_eq!(segment.start_sec, 10.0);
        assert_eq!(segment.end_sec, 10.6);
        assert_eq!(segment.words.len(), 2);
        assert!((segment.words[1].start_sec - 10.2).abs() < 1e-9);
        assert_eq!(segment.words[1].end_sec, 10.6);
        assert!((segment.confidence.unwrap() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn test_build_segment_drops_no_speech_low_confidence() {
        let island = SpeechIsland {
            start_sec: 0.0,
            end_sec: 5.0,
        };
        let raw = RawSegment {
            text: "Thank you.".to_string(),
            start_sec: 0.0,
            end_sec: 1.0,
            no_speech_prob: 0.9,
            tokens: vec![RawToken {
                probability: 0.2,
                ..token(b" Thank you.", 0.0, 1.0)
            }],
        };
        assert!(build_segment(raw, &island, true).is_none());
    }

    #[test]
    fn test_glossary_prompt_joins_terms() {
        assert_eq!(glossary_prompt(&[]), None);
        assert_eq!(
            glossary_prompt(&["Kubernetes".into(), " ".into(), "kubectl\0".into()]).as_deref(),
            Some("Kubernetes, kubectl")
        );
    }

    #[tokio::test]
    async fn test_native_adapter_missing_model_is_tool_not_found() {
        let adapter = NativeWhisperAdapter::new(NativeWhisperOptions {
            model_path: PathBuf::from("/nonexistent/ggml.bin"),
            language: "ja".to_string(),
            use_gpu: false,
            threads: 1,
            vad_enabled: true,
            word_timestamps: true,
            glossary: vec![],
            hallucination_filter: true,
        });
        assert!(matches!(
            adapter.transcribe(Path::new("/tmp/a.wav")).await,
            Err(VidxError::ToolNotFound(_))
        ));
    }

    #[tokio::test]
    async fn test_native_adapter_silent_audio_skips_model_and_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("silence.wav");
        std::fs::write(
            &wav,
            crate::wav::encode_wav_16k(&vec![0.0; 32_000]).unwrap(),
        )
        .unwrap();
        // A non-model file: if VAD wrongly let silence through, loading would fail.
        let fake_model = dir.path().join("ggml-fake.bin");
        std::fs::write(&fake_model, b"not a model").unwrap();
        let adapter = NativeWhisperAdapter::new(NativeWhisperOptions {
            model_path: fake_model,
            language: "auto".to_string(),
            use_gpu: false,
            threads: 1,
            vad_enabled: true,
            word_timestamps: true,
            glossary: vec![],
            hallucination_filter: true,
        });

        let timeline = adapter.transcribe(&wav).await.unwrap();

        assert!(timeline.segments.is_empty());
    }
}
