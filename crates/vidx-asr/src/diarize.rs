//! Neural speaker diarization (Sortformer v3) and speaker attribution of transcripts.

use async_trait::async_trait;
use parakeet_rs::ExecutionConfig;
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use vidx_core::config::AsrConfig;
use vidx_core::{
    SpeakerSegment, SpeakerTurn, TranscriptSegment, TranscriptTimeline, TranscriptWord, VidxError,
    join_transcript_pieces,
};

use crate::adapter::WarningLog;
use crate::models::{ModelResolver, default_model_dir};
use crate::onnx::{InferenceRun, run_with_fallback};
use crate::wav::{WHISPER_SAMPLE_RATE, read_wav_mono_16k};
use crate::words::locate_words;

/// Speech just outside every speaker segment goes to the nearest one within this distance;
/// diarization and ASR rarely agree on word edges to the frame.
const NEAREST_SPEAKER_MAX_GAP_SEC: f64 = 0.4;
/// Overlap differences below this are ties (simultaneous speech covering the same word).
const OVERLAP_TIE_SEC: f64 = 1e-6;

/// Detects who speaks when.
#[async_trait]
pub trait SpeakerDiarizer: Send + Sync {
    /// Speaker segments of a WAV file, sorted by start time.
    async fn diarize(&self, wav_path: &Path) -> Result<Vec<SpeakerSegment>, VidxError>;

    /// Like [`AsrAdapter::take_warnings`](crate::AsrAdapter::take_warnings).
    fn take_warnings(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Settings for [`SortformerDiarizer`].
#[derive(Debug, Clone)]
pub struct DiarizationOptions {
    /// Sortformer v3 graph (`nemotron3_diar_v3.onnx`).
    pub model_path: PathBuf,
    pub onset: f32,
    pub offset: f32,
    pub use_gpu: bool,
    /// CPU threads; `0` picks a value from available parallelism.
    pub threads: usize,
}

impl DiarizationOptions {
    /// Combine `[asr]` settings with a resolved model path.
    pub(crate) fn from_config(config: &AsrConfig, model_path: PathBuf) -> Self {
        Self {
            model_path,
            onset: config.diarize_onset,
            offset: config.diarize_offset,
            use_gpu: config.gpu,
            threads: config.threads,
        }
    }

    pub(crate) fn ensure_model_exists(&self) -> Result<(), VidxError> {
        if self.model_path.is_file() {
            return Ok(());
        }
        Err(VidxError::ToolNotFound(format!(
            "diarization model not found: {}",
            self.model_path.display()
        )))
    }
}

/// Sortformer v3 running inside the vidx process (up to 8 speakers, 10 ms resolution).
///
/// The session lives only for the duration of one `diarize` call, so its VRAM is free for
/// later stages.
pub struct SortformerDiarizer {
    options: DiarizationOptions,
    warnings: WarningLog,
}

impl SortformerDiarizer {
    /// Create a diarizer for an existing model file.
    pub fn new(options: DiarizationOptions) -> Self {
        Self {
            options,
            warnings: WarningLog::default(),
        }
    }
}

#[async_trait]
impl SpeakerDiarizer for SortformerDiarizer {
    async fn diarize(&self, wav_path: &Path) -> Result<Vec<SpeakerSegment>, VidxError> {
        self.options.ensure_model_exists()?;
        let options = self.options.clone();
        let wav_path = wav_path.to_path_buf();
        let run = tokio::task::spawn_blocking(move || diarize_blocking(&options, &wav_path))
            .await
            .map_err(|e| VidxError::Asr(format!("diarization worker panicked: {e}")))??;
        self.warnings.extend(run.warning);
        Ok(run.value)
    }

    fn take_warnings(&self) -> Vec<String> {
        self.warnings.take()
    }
}

/// Build the diarizer selected by `[asr]`, or `None` when `asr.diarize` is off.
///
/// Downloads the model preset when it is missing and `asr.auto_download` allows it.
pub async fn select_diarizer(
    config: &AsrConfig,
) -> Result<Option<Box<dyn SpeakerDiarizer>>, VidxError> {
    if !config.diarize {
        return Ok(None);
    }
    let resolver = ModelResolver::new(default_model_dir()?, config.auto_download);
    let model_path = resolver
        .resolve_diarization_model(&config.diarize_model)
        .await?;
    Ok(Some(Box::new(SortformerDiarizer::new(
        DiarizationOptions::from_config(config, model_path),
    ))))
}

pub(crate) fn load_sortformer(
    options: &DiarizationOptions,
    config: ExecutionConfig,
) -> parakeet_rs::Result<Sortformer> {
    Sortformer::with_config(
        &options.model_path,
        Some(config),
        DiarizationConfig::custom(options.onset, options.offset),
    )
}

fn diarize_blocking(
    options: &DiarizationOptions,
    wav_path: &Path,
) -> Result<InferenceRun<Vec<SpeakerSegment>>, VidxError> {
    let samples = read_wav_mono_16k(wav_path)?;
    if samples.is_empty() {
        return Ok(InferenceRun {
            value: Vec::new(),
            warning: None,
        });
    }
    let run = run_with_fallback(options.use_gpu, options.threads, |config| {
        let mut model = load_sortformer(options, config)?;
        let segments = model.diarize(samples.clone(), WHISPER_SAMPLE_RATE, 1);
        // Release the session's VRAM before any later stage runs.
        drop(model);
        segments
    })?;
    let to_sec = |sample: u64| sample as f64 / WHISPER_SAMPLE_RATE as f64;
    Ok(InferenceRun {
        value: run
            .value
            .into_iter()
            .map(|segment| SpeakerSegment {
                speaker: speaker_label(segment.speaker_id),
                start_sec: to_sec(segment.start),
                end_sec: to_sec(segment.end),
            })
            .collect(),
        warning: run.warning,
    })
}

/// Stable label of a zero-based speaker index.
pub(crate) fn speaker_label(speaker_id: usize) -> String {
    format!("speaker_{speaker_id}")
}

/// Label a transcript with diarized speakers.
///
/// Every word gets the speaker it overlaps longest, or the nearest speaker within 0.4 s.
/// Segments are split where the speaker changes, so each resulting segment has one speaker
/// and the time range of its own words. Words no speaker is near stay unlabelled and remain
/// with the surrounding speech. Segments without word timings cannot be split and get their
/// dominant speaker.
///
/// Returns the labelled timeline and the speaker changes along it.
pub fn attribute_speakers(
    timeline: TranscriptTimeline,
    speaker_segments: &[SpeakerSegment],
) -> (TranscriptTimeline, Vec<SpeakerTurn>) {
    let mut previous: Option<String> = None;
    let mut segments = Vec::with_capacity(timeline.segments.len());
    for mut segment in timeline.segments {
        if segment.words.is_empty() {
            let speaker = dominant_speaker(
                segment.start_sec,
                segment.end_sec,
                speaker_segments,
                previous.as_deref(),
            );
            if speaker.is_some() {
                previous.clone_from(&speaker);
                segment.speaker = speaker;
            }
            segments.push(segment);
            continue;
        }
        for word in &mut segment.words {
            word.speaker = dominant_speaker(
                word.start_sec,
                word.end_sec,
                speaker_segments,
                previous.as_deref(),
            );
            if word.speaker.is_some() {
                previous.clone_from(&word.speaker);
            }
        }
        segments.extend(split_by_speaker(segment));
    }
    let turns = speaker_turns(&segments);
    (TranscriptTimeline { segments }, turns)
}

/// Speaker talking longest within `[start_sec, end_sec]`, else the nearest one in reach.
/// Ties go to `previous`, so simultaneous speech does not flip speakers word by word.
fn dominant_speaker(
    start_sec: f64,
    end_sec: f64,
    speaker_segments: &[SpeakerSegment],
    previous: Option<&str>,
) -> Option<String> {
    let mut overlaps: BTreeMap<&str, f64> = BTreeMap::new();
    let mut nearest: Option<(&str, f64)> = None;
    for segment in speaker_segments {
        let speaker = segment.speaker.as_str();
        let overlap = end_sec.min(segment.end_sec) - start_sec.max(segment.start_sec);
        if overlap > 0.0 {
            *overlaps.entry(speaker).or_default() += overlap;
        }
        let distance = (-overlap).max(0.0);
        let closer = nearest.is_none_or(|(_, best)| {
            distance < best || (distance == best && previous == Some(speaker))
        });
        if distance <= NEAREST_SPEAKER_MAX_GAP_SEC && closer {
            nearest = Some((speaker, distance));
        }
    }

    let longest = overlaps.values().copied().fold(0.0, f64::max);
    if longest <= 0.0 {
        return nearest.map(|(speaker, _)| speaker.to_string());
    }
    let mut tied = overlaps
        .into_iter()
        .filter(|(_, overlap)| longest - overlap <= OVERLAP_TIE_SEC)
        .map(|(speaker, _)| speaker);
    let first = tied.next();
    previous
        .filter(|previous| first == Some(*previous) || tied.any(|speaker| speaker == *previous))
        .or(first)
        .map(str::to_string)
}

/// Split a worded segment into runs of one speaker each.
fn split_by_speaker(segment: TranscriptSegment) -> Vec<TranscriptSegment> {
    // (speaker, index of the run's first word)
    let mut runs: Vec<(Option<&str>, usize)> = Vec::new();
    for (index, word) in segment.words.iter().enumerate() {
        let speaker = word.speaker.as_deref();
        match runs.last_mut() {
            Some((current, _)) if speaker.is_none() || *current == speaker => {}
            Some((current @ None, _)) => *current = speaker,
            _ => runs.push((speaker, index)),
        }
    }

    if let [(speaker, _)] = runs[..] {
        let speaker = speaker.map(str::to_string);
        return vec![TranscriptSegment {
            speaker: speaker.or_else(|| segment.speaker.clone()),
            ..segment
        }];
    }

    // Slicing the original text keeps punctuation that bare word timings lack.
    let located = locate_words(
        &segment.text,
        segment.words.iter().map(|word| word.word.as_str()),
    )
    .into_iter()
    .collect::<Option<Vec<_>>>();
    let starts = runs.iter().map(|(_, start)| *start).collect::<Vec<_>>();
    runs.iter()
        .enumerate()
        .map(|(run, (speaker, start))| {
            let end = starts.get(run + 1).copied();
            let words = segment.words[*start..end.unwrap_or(segment.words.len())].to_vec();
            let text = match &located {
                Some(ranges) => {
                    let from = if run == 0 { 0 } else { ranges[*start].start };
                    let to = end.map_or(segment.text.len(), |end| ranges[end].start);
                    segment.text[from..to].trim().to_string()
                }
                None => join_transcript_pieces(words.iter().map(|word| word.word.as_str())),
            };
            TranscriptSegment {
                start_sec: words.first().map_or(segment.start_sec, |w| w.start_sec),
                end_sec: words.last().map_or(segment.end_sec, |w| w.end_sec),
                text,
                speaker: speaker.map(str::to_string),
                confidence: mean_confidence(&words).or(segment.confidence),
                words,
                raw_text: segment.raw_text.clone(),
            }
        })
        .collect()
}

fn mean_confidence(words: &[TranscriptWord]) -> Option<f32> {
    let values = words
        .iter()
        .map(|word| word.confidence)
        .collect::<Option<Vec<_>>>()?;
    (!values.is_empty()).then(|| values.iter().sum::<f32>() / values.len() as f32)
}

/// Speaker changes between consecutive labelled segments.
pub fn speaker_turns(segments: &[TranscriptSegment]) -> Vec<SpeakerTurn> {
    let labelled = segments
        .iter()
        .filter_map(|segment| Some((segment.start_sec, segment.speaker.as_deref()?)))
        .collect::<Vec<_>>();
    labelled
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| SpeakerTurn {
            at_sec: pair[1].0,
            from_speaker: pair[0].1.to_string(),
            to_speaker: pair[1].1.to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speaker(id: usize, start_sec: f64, end_sec: f64) -> SpeakerSegment {
        SpeakerSegment {
            speaker: speaker_label(id),
            start_sec,
            end_sec,
        }
    }

    fn segment(text: &str, words: &[(&str, f64, f64)]) -> TranscriptSegment {
        let mut segment = TranscriptSegment::new(words[0].1, words[words.len() - 1].2, text);
        segment.words = words
            .iter()
            .map(|(word, start_sec, end_sec)| TranscriptWord {
                word: word.to_string(),
                start_sec: *start_sec,
                end_sec: *end_sec,
                confidence: None,
                speaker: None,
            })
            .collect();
        segment
    }

    fn attribute(
        segments: Vec<TranscriptSegment>,
        speakers: &[SpeakerSegment],
    ) -> (Vec<TranscriptSegment>, Vec<SpeakerTurn>) {
        let (timeline, turns) = attribute_speakers(TranscriptTimeline { segments }, speakers);
        (timeline.segments, turns)
    }

    fn word_speakers(segment: &TranscriptSegment) -> Vec<Option<&str>> {
        segment.words.iter().map(|w| w.speaker.as_deref()).collect()
    }

    #[test]
    fn test_attribute_speakers_splits_segment_at_speaker_change() {
        let input = segment(
            "Did you save it? Yes, I did.",
            &[
                ("Did", 0.0, 0.3),
                ("you", 0.3, 0.5),
                ("save", 0.5, 0.9),
                ("it", 0.9, 1.1),
                ("Yes", 1.5, 1.8),
                ("I", 1.9, 2.0),
                ("did", 2.0, 2.4),
            ],
        );

        let (segments, turns) =
            attribute(vec![input], &[speaker(0, 0.0, 1.2), speaker(1, 1.45, 2.5)]);

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Did you save it?");
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_0"));
        assert_eq!((segments[0].start_sec, segments[0].end_sec), (0.0, 1.1));
        assert_eq!(segments[1].text, "Yes, I did.");
        assert_eq!(segments[1].speaker.as_deref(), Some("speaker_1"));
        assert_eq!((segments[1].start_sec, segments[1].end_sec), (1.5, 2.4));
        assert_eq!(word_speakers(&segments[1]), [Some("speaker_1"); 3]);
        assert_eq!(
            turns,
            [SpeakerTurn {
                at_sec: 1.5,
                from_speaker: "speaker_0".to_string(),
                to_speaker: "speaker_1".to_string(),
            }]
        );
    }

    #[test]
    fn test_attribute_speakers_word_goes_to_maximum_overlap() {
        let input = segment("one two", &[("one", 0.0, 1.0), ("two", 1.0, 2.0)]);
        // "two" overlaps speaker_0 for 0.3 s and speaker_1 for 0.4 + 0.2 s in two parts.
        let speakers = [
            speaker(0, 0.0, 1.3),
            speaker(1, 1.2, 1.6),
            speaker(1, 1.8, 2.0),
        ];

        let (segments, _) = attribute(vec![input], &speakers);

        assert_eq!(segments.len(), 2);
        assert_eq!(word_speakers(&segments[0]), [Some("speaker_0")]);
        assert_eq!(word_speakers(&segments[1]), [Some("speaker_1")]);
    }

    #[test]
    fn test_attribute_speakers_full_overlap_keeps_current_speaker() {
        let input = segment(
            "a b c",
            &[("a", 0.0, 0.5), ("b", 1.0, 1.5), ("c", 2.0, 2.5)],
        );
        // speaker_0 talks over all of speaker_1's monologue from 0.9 s on.
        let speakers = [speaker(1, 0.0, 3.0), speaker(0, 0.9, 3.0)];

        let (segments, turns) = attribute(vec![input], &speakers);

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_1"));
        assert!(turns.is_empty());
    }

    #[test]
    fn test_attribute_speakers_nearest_fallback_is_limited_to_400ms() {
        let input = segment(
            "near far zero",
            &[("near", 1.3, 1.5), ("far", 1.5, 1.8), ("zero", 0.5, 0.5)],
        );

        let (segments, _) = attribute(vec![input], &[speaker(0, 0.0, 1.0)]);

        // "far" starts 0.5 s after the last speech: unlabelled, but not split off.
        assert_eq!(segments.len(), 1);
        assert_eq!(
            word_speakers(&segments[0]),
            [Some("speaker_0"), None, Some("speaker_0")]
        );
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_0"));
    }

    #[test]
    fn test_attribute_speakers_leading_unlabelled_word_joins_first_speaker() {
        let input = segment("um yes", &[("um", 0.0, 0.2), ("yes", 2.0, 2.4)]);
        let (segments, turns) = attribute(vec![input], &[speaker(3, 2.0, 2.5)]);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_3"));
        assert!(turns.is_empty());
    }

    #[test]
    fn test_attribute_speakers_back_and_forth_emits_every_turn() {
        let input = segment(
            "保存しますか。はい。では次へ。",
            &[
                ("保存しますか。", 0.0, 1.0),
                ("はい。", 1.2, 1.5),
                ("では", 1.8, 2.0),
                ("次へ。", 2.0, 2.5),
            ],
        );
        let follow_up = segment("続けます。", &[("続けます。", 3.0, 3.6)]);
        let speakers = [
            speaker(0, 0.0, 1.1),
            speaker(1, 1.15, 1.6),
            speaker(0, 1.7, 2.6),
            speaker(1, 2.9, 3.7),
        ];

        let (segments, turns) = attribute(vec![input, follow_up], &speakers);

        let summary = segments
            .iter()
            .map(|s| (s.speaker.as_deref().unwrap(), s.text.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            summary,
            [
                ("speaker_0", "保存しますか。"),
                ("speaker_1", "はい。"),
                ("speaker_0", "では次へ。"),
                ("speaker_1", "続けます。"),
            ]
        );
        assert_eq!(
            turns.iter().map(|t| t.at_sec).collect::<Vec<_>>(),
            [1.2, 1.8, 3.0]
        );
    }

    #[test]
    fn test_attribute_speakers_rebuilds_text_when_words_do_not_match_it() {
        let input = segment("totally different", &[("hi", 0.0, 0.5), ("yo", 1.0, 1.5)]);
        let (segments, _) = attribute(vec![input], &[speaker(0, 0.0, 0.6), speaker(1, 0.9, 1.6)]);
        assert_eq!(segments[0].text, "hi");
        assert_eq!(segments[1].text, "yo");
    }

    #[test]
    fn test_attribute_speakers_wordless_segment_gets_dominant_speaker_unsplit() {
        let input = TranscriptSegment::new(0.0, 4.0, "whole sentence");
        let (segments, _) = attribute(vec![input], &[speaker(0, 0.0, 1.0), speaker(1, 1.0, 4.0)]);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "whole sentence");
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_1"));
        assert_eq!((segments[0].start_sec, segments[0].end_sec), (0.0, 4.0));
    }

    #[test]
    fn test_attribute_speakers_without_diarization_leaves_transcript_unchanged() {
        let input = segment("hello there", &[("hello", 0.0, 0.5), ("there", 0.5, 1.0)]);
        let (segments, turns) = attribute(vec![input], &[]);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "hello there");
        assert_eq!(segments[0].speaker, None);
        assert_eq!(word_speakers(&segments[0]), [None, None]);
        assert!(turns.is_empty());
    }

    #[tokio::test]
    async fn test_select_diarizer_disabled_is_none_and_missing_model_is_reported() {
        let mut config = AsrConfig {
            diarize: false,
            auto_download: false,
            ..AsrConfig::default()
        };
        assert!(select_diarizer(&config).await.unwrap().is_none());

        config.diarize = true;
        config.diarize_model = "/nonexistent/diar.onnx".to_string();
        assert!(matches!(
            select_diarizer(&config).await,
            Err(VidxError::ToolNotFound(_))
        ));
    }

    #[tokio::test]
    async fn test_sortformer_broken_graph_is_asr_error() {
        let dir = tempfile::tempdir().unwrap();
        let model_path = dir.path().join("diar.onnx");
        let wav = dir.path().join("a.wav");
        std::fs::write(&model_path, b"broken").unwrap();
        std::fs::write(
            &wav,
            crate::wav::encode_wav_16k(&vec![0.1; 16_000]).unwrap(),
        )
        .unwrap();
        let diarizer = SortformerDiarizer::new(DiarizationOptions {
            model_path,
            onset: 0.55,
            offset: 0.45,
            use_gpu: false,
            threads: 1,
        });
        assert!(matches!(
            diarizer.diarize(&wav).await,
            Err(VidxError::Asr(_))
        ));
    }
}
