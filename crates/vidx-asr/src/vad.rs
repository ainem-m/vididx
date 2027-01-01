//! Pure-Rust speech-island pre-segmenter for 16 kHz mono PCM.
//!
//! Whisper hallucinates on silence and music ("Thank you for watching", repeated
//! phrases) and tends to drop the tail of long windows. Feeding it only padded speech
//! islands of bounded length avoids both failure modes without any model download.
//!
//! Detection is frame based (20 ms): a frame is speech when its voice-band energy
//! rises a margin above an adaptive noise floor, most of its energy lies in the voice
//! band (rejecting hum/rumble), and its zero-crossing rate is not noise-like (rejecting
//! hiss). Runs are then cleaned (short blips dropped, gaps < 0.45 s merged), long runs
//! are split at local energy minima, and islands are padded by 0.20 s.

use std::ops::Range;

/// Tunables for [`detect_speech_islands`].
#[derive(Debug, Clone)]
pub struct VadConfig {
    pub frame_sec: f64,
    /// Required voice-band energy above the adaptive noise floor.
    pub margin_db: f64,
    /// Frames quieter than this (dBFS) are never speech.
    pub absolute_floor_db: f64,
    /// Minimum fraction of frame energy inside the voice band.
    pub min_voice_band_ratio: f64,
    /// Maximum zero-crossing rate (crossings per sample) before a frame is noise-like.
    pub max_zcr: f64,
    /// Speech runs shorter than this are treated as clicks.
    pub min_speech_sec: f64,
    /// Gaps shorter than this between speech runs are bridged.
    pub merge_gap_sec: f64,
    /// Padding added on both sides of an island (not at forced split points).
    pub pad_sec: f64,
    /// Islands longer than this (after padding) are split at local energy minima.
    pub max_island_sec: f64,
    /// Islands whose unpadded speech is shorter than this are dropped.
    pub min_island_sec: f64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_sec: 0.02,
            margin_db: 9.0,
            absolute_floor_db: -60.0,
            min_voice_band_ratio: 0.25,
            max_zcr: 0.40,
            min_speech_sec: 0.08,
            merge_gap_sec: 0.45,
            pad_sec: 0.20,
            max_island_sec: 24.0,
            min_island_sec: 0.20,
        }
    }
}

/// A padded region of audio that contains speech.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechIsland {
    pub start_sec: f64,
    pub end_sec: f64,
}

impl SpeechIsland {
    /// Island length in seconds.
    pub fn duration_sec(&self) -> f64 {
        self.end_sec - self.start_sec
    }

    /// Sample index range of this island, clamped to `total_samples`.
    pub fn sample_range(&self, sample_rate: u32, total_samples: usize) -> Range<usize> {
        let to_index =
            |sec: f64| ((sec * sample_rate as f64).round().max(0.0) as usize).min(total_samples);
        to_index(self.start_sec)..to_index(self.end_sec)
    }
}

#[derive(Debug, Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    pad_start: bool,
    pad_end: bool,
}

/// Detect speech islands in mono PCM samples (`-1.0..=1.0`).
pub fn detect_speech_islands(
    samples: &[f32],
    sample_rate: u32,
    config: &VadConfig,
) -> Vec<SpeechIsland> {
    let frame_len = ((config.frame_sec * sample_rate as f64).round() as usize).max(1);
    let frames = frame_features(samples, sample_rate, frame_len);
    if frames.is_empty() {
        return Vec::new();
    }

    let flags = classify_frames(&frames, config);
    let frame_sec = frame_len as f64 / sample_rate as f64;
    let to_frames = |sec: f64| (sec / frame_sec).round() as usize;

    let mut runs = speech_runs(&flags)
        .into_iter()
        .filter(|run| run.end - run.start >= to_frames(config.min_speech_sec).max(1))
        .collect::<Vec<_>>();
    runs = merge_close_runs(runs, to_frames(config.merge_gap_sec));
    runs.retain(|run| run.end - run.start >= to_frames(config.min_island_sec).max(1));

    let max_unpadded = to_frames((config.max_island_sec - 2.0 * config.pad_sec).max(1.0)).max(2);
    let energies = frames.iter().map(|f| f.energy_db).collect::<Vec<_>>();
    let runs = runs
        .into_iter()
        .flat_map(|run| split_long_run(run, max_unpadded, &energies))
        .collect::<Vec<_>>();

    let total_sec = samples.len() as f64 / sample_rate as f64;
    runs.into_iter()
        .map(|run| {
            let start = run.start as f64 * frame_sec;
            let end = (run.end as f64 * frame_sec).min(total_sec);
            SpeechIsland {
                start_sec: if run.pad_start {
                    (start - config.pad_sec).max(0.0)
                } else {
                    start
                },
                end_sec: if run.pad_end {
                    (end + config.pad_sec).min(total_sec)
                } else {
                    end
                },
            }
        })
        .filter(|island| island.end_sec > island.start_sec)
        .collect()
}

/// Group consecutive islands into windows no longer than `max_window_sec`.
///
/// Used by remote ASR backends with upload size limits: each window spans from its
/// first island's start to its last island's end.
pub fn group_islands(islands: &[SpeechIsland], max_window_sec: f64) -> Vec<SpeechIsland> {
    group_nearby_islands(islands, max_window_sec, f64::INFINITY)
}

/// Like [`group_islands`], but never bridges a silence longer than `max_gap_sec`.
///
/// In-process engines gain context from longer windows, yet must not be fed the long
/// pauses VAD exists to remove.
pub fn group_nearby_islands(
    islands: &[SpeechIsland],
    max_window_sec: f64,
    max_gap_sec: f64,
) -> Vec<SpeechIsland> {
    let mut windows: Vec<SpeechIsland> = Vec::new();
    for island in islands {
        match windows.last_mut() {
            Some(window)
                if island.end_sec - window.start_sec <= max_window_sec
                    && island.start_sec - window.end_sec <= max_gap_sec =>
            {
                window.end_sec = island.end_sec;
            }
            _ => windows.push(*island),
        }
    }
    windows
}

/// Pauses up to this length stay inside a decoding window so sentences keep their context.
const MAX_WINDOW_GAP_SEC: f64 = 1.0;

/// Windows of audio to decode with an in-process ONNX engine.
///
/// With VAD on, nearby speech islands are grouped up to `max_window_sec`. With VAD off the
/// whole recording is one window (the engines split long audio themselves).
pub fn speech_windows(
    samples: &[f32],
    sample_rate: u32,
    vad_enabled: bool,
    max_window_sec: f64,
) -> Vec<SpeechIsland> {
    let mut windows = if vad_enabled {
        let islands = detect_speech_islands(samples, sample_rate, &VadConfig::default());
        group_nearby_islands(&islands, max_window_sec, MAX_WINDOW_GAP_SEC)
    } else {
        vec![SpeechIsland {
            start_sec: 0.0,
            end_sec: samples.len() as f64 / sample_rate as f64,
        }]
    };
    windows.retain(|window| !window.sample_range(sample_rate, samples.len()).is_empty());
    windows
}

/// Silence kept between two speech windows by [`CompactSpeech`]. Longer than any pause
/// within a window, so that models still hear a break there.
const COMPACT_GAP_SEC: f64 = 2.0;

/// A recording reduced to its speech windows, for models that must see all of it at once.
///
/// Diarization numbers speakers by first appearance, so transcribing the windows one by one
/// would give the same person different numbers. Here the windows are joined in order, with
/// true silence of at most [`COMPACT_GAP_SEC`] in place of whatever was between them.
#[derive(Debug, Clone)]
pub struct CompactSpeech {
    pub samples: Vec<f32>,
    pieces: Vec<CompactPiece>,
}

#[derive(Debug, Clone, Copy)]
struct CompactPiece {
    compact_start_sec: f64,
    source: SpeechIsland,
}

impl CompactSpeech {
    /// Join `windows` (sorted, not overlapping) of `samples`.
    pub fn new(samples: &[f32], sample_rate: u32, windows: &[SpeechIsland]) -> Self {
        let to_sec = |index: usize| index as f64 / sample_rate as f64;
        let max_gap = (COMPACT_GAP_SEC * sample_rate as f64) as usize;
        let mut compact = Vec::new();
        let mut pieces = Vec::with_capacity(windows.len());
        let mut previous_end = None;
        for window in windows {
            let range = window.sample_range(sample_rate, samples.len());
            if range.is_empty() {
                continue;
            }
            if let Some(end) = previous_end {
                let gap = range.start.saturating_sub(end).min(max_gap);
                compact.resize(compact.len() + gap, 0.0);
            }
            previous_end = Some(range.end);
            pieces.push(CompactPiece {
                compact_start_sec: to_sec(compact.len()),
                source: SpeechIsland {
                    start_sec: to_sec(range.start),
                    end_sec: to_sec(range.end),
                },
            });
            compact.extend_from_slice(&samples[range]);
        }
        Self {
            samples: compact,
            pieces,
        }
    }

    /// Time range in the recording of a word at `start_sec..end_sec` of [`Self::samples`].
    ///
    /// The word belongs to the window nearest to its middle and never extends past it.
    pub fn to_source(&self, start_sec: f64, end_sec: f64) -> (f64, f64) {
        let middle = (start_sec + end_sec) / 2.0;
        let distance = |piece: &CompactPiece| {
            let end = piece.compact_start_sec + piece.source.duration_sec();
            (piece.compact_start_sec - middle).max(middle - end)
        };
        let Some(piece) = self
            .pieces
            .iter()
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        else {
            return (start_sec, end_sec);
        };
        let shift = |sec: f64| {
            (sec - piece.compact_start_sec + piece.source.start_sec)
                .clamp(piece.source.start_sec, piece.source.end_sec)
        };
        (shift(start_sec), shift(end_sec))
    }
}

#[derive(Debug, Clone, Copy)]
struct FrameFeature {
    energy_db: f64,
    voice_ratio: f64,
    zcr: f64,
}

fn frame_features(samples: &[f32], sample_rate: u32, frame_len: usize) -> Vec<FrameFeature> {
    let fs = sample_rate as f64;
    let mut dc_block = Biquad::highpass(fs, 60.0, 0.707);
    let mut voice_hp1 = Biquad::highpass(fs, 150.0, 0.707);
    let mut voice_hp2 = Biquad::highpass(fs, 150.0, 0.707);
    let mut voice_lp = Biquad::lowpass(fs, (fs * 0.45).min(4000.0), 0.707);

    let mut features = Vec::with_capacity(samples.len() / frame_len + 1);
    for frame in samples.chunks(frame_len) {
        if frame.len() < frame_len / 2 {
            break;
        }
        let mut total = 0.0f64;
        let mut voice = 0.0f64;
        let mut crossings = 0usize;
        let mut prev = 0.0f64;
        for (index, &sample) in frame.iter().enumerate() {
            let x = dc_block.process(sample as f64);
            let v = voice_lp.process(voice_hp2.process(voice_hp1.process(x)));
            total += x * x;
            voice += v * v;
            if index > 0 && (x >= 0.0) != (prev >= 0.0) {
                crossings += 1;
            }
            prev = x;
        }
        let n = frame.len() as f64;
        features.push(FrameFeature {
            energy_db: 10.0 * (voice / n + 1e-12).log10(),
            voice_ratio: voice / (total + 1e-12),
            zcr: crossings as f64 / n,
        });
    }
    features
}

fn classify_frames(frames: &[FrameFeature], config: &VadConfig) -> Vec<bool> {
    let mut sorted = frames.iter().map(|f| f.energy_db).collect::<Vec<_>>();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let percentile = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    // A recording that is speech end-to-end has no quiet frames, so the low percentile
    // alone would sit on speech; bounding it below the loud percentile keeps a usable
    // floor in that case.
    let mut floor = percentile(0.10).min(percentile(0.90) - 15.0).max(-100.0);

    frames
        .iter()
        .map(|frame| {
            let energy = frame.energy_db;
            if energy < floor {
                floor = 0.7 * floor + 0.3 * energy;
            } else if energy < floor + config.margin_db {
                // Background drift: follow slowly rising noise, but never speech.
                floor = 0.99 * floor + 0.01 * energy;
            }
            let threshold = (floor + config.margin_db).max(config.absolute_floor_db);
            energy > threshold
                && frame.voice_ratio >= config.min_voice_band_ratio
                && frame.zcr <= config.max_zcr
        })
        .collect()
}

fn speech_runs(flags: &[bool]) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut start = None;
    for (index, &is_speech) in flags.iter().enumerate() {
        match (is_speech, start) {
            (true, None) => start = Some(index),
            (false, Some(s)) => {
                runs.push(Run {
                    start: s,
                    end: index,
                    pad_start: true,
                    pad_end: true,
                });
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push(Run {
            start: s,
            end: flags.len(),
            pad_start: true,
            pad_end: true,
        });
    }
    runs
}

fn merge_close_runs(runs: Vec<Run>, max_gap: usize) -> Vec<Run> {
    let mut merged: Vec<Run> = Vec::with_capacity(runs.len());
    for run in runs {
        match merged.last_mut() {
            Some(last) if run.start.saturating_sub(last.end) < max_gap => last.end = run.end,
            _ => merged.push(run),
        }
    }
    merged
}

fn split_long_run(run: Run, max_len: usize, energies: &[f64]) -> Vec<Run> {
    let mut pieces = Vec::new();
    let mut current = run;
    while current.end - current.start > max_len {
        let search = (current.start + max_len / 2)..(current.start + max_len);
        let split = search
            .min_by(|&a, &b| smoothed(energies, a).total_cmp(&smoothed(energies, b)))
            .unwrap_or(current.start + max_len);
        pieces.push(Run {
            start: current.start,
            end: split,
            pad_start: current.pad_start,
            pad_end: false,
        });
        current = Run {
            start: split,
            end: current.end,
            pad_start: false,
            pad_end: current.pad_end,
        };
    }
    pieces.push(current);
    pieces
}

fn smoothed(energies: &[f64], index: usize) -> f64 {
    let lo = index.saturating_sub(2);
    let hi = (index + 3).min(energies.len());
    energies[lo..hi].iter().sum::<f64>() / (hi - lo).max(1) as f64
}

/// RBJ biquad filter (transposed direct form II).
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn highpass(fs: f64, f0: f64, q: f64) -> Self {
        let (cos, alpha) = Self::prewarp(fs, f0, q);
        Self::normalized(
            (1.0 + cos) / 2.0,
            -(1.0 + cos),
            (1.0 + cos) / 2.0,
            1.0 + alpha,
            -2.0 * cos,
            1.0 - alpha,
        )
    }

    fn lowpass(fs: f64, f0: f64, q: f64) -> Self {
        let (cos, alpha) = Self::prewarp(fs, f0, q);
        Self::normalized(
            (1.0 - cos) / 2.0,
            1.0 - cos,
            (1.0 - cos) / 2.0,
            1.0 + alpha,
            -2.0 * cos,
            1.0 - alpha,
        )
    }

    fn prewarp(fs: f64, f0: f64, q: f64) -> (f64, f64) {
        let w0 = 2.0 * std::f64::consts::PI * f0 / fs;
        (w0.cos(), w0.sin() / (2.0 * q))
    }

    fn normalized(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;

    /// Deterministic low-level background noise.
    fn noise(seconds: f64, amplitude: f32, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..(seconds * SR as f64) as usize)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * amplitude
            })
            .collect()
    }

    /// Voiced, syllable-modulated harmonic signal resembling speech.
    fn add_speech(signal: &mut [f32], start_sec: f64, end_sec: f64) {
        let start = (start_sec * SR as f64) as usize;
        let end = ((end_sec * SR as f64) as usize).min(signal.len());
        for (i, sample) in signal[start..end].iter_mut().enumerate() {
            let t = i as f64 / SR as f64;
            let envelope = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 4.0 * t).sin();
            let voiced = (1..=8)
                .map(|k| (2.0 * std::f64::consts::PI * 160.0 * k as f64 * t).sin())
                .sum::<f64>()
                / 8.0;
            *sample += (0.3 * envelope * voiced) as f32;
        }
    }

    fn detect(signal: &[f32]) -> Vec<SpeechIsland> {
        detect_speech_islands(signal, SR, &VadConfig::default())
    }

    #[test]
    fn test_vad_silence_and_noise_yield_no_islands() {
        assert!(detect(&vec![0.0; SR as usize * 3]).is_empty());
        assert!(detect(&noise(5.0, 0.01, 7)).is_empty());
    }

    #[test]
    fn test_vad_low_frequency_hum_is_not_speech() {
        let hum = (0..SR as usize * 4)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 50.0 * i as f32 / SR as f32).sin())
            .collect::<Vec<_>>();
        assert!(detect(&hum).is_empty());
    }

    #[test]
    fn test_vad_single_burst_is_padded_island() {
        let mut signal = noise(5.0, 0.001, 1);
        add_speech(&mut signal, 1.0, 2.5);

        let islands = detect(&signal);

        assert_eq!(islands.len(), 1, "{islands:?}");
        assert!((islands[0].start_sec - 0.8).abs() < 0.1, "{islands:?}");
        assert!((islands[0].end_sec - 2.7).abs() < 0.15, "{islands:?}");
    }

    #[test]
    fn test_vad_short_gaps_merge_long_gaps_split() {
        let mut signal = noise(8.0, 0.001, 2);
        add_speech(&mut signal, 1.0, 2.0);
        add_speech(&mut signal, 2.3, 3.0);
        add_speech(&mut signal, 4.5, 5.5);

        let islands = detect(&signal);

        assert_eq!(islands.len(), 2, "{islands:?}");
        assert!(islands[0].start_sec < 1.0 && islands[0].end_sec > 3.0);
        assert!(islands[1].start_sec > 4.0 && islands[1].end_sec < 6.0);
    }

    #[test]
    fn test_vad_long_speech_split_into_bounded_non_overlapping_islands() {
        let mut signal = noise(62.0, 0.001, 3);
        add_speech(&mut signal, 1.0, 61.0);
        let config = VadConfig::default();

        let islands = detect(&signal);

        assert!(islands.len() >= 3, "{islands:?}");
        for island in &islands {
            assert!(
                island.duration_sec() <= config.max_island_sec + 1e-6,
                "{island:?}"
            );
        }
        for pair in islands.windows(2) {
            assert!(pair[0].end_sec <= pair[1].start_sec + 1e-9, "{pair:?}");
        }
        let covered: f64 = islands.iter().map(SpeechIsland::duration_sec).sum();
        assert!(covered > 55.0, "covered {covered}");
    }

    #[test]
    fn test_group_islands_respects_window_limit() {
        let islands = [
            SpeechIsland {
                start_sec: 0.0,
                end_sec: 100.0,
            },
            SpeechIsland {
                start_sec: 200.0,
                end_sec: 500.0,
            },
            SpeechIsland {
                start_sec: 550.0,
                end_sec: 700.0,
            },
        ];
        let windows = group_islands(&islands, 600.0);
        assert_eq!(windows.len(), 2);
        assert_eq!((windows[0].start_sec, windows[0].end_sec), (0.0, 500.0));
        assert_eq!((windows[1].start_sec, windows[1].end_sec), (550.0, 700.0));
    }

    #[test]
    fn test_group_nearby_islands_does_not_bridge_long_silence() {
        let island = |start_sec, end_sec| SpeechIsland { start_sec, end_sec };
        let islands = [island(0.0, 2.0), island(2.5, 4.0), island(9.0, 10.0)];
        let windows = group_nearby_islands(&islands, 30.0, 1.0);
        assert_eq!(windows, [island(0.0, 4.0), island(9.0, 10.0)]);
    }

    #[test]
    fn test_speech_windows_without_vad_cover_everything_and_skip_empty_audio() {
        let windows = speech_windows(&vec![0.0; 32_000], 16_000, false, 30.0);
        assert_eq!(
            windows,
            [SpeechIsland {
                start_sec: 0.0,
                end_sec: 2.0
            }]
        );
        assert!(speech_windows(&[], 16_000, false, 30.0).is_empty());
        assert!(speech_windows(&vec![0.0; 32_000], 16_000, true, 30.0).is_empty());
    }

    #[test]
    fn test_sample_range_clamps() {
        let island = SpeechIsland {
            start_sec: 0.5,
            end_sec: 10.0,
        };
        assert_eq!(island.sample_range(SR, 16_000), 8_000..16_000);
    }

    #[test]
    fn test_compact_speech_drops_outer_audio_and_shortens_long_gaps() {
        let rate = 100;
        let island = |start_sec: f64, end_sec: f64| SpeechIsland { start_sec, end_sec };
        // Every sample is non-zero, so anything between the windows would show.
        let samples = vec![1.0; 60 * rate as usize];
        let windows = [island(5.0, 8.0), island(9.5, 11.0), island(40.0, 42.0)];

        let compact = CompactSpeech::new(&samples, rate, &windows);

        // 3 s + 1.5 s gap + 1.5 s + 2 s shortened gap + 2 s
        assert_eq!(compact.samples.len(), 10 * rate as usize);
        let silent = |from: f64, to: f64| {
            compact.samples[(from * 100.0) as usize..(to * 100.0) as usize]
                .iter()
                .all(|sample| *sample == 0.0)
        };
        assert!(silent(3.0, 4.5) && silent(6.0, 8.0));
        assert_eq!(compact.samples.iter().sum::<f32>(), 650.0);

        assert_eq!(compact.to_source(0.5, 1.0), (5.5, 6.0));
        assert_eq!(compact.to_source(5.0, 5.5), (10.0, 10.5));
        assert_eq!(compact.to_source(8.5, 9.0), (40.5, 41.0));
        // Model timings are coarse: a word may start just before its window.
        assert_eq!(compact.to_source(7.9, 8.4), (40.0, 40.4));
    }

    #[test]
    fn test_compact_speech_of_the_whole_recording_changes_nothing() {
        let samples = (0..500).map(|i| i as f32).collect::<Vec<_>>();
        let whole = speech_windows(&samples, 100, false, 60.0);
        let compact = CompactSpeech::new(&samples, 100, &whole);
        assert_eq!(compact.samples, samples);
        assert_eq!(compact.to_source(1.25, 2.5), (1.25, 2.5));
    }
}
