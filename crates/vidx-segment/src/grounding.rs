//! Cross-modal grounding of speech to screenshots.
//!
//! Instructions are spoken *before* the screen reacts: "click Install" is heard, then the
//! dialog opens, then it settles. Picking the frame at speech onset therefore shows the
//! state the speaker is leaving. Every utterance/frame pair is scored on timing relative to
//! the spoken cue, on UI text that newly appeared, on the size of the settled change and on
//! sharpness; a monotonic Viterbi pass then picks the best frame sequence that never jumps
//! back in time.

use std::collections::HashSet;
use vidx_core::{
    FrameKind, FrameVisualMeta, GroundedStep, GroundingBreakdown, TranscriptSegment,
    TranscriptTimeline, TranscriptWord, is_cjk, join_transcript_pieces,
};

use crate::text::{content_tokens, ends_sentence, fold_char, truncate_chars};

/// Shortest utterance worth its own step unless a pause or speaker change isolates it.
const MIN_UTTERANCE_SEC: f64 = 2.5;
/// Longest utterance before it is split at its widest pause.
const MAX_UTTERANCE_SEC: f64 = 15.0;
/// Pause that ends an utterance which already reached the minimum length.
const SOFT_PAUSE_SEC: f64 = 0.6;
/// Pause that always ends an utterance.
const HARD_PAUSE_SEC: f64 = 2.0;

/// Frames this long before an utterance are still candidates.
const WINDOW_BEFORE_SEC: f64 = 1.5;
/// Frames this long after an utterance are still candidates (action plus UI settling).
const WINDOW_AFTER_SEC: f64 = 4.5;
/// Bounds of the post-cue plateau in which the result of an action is on screen.
const ACTION_LAG_MIN_SEC: f64 = 0.25;
const ACTION_LAG_MAX_SEC: f64 = 3.5;
/// Weaker responses mean the frame is not what the cue refers to.
const MIN_CUE_RESPONSE: f64 = 0.3;
/// Temporal score of a frame captured before the window that is still on screen.
const CARRIED_OVER_PROXIMITY: f64 = 0.35;

const WEIGHT_TEMPORAL: f64 = 0.20;
const WEIGHT_DEICTIC: f64 = 0.30;
const WEIGHT_OCR: f64 = 0.25;
const WEIGHT_CHANGE: f64 = 0.15;
const WEIGHT_SHARPNESS: f64 = 0.10;
/// Captions exist for a few frames only, so they add a bonus instead of a weighted term.
const CAPTION_BONUS: f64 = 0.10;
/// Matching this many newly shown tokens already counts as full overlap.
const OCR_FULL_MATCH_TOKENS: usize = 3;

const OCR_SNIPPET_CHARS: usize = 160;

/// English cue verbs and deictics, matched with their regular inflections.
const ENGLISH_CUES: &[&str] = &[
    "click",
    "open",
    "run",
    "wait",
    "message",
    "read",
    "terms",
    "install",
    "delete",
    "navigate",
    "enter",
    "download",
    "save",
    "see",
    "here",
    "select",
    "choose",
    "press",
    "type",
    "tap",
    "close",
    "next",
    "uninstall",
    "launch",
];

/// Japanese cues; earlier entries win, so longer phrases precede their prefixes.
const JAPANESE_CUES: &[&str] = &[
    "この画面",
    "このボタン",
    "こちら",
    "ここ",
    "クリック",
    "タップ",
    "ダウンロード",
    "アンインストール",
    "インストール",
    "貼り付け",
    "選択",
    "選ん",
    "選び",
    "入力",
    "表示",
    "設定",
    "保存",
    "削除",
    "実行",
    "起動",
    "押",
    "開",
    "次",
];

/// Compounds in which a single-kanji cue has an unrelated meaning.
const JAPANESE_CUE_EXCEPTIONS: &[&str] = &[
    "開発", "開催", "開示", "開封", "公開", "展開", "再開", "目次", "次第", "次元", "次期", "年次",
    "一次", "二次", "三次", "順次", "押収",
];

/// A natural stretch of speech by one speaker.
#[derive(Debug, Clone, PartialEq)]
pub struct UtteranceSpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    /// Word timings when the transcript has them.
    pub words: Vec<TranscriptWord>,
    pub speaker: Option<String>,
}

/// An extracted frame that speech may be grounded to.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateFrame {
    pub path: String,
    pub at_sec: f64,
    pub kind: FrameKind,
    /// Scanner scores, OCR text and caption known so far.
    pub meta: FrameVisualMeta,
}

/// Grounding of a whole timeline.
#[derive(Debug, Clone, Default)]
pub struct GroundingResult {
    /// One step per utterance, in order.
    pub steps: Vec<GroundedStep>,
    /// Updated metadata per input frame, in input order.
    pub frame_meta: Vec<FrameVisualMeta>,
}

// ---------------------------------------------------------------------------
// Utterance splitting
// ---------------------------------------------------------------------------

/// Cut segments without word timings into sentences with interpolated times.
///
/// A word-less segment belongs to one chunk as a whole, so a long one spanning a chunk
/// boundary would drag its later sentences into the wrong chunk.
pub fn split_wordless_segments(timeline: &TranscriptTimeline) -> TranscriptTimeline {
    let segments = timeline
        .segments
        .iter()
        .flat_map(|segment| {
            if !segment.words.is_empty() {
                return vec![segment.clone()];
            }
            timed_sentences(&segment.text, segment.start_sec, segment.end_sec)
                .into_iter()
                .map(|(text, start_sec, end_sec)| TranscriptSegment {
                    start_sec,
                    end_sec,
                    text: text.trim().to_string(),
                    ..segment.clone()
                })
                .filter(|piece| !piece.text.is_empty())
                .collect()
        })
        .collect();
    TranscriptTimeline { segments }
}

/// Smallest piece of transcript that is never split: one word, or one sentence when the
/// transcript has no word timings.
struct Atom {
    start_sec: f64,
    end_sec: f64,
    /// Original text including trailing whitespace, so atoms of one segment concatenate.
    text: String,
    word: Option<TranscriptWord>,
    speaker: Option<String>,
    segment: usize,
}

/// Split a transcript into utterances of roughly 2.5-15 s at pauses, sentence ends and
/// speaker changes.
pub fn split_utterances(timeline: &TranscriptTimeline) -> Vec<UtteranceSpan> {
    let mut groups: Vec<Vec<Atom>> = Vec::new();
    let mut current: Vec<Atom> = Vec::new();

    for atom in atoms(timeline) {
        if let (Some(first), Some(last)) = (current.first(), current.last()) {
            let pause = atom.start_sec - last.end_sec;
            let long_enough = last.end_sec - first.start_sec >= MIN_UTTERANCE_SEC;
            if speaker_changes(&current, &atom)
                || pause >= HARD_PAUSE_SEC
                || (long_enough && (pause >= SOFT_PAUSE_SEC || ends_sentence(&last.text)))
            {
                groups.push(std::mem::take(&mut current));
            } else if atom.end_sec - first.start_sec > MAX_UTTERANCE_SEC {
                let tail = current.split_off(widest_pause(&current));
                groups.push(std::mem::replace(&mut current, tail));
            }
        }
        current.push(atom);
    }
    if !current.is_empty() {
        groups.push(current);
    }

    merge_short_tails(groups)
        .into_iter()
        .map(|group| utterance(&group))
        .filter(|utterance| !utterance.text.is_empty())
        .collect()
}

fn speaker_changes(group: &[Atom], next: &Atom) -> bool {
    let current = group.iter().rev().find_map(|atom| atom.speaker.as_deref());
    matches!((current, next.speaker.as_deref()), (Some(a), Some(b)) if a != b)
}

/// Index at which to split an over-long group: after its widest pause, once the left part is
/// long enough. Later positions win ties. Returns the group length when nothing fits.
fn widest_pause(group: &[Atom]) -> usize {
    let start = group[0].start_sec;
    (1..group.len())
        .filter(|&index| group[index - 1].end_sec - start >= MIN_UTTERANCE_SEC)
        .max_by(|&a, &b| {
            let pause = |index: usize| group[index].start_sec - group[index - 1].end_sec;
            pause(a).total_cmp(&pause(b))
        })
        .unwrap_or(group.len())
}

/// Attach fragments left over after a sentence or length split to the preceding utterance.
fn merge_short_tails(groups: Vec<Vec<Atom>>) -> Vec<Vec<Atom>> {
    let mut merged: Vec<Vec<Atom>> = Vec::new();
    for group in groups {
        if let Some(previous) = merged.last_mut()
            && let (Some(first), Some(last)) = (group.first(), group.last())
            && let (Some(start), Some(end)) = (previous.first(), previous.last())
            && last.end_sec - first.start_sec < MIN_UTTERANCE_SEC
            && first.start_sec - end.end_sec < SOFT_PAUSE_SEC
            && last.end_sec - start.start_sec <= MAX_UTTERANCE_SEC
            && !speaker_changes(previous, first)
        {
            previous.extend(group);
        } else {
            merged.push(group);
        }
    }
    merged
}

fn utterance(group: &[Atom]) -> UtteranceSpan {
    // Atoms of one segment carry their own whitespace; segments are joined script-aware.
    let mut pieces: Vec<(usize, String)> = Vec::new();
    for atom in group {
        match pieces.last_mut() {
            Some((segment, text)) if *segment == atom.segment => text.push_str(&atom.text),
            _ => pieces.push((atom.segment, atom.text.clone())),
        }
    }
    UtteranceSpan {
        start_sec: group.first().map_or(0.0, |atom| atom.start_sec),
        end_sec: group.iter().map(|atom| atom.end_sec).fold(0.0, f64::max),
        text: join_transcript_pieces(pieces.iter().map(|(_, text)| text.as_str())),
        words: group.iter().filter_map(|atom| atom.word.clone()).collect(),
        speaker: group.iter().find_map(|atom| atom.speaker.clone()),
    }
}

fn atoms(timeline: &TranscriptTimeline) -> Vec<Atom> {
    let mut atoms = Vec::new();
    for (segment_index, segment) in timeline.segments.iter().enumerate() {
        if segment.words.is_empty() {
            let pieces = timed_sentences(&segment.text, segment.start_sec, segment.end_sec);
            atoms.extend(pieces.into_iter().map(|(text, start_sec, end_sec)| Atom {
                start_sec,
                end_sec,
                text,
                word: None,
                speaker: segment.speaker.clone(),
                segment: segment_index,
            }));
            continue;
        }
        let texts = word_slices(&segment.text, &segment.words);
        for (index, word) in segment.words.iter().enumerate() {
            let text = match &texts {
                Some(texts) => texts[index].clone(),
                None => spaced_word(&segment.words, index),
            };
            atoms.push(Atom {
                start_sec: word.start_sec,
                end_sec: word.end_sec.max(word.start_sec),
                text,
                word: Some(word.clone()),
                speaker: word.speaker.clone().or_else(|| segment.speaker.clone()),
                segment: segment_index,
            });
        }
    }
    atoms
}

/// Text of each word sliced out of the segment text, which keeps the punctuation that bare
/// word timings lack. `None` when the words do not line up with the text.
fn word_slices(text: &str, words: &[TranscriptWord]) -> Option<Vec<String>> {
    let mut starts = Vec::with_capacity(words.len());
    let mut cursor = 0;
    for word in words {
        let needle = word.word.trim();
        let found = cursor + text[cursor..].find(needle)?;
        starts.push(found);
        cursor = found + needle.len();
    }
    // Leading punctuation belongs to the first word.
    if let Some(first) = starts.first_mut() {
        *first = 0;
    }
    Some(
        starts
            .iter()
            .enumerate()
            .map(|(index, &start)| {
                let end = starts.get(index + 1).copied().unwrap_or(text.len());
                text[start..end].to_string()
            })
            .collect(),
    )
}

/// Word text plus a trailing space where the script needs one before the next word.
fn spaced_word(words: &[TranscriptWord], index: usize) -> String {
    let word = words[index].word.trim();
    match words.get(index + 1) {
        Some(next) => {
            let joined = join_transcript_pieces([word, next.word.trim()]);
            joined[..joined.len() - next.word.trim().len()].to_string()
        }
        None => word.to_string(),
    }
}

/// Sentences of a word-less segment with times interpolated by character position.
/// Sentences too long for one utterance are cut further at commas or spaces.
fn timed_sentences(text: &str, start_sec: f64, end_sec: f64) -> Vec<(String, f64, f64)> {
    let total = text.chars().count();
    if total == 0 {
        return Vec::new();
    }
    let duration = (end_sec - start_sec).max(0.0);
    let max_chars = (duration > MAX_UTTERANCE_SEC)
        .then(|| ((total as f64 * MAX_UTTERANCE_SEC / duration).floor() as usize).max(1));
    let time_at = |chars: usize| start_sec + duration * chars as f64 / total as f64;

    let mut out = Vec::new();
    let mut piece = String::new();
    let mut piece_chars = 0;
    let mut done = 0;
    let mut characters = text.chars().peekable();
    while let Some(c) = characters.next() {
        piece.push(c);
        piece_chars += 1;
        let next_is_gap = characters.peek().is_none_or(|next| next.is_whitespace());
        let sentence_end =
            matches!(c, '。' | '！' | '？') || (matches!(c, '.' | '!' | '?') && next_is_gap);
        let soft_cut = max_chars.is_some_and(|max_chars| {
            piece_chars * 4 >= max_chars * 3
                && (c.is_whitespace()
                    || matches!(c, '、' | ',')
                    || is_cjk(c) && piece_chars >= max_chars)
        });
        if sentence_end || soft_cut || characters.peek().is_none() {
            let end = done + piece_chars;
            out.push((std::mem::take(&mut piece), time_at(done), time_at(end)));
            done = end;
            piece_chars = 0;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Cue detection
// ---------------------------------------------------------------------------

/// A spoken word that points at the screen or announces an action.
#[derive(Debug, Clone, PartialEq)]
pub struct SpokenCue {
    /// The cue as spoken, lowercased (`clicking`, `ここ`).
    pub text: String,
    pub at_sec: f64,
}

/// Find deictic and action cues with the time each one is spoken.
pub fn find_cues(utterance: &UtteranceSpan) -> Vec<SpokenCue> {
    let chars = timed_chars(utterance);
    let folded = chars.iter().map(|(c, _)| *c).collect::<Vec<_>>();
    let matches_at = |index: usize, pattern: &str| {
        let mut position = index;
        pattern.chars().all(|c| {
            let hit = folded.get(position) == Some(&c);
            position += 1;
            hit
        })
    };

    let mut cues = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if folded[index].is_ascii_alphabetic() {
            let end = (index..folded.len())
                .find(|&i| !folded[i].is_ascii_alphanumeric())
                .unwrap_or(folded.len());
            let token = folded[index..end].iter().collect::<String>();
            if ENGLISH_CUES.iter().any(|stem| is_inflection(&token, stem)) {
                cues.push(SpokenCue {
                    text: token,
                    at_sec: chars[index].1,
                });
            }
            index = end;
            continue;
        }
        if let Some(compound) = JAPANESE_CUE_EXCEPTIONS
            .iter()
            .find(|compound| matches_at(index, compound))
        {
            index += compound.chars().count();
            continue;
        }
        if let Some(cue) = JAPANESE_CUES.iter().find(|cue| matches_at(index, cue)) {
            cues.push(SpokenCue {
                text: cue.to_string(),
                at_sec: chars[index].1,
            });
            index += cue.chars().count();
            continue;
        }
        index += 1;
    }
    cues
}

fn is_inflection(token: &str, stem: &str) -> bool {
    let Some(suffix) = token.strip_prefix(stem) else {
        // "navigating", "saving"
        return stem
            .strip_suffix('e')
            .and_then(|base| token.strip_prefix(base))
            .is_some_and(|suffix| suffix == "ing");
    };
    let doubled = stem
        .chars()
        .last()
        .and_then(|last| suffix.strip_prefix(last))
        .is_some_and(|rest| matches!(rest, "ing" | "ed"));
    matches!(suffix, "" | "s" | "es" | "ed" | "ing")
        || (suffix == "d" && stem.ends_with('e'))
        || doubled
}

/// Folded characters of an utterance with the time each is spoken: interpolated inside
/// words, or across the whole span without word timings.
fn timed_chars(utterance: &UtteranceSpan) -> Vec<(char, f64)> {
    let spread = |text: &str, start: f64, end: f64| {
        let count = text.chars().count().max(1) as f64;
        text.chars()
            .enumerate()
            .map(|(i, c)| (fold_char(c), start + (end - start) * i as f64 / count))
            .collect::<Vec<_>>()
    };
    if utterance.words.is_empty() {
        return spread(&utterance.text, utterance.start_sec, utterance.end_sec);
    }
    let mut out = Vec::new();
    for (index, word) in utterance.words.iter().enumerate() {
        out.extend(spread(
            &spaced_word(&utterance.words, index),
            word.start_sec,
            word.end_sec.max(word.start_sec),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

/// Per-utterance features used against every candidate frame.
struct UtteranceFeatures {
    tokens: HashSet<String>,
    cues: Vec<SpokenCue>,
}

/// Per-frame features independent of any utterance.
struct FrameFeatures {
    /// OCR tokens, and the subset not shown on the previous frame.
    tokens: HashSet<String>,
    new_tokens: HashSet<String>,
    caption_tokens: HashSet<String>,
    change: f64,
    sharpness: f64,
}

/// Which optional signals exist at all; missing ones must not drag every score down.
struct Signals {
    ocr: bool,
    change: bool,
    sharpness: bool,
}

#[derive(Debug, Clone)]
struct PairScore {
    /// May exceed 1 by the caption bonus, so that the bonus still ranks perfect matches.
    total: f64,
    breakdown: GroundingBreakdown,
    cue: Option<String>,
}

/// Response to an action cue: low while the cue is being spoken, a plateau while the settled
/// result is on screen, then a decay as later actions become more likely.
fn action_lag_kernel(lag_sec: f64) -> f64 {
    const PEAK_SEC: f64 = 1.0;
    if lag_sec < ACTION_LAG_MIN_SEC {
        0.35 * (-(ACTION_LAG_MIN_SEC - lag_sec) / 0.5).exp()
    } else if lag_sec <= PEAK_SEC {
        0.8 + 0.2 * (lag_sec - ACTION_LAG_MIN_SEC) / (PEAK_SEC - ACTION_LAG_MIN_SEC)
    } else if lag_sec <= ACTION_LAG_MAX_SEC {
        1.0 - 0.3 * (lag_sec - PEAK_SEC) / (ACTION_LAG_MAX_SEC - PEAK_SEC)
    } else {
        0.7 * (-(lag_sec - ACTION_LAG_MAX_SEC) / 0.8).exp()
    }
}

/// How much a frame kind says about the result of an action.
fn settled_factor(kind: &FrameKind) -> f64 {
    match kind {
        FrameKind::SettledUiChange | FrameKind::SceneChange | FrameKind::TimestampCue => 1.0,
        FrameKind::Keyframe | FrameKind::Uniform | FrameKind::Periodic | FrameKind::FirstFrame => {
            0.7
        }
        FrameKind::PreTransition => 0.4,
    }
}

fn temporal_proximity(utterance: &UtteranceSpan, at_sec: f64) -> f64 {
    if at_sec < utterance.start_sec - WINDOW_BEFORE_SEC {
        CARRIED_OVER_PROXIMITY
    } else if at_sec < utterance.start_sec {
        (-(utterance.start_sec - at_sec) / 0.6)
            .exp()
            .max(CARRIED_OVER_PROXIMITY)
    } else if at_sec <= utterance.end_sec {
        1.0
    } else {
        (-(at_sec - utterance.end_sec) / 2.5).exp()
    }
}

/// Spoken tokens found on screen; tokens that just appeared count twice.
fn ocr_overlap(spoken: &HashSet<String>, frame: &FrameFeatures) -> f64 {
    if spoken.is_empty() {
        return 0.0;
    }
    let matched = spoken
        .intersection(&frame.tokens)
        .map(|token| {
            if frame.new_tokens.contains(token) {
                2.0
            } else {
                1.0
            }
        })
        .sum::<f64>();
    (matched / (2 * spoken.len().min(OCR_FULL_MATCH_TOKENS)) as f64).min(1.0)
}

fn caption_overlap(spoken: &HashSet<String>, frame: &FrameFeatures) -> f64 {
    if spoken.is_empty() {
        return 0.0;
    }
    let matched = spoken.intersection(&frame.caption_tokens).count();
    (matched as f64 / spoken.len().min(OCR_FULL_MATCH_TOKENS) as f64).min(1.0)
}

fn score_pair(
    utterance: &UtteranceSpan,
    spoken: &UtteranceFeatures,
    frame: &CandidateFrame,
    features: &FrameFeatures,
    signals: &Signals,
) -> PairScore {
    let (deictic, cue) = spoken
        .cues
        .iter()
        .map(|cue| {
            let response =
                action_lag_kernel(frame.at_sec - cue.at_sec) * settled_factor(&frame.kind);
            (response, &cue.text)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or((0.0, None), |(response, text)| {
            let anchored = response >= MIN_CUE_RESPONSE;
            (response, anchored.then(|| text.clone()))
        });

    let breakdown = GroundingBreakdown {
        temporal_proximity: temporal_proximity(utterance, frame.at_sec),
        deictic_alignment: deictic,
        ocr_overlap: ocr_overlap(&spoken.tokens, features),
        visual_change: features.change,
        sharpness: features.sharpness,
        caption_overlap: caption_overlap(&spoken.tokens, features),
    };
    let terms = [
        (true, WEIGHT_TEMPORAL, breakdown.temporal_proximity),
        (!spoken.cues.is_empty(), WEIGHT_DEICTIC, deictic),
        (
            signals.ocr && !spoken.tokens.is_empty(),
            WEIGHT_OCR,
            breakdown.ocr_overlap,
        ),
        (signals.change, WEIGHT_CHANGE, breakdown.visual_change),
        (signals.sharpness, WEIGHT_SHARPNESS, breakdown.sharpness),
    ];
    let (sum, weight) = terms
        .iter()
        .filter(|(available, _, _)| *available)
        .fold((0.0, 0.0), |(sum, weight), (_, w, value)| {
            (sum + w * value, weight + w)
        });
    PairScore {
        total: sum / weight + CAPTION_BONUS * breakdown.caption_overlap,
        breakdown,
        cue,
    }
}

fn frame_features(frames: &[&CandidateFrame]) -> Vec<FrameFeatures> {
    let mut sharpness = frames
        .iter()
        .filter_map(|frame| frame.meta.sharpness_score)
        .collect::<Vec<_>>();
    sharpness.sort_by(f64::total_cmp);
    let typical = sharpness
        .get(sharpness.len() / 2)
        .copied()
        .unwrap_or(0.0)
        .max(1e-6);

    let mut out: Vec<FrameFeatures> = Vec::with_capacity(frames.len());
    for frame in frames {
        let tokens = content_tokens(frame.meta.ocr_text.as_deref().unwrap_or_default());
        // Nothing precedes the first frame, so its text cannot be said to have "appeared".
        let new_tokens = out.last().map_or_else(HashSet::new, |previous| {
            tokens.difference(&previous.tokens).cloned().collect()
        });
        out.push(FrameFeatures {
            new_tokens,
            caption_tokens: content_tokens(
                frame.meta.visual_caption.as_deref().unwrap_or_default(),
            ),
            change: frame.meta.change_score.map_or(0.0, |change| {
                (1.0 - (-change / 25.0).exp()) * settled_factor(&frame.kind)
            }),
            sharpness: frame
                .meta
                .sharpness_score
                .map_or(0.0, |value| value / (value + typical)),
            tokens,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Monotonic alignment
// ---------------------------------------------------------------------------

/// Best frame per utterance such that matched frame indices never decrease.
///
/// `scores[u]` lists `(frame, score)` pairs in frame order. Maximizes the total score; ties
/// go to earlier frames. Utterances without candidates stay unmatched.
fn align_monotonic(scores: &[Vec<(usize, f64)>], frame_count: usize) -> Vec<Option<usize>> {
    // best[s]: best total so far when the last matched frame is s - 1 (0 = none yet).
    let mut best = vec![f64::NEG_INFINITY; frame_count + 1];
    best[0] = 0.0;
    // Per utterance: states entered by a match, with the state they were entered from.
    let mut entered: Vec<Vec<(usize, usize)>> = Vec::with_capacity(scores.len());

    for candidates in scores {
        let mut next = best.clone();
        let mut entries = Vec::with_capacity(candidates.len());
        let mut candidates = candidates.iter().peekable();
        let (mut prefix_best, mut prefix_state) = (f64::NEG_INFINITY, 0);
        for (state, &value) in best.iter().enumerate() {
            if value > prefix_best {
                (prefix_best, prefix_state) = (value, state);
            }
            while let Some(&&(frame, score)) = candidates.peek() {
                if frame + 1 != state {
                    break;
                }
                let total = prefix_best + score;
                if total > next[state] {
                    next[state] = total;
                    entries.push((state, prefix_state));
                }
                candidates.next();
            }
        }
        best = next;
        entered.push(entries);
    }

    let mut state = (0..best.len()).fold(0, |winner, candidate| {
        if best[candidate] > best[winner] {
            candidate
        } else {
            winner
        }
    });
    let mut path = vec![None; scores.len()];
    for (utterance, entries) in entered.iter().enumerate().rev() {
        if let Some(&(_, previous)) = entries.iter().find(|(entry, _)| *entry == state) {
            path[utterance] = Some(state - 1);
            state = previous;
        }
    }
    path
}

/// Ground every utterance to the frame that best shows what is being said.
///
/// Candidates are the frames within `[start - 1.5 s, end + 4.5 s]` plus the last frame before
/// that window, which is what the screen still shows when nothing changed since.
pub fn ground_utterances(
    utterances: &[UtteranceSpan],
    frames: &[CandidateFrame],
) -> GroundingResult {
    let mut order = (0..frames.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| frames[a].at_sec.total_cmp(&frames[b].at_sec));
    let sorted = order
        .iter()
        .map(|&index| &frames[index])
        .collect::<Vec<_>>();
    let features = frame_features(&sorted);
    let signals = Signals {
        ocr: features.iter().any(|frame| !frame.tokens.is_empty()),
        change: sorted.iter().any(|frame| frame.meta.change_score.is_some()),
        sharpness: sorted
            .iter()
            .any(|frame| frame.meta.sharpness_score.is_some()),
    };

    let spoken = utterances
        .iter()
        .map(|utterance| UtteranceFeatures {
            tokens: content_tokens(&utterance.text),
            cues: find_cues(utterance),
        })
        .collect::<Vec<_>>();
    let pairs = utterances
        .iter()
        .zip(&spoken)
        .map(|(utterance, spoken)| {
            let window_start = utterance.start_sec - WINDOW_BEFORE_SEC;
            let first = sorted.partition_point(|frame| frame.at_sec < window_start);
            let end = sorted
                .partition_point(|frame| frame.at_sec <= utterance.end_sec + WINDOW_AFTER_SEC);
            (first.saturating_sub(1)..end)
                .map(|index| {
                    let score =
                        score_pair(utterance, spoken, sorted[index], &features[index], &signals);
                    (index, score)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let totals = pairs
        .iter()
        .map(|row| {
            row.iter()
                .map(|(index, score)| (*index, score.total))
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    let path = align_monotonic(&totals, sorted.len());

    let mut frame_meta = frames
        .iter()
        .map(|frame| frame.meta.clone())
        .collect::<Vec<_>>();
    let mut steps = Vec::with_capacity(utterances.len());
    for (index, utterance) in utterances.iter().enumerate() {
        let mut step = GroundedStep {
            step_index: index,
            start_sec: utterance.start_sec,
            end_sec: utterance.end_sec,
            transcript: utterance.text.clone(),
            deictic_cues: distinct_cues(&spoken[index].cues),
            speaker: utterance.speaker.clone(),
            ..GroundedStep::default()
        };
        if let Some(matched) = path[index]
            && let Some((_, score)) = pairs[index].iter().find(|(frame, _)| *frame == matched)
        {
            let frame = sorted[matched];
            step.image_path = Some(frame.path.clone());
            step.frame_at_sec = Some(frame.at_sec);
            step.grounding_score = score.total.min(1.0);
            step.grounding_breakdown = score.breakdown.clone();
            step.ocr_snippet = ocr_snippet(frame, &features[matched], &spoken[index].tokens);
            step.visual_caption = frame.meta.visual_caption.clone();

            // Several utterances can share a frame; it advertises its strongest one.
            let meta = &mut frame_meta[order[matched]];
            if meta
                .grounding_score
                .is_none_or(|best| step.grounding_score > best)
            {
                meta.grounding_score = Some(step.grounding_score);
                meta.matched_utterance = Some(utterance.text.clone());
                meta.matched_cue = score.cue.clone();
            }
        }
        steps.push(step);
    }
    GroundingResult { steps, frame_meta }
}

fn distinct_cues(cues: &[SpokenCue]) -> Vec<String> {
    let mut seen = HashSet::new();
    cues.iter()
        .filter(|cue| seen.insert(cue.text.as_str()))
        .map(|cue| cue.text.clone())
        .collect()
}

/// The on-screen lines most relevant to the utterance: spoken ones, then new ones.
fn ocr_snippet(
    frame: &CandidateFrame,
    features: &FrameFeatures,
    spoken: &HashSet<String>,
) -> Option<String> {
    let mut lines = frame
        .meta
        .ocr_text
        .as_deref()?
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let tokens = content_tokens(line);
            let rank = if !tokens.is_disjoint(spoken) {
                0
            } else if !tokens.is_disjoint(&features.new_tokens) {
                1
            } else {
                2
            };
            (rank, line)
        })
        .collect::<Vec<_>>();
    lines.sort_by_key(|(rank, _)| *rank);
    let snippet = lines
        .iter()
        .take(3)
        .map(|(_, line)| *line)
        .collect::<Vec<_>>()
        .join(" / ");
    (!snippet.is_empty()).then(|| truncate_chars(&snippet, OCR_SNIPPET_CHARS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start_sec: f64, end_sec: f64) -> TranscriptWord {
        TranscriptWord {
            word: text.to_string(),
            start_sec,
            end_sec,
            confidence: None,
            speaker: None,
        }
    }

    fn worded(text: &str, words: &[(&str, f64, f64)]) -> TranscriptSegment {
        let words = words
            .iter()
            .map(|(text, start, end)| word(text, *start, *end))
            .collect::<Vec<_>>();
        TranscriptSegment {
            words: words.clone(),
            ..TranscriptSegment::new(words[0].start_sec, words[words.len() - 1].end_sec, text)
        }
    }

    fn timeline(segments: Vec<TranscriptSegment>) -> TranscriptTimeline {
        TranscriptTimeline { segments }
    }

    fn frame(path: &str, at_sec: f64, kind: FrameKind, ocr: &str) -> CandidateFrame {
        CandidateFrame {
            path: path.to_string(),
            at_sec,
            kind,
            meta: FrameVisualMeta {
                ocr_text: (!ocr.is_empty()).then(|| ocr.to_string()),
                ..FrameVisualMeta::default()
            },
        }
    }

    fn scanned(mut frame: CandidateFrame, change: f64, sharpness: f64) -> CandidateFrame {
        frame.meta.change_score = Some(change);
        frame.meta.sharpness_score = Some(sharpness);
        frame.meta.settle_delay_ms = Some(500);
        frame
    }

    #[test]
    fn test_split_utterances_breaks_on_pause_and_speaker_change() {
        let mut second = worded(
            "Yes I see it now.",
            &[
                ("Yes", 4.1, 4.4),
                ("I", 4.5, 4.6),
                ("see", 4.7, 5.0),
                ("it", 5.1, 5.3),
                ("now.", 5.4, 5.9),
            ],
        );
        second.speaker = Some("speaker_1".to_string());
        let mut first = worded(
            "Open the settings, then wait.",
            &[
                ("Open", 0.0, 0.5),
                ("the", 0.6, 0.8),
                ("settings", 0.9, 1.8),
                ("then", 2.0, 2.3),
                ("wait", 2.4, 4.0),
            ],
        );
        first.speaker = Some("speaker_0".to_string());
        let mut third = worded("Next page.", &[("Next", 9.0, 9.5), ("page", 9.6, 10.0)]);
        third.speaker = Some("speaker_1".to_string());

        let spans = split_utterances(&timeline(vec![first, second, third]));

        assert_eq!(
            spans
                .iter()
                .map(|span| (span.text.as_str(), span.speaker.as_deref().unwrap()))
                .collect::<Vec<_>>(),
            vec![
                ("Open the settings, then wait.", "speaker_0"),
                ("Yes I see it now.", "speaker_1"),
                ("Next page.", "speaker_1"),
            ]
        );
        assert_eq!(spans[0].words.len(), 5);
        assert_eq!((spans[2].start_sec, spans[2].end_sec), (9.0, 10.0));
    }

    #[test]
    fn test_split_utterances_bounds_length_without_losing_words() {
        let words = (0..120)
            .map(|i| (format!("w{i}"), i as f64 * 0.5, i as f64 * 0.5 + 0.4))
            .collect::<Vec<_>>();
        let refs = words
            .iter()
            .map(|(text, start, end)| (text.as_str(), *start, *end))
            .collect::<Vec<_>>();
        let text = words
            .iter()
            .map(|(text, _, _)| text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        let spans = split_utterances(&timeline(vec![worded(&text, &refs)]));

        assert!(spans.iter().all(|span| {
            let length = span.end_sec - span.start_sec;
            (MIN_UTTERANCE_SEC..=MAX_UTTERANCE_SEC).contains(&length)
        }));
        assert_eq!(
            spans.iter().map(|span| span.words.len()).sum::<usize>(),
            120
        );
        assert_eq!(
            spans
                .iter()
                .map(|span| span.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            text
        );
    }

    #[test]
    fn test_split_utterances_wordless_long_japanese_segment() {
        let text = "まず設定画面を開きます。次にインストールをクリックします。終わるまで待ちます。";
        let spans = split_utterances(&timeline(vec![TranscriptSegment::new(0.0, 36.0, text)]));

        assert_eq!(spans.len(), 3);
        assert_eq!(
            spans.iter().map(|s| s.text.as_str()).collect::<String>(),
            text
        );
        assert!(
            spans
                .windows(2)
                .all(|p| p[0].end_sec <= p[1].start_sec + 1e-9)
        );
        assert!((spans[2].end_sec - 36.0).abs() < 1e-9);
    }

    #[test]
    fn test_split_wordless_segments_assigns_sentences_to_their_own_chunk() {
        let split = split_wordless_segments(&timeline(vec![TranscriptSegment::new(
            0.0,
            20.0,
            "First sentence. Other sentence.",
        )]));
        assert_eq!(split.text_in_range(0.0, 10.0), "First sentence.");
        assert_eq!(split.text_in_range(10.0, 20.0), "Other sentence.");
    }

    #[test]
    fn test_split_wordless_segments_keeps_short_cue_whole() {
        let split = split_wordless_segments(&timeline(vec![TranscriptSegment::new(
            2.0,
            5.0,
            "This is the project home.",
        )]));
        assert_eq!(split.segments.len(), 1);
        assert_eq!(split.segments[0].text, "This is the project home.");
    }

    #[test]
    fn test_find_cues_inflections_and_word_boundaries() {
        let cues = |text: &str| {
            let span = UtteranceSpan {
                start_sec: 0.0,
                end_sec: 1.0,
                text: text.to_string(),
                words: Vec::new(),
                speaker: None,
            };
            find_cues(&span)
                .into_iter()
                .map(|cue| cue.text)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            cues("Clicking opens it, running and saving here"),
            vec!["clicking", "opens", "running", "saving", "here"]
        );
        assert!(cues("There is already a runtime, OpenAI seems ready").is_empty());
        assert_eq!(
            cues("次にこの画面のここを押して開きます"),
            vec!["次", "この画面", "ここ", "押", "開"]
        );
        assert!(cues("開発版を公開した目次").is_empty());
    }

    #[test]
    fn test_find_cues_uses_word_timing() {
        let span = &split_utterances(&timeline(vec![worded(
            "では ここを クリックします",
            &[
                ("では", 0.0, 2.0),
                ("ここを", 5.0, 5.6),
                ("クリックします", 5.7, 7.1),
            ],
        )]))[1];
        let cues = find_cues(span);
        assert_eq!(
            cues[0],
            SpokenCue {
                text: "ここ".to_string(),
                at_sec: 5.0
            }
        );
        assert!((cues[1].at_sec - 5.7).abs() < 1e-9);
    }

    #[test]
    fn test_action_lag_kernel_peaks_after_the_cue() {
        assert!(action_lag_kernel(0.0) < 0.3);
        assert!(action_lag_kernel(1.0) > 0.99);
        for lag in [0.25, 2.0, 3.5] {
            assert!(action_lag_kernel(lag) >= 0.7 - 1e-9, "{lag}");
        }
        assert!(action_lag_kernel(6.0) < 0.1);
    }

    /// The core promise: the frame showing the *result* wins over the frame at speech onset.
    #[test]
    fn test_ground_picks_post_action_settled_frame_over_speech_onset_frame() {
        let spans = split_utterances(&timeline(vec![worded(
            "Now click Install to accept the license terms.",
            &[
                ("Now", 10.0, 10.3),
                ("click", 10.4, 10.8),
                ("Install", 10.9, 11.4),
                ("to", 11.5, 11.6),
                ("accept", 11.7, 12.1),
                ("the", 12.2, 12.3),
                ("license", 12.4, 12.9),
                ("terms.", 13.0, 13.4),
            ],
        )]));
        let frames = vec![
            // At speech onset: sharper, and "Install" is already visible on the old screen.
            scanned(
                frame("onset.jpg", 10.0, FrameKind::Periodic, "Welcome\nInstall"),
                0.0,
                900.0,
            ),
            scanned(
                frame(
                    "moving.jpg",
                    11.6,
                    FrameKind::PreTransition,
                    "Welcome\nInstall",
                ),
                15.0,
                200.0,
            ),
            scanned(
                frame(
                    "settled.jpg",
                    12.5,
                    FrameKind::SettledUiChange,
                    "License terms\nAccept\nInstall",
                ),
                60.0,
                700.0,
            ),
        ];

        let result = ground_utterances(&spans, &frames);

        let step = &result.steps[0];
        assert_eq!(step.image_path.as_deref(), Some("settled.jpg"));
        assert_eq!(step.frame_at_sec, Some(12.5));
        assert!(step.grounding_breakdown.deictic_alignment > 0.7);
        assert!(step.grounding_breakdown.ocr_overlap > 0.9);
        assert_eq!(
            step.ocr_snippet.as_deref(),
            Some("License terms / Accept / Install")
        );
        assert_eq!(step.deictic_cues, vec!["click", "install", "terms"]);

        let meta = &result.frame_meta[2];
        assert_eq!(meta.grounding_score, Some(step.grounding_score));
        assert_eq!(meta.matched_cue.as_deref(), Some("install"));
        assert_eq!(
            meta.matched_utterance.as_deref(),
            Some(step.transcript.as_str())
        );
        assert_eq!(meta.settle_delay_ms, Some(500));
        assert_eq!(result.frame_meta[0].grounding_score, None);
    }

    #[test]
    fn test_ground_deictic_lag_alone_prefers_post_cue_frame() {
        let spans = split_utterances(&timeline(vec![worded(
            "ここをクリックします",
            &[("ここを", 5.0, 5.5), ("クリックします", 5.6, 8.0)],
        )]));
        let frames = vec![
            frame("onset.jpg", 5.0, FrameKind::SettledUiChange, ""),
            frame("after.jpg", 6.8, FrameKind::SettledUiChange, ""),
        ];
        let step = &ground_utterances(&spans, &frames).steps[0];
        assert_eq!(step.image_path.as_deref(), Some("after.jpg"));
    }

    #[test]
    fn test_ground_newly_appeared_text_beats_text_that_was_already_there() {
        let spans = split_utterances(&timeline(vec![TranscriptSegment::new(
            20.0,
            24.0,
            "ライセンス契約の内容です",
        )]));
        let frames = vec![
            frame("old.jpg", 19.0, FrameKind::SettledUiChange, "メニュー"),
            frame(
                "new.jpg",
                21.0,
                FrameKind::SettledUiChange,
                "ライセンス契約",
            ),
            frame(
                "still.jpg",
                23.0,
                FrameKind::SettledUiChange,
                "ライセンス契約\n同意",
            ),
        ];
        let step = &ground_utterances(&spans, &frames).steps[0];
        assert_eq!(step.image_path.as_deref(), Some("new.jpg"));
    }

    #[test]
    fn test_ground_static_screen_carries_over_and_missing_frames_leave_step_unmatched() {
        let spans = split_utterances(&timeline(vec![
            TranscriptSegment::new(5.0, 8.0, "before any frame"),
            TranscriptSegment::new(60.0, 64.0, "the slide is unchanged"),
        ]));
        let result = ground_utterances(
            &spans,
            &[frame("slide.jpg", 30.0, FrameKind::SettledUiChange, "")],
        );
        assert_eq!(result.steps[0].image_path, None);
        assert_eq!(result.steps[0].grounding_score, 0.0);
        assert_eq!(result.steps[1].image_path.as_deref(), Some("slide.jpg"));
        assert!(ground_utterances(&spans, &[]).steps[1].image_path.is_none());
    }

    #[test]
    fn test_ground_caption_overlap_breaks_a_tie() {
        let spans = split_utterances(&timeline(vec![TranscriptSegment::new(
            0.0,
            4.0,
            "the preferences dialog",
        )]));
        let plain = frame("a.jpg", 1.0, FrameKind::SettledUiChange, "");
        let mut captioned = frame("b.jpg", 2.0, FrameKind::SettledUiChange, "");
        captioned.meta.visual_caption = Some("A preferences dialog is open".to_string());
        let result = ground_utterances(&spans, &[plain, captioned]);
        assert_eq!(result.steps[0].image_path.as_deref(), Some("b.jpg"));
        assert!(result.steps[0].visual_caption.is_some());
    }

    /// Exhaustive search over all monotonic assignments.
    fn brute_force(scores: &[Vec<(usize, f64)>], from: usize) -> f64 {
        let Some((first, rest)) = scores.split_first() else {
            return 0.0;
        };
        first
            .iter()
            .filter(|(frame, _)| *frame >= from)
            .map(|(frame, score)| score + brute_force(rest, *frame))
            .fold(brute_force(rest, from), f64::max)
    }

    #[test]
    fn test_align_monotonic_is_optimal_and_never_goes_back() {
        // Deterministic LCG: reproducible "random" score tables without a new dependency.
        let mut seed = 0x2545_F491u64;
        let mut random = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..300 {
            let frames = 1 + (random() * 6.0) as usize;
            let mut scores = vec![Vec::new(); 1 + (random() * 5.0) as usize];
            for row in &mut scores {
                for frame in 0..frames {
                    if random() < 0.6 {
                        row.push((frame, random()));
                    }
                }
            }

            let path = align_monotonic(&scores, frames);

            let matched = path.iter().flatten().collect::<Vec<_>>();
            assert!(
                matched.windows(2).all(|pair| pair[0] <= pair[1]),
                "{path:?}"
            );
            let total = path
                .iter()
                .zip(&scores)
                .filter_map(|(matched, row)| {
                    let matched = (*matched)?;
                    row.iter().find(|(frame, _)| *frame == matched)
                })
                .map(|(_, score)| score)
                .sum::<f64>();
            assert!((total - brute_force(&scores, 0)).abs() < 1e-9);
        }
    }

    #[test]
    fn test_ground_monotonic_overrides_locally_better_earlier_frame() {
        // The second utterance matches the first frame's text better, but going back in time
        // would misrepresent the session.
        let spans = split_utterances(&timeline(vec![
            TranscriptSegment::new(10.0, 13.0, "download finished."),
            TranscriptSegment::new(13.0, 16.0, "license window."),
        ]));
        let frames = vec![
            frame(
                "first.jpg",
                11.6,
                FrameKind::SettledUiChange,
                "license window",
            ),
            frame(
                "second.jpg",
                12.4,
                FrameKind::SettledUiChange,
                "download finished",
            ),
        ];
        let result = ground_utterances(&spans, &frames);
        let times = result
            .steps
            .iter()
            .filter_map(|step| step.frame_at_sec)
            .collect::<Vec<_>>();
        assert_eq!(times, vec![12.4, 12.4]);
    }
}
