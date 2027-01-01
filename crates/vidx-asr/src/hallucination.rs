//! Post-ASR hallucination filter.
//!
//! Whisper's characteristic failure modes are (1) stock outro phrases learned from
//! subtitled video ("ご視聴ありがとうございました", "Thanks for watching") emitted over
//! silence or music, (2) decoding loops that repeat a phrase many times, and (3) the same
//! sentence re-emitted for consecutive windows. Each is removed here while the original
//! text is preserved in `raw_text` whenever a segment is rewritten.

use std::ops::Range;

use vidx_core::{TranscriptSegment, TranscriptWord, join_transcript_pieces};

/// Phrases that are almost always hallucinated when they make up an entire segment.
/// Stored pre-normalized (lowercase, no spaces or punctuation).
const STOCK_PHRASES: &[&str] = &[
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご清聴ありがとうございました",
    "最後までご視聴いただきありがとうございました",
    "チャンネル登録お願いします",
    "チャンネル登録をお願いします",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録と高評価をお願いします",
    "字幕視聴ありがとうございました",
    "thankyouforwatching",
    "thanksforwatching",
    "thankyousomuchforwatching",
    "pleasesubscribe",
    "pleaselikeandsubscribe",
    "likeandsubscribe",
    "subtitlesbytheamaraorgcommunity",
    "subtitlesbyamaraorg",
    "transcribedbyesoittranscriptioncompany",
    "thankyou",
];

/// Minimum repeats of a short unit (≤ 4 chars) before it counts as a decoding loop.
const MIN_REPEATS_SHORT_UNIT: usize = 4;
/// Minimum repeats of a longer unit before it counts as a decoding loop.
const MIN_REPEATS_LONG_UNIT: usize = 3;
/// Consecutive identical segments shorter than this are plausibly real ("はい", "OK").
const MIN_DUPLICATE_SEGMENT_CHARS: usize = 6;

/// Remove hallucinated segments and collapse repetition loops.
pub fn filter_hallucinations(segments: Vec<TranscriptSegment>) -> Vec<TranscriptSegment> {
    let mut kept: Vec<TranscriptSegment> = Vec::with_capacity(segments.len());
    for mut segment in segments {
        if is_stock_phrase_only(&segment.text) {
            continue;
        }
        collapse_segment_loops(&mut segment);
        if normalize(&segment.text).is_empty() {
            continue;
        }
        if let Some(previous) = kept.last() {
            let text = normalize(&segment.text);
            if text.chars().count() >= MIN_DUPLICATE_SEGMENT_CHARS
                // Two people may well say the same thing one after the other.
                && segment.speaker == previous.speaker
                && text == normalize(&previous.text)
            {
                continue;
            }
        }
        kept.push(segment);
    }
    kept
}

/// Lowercase and strip whitespace/punctuation so phrase matching ignores formatting.
fn normalize(text: &str) -> String {
    text.chars().flat_map(letters_of).collect()
}

/// The lowercase form of a letter or digit; nothing for other characters.
fn letters_of(c: char) -> impl Iterator<Item = char> {
    c.is_alphanumeric()
        .then(|| c.to_lowercase())
        .into_iter()
        .flatten()
}

fn is_stock_phrase_only(text: &str) -> bool {
    let mut rest = normalize(text);
    if rest.is_empty() {
        return true;
    }
    // Longest first so "thankyouforwatching" is consumed before "thankyou".
    let mut phrases = STOCK_PHRASES.to_vec();
    phrases.sort_by_key(|phrase| std::cmp::Reverse(phrase.len()));
    loop {
        let before = rest.len();
        for phrase in &phrases {
            rest = rest.replace(phrase, "");
        }
        if rest.is_empty() {
            return true;
        }
        if rest.len() == before {
            return false;
        }
    }
}

fn collapse_segment_loops(segment: &mut TranscriptSegment) {
    let collapsed = collapse_repeats(&segment.text);
    if collapsed.text == segment.text {
        return;
    }
    if !segment.words.is_empty() {
        segment.words = retained_words(&segment.text, &segment.words, &collapsed.retained);
        if let Some(last) = segment.words.last() {
            segment.end_sec = last.end_sec.max(segment.start_sec);
        }
    }
    segment.raw_text.get_or_insert_with(|| segment.text.clone());
    segment.text = collapsed.text;
}

/// Words of `text` that survive a collapse, each with its own original timing.
///
/// A word is kept when any of its letters lies in a `retained` byte range; a word that is
/// itself a loop ("ああああああ") is shortened to its retained part. Words without letters
/// and words that do not occur in the text share the fate of the word before them.
fn retained_words(
    text: &str,
    words: &[TranscriptWord],
    retained: &[Range<usize>],
) -> Vec<TranscriptWord> {
    let letters = text
        .char_indices()
        .flat_map(|(at, c)| letters_of(c).map(move |letter| (letter, at)))
        .collect::<Vec<_>>();
    let is_retained = |at: usize| retained.iter().any(|range| range.contains(&at));
    let mut cursor = 0;
    let mut keep = true;
    let mut kept = Vec::new();
    for word in words {
        let wanted = word.word.chars().flat_map(letters_of).collect::<Vec<_>>();
        let found = (!wanted.is_empty())
            .then(|| {
                letters[cursor..]
                    .windows(wanted.len())
                    .position(|window| window.iter().map(|(c, _)| c).eq(&wanted))
            })
            .flatten();
        let Some(offset) = found else {
            if keep {
                kept.push(word.clone());
            }
            continue;
        };
        let start = cursor + offset;
        cursor = start + wanted.len();
        let positions = &letters[start..cursor];
        let survivors = positions.iter().filter(|(_, at)| is_retained(*at)).count();
        keep = survivors > 0;
        if survivors == positions.len() {
            kept.push(word.clone());
        } else if keep {
            kept.push(TranscriptWord {
                word: retained_part(text, &word.word, positions, is_retained),
                ..word.clone()
            });
        }
    }
    kept
}

/// The retained letters of a word found at `positions`, in the punctuation of `word`.
fn retained_part(
    text: &str,
    word: &str,
    positions: &[(char, usize)],
    is_retained: impl Fn(usize) -> bool,
) -> String {
    let (Some((_, first)), Some((_, last))) = (positions.first(), positions.last()) else {
        return word.to_string();
    };
    let body = text[*first..]
        .char_indices()
        .map(|(offset, c)| (first + offset, c))
        .take_while(|(at, _)| at <= last)
        .filter(|(at, _)| is_retained(*at))
        .map(|(_, c)| c);
    let is_punctuation = |c: &char| !c.is_alphanumeric();
    let opening = word.chars().take_while(is_punctuation);
    let closing = word.chars().rev().take_while(is_punctuation);
    let closing = closing.collect::<Vec<_>>().into_iter().rev();
    opening.chain(body).chain(closing).collect()
}

/// Text with its repetition loops removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollapsedText {
    pub text: String,
    /// Byte ranges of the original text that `text` consists of, in order. Of every loop it
    /// is the first occurrence that is retained.
    pub retained: Vec<Range<usize>>,
}

/// Collapse any unit repeated back-to-back beyond the loop threshold to one occurrence.
///
/// Works on both space-delimited text ("no no no no") and unspaced CJK text
/// ("ありがとうありがとうありがとう").
pub fn collapse_repeats(text: &str) -> CollapsedText {
    // Every character with its origin; spaces inserted by joining words have none.
    let chars = collapse_word_repeats(text);
    let same = |a: usize, b: usize, len: usize| {
        chars[a..a + len]
            .iter()
            .map(|(c, _)| c)
            .eq(chars[b..b + len].iter().map(|(c, _)| c))
    };
    let mut out: Vec<(char, Option<usize>)> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    'outer: while i < chars.len() {
        let max_unit = (chars.len() - i) / MIN_REPEATS_LONG_UNIT;
        for unit in 1..=max_unit {
            // Digits and punctuation legitimately repeat ("100000", "..."), so only
            // units containing letters/kana/kanji are loop candidates.
            if !chars[i..i + unit].iter().any(|(c, _)| c.is_alphabetic()) {
                continue;
            }
            let mut repeats = 1usize;
            while i + (repeats + 1) * unit <= chars.len() && same(i, i + repeats * unit, unit) {
                repeats += 1;
            }
            let needed = if unit <= 4 {
                MIN_REPEATS_SHORT_UNIT
            } else {
                MIN_REPEATS_LONG_UNIT
            };
            if repeats >= needed {
                out.extend_from_slice(&chars[i..i + unit]);
                i += repeats * unit;
                continue 'outer;
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    let mut retained: Vec<Range<usize>> = Vec::new();
    for (c, origin) in &out {
        let Some(start) = *origin else { continue };
        let end = start + c.len_utf8();
        match retained.last_mut() {
            Some(last) if last.end == start => last.end = end,
            _ => retained.push(start..end),
        }
    }
    let text = out.into_iter().map(|(c, _)| c).collect::<String>();
    CollapsedText {
        text: text.trim().to_string(),
        retained,
    }
}

/// Collapse loops of whole words, returning characters with their byte offset in `text`.
fn collapse_word_repeats(text: &str) -> Vec<(char, Option<usize>)> {
    let untouched = || text.char_indices().map(|(at, c)| (c, Some(at))).collect();
    let words = text.split_whitespace().collect::<Vec<_>>();
    if words.len() < MIN_REPEATS_LONG_UNIT {
        return untouched();
    }
    let keys = words.iter().map(|word| normalize(word)).collect::<Vec<_>>();
    let mut kept: Vec<usize> = Vec::with_capacity(words.len());
    let mut i = 0usize;
    'outer: while i < words.len() {
        for unit in 1..=((words.len() - i) / MIN_REPEATS_LONG_UNIT) {
            let pattern = &keys[i..i + unit];
            if pattern.iter().all(String::is_empty) {
                continue;
            }
            let mut repeats = 1usize;
            while i + (repeats + 1) * unit <= words.len()
                && &keys[i + repeats * unit..i + (repeats + 1) * unit] == pattern
            {
                repeats += 1;
            }
            let needed = if unit == 1 {
                MIN_REPEATS_SHORT_UNIT
            } else {
                MIN_REPEATS_LONG_UNIT
            };
            if repeats >= needed {
                kept.extend(i..i + unit);
                i += repeats * unit;
                continue 'outer;
            }
        }
        kept.push(i);
        i += 1;
    }
    if kept.len() == words.len() {
        return untouched();
    }

    let mut origins = kept.iter().flat_map(|&index| {
        let word = words[index];
        // `word` is a subslice of `text`, so this is its byte offset there.
        let start = word.as_ptr() as usize - text.as_ptr() as usize;
        word.char_indices().map(move |(at, _)| start + at)
    });
    join_transcript_pieces(kept.iter().map(|&index| words[index]))
        .chars()
        // Words contain no whitespace, so every space was inserted by joining.
        .map(|c| (c, (c != ' ').then(|| origins.next()).flatten()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, text: &str) -> TranscriptSegment {
        TranscriptSegment::new(start, end, text)
    }

    #[test]
    fn test_filter_drops_stock_outro_segments_only_when_whole_segment() {
        let segments = vec![
            seg(0.0, 2.0, "Open the settings."),
            seg(50.0, 52.0, "ご視聴ありがとうございました。"),
            seg(52.0, 54.0, "Thanks for watching! Thank you."),
            seg(54.0, 57.0, "Thank you for watching this guide on Docker."),
        ];

        let kept = filter_hallucinations(segments);

        let texts = kept.iter().map(|s| s.text.as_str()).collect::<Vec<_>>();
        assert_eq!(
            texts,
            vec![
                "Open the settings.",
                "Thank you for watching this guide on Docker."
            ]
        );
    }

    #[test]
    fn test_filter_collapses_repetition_loop_and_keeps_raw_text() {
        let mut segment = seg(0.0, 6.0, "Click save. Click save. Click save. Click save.");
        segment.words = [
            "Click", "save.", "Click", "save.", "Click", "save.", "Click", "save.",
        ]
        .iter()
        .enumerate()
        .map(|(i, w)| TranscriptWord {
            word: w.to_string(),
            start_sec: i as f64 * 0.7,
            end_sec: i as f64 * 0.7 + 0.5,
            confidence: None,
            speaker: None,
        })
        .collect();

        let kept = filter_hallucinations(vec![segment]);

        assert_eq!(kept[0].text, "Click save.");
        assert_eq!(
            kept[0].raw_text.as_deref(),
            Some("Click save. Click save. Click save. Click save.")
        );
        assert_eq!(kept[0].words.len(), 2);
        assert!((kept[0].end_sec - 1.2).abs() < 1e-9);
    }

    #[test]
    fn test_collapse_repeats_handles_cjk_loops() {
        assert_eq!(
            collapse_repeats("設定を開きますありがとうありがとうありがとうありがとう").text,
            "設定を開きますありがとう"
        );
        assert_eq!(collapse_repeats("ああああああ").text, "あ");
    }

    #[test]
    fn test_collapse_repeats_leaves_natural_repetition() {
        assert_eq!(collapse_repeats("はいはいはい").text, "はいはいはい");
        assert_eq!(
            collapse_repeats("no no, not that one").text,
            "no no, not that one"
        );
        assert_eq!(collapse_repeats("the 1000 files").text, "the 1000 files");
        assert_eq!(
            collapse_repeats("costs 1000000 yen...").text,
            "costs 1000000 yen..."
        );
    }

    #[test]
    fn test_filter_drops_consecutive_duplicate_segments() {
        let kept = filter_hallucinations(vec![
            seg(0.0, 3.0, "Now we deploy the service."),
            seg(3.0, 6.0, "Now we deploy the service."),
            seg(6.0, 7.0, "はい"),
            seg(7.0, 8.0, "はい"),
        ]);
        assert_eq!(kept.len(), 3);
    }

    fn timed(words: &[&str]) -> Vec<TranscriptWord> {
        words
            .iter()
            .enumerate()
            .map(|(index, word)| TranscriptWord {
                word: word.to_string(),
                start_sec: index as f64,
                end_sec: index as f64 + 0.5,
                confidence: None,
                speaker: None,
            })
            .collect()
    }

    /// Filter one segment of these words, one per second; returns text and word starts.
    fn collapse_timed(text: &str, words: &[&str]) -> (TranscriptSegment, Vec<(String, f64)>) {
        let mut segment = seg(0.0, words.len() as f64, text);
        segment.words = timed(words);
        let kept = filter_hallucinations(vec![segment]).remove(0);
        let starts = kept
            .words
            .iter()
            .map(|word| (word.word.clone(), word.start_sec))
            .collect();
        (kept, starts)
    }

    fn expected(words: &[(&str, f64)]) -> Vec<(String, f64)> {
        words.iter().map(|(w, at)| (w.to_string(), *at)).collect()
    }

    #[test]
    fn test_collapse_keeps_true_timestamp_of_word_after_english_loop() {
        let (segment, starts) =
            collapse_timed("go go go go save", &["go", "go", "go", "go", "save"]);
        assert_eq!(segment.text, "go save");
        assert_eq!(starts, expected(&[("go", 0.0), ("save", 4.0)]));
        assert_eq!(segment.end_sec, 4.5);

        let (segment, starts) = collapse_timed(
            "Now click save, click save, click save. Then close it.",
            &[
                "Now", "click", "save,", "click", "save,", "click", "save.", "Then", "close", "it.",
            ],
        );
        assert_eq!(segment.text, "Now click save, Then close it.");
        assert_eq!(
            starts,
            expected(&[
                ("Now", 0.0),
                ("click", 1.0),
                ("save,", 2.0),
                ("Then", 7.0),
                ("close", 8.0),
                ("it.", 9.0)
            ])
        );
    }

    #[test]
    fn test_collapse_keeps_true_timestamps_after_japanese_loop() {
        let (segment, starts) = collapse_timed(
            "設定を開いて開いて開いて開いて保存します。",
            &[
                "設定",
                "を",
                "開いて",
                "開いて",
                "開いて",
                "開いて",
                "保存",
                "します。",
            ],
        );
        assert_eq!(segment.text, "設定を開いて保存します。");
        assert_eq!(
            starts,
            expected(&[
                ("設定", 0.0),
                ("を", 1.0),
                ("開いて", 2.0),
                ("保存", 6.0),
                ("します。", 7.0)
            ])
        );
        assert_eq!(segment.end_sec, 7.5);
    }

    #[test]
    fn test_collapse_shortens_a_word_that_is_a_loop_itself() {
        let (segment, starts) =
            collapse_timed("「ああああああ」保存", &["「ああああああ」", "保存"]);
        assert_eq!(segment.text, "「あ」保存");
        assert_eq!(starts, expected(&[("「あ」", 0.0), ("保存", 1.0)]));
    }

    #[test]
    fn test_collapse_matches_words_written_differently_from_the_text() {
        // Some engines time bare lowercase words and punctuation on its own.
        let (_, starts) = collapse_timed(
            "Go! Go! Go! Go! Save.",
            &["go", "!", "go", "!", "go", "!", "go", "!", "save", "."],
        );
        assert_eq!(
            starts,
            expected(&[("go", 0.0), ("!", 1.0), ("save", 8.0), (".", 9.0)])
        );
    }

    #[test]
    fn test_collapse_repeats_reports_retained_ranges_of_the_original() {
        let text = "go go go go save";
        let collapsed = collapse_repeats(text);
        let pieces = collapsed
            .retained
            .iter()
            .map(|range| &text[range.clone()])
            .collect::<Vec<_>>();
        assert_eq!(pieces, ["go", "save"]);
        assert_eq!(collapsed.retained[1], 12..16);
    }

    #[test]
    fn test_filter_keeps_the_same_sentence_from_another_speaker() {
        let said_by = |start: f64, speaker: &str| {
            let mut segment = seg(start, start + 2.0, "Looks good to me.");
            segment.speaker = Some(speaker.to_string());
            segment
        };
        let kept = filter_hallucinations(vec![
            said_by(0.0, "speaker_0"),
            said_by(1.0, "speaker_1"),
            said_by(3.0, "speaker_1"),
        ]);
        assert_eq!(kept.len(), 2);
    }
}
