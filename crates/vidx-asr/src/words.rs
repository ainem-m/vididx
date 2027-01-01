//! Map engine word timings back onto the punctuated transcript text.
//!
//! The ONNX engines time bare words (Cohere drops punctuation and times Japanese/Chinese
//! per token), while downstream slicing rebuilds text from words. Words are therefore
//! located in the transcript and extended over the punctuation around them, so that the
//! concatenated words always reproduce the full text.

use std::ops::Range;

use parakeet_rs::TimedToken;
use vidx_core::{TranscriptSegment, TranscriptWord, is_cjk};

/// Find each word in `text`, in order. `None` marks words that do not occur.
pub(crate) fn locate_words<'a>(
    text: &str,
    words: impl IntoIterator<Item = &'a str>,
) -> Vec<Option<Range<usize>>> {
    let mut cursor = 0;
    words
        .into_iter()
        .map(|word| {
            let word = word.trim();
            if word.is_empty() {
                return None;
            }
            let start = cursor + text[cursor..].find(word)?;
            cursor = start + word.len();
            Some(start..cursor)
        })
        .collect()
}

/// A timed stretch of the transcript text. Spans tile the text without gaps.
#[derive(Debug, Clone, PartialEq)]
struct Span {
    range: Range<usize>,
    start_sec: f64,
    end_sec: f64,
}

fn span_words(text: &str, tokens: &[TimedToken]) -> Vec<Span> {
    let located = locate_words(text, tokens.iter().map(|token| token.text.as_str()));
    let mut spans: Vec<Span> = Vec::with_capacity(tokens.len());
    for (range, token) in located.into_iter().zip(tokens) {
        let Some(range) = range else { continue };
        let (start_sec, end_sec) = (token.start as f64, token.end.max(token.start) as f64);
        match spans.last_mut() {
            Some(last) if continues_word(text, last.range.end, range.start) => {
                last.range.end = range.end;
                last.end_sec = last.end_sec.max(end_sec);
            }
            Some(last) => {
                let split =
                    last.range.end + opening_punct_start(&text[last.range.end..range.start]);
                last.range.end = split;
                spans.push(Span {
                    range: split..range.end,
                    start_sec,
                    end_sec,
                });
            }
            None => spans.push(Span {
                range: 0..range.end,
                start_sec,
                end_sec,
            }),
        }
    }
    if let Some(last) = spans.last_mut() {
        last.range.end = text.len();
    }
    spans
}

/// Whether two located pieces belong to one written word: nothing but attached
/// punctuation between them, in a script that separates words with spaces. This rejoins
/// Latin terms split into sub-word tokens inside Japanese text.
fn continues_word(text: &str, left_end: usize, right_start: usize) -> bool {
    let left = text[..left_end].chars().last();
    let right = text[right_start..].chars().next();
    left.into_iter()
        .chain(text[left_end..right_start].chars())
        .chain(right)
        .all(|c| !c.is_whitespace() && !is_cjk(c))
}

/// Byte offset in `gap` where trailing opening brackets start; those belong to the next word.
fn opening_punct_start(gap: &str) -> usize {
    gap.trim_end_matches(|c: char| {
        matches!(
            c,
            '(' | '[' | '{' | '“' | '‘' | '「' | '『' | '（' | '【' | '〈' | '《'
        )
    })
    .len()
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(['"', '\'', ')', '”', '’', '」', '』', '）'])
        .ends_with(['.', '?', '!', '。', '？', '！'])
}

/// Build sentence segments from a decoded window, shifting times by `window.start`.
///
/// Times are clamped to `window` (seconds). Text whose words could not be timed becomes one
/// segment spanning the window. With `keep_words` off, only sentence times are kept.
pub(crate) fn build_sentences(
    text: &str,
    tokens: &[TimedToken],
    window: Range<f64>,
    keep_words: bool,
) -> Vec<TranscriptSegment> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let spans = span_words(text, tokens);
    if spans.is_empty() {
        return vec![TranscriptSegment::new(window.start, window.end, text)];
    }

    let to_absolute = |sec: f64| (window.start + sec).clamp(window.start, window.end);
    spans
        .split_inclusive(|span| ends_sentence(&text[span.range.clone()]))
        .filter_map(|sentence| {
            let (first, last) = (sentence.first()?, sentence.last()?);
            let mut segment = TranscriptSegment::new(
                to_absolute(first.start_sec),
                to_absolute(last.end_sec),
                text[first.range.start..last.range.end].trim(),
            );
            if keep_words {
                segment.words = sentence
                    .iter()
                    .map(|span| TranscriptWord {
                        word: text[span.range.clone()].trim().to_string(),
                        start_sec: to_absolute(span.start_sec),
                        end_sec: to_absolute(span.end_sec),
                        confidence: None,
                        speaker: None,
                    })
                    .collect();
            }
            Some(segment)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::join_transcript_pieces;

    fn token(text: &str, start: f32, end: f32) -> TimedToken {
        TimedToken {
            text: text.to_string(),
            start,
            end,
        }
    }

    fn word_texts(segment: &TranscriptSegment) -> Vec<&str> {
        segment.words.iter().map(|w| w.word.as_str()).collect()
    }

    #[test]
    fn test_build_sentences_restores_punctuation_and_offsets_times() {
        let tokens = [
            token("Open", 0.0, 0.5),
            token("settings", 0.5, 1.0),
            token("Click", 1.5, 2.0),
            token("save", 2.0, 2.5),
        ];

        let segments = build_sentences("Open settings. Click save!", &tokens, 10.0..13.0, true);

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Open settings.");
        assert_eq!(word_texts(&segments[0]), ["Open", "settings."]);
        assert_eq!((segments[0].start_sec, segments[0].end_sec), (10.0, 11.0));
        assert_eq!(segments[1].text, "Click save!");
        assert_eq!(segments[1].words[1].start_sec, 12.0);
    }

    #[test]
    fn test_build_sentences_japanese_tokens_and_split_latin_term() {
        let text = "「設定」を開き、Kubernetesを起動します。次へ。";
        let tokens = [
            token("設定", 0.0, 0.4),
            token("を", 0.4, 0.5),
            token("開き", 0.5, 0.9),
            token("Kub", 1.0, 1.2),
            token("ernetes", 1.2, 1.6),
            token("を", 1.6, 1.7),
            token("起動します", 1.7, 2.4),
            token("次へ", 3.0, 3.4),
        ];

        let segments = build_sentences(text, &tokens, 0.0..4.0, true);

        assert_eq!(segments.len(), 2);
        assert_eq!(
            word_texts(&segments[0]),
            [
                "「設定」",
                "を",
                "開き、",
                "Kubernetes",
                "を",
                "起動します。"
            ]
        );
        assert!((segments[0].words[3].end_sec - 1.6).abs() < 1e-6);
        assert_eq!(segments[1].text, "次へ。");
        for segment in &segments {
            assert_eq!(join_transcript_pieces(word_texts(segment)), segment.text);
        }
    }

    #[test]
    fn test_build_sentences_keeps_decimals_and_standalone_punctuation_tokens() {
        let tokens = [
            token("Version", 0.0, 0.4),
            token("3.5", 0.4, 0.9),
            token("ships", 0.9, 1.2),
            token(".", 1.2, 1.25),
        ];
        let segments = build_sentences("Version 3.5 ships.", &tokens, 0.0..2.0, true);
        assert_eq!(segments.len(), 1);
        assert_eq!(word_texts(&segments[0]), ["Version", "3.5", "ships."]);
    }

    #[test]
    fn test_build_sentences_opening_bracket_attaches_to_next_word() {
        let tokens = [token("設定", 0.0, 0.4), token("保存", 0.5, 0.9)];
        let segments = build_sentences("設定「保存」", &tokens, 0.0..1.0, true);
        assert_eq!(word_texts(&segments[0]), ["設定", "「保存」"]);
    }

    #[test]
    fn test_build_sentences_without_timings_spans_window() {
        let segments = build_sentences(" Hello. ", &[], 2.0..3.5, true);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "Hello.");
        assert_eq!((segments[0].start_sec, segments[0].end_sec), (2.0, 3.5));
        assert!(build_sentences("  ", &[], 0.0..1.0, true).is_empty());
    }

    #[test]
    fn test_build_sentences_can_omit_words_but_keeps_sentence_times() {
        let tokens = [token("Hi", 0.2, 0.4), token("Bye", 1.0, 1.4)];
        let segments = build_sentences("Hi. Bye.", &tokens, 0.0..1.2, false);
        assert_eq!(segments.len(), 2);
        assert!(segments.iter().all(|s| s.words.is_empty()));
        assert_eq!(segments[1].end_sec, 1.2, "clamped to the window");
    }

    #[test]
    fn test_locate_words_reports_missing_words_without_losing_position() {
        let found = locate_words("a b c", ["a", "zzz", "c"]);
        assert_eq!(found, [Some(0..1), None, Some(4..5)]);
    }
}
