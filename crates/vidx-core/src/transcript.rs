//! Word-accurate transcript slicing helpers.
//!
//! Chunk boundaries rarely coincide with ASR segment boundaries. Attaching a whole
//! sentence to every chunk it overlaps duplicates speech across neighbours, so each
//! word (or word-less segment) is owned by exactly one half-open range `[start, end)`
//! through its temporal midpoint.

use crate::model::{TranscriptSegment, TranscriptTimeline, TranscriptWord};

impl TranscriptWord {
    /// Temporal midpoint used for range ownership.
    pub fn midpoint_sec(&self) -> f64 {
        (self.start_sec + self.end_sec) / 2.0
    }
}

impl TranscriptSegment {
    /// Temporal midpoint used for range ownership when no word timings exist.
    pub fn midpoint_sec(&self) -> f64 {
        (self.start_sec + self.end_sec) / 2.0
    }

    /// Clip this segment to `[start_sec, end_sec)`.
    ///
    /// With word timings, only words whose midpoint falls inside the range survive and
    /// the text is rebuilt from them when words were dropped. Without word timings the
    /// segment is kept (time-clamped) whenever it overlaps the range.
    pub fn clip_to(&self, start_sec: f64, end_sec: f64) -> Option<TranscriptSegment> {
        if self.words.is_empty() {
            let clipped_start = self.start_sec.max(start_sec);
            let clipped_end = self.end_sec.min(end_sec);
            if clipped_end <= clipped_start {
                return None;
            }
            let mut segment = self.clone();
            segment.start_sec = clipped_start;
            segment.end_sec = clipped_end;
            return Some(segment);
        }

        let kept = self
            .words
            .iter()
            .filter(|word| in_half_open(word.midpoint_sec(), start_sec, end_sec))
            .cloned()
            .collect::<Vec<_>>();
        let (first, last) = (kept.first()?, kept.last()?);

        let mut segment = self.clone();
        segment.start_sec = first.start_sec;
        segment.end_sec = last.end_sec;
        if kept.len() != self.words.len() {
            segment.text = join_transcript_pieces(kept.iter().map(|word| word.word.as_str()));
        }
        segment.words = kept;
        Some(segment)
    }
}

impl TranscriptTimeline {
    /// Return the part of the timeline owned by `[start_sec, end_sec)`.
    ///
    /// Worded segments are split at word granularity; word-less segments are owned
    /// whole by the range containing their midpoint. Adjacent ranges therefore never
    /// share the same speech.
    pub fn slice(&self, start_sec: f64, end_sec: f64) -> TranscriptTimeline {
        let segments = self
            .segments
            .iter()
            .filter_map(|segment| {
                if segment.words.is_empty() {
                    in_half_open(segment.midpoint_sec(), start_sec, end_sec)
                        .then(|| segment.clone())
                } else {
                    segment.clip_to(start_sec, end_sec)
                }
            })
            .filter(|segment| !segment.text.trim().is_empty())
            .collect();
        TranscriptTimeline { segments }
    }

    /// Transcript text owned by `[start_sec, end_sec)`, joined with script-aware spacing.
    pub fn text_in_range(&self, start_sec: f64, end_sec: f64) -> String {
        join_transcript_pieces(
            self.slice(start_sec, end_sec)
                .segments
                .iter()
                .map(|segment| segment.text.as_str()),
        )
    }
}

fn in_half_open(value: f64, start: f64, end: f64) -> bool {
    value >= start && value < end
}

/// Join transcript pieces, inserting a space only where the script uses spaces.
///
/// Japanese/Chinese text is concatenated directly, while Latin words are separated by
/// single spaces and trailing punctuation attaches to the preceding word.
pub fn join_transcript_pieces<I, S>(pieces: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out = String::new();
    for piece in pieces {
        let piece = piece.as_ref().trim();
        if piece.is_empty() {
            continue;
        }
        if let (Some(prev), Some(next)) = (out.chars().last(), piece.chars().next())
            && needs_space(prev, next)
        {
            out.push(' ');
        }
        out.push_str(piece);
    }
    out
}

fn needs_space(prev: char, next: char) -> bool {
    !(is_cjk(prev)
        || is_cjk(next)
        || matches!(
            next,
            ',' | '.' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '%' | '\''
        )
        || matches!(prev, '(' | '[' | '{'))
}

/// Whether `c` belongs to a script written without inter-word spaces (Japanese/Chinese),
/// including full-width punctuation.
pub fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x3000..=0x303F // CJK symbols and punctuation
        | 0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x31F0..=0x31FF // Katakana phonetic extensions
        | 0x3400..=0x4DBF // CJK extension A
        | 0x4E00..=0x9FFF // CJK unified ideographs
        | 0xF900..=0xFAFF // CJK compatibility ideographs
        | 0xFF00..=0xFFEF // Half/full-width forms
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f64, end: f64) -> TranscriptWord {
        TranscriptWord {
            word: text.to_string(),
            start_sec: start,
            end_sec: end,
            confidence: None,
            speaker: None,
        }
    }

    fn worded_segment(words: Vec<TranscriptWord>, text: &str) -> TranscriptSegment {
        let mut segment = TranscriptSegment::new(
            words.first().unwrap().start_sec,
            words.last().unwrap().end_sec,
            text,
        );
        segment.words = words;
        segment
    }

    #[test]
    fn test_slice_adjacent_ranges_never_duplicate_words() {
        let timeline = TranscriptTimeline {
            segments: vec![worded_segment(
                vec![
                    word("Open", 8.0, 8.5),
                    word("the", 8.6, 8.9),
                    word("settings", 9.2, 10.4),
                    word("menu.", 10.5, 11.0),
                ],
                "Open the settings menu.",
            )],
        };

        let left = timeline.text_in_range(0.0, 10.0);
        let right = timeline.text_in_range(10.0, 20.0);

        assert_eq!(left, "Open the settings");
        assert_eq!(right, "menu.");
    }

    #[test]
    fn test_slice_keeps_original_text_when_all_words_owned() {
        let timeline = TranscriptTimeline {
            segments: vec![worded_segment(
                vec![word("Hello,", 1.0, 1.4), word("world!", 1.5, 2.0)],
                "Hello, world!",
            )],
        };
        let sliced = timeline.slice(0.0, 5.0);
        assert_eq!(sliced.segments[0].text, "Hello, world!");
        assert_eq!(sliced.segments[0].words.len(), 2);
    }

    #[test]
    fn test_slice_wordless_segment_owned_by_midpoint_range_only() {
        let timeline = TranscriptTimeline {
            segments: vec![TranscriptSegment::new(8.0, 14.0, "whole sentence")],
        };

        assert_eq!(timeline.text_in_range(0.0, 10.0), "");
        assert_eq!(timeline.text_in_range(10.0, 20.0), "whole sentence");
    }

    #[test]
    fn test_slice_rebuilds_japanese_text_without_spaces() {
        let timeline = TranscriptTimeline {
            segments: vec![worded_segment(
                vec![
                    word("\u{8a2d}\u{5b9a}", 0.0, 0.5),
                    word("\u{3092}", 0.5, 0.7),
                    word("\u{958b}\u{304d}", 0.7, 1.2),
                    word("\u{307e}\u{3059}", 3.0, 3.4),
                ],
                "\u{8a2d}\u{5b9a}\u{3092}\u{958b}\u{304d}\u{307e}\u{3059}",
            )],
        };
        assert_eq!(
            timeline.text_in_range(0.0, 2.0),
            "\u{8a2d}\u{5b9a}\u{3092}\u{958b}\u{304d}"
        );
    }

    #[test]
    fn test_clip_to_wordless_segment_clamps_times() {
        let segment = TranscriptSegment::new(5.0, 15.0, "x");
        let clipped = segment.clip_to(10.0, 20.0).unwrap();
        assert_eq!((clipped.start_sec, clipped.end_sec), (10.0, 15.0));
        assert!(segment.clip_to(15.0, 20.0).is_none());
    }

    #[test]
    fn test_join_transcript_pieces_script_aware_spacing() {
        assert_eq!(
            join_transcript_pieces(["Click", "Save", "."]),
            "Click Save."
        );
        assert_eq!(
            join_transcript_pieces([
                "\u{3053}\u{3053}\u{3092}",
                "Click",
                "\u{3057}\u{307e}\u{3059}"
            ]),
            "\u{3053}\u{3053}\u{3092}Click\u{3057}\u{307e}\u{3059}"
        );
        assert_eq!(join_transcript_pieces(["  a ", "", "b"]), "a b");
    }
}
