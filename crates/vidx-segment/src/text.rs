//! Script-aware text helpers shared by grounding, segmentation and annotation.
//!
//! Japanese has no spaces, so "words" are runs of one script: katakana runs are usually
//! loanwords or UI labels, kanji runs are compounds, hiragana is mostly grammar. All
//! truncation counts characters, never bytes.

use std::collections::{HashMap, HashSet};
use vidx_core::is_cjk;

/// English words that carry no retrieval or matching value.
const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been",
    "but", "by", "can", "could", "did", "do", "does", "for", "from", "get", "go", "going", "gonna",
    "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "know", "let", "like", "me", "more", "my", "no", "not", "now", "of", "ok",
    "okay", "on", "one", "only", "or", "our", "out", "right", "she", "so", "some", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "thing", "this", "those", "to", "up",
    "us", "very", "want", "was", "we", "well", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "yeah", "yes", "you", "your",
];

/// Spoken lead-ins removed from titles when a separator follows them.
const FILLERS: &[&str] = &[
    "えーっと",
    "えーと",
    "えっと",
    "ええと",
    "えー",
    "あのー",
    "あの",
    "まあ",
    "はい",
    "さて",
    "それでは",
    "では",
    "じゃあ",
    "alright",
    "all right",
    "okay",
    "ok",
    "so",
    "well",
    "um",
    "uh",
    "now",
    "and",
    "yeah",
];

/// Openers that say nothing about the topic of a chunk.
const GREETINGS: &[&str] = &[
    "こんにちは",
    "こんばんは",
    "おはようございます",
    "よろしくお願いします",
    "hello",
    "hi ",
    "hey ",
    "welcome back",
    "thanks for watching",
];

/// Shorten `text` to at most `max_chars` characters, ending in `…` when something was cut.
pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out = text
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect::<String>();
    out.truncate(out.trim_end().len());
    out.push('…');
    out
}

/// Lowercase and map full-width ASCII to its half-width form, one char per char.
pub(crate) fn fold_char(c: char) -> char {
    let c = match c as u32 {
        code @ 0xFF01..=0xFF5E => char::from_u32(code - 0xFEE0).unwrap_or(c),
        0x3000 => ' ',
        _ => c,
    };
    c.to_lowercase().next().unwrap_or(c)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Script {
    Word,
    Katakana,
    Kanji,
    Other,
}

fn script(c: char) -> Script {
    match c as u32 {
        0x30A1..=0x30FA | 0x30FC => Script::Katakana,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x3005 => Script::Kanji,
        _ if is_cjk(c) => Script::Other,
        _ if c.is_alphanumeric() => Script::Word,
        _ => Script::Other,
    }
}

/// Runs of one content-bearing script, in order, with their folded text.
fn script_runs(text: &str) -> Vec<(Script, String)> {
    let mut runs: Vec<(Script, String)> = Vec::new();
    let mut previous = Script::Other;
    for c in text.chars().map(fold_char) {
        let current = script(c);
        if current != Script::Other {
            match runs.last_mut() {
                Some((_, run)) if previous == current => run.push(c),
                _ => runs.push((current, c.to_string())),
            }
        }
        previous = current;
    }
    runs
}

pub(crate) fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

fn singular(word: String) -> String {
    if word.len() > 3 && word.is_ascii() && word.ends_with('s') && !word.ends_with("ss") {
        word[..word.len() - 1].to_string()
    } else {
        word
    }
}

/// Distinct matching tokens of `text`: words, katakana runs and kanji bigrams.
///
/// Kanji compounds are compared by bigram so that 設定 still matches 設定画面.
pub fn content_tokens(text: &str) -> HashSet<String> {
    let mut tokens = HashSet::new();
    for (script, run) in script_runs(text) {
        let chars = run.chars().collect::<Vec<_>>();
        match script {
            Script::Kanji => {
                tokens.extend(chars.windows(2).map(|pair| pair.iter().collect::<String>()));
            }
            Script::Word if chars.len() < 2 || is_stopword(&run) => {}
            Script::Katakana if chars.len() < 2 => {}
            _ => {
                tokens.insert(singular(run));
            }
        }
    }
    tokens
}

/// Whether `c` closes a sentence on its own (an ASCII period also needs a following gap).
pub(crate) fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .chars()
        .next_back()
        .is_some_and(|c| matches!(c, '。' | '！' | '？' | '!' | '?' | '.' | '．'))
}

/// Split `text` into trimmed, non-empty sentences, keeping their punctuation.
pub fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        let next = chars.peek().map(|(_, next)| *next);
        let ends = match c {
            '。' | '！' | '？' | '\n' => true,
            '.' | '!' | '?' => next.is_none_or(char::is_whitespace),
            _ => false,
        };
        if ends {
            let end = index + c.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    out.push(&text[start..]);
    out.into_iter()
        .map(str::trim)
        .filter(|sentence| !sentence.is_empty())
        .collect()
}

fn strip_fillers(sentence: &str) -> &str {
    let is_separator = |c: char| c.is_whitespace() || matches!(c, '、' | ',' | '。' | '.' | '…');
    let mut rest = sentence.trim_start_matches(is_separator);
    'outer: loop {
        for filler in FILLERS {
            // `get` rejects prefixes that would end inside a multi-byte character.
            let Some(head) = rest.get(..filler.len()) else {
                continue;
            };
            let tail = &rest[filler.len()..];
            if head.eq_ignore_ascii_case(filler) && tail.starts_with(is_separator) {
                rest = tail.trim_start_matches(is_separator);
                continue 'outer;
            }
        }
        return rest;
    }
}

fn is_greeting(sentence: &str) -> bool {
    let folded = sentence.chars().map(fold_char).collect::<String>();
    GREETINGS.iter().any(|greeting| {
        folded.starts_with(greeting) && folded.chars().count() < greeting.chars().count() + 20
    })
}

/// Longest phrase of `sentence` that fits `max_chars` and does not stop mid-phrase.
fn fit_phrase(sentence: &str, max_chars: usize) -> String {
    let sentence = sentence
        .trim()
        .trim_end_matches(['。', '.', '、', ',', '．', ' ']);
    if sentence.chars().count() <= max_chars {
        return sentence.to_string();
    }

    let budget = max_chars.saturating_sub(1);
    let limit = sentence
        .char_indices()
        .nth(budget)
        .map_or(sentence.len(), |(index, _)| index);
    let head = &sentence[..limit];
    let long_enough = |cut: &str| cut.chars().count() * 3 >= max_chars;

    // A whole clause reads as a complete title, so it needs no ellipsis.
    if let Some(clause) = head
        .rfind(['、', ',', ';', ':', '；'])
        .map(|index| head[..index].trim())
        .filter(|clause| long_enough(clause))
    {
        return clause.to_string();
    }

    let next_is_cjk = sentence[limit..].chars().next().is_some_and(is_cjk);
    let cut = if next_is_cjk {
        // Case particles end a Japanese phrase; cutting after one never splits a word.
        head.rfind(['を', 'に', 'は', 'が', 'で', 'と', 'て'])
            .and_then(|index| {
                let end = index + head[index..].chars().next().map_or(0, char::len_utf8);
                Some(&head[..end]).filter(|cut| long_enough(cut))
            })
            .unwrap_or(head)
    } else {
        let mut words = match head.rfind(char::is_whitespace) {
            Some(index) if !sentence[limit..].starts_with(char::is_whitespace) => &head[..index],
            _ => head,
        };
        while let Some(index) = words.trim_end().rfind(char::is_whitespace) {
            if !is_stopword(&words[index..].trim().to_lowercase()) {
                break;
            }
            words = &words[..index];
        }
        words
    };
    format!("{}…", cut.trim_end())
}

/// Title for `text`: its first informative sentence, cut at a phrase boundary if needed.
pub fn phrase_title(text: &str, max_chars: usize) -> Option<String> {
    let candidates = sentences(text)
        .into_iter()
        .map(strip_fillers)
        .filter(|sentence| !sentence.is_empty())
        .collect::<Vec<_>>();
    let informative = candidates
        .iter()
        .find(|sentence| !is_greeting(sentence) && content_tokens(sentence).len() >= 2);
    let title = fit_phrase(informative.or(candidates.first())?, max_chars);
    (!title.is_empty()).then_some(title)
}

/// Leading whole sentences of `text` up to `max_chars`; a single longer one is truncated.
pub fn lead_summary(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for sentence in sentences(text) {
        let separator = match (out.chars().last(), sentence.chars().next()) {
            (Some(last), Some(first)) if !is_cjk(last) && !is_cjk(first) => " ",
            _ => "",
        };
        let length = out.chars().count() + separator.len() + sentence.chars().count();
        if length > max_chars {
            if out.is_empty() {
                return truncate_chars(sentence, max_chars);
            }
            break;
        }
        out.push_str(separator);
        out.push_str(sentence);
    }
    out
}

/// Up to `max` keyphrases ranked by frequency, favouring terms both spoken and on screen.
pub fn keyphrases(transcript: &str, ocr_text: &str, max: usize) -> Vec<String> {
    struct Term {
        text: String,
        spoken: f64,
        shown: f64,
        order: usize,
    }
    let mut terms: Vec<Term> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (source, is_speech) in [(transcript, true), (ocr_text, false)] {
        for (script, run) in script_runs(source) {
            let length = run.chars().count();
            let useful = match script {
                Script::Word => {
                    length >= 3 && !is_stopword(&run) && !run.chars().all(|c| c.is_ascii_digit())
                }
                _ => length >= 2,
            };
            if !useful {
                continue;
            }
            let slot = *index.entry(run.clone()).or_insert_with(|| {
                terms.push(Term {
                    text: run,
                    spoken: 0.0,
                    shown: 0.0,
                    order: terms.len(),
                });
                terms.len() - 1
            });
            if is_speech {
                terms[slot].spoken += 1.0;
            } else {
                terms[slot].shown += 1.0;
            }
        }
    }
    // Repeated toolbar text would otherwise outrank everything that was actually said.
    let score =
        |term: &Term| term.spoken + term.shown.min(1.0) * if term.spoken > 0.0 { 1.5 } else { 0.5 };
    terms.sort_by(|a, b| score(b).total_cmp(&score(a)).then(a.order.cmp(&b.order)));
    terms.into_iter().take(max).map(|term| term.text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_truncate_chars_multibyte_never_panics_at_any_length() {
        let text = "設定画面を開いて、インストール🎬ボタンをクリックします。";
        for max in 0..40 {
            let cut = truncate_chars(text, max);
            assert!(cut.chars().count() <= max.max(1), "{max}: {cut}");
        }
        assert_eq!(truncate_chars("短い", 10), "短い");
    }

    #[test]
    fn test_content_tokens_match_across_scripts_and_inflection() {
        let spoken = content_tokens("次に設定画面を開いてインストールします");
        let shown = content_tokens("設定 / インストール");
        assert!(spoken.contains("設定") && shown.contains("設定"));
        assert!(spoken.contains("インストール") && shown.contains("インストール"));
        assert_eq!(
            content_tokens("Open the Settings"),
            content_tokens("ｏｐｅｎ setting")
        );
    }

    #[test]
    fn test_sentences_split_japanese_and_english() {
        assert_eq!(
            sentences("まず開きます。次に v2.0 を選びます！"),
            vec!["まず開きます。", "次に v2.0 を選びます！"]
        );
        assert_eq!(
            sentences("Use v1.2 here. Done?"),
            vec!["Use v1.2 here.", "Done?"]
        );
    }

    #[test]
    fn test_phrase_title_skips_filler_and_greeting() {
        assert_eq!(
            phrase_title(
                "こんにちは。えーと、設定画面を開いてインストールします。",
                40
            ),
            Some("設定画面を開いてインストールします".to_string())
        );
        assert_eq!(
            phrase_title("Okay, so, open the settings dialog. Then wait.", 50),
            Some("open the settings dialog".to_string())
        );
        assert_eq!(phrase_title("  ", 40), None);
    }

    #[test]
    fn test_phrase_title_long_text_stops_at_phrase_boundary() {
        let english = phrase_title(
            "we are going to download the installer from the official website and run it",
            40,
        )
        .unwrap();
        assert!(english.chars().count() <= 40);
        assert_eq!(english, "we are going to download the installer…");

        let japanese = phrase_title(
            "公式サイトからインストーラーをダウンロードして実行ファイルを起動してください",
            24,
        )
        .unwrap();
        assert!(japanese.chars().count() <= 24);
        assert_eq!(japanese, "公式サイトからインストーラーをダウンロードして…");
    }

    #[test]
    fn test_keyphrases_prefer_terms_spoken_and_on_screen() {
        let phrases = keyphrases(
            "ライセンスを確認してインストールをクリック",
            "ファイル\nファイル\nファイル\nインストール",
            3,
        );
        assert_eq!(phrases[0], "インストール");
        assert!(phrases.contains(&"ライセンス".to_string()));
    }

    #[test]
    fn test_lead_summary_keeps_whole_sentences() {
        assert_eq!(
            lead_summary("One two. Three four. Five six seven.", 22),
            "One two. Three four."
        );
        assert_eq!(lead_summary("とても長い文章です", 5), "とても長…");
    }
}
