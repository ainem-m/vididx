use serde::{Deserialize, Serialize};
use tera::Tera;
use vidx_core::{AnnotatedChunk, NormalizedChunk, VidxError, is_cjk};
use vidx_llm::LlmClient;

use crate::text::{keyphrases, lead_summary, phrase_title, truncate_chars};

/// Title length in characters; CJK characters carry about twice as much each.
const TITLE_MAX_CHARS: usize = 50;
const TITLE_MAX_CJK_CHARS: usize = 40;
const SUMMARY_MAX_CHARS: usize = 200;
const MAX_KEYWORDS: usize = 8;
/// On-screen text beyond this adds cost, not information.
const PROMPT_OCR_MAX_CHARS: usize = 2000;

#[derive(Debug, Serialize, Deserialize)]
struct AnnotationResponse {
    title: String,
    summary: String,
    keywords: Vec<String>,
}

/// What is known about a chunk besides its transcript.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnnotationContext<'a> {
    pub ocr_text: Option<&'a str>,
    /// Question or purpose the viewer stated for this video.
    pub viewing_intent: Option<&'a str>,
}

/// Generate annotations (title, summary, keywords) for a chunk using LLM.
///
/// Failures are returned so the caller can use [`fallback_annotation`] and record why.
pub async fn annotate_chunk(
    llm_client: &LlmClient,
    chunk: &NormalizedChunk,
    context: &AnnotationContext<'_>,
) -> Result<AnnotatedChunk, VidxError> {
    let prompt = render_annotation_prompt(chunk, context)?;

    let system_prompt = "You are an expert at summarizing and annotating video content. \
        Analyze the provided transcript and generate a concise title, summary, and keywords.";

    let response = llm_client
        .call_with_json_mode(system_prompt, &prompt)
        .await?;
    let annotation = parse_annotation_response(&response)?;
    Ok(annotated(
        chunk,
        truncate_chars(annotation.title.trim(), 2 * TITLE_MAX_CHARS),
        annotation.summary,
        annotation.keywords,
    ))
}

fn render_annotation_prompt(
    chunk: &NormalizedChunk,
    context: &AnnotationContext<'_>,
) -> Result<String, VidxError> {
    let mut tera = Tera::default();
    tera.add_raw_template(
        "annotate",
        include_str!("../../../prompts/annotate_chunk.jinja"),
    )
    .map_err(|e| VidxError::Segment(format!("Failed to add template: {}", e)))?;

    let mut values = tera::Context::new();
    values.insert("transcript_text", &chunk.transcript_text);
    values.insert("duration_sec", &(chunk.end_sec - chunk.start_sec));
    values.insert(
        "ocr_text",
        &truncate_chars(context.ocr_text.unwrap_or_default(), PROMPT_OCR_MAX_CHARS),
    );
    values.insert("viewing_intent", context.viewing_intent.unwrap_or_default());

    tera.render("annotate", &values)
        .map_err(|e| VidxError::Segment(format!("Failed to render template: {}", e)))
}

fn parse_annotation_response(
    response: &serde_json::Value,
) -> Result<AnnotationResponse, VidxError> {
    let annotation: AnnotationResponse = serde_json::from_value(response.clone())
        .map_err(|e| VidxError::Segment(format!("Failed to parse annotation: {}", e)))?;
    if annotation.title.trim().is_empty() {
        return Err(VidxError::Segment("Annotation has no title".to_string()));
    }
    Ok(annotation)
}

/// Annotate a chunk from its own words: the first informative sentence as title, leading
/// sentences as summary, and terms that are spoken and shown as keywords.
pub fn fallback_annotation(
    chunk: &NormalizedChunk,
    context: &AnnotationContext<'_>,
) -> AnnotatedChunk {
    let transcript = chunk.transcript_text.trim();
    let ocr_text = context.ocr_text.unwrap_or_default();

    let title = phrase_title(transcript, title_limit(transcript))
        .or_else(|| {
            // Short lines are labels and headings rather than wrapped body text.
            let heading = ocr_text.lines().map(str::trim).find(|line| {
                let length = line.chars().count();
                (3..=TITLE_MAX_CHARS).contains(&length) && line.chars().any(char::is_alphabetic)
            })?;
            phrase_title(heading, title_limit(heading))
        })
        .unwrap_or_else(|| format!("Segment {}", chunk.chunk_id));

    let keywords = keyphrases(transcript, ocr_text, MAX_KEYWORDS);
    let mut summary = lead_summary(transcript, SUMMARY_MAX_CHARS);
    if summary.is_empty() {
        summary = if keywords.is_empty() {
            "No transcript available. Chunk generated from timing and visual boundaries."
                .to_string()
        } else {
            format!("No speech. On screen: {}", keywords.join(", "))
        };
    }
    annotated(chunk, title, summary, keywords)
}

fn title_limit(text: &str) -> usize {
    if text.chars().any(is_cjk) {
        TITLE_MAX_CJK_CHARS
    } else {
        TITLE_MAX_CHARS
    }
}

fn annotated(
    chunk: &NormalizedChunk,
    title: String,
    summary: String,
    keywords: Vec<String>,
) -> AnnotatedChunk {
    AnnotatedChunk {
        chunk_id: chunk.chunk_id.clone(),
        parent_segment_id: chunk.parent_segment_id.clone(),
        start_sec: chunk.start_sec,
        end_sec: chunk.end_sec,
        transcript_text: chunk.transcript_text.clone(),
        title,
        summary,
        keywords,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(text: &str) -> NormalizedChunk {
        NormalizedChunk {
            chunk_id: "test_chunk".to_string(),
            parent_segment_id: "segment_0".to_string(),
            start_sec: 0.0,
            end_sec: 50.0,
            transcript_text: text.to_string(),
        }
    }

    fn fallback(text: &str) -> AnnotatedChunk {
        fallback_annotation(&chunk(text), &AnnotationContext::default())
    }

    #[test]
    fn test_parse_valid_annotation() {
        let response = serde_json::json!({
            "title": "Introduction to Rust",
            "summary": "An overview of Rust programming basics.",
            "keywords": ["rust", "programming", "basics"]
        });

        let result = parse_annotation_response(&response);
        assert!(result.is_ok());
        let annotation = result.unwrap();
        assert_eq!(annotation.title, "Introduction to Rust");
        assert_eq!(annotation.keywords.len(), 3);
    }

    #[test]
    fn test_parse_invalid_annotation() {
        let response = serde_json::json!({
            "wrong_field": "value"
        });

        let result = parse_annotation_response(&response);
        assert!(result.is_err());
    }

    #[test]
    fn test_fallback_annotation() {
        let result = fallback("This is a test transcript with some content.");
        assert_eq!(result.chunk_id, "test_chunk");
        assert_eq!(result.title, "This is a test transcript with some content");
        assert_eq!(
            result.summary,
            "This is a test transcript with some content."
        );
        assert!(result.keywords.contains(&"transcript".to_string()));
    }

    #[test]
    fn test_fallback_long_title_truncation() {
        let result = fallback(
            "This is a very long transcript that should be truncated when used as a title \
             because it exceeds the maximum title length of fifty characters.",
        );
        assert!(result.title.chars().count() <= 50);
        assert!(result.title.ends_with('…'));
    }

    #[test]
    fn test_fallback_annotation_japanese_without_spaces_never_splits_characters() {
        // 47- and 60-byte cuts both fall inside a three-byte character here.
        let text = "このビデオでは管理画面からプラグインをインストールして有効化する手順を最初から最後まで詳しく説明していきます";
        for cut in 1..=text.chars().count() {
            let part = text.chars().take(cut).collect::<String>();
            let result = fallback(&part);
            assert!(result.title.chars().count() <= 40, "{}", result.title);
            assert!(!result.title.contains('\u{FFFD}'));
        }
        let result = fallback(text);
        assert!(text.starts_with(result.title.trim_end_matches('…')));
        assert!(result.keywords.contains(&"インストール".to_string()));
    }

    #[test]
    fn test_fallback_annotation_without_speech_uses_screen_text() {
        let result = fallback_annotation(
            &chunk(""),
            &AnnotationContext {
                ocr_text: Some("12\nライセンス契約\n同意する"),
                ..AnnotationContext::default()
            },
        );
        assert_eq!(result.title, "ライセンス契約");
        assert!(result.summary.contains("ライセンス"));
        assert_eq!(fallback("").title, "Segment test_chunk");
    }

    #[test]
    fn test_annotation_prompt_includes_screen_text_and_intent_only_when_present() {
        let plain =
            render_annotation_prompt(&chunk("hello"), &AnnotationContext::default()).unwrap();
        assert!(!plain.contains("visible on screen") && !plain.contains("viewer wants"));
        let full = render_annotation_prompt(
            &chunk("hello"),
            &AnnotationContext {
                ocr_text: Some("Save Project"),
                viewing_intent: Some("find the bug"),
            },
        )
        .unwrap();
        assert!(full.contains("Save Project") && full.contains("find the bug"));
    }
}
