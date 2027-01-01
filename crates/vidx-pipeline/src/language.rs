//! LLM-backed stages (semantic segmentation, annotation) with offline fallbacks.

use futures_util::future::join_all;
use tokio::sync::OnceCell;
use vidx_core::{CoarseSegment, LlmAdapterKind, NormalizedChunk, TranscriptTimeline, VidxError};
use vidx_llm::{LlmClient, resolve_llm_client};
use vidx_segment::{
    AnnotationContext, BoundarySignals, annotate_chunk, fallback_annotation, heuristic_chunks,
    semantic_chunk,
};

use crate::artifacts::{AnnotateStageArtifact, SemanticStageArtifact, relative_message};
use crate::cache::StageOutput;
use crate::stage::JobContext;

/// LLM client resolved on first use, so fully cached runs never probe a server.
#[derive(Default)]
pub(crate) struct LazyLlm {
    client: OnceCell<Result<LlmClient, String>>,
}

impl LazyLlm {
    /// The configured client, or the reason why heuristics are used instead.
    async fn get(&self, ctx: &JobContext) -> Result<&LlmClient, &str> {
        self.client
            .get_or_init(|| async {
                match resolve_llm_client(&ctx.config.llm, &ctx.config.secrets).await {
                    Ok(Some(client)) => Ok(client),
                    Ok(None) if ctx.config.llm.adapter == LlmAdapterKind::Heuristic => {
                        Err("llm.adapter is heuristic".to_string())
                    }
                    Ok(None) => Err("no LLM is configured or reachable".to_string()),
                    Err(err) => Err(err.to_string()),
                }
            })
            .await
            .as_ref()
            .map_err(String::as_str)
    }
}

/// Heuristics chosen on purpose are final; otherwise an LLM may be reachable next time.
fn wants_llm(ctx: &JobContext) -> bool {
    ctx.config.llm.adapter != LlmAdapterKind::Heuristic
}

/// One warning for all failures of a stage; they nearly always share their cause.
fn failure_warning(what: &str, failures: &[VidxError], total: usize) -> Option<String> {
    let first = failures.first()?;
    let warning = format!(
        "LLM {what} failed for {} of {total}, used offline heuristics there: {first}",
        failures.len()
    );
    eprintln!("warning: {warning}");
    Some(warning)
}

fn offline_warning(ctx: &JobContext, what: &str, reason: &str) -> Vec<String> {
    if !wants_llm(ctx) {
        return Vec::new();
    }
    let warning = format!("{what} used offline heuristics: {reason}");
    eprintln!("warning: {warning}");
    ctx.storable(vec![warning])
}

/// Split coarse segments into topics.
pub(crate) async fn segment_semantically(
    ctx: &JobContext,
    llm: &LazyLlm,
    coarse: &[CoarseSegment],
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
) -> StageOutput<SemanticStageArtifact> {
    let config = &ctx.config.segment.semantic;
    let (min, max) = (config.target_min_sec, config.target_max_sec);
    let heuristic = |segment: &CoarseSegment| {
        heuristic_chunks(
            segment.start_sec,
            segment.end_sec,
            transcript,
            signals,
            min,
            max,
        )
    };

    let client = match llm.get(ctx).await {
        Ok(client) => client,
        Err(reason) => {
            return StageOutput {
                value: SemanticStageArtifact {
                    chunks: coarse.iter().flat_map(heuristic).collect(),
                    engine: "heuristic".to_string(),
                    warnings: offline_warning(ctx, "segmentation", reason),
                },
                degraded: wants_llm(ctx),
            };
        }
    };

    // The client limits concurrency to `llm.max_concurrency` itself.
    let results = join_all(coarse.iter().map(|segment| async move {
        // Without speech there is no topic to find, only screen changes.
        if transcript
            .slice(segment.start_sec, segment.end_sec)
            .segments
            .is_empty()
        {
            return Ok(None);
        }
        semantic_chunk(client, segment, transcript, signals, min, max)
            .await
            .map(Some)
    }))
    .await;

    let mut chunks = Vec::new();
    let mut failures = Vec::new();
    for (segment, result) in coarse.iter().zip(results) {
        match result {
            Ok(Some(found)) => chunks.extend(found),
            Ok(None) => chunks.extend(heuristic(segment)),
            Err(err) => {
                chunks.extend(heuristic(segment).into_iter().map(|mut chunk| {
                    chunk.rationale = format!(
                        "{} (LLM failed: {})",
                        chunk.rationale,
                        relative_message(&ctx.out_dir, &err.to_string())
                    );
                    chunk
                }));
                failures.push(err);
            }
        }
    }
    StageOutput {
        degraded: !failures.is_empty(),
        value: SemanticStageArtifact {
            chunks,
            engine: client.provider().as_str().to_string(),
            warnings: ctx.storable(
                failure_warning("segmentation", &failures, coarse.len())
                    .into_iter()
                    .collect(),
            ),
        },
    }
}

/// Give every chunk a title, summary and keywords. `ocr_texts` runs parallel to `chunks`.
pub(crate) async fn annotate(
    ctx: &JobContext,
    llm: &LazyLlm,
    chunks: &[NormalizedChunk],
    ocr_texts: &[Option<String>],
) -> StageOutput<AnnotateStageArtifact> {
    let inputs = chunks
        .iter()
        .zip(ocr_texts)
        .map(|(chunk, ocr_text)| {
            let context = AnnotationContext {
                ocr_text: ocr_text.as_deref(),
                viewing_intent: ctx.viewing_intent.as_deref(),
            };
            (chunk, context)
        })
        .collect::<Vec<_>>();

    let client = match llm.get(ctx).await {
        Ok(client) => client,
        Err(reason) => {
            return StageOutput {
                value: AnnotateStageArtifact {
                    chunks: inputs
                        .iter()
                        .map(|(chunk, context)| fallback_annotation(chunk, context))
                        .collect(),
                    engine: "heuristic".to_string(),
                    warnings: offline_warning(ctx, "annotation", reason),
                },
                degraded: wants_llm(ctx),
            };
        }
    };

    let results = join_all(
        inputs
            .iter()
            .map(|(chunk, context)| annotate_chunk(client, chunk, context)),
    )
    .await;
    let mut failures = Vec::new();
    let annotated = inputs
        .iter()
        .zip(results)
        .map(|((chunk, context), result)| {
            result.unwrap_or_else(|err| {
                failures.push(err);
                fallback_annotation(chunk, context)
            })
        })
        .collect();
    StageOutput {
        degraded: !failures.is_empty(),
        value: AnnotateStageArtifact {
            chunks: annotated,
            engine: client.provider().as_str().to_string(),
            warnings: ctx.storable(
                failure_warning("annotation", &failures, chunks.len())
                    .into_iter()
                    .collect(),
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{job_context, offline_config};
    use std::path::PathBuf;
    use vidx_core::TranscriptSegment;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn context(base_url: Option<&str>) -> JobContext {
        let mut config = offline_config();
        if let Some(base_url) = base_url {
            config.llm.adapter = LlmAdapterKind::OpenaiCompatible;
            config.llm.base_url = base_url.to_string();
            config.llm.model = "test".to_string();
            config.llm.retry_max = 0;
        }
        job_context(PathBuf::from("a.mp4"), PathBuf::from("/tmp/out"), config)
    }

    fn reply(content: serde_json::Value) -> MockResponse {
        MockResponse::json(
            200,
            serde_json::json!({"choices": [{"message": {"content": content.to_string()}}]}),
        )
    }

    fn segment(index: usize, start_sec: f64, end_sec: f64) -> CoarseSegment {
        CoarseSegment {
            index,
            start_sec,
            end_sec,
            transcript_text: String::new(),
        }
    }

    fn transcript() -> TranscriptTimeline {
        TranscriptTimeline {
            segments: vec![
                TranscriptSegment::new(0.0, 20.0, "設定を開きます。"),
                TranscriptSegment::new(22.0, 50.0, "保存をクリックします。"),
            ],
        }
    }

    #[tokio::test]
    async fn test_segment_semantically_uses_llm_and_skips_silent_segments() {
        let server = MockServer::start(vec![reply(serde_json::json!({"chunks": [
            {"start_sec": 0, "end_sec": 21, "rationale": "settings"},
            {"start_sec": 21, "end_sec": 60, "rationale": "saving"}
        ]}))])
        .await;
        let ctx = context(Some(&server.base_url));
        let output = segment_semantically(
            &ctx,
            &LazyLlm::default(),
            &[segment(0, 0.0, 60.0), segment(1, 60.0, 100.0)],
            &transcript(),
            &BoundarySignals::default(),
        )
        .await;
        assert!(!output.degraded);
        assert_eq!(output.value.engine, "openai_compatible");
        assert_eq!(output.value.chunks.len(), 3);
        assert_eq!(output.value.chunks[1].rationale, "saving");
        assert!(output.value.chunks[2].rationale.starts_with("heuristic"));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn test_segment_semantically_llm_failure_falls_back_with_reason() {
        let server = MockServer::start(vec![MockResponse::json(
            400,
            serde_json::json!({"error": "bad"}),
        )])
        .await;
        let ctx = context(Some(&server.base_url));
        let output = segment_semantically(
            &ctx,
            &LazyLlm::default(),
            &[segment(0, 0.0, 60.0)],
            &transcript(),
            &BoundarySignals::default(),
        )
        .await;
        assert!(output.degraded);
        assert_eq!(output.value.chunks.last().unwrap().end_sec, 60.0);
        assert!(output.value.chunks[0].rationale.contains("LLM failed"));
        assert!(output.value.warnings[0].contains("1 of 1"));
    }

    #[tokio::test]
    async fn test_explicit_heuristic_is_final_but_unreachable_llm_is_degraded() {
        let chunks = [NormalizedChunk {
            chunk_id: "c0".to_string(),
            parent_segment_id: String::new(),
            start_sec: 0.0,
            end_sec: 30.0,
            transcript_text: "保存をクリックします。".to_string(),
        }];
        let offline = annotate(&context(None), &LazyLlm::default(), &chunks, &[None]).await;
        assert!(!offline.degraded && offline.value.warnings.is_empty());
        assert_eq!(offline.value.chunks[0].title, "保存をクリックします");

        let mut ctx = context(None);
        ctx.config.llm.adapter = LlmAdapterKind::CodexApi;
        ctx.config.secrets.codex_api_key = None;
        let missing_key = annotate(&ctx, &LazyLlm::default(), &chunks, &[None]).await;
        assert!(missing_key.degraded);
        assert!(missing_key.value.warnings[0].contains("CODEX_API_KEY"));
    }

    #[tokio::test]
    async fn test_annotate_uses_llm_reply() {
        let server = MockServer::start(vec![reply(
            serde_json::json!({"title": "保存", "summary": "s", "keywords": ["k"]}),
        )])
        .await;
        let chunks = [NormalizedChunk {
            chunk_id: "c0".to_string(),
            parent_segment_id: String::new(),
            start_sec: 0.0,
            end_sec: 30.0,
            transcript_text: "text".to_string(),
        }];
        let output = annotate(
            &context(Some(&server.base_url)),
            &LazyLlm::default(),
            &chunks,
            &[Some("SAVE-LABEL".to_string())],
        )
        .await;
        assert_eq!(output.value.chunks[0].title, "保存");
        let body = String::from_utf8(server.requests()[0].body.clone()).unwrap();
        assert!(body.contains("SAVE-LABEL"));
    }
}
