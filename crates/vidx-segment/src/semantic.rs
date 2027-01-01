use serde::{Deserialize, Serialize};
use tera::Tera;
use vidx_core::{CoarseSegment, SemanticChunk, TranscriptTimeline, VidxError};
use vidx_llm::LlmClient;

use crate::grounding::split_utterances;
use crate::signals::BoundarySignals;
use crate::text::ends_sentence;

/// LLMs round timestamps; boundaries off by at most this much are snapped together.
const BOUNDARY_TOLERANCE_SEC: f64 = 2.0;
/// Longest list of hint timestamps worth spending prompt tokens on.
const MAX_PROMPT_HINTS: usize = 60;
/// Signals this close together describe the same moment.
const JOINT_SIGNAL_SEC: f64 = 1.5;
/// Speech gaps at least this long suggest a boundary on their own.
const SPEECH_GAP_SEC: f64 = 0.6;

#[derive(Debug, Serialize, Deserialize)]
struct ChunkResponse {
    chunks: Vec<ChunkData>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChunkData {
    start_sec: f64,
    end_sec: f64,
    #[serde(default)]
    rationale: String,
}

/// Segment using LLM-based semantic boundary detection.
///
/// An invalid reply is retried once. Errors are returned rather than papered over, so the
/// caller can fall back to [`heuristic_chunks`] and record why.
pub async fn semantic_chunk(
    llm_client: &LlmClient,
    coarse: &CoarseSegment,
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
    target_min: f64,
    target_max: f64,
) -> Result<Vec<SemanticChunk>, VidxError> {
    let prompt = render_semantic_prompt(coarse, transcript, signals, target_min, target_max)?;
    let system_prompt = "You are an expert at identifying semantic boundaries in transcripts. \
        Analyze the provided transcript and return valid JSON chunks with semantic breakpoints.";

    let response = llm_client
        .call_with_json_mode(system_prompt, &prompt)
        .await?;
    match parse_and_validate_chunks(&response, coarse, transcript) {
        Ok(chunks) => Ok(chunks),
        Err(_) => {
            let response = llm_client
                .call_with_json_mode(system_prompt, &prompt)
                .await?;
            parse_and_validate_chunks(&response, coarse, transcript)
        }
    }
}

fn render_semantic_prompt(
    coarse: &CoarseSegment,
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
    target_min: f64,
    target_max: f64,
) -> Result<String, VidxError> {
    let lines = split_utterances(&transcript.slice(coarse.start_sec, coarse.end_sec))
        .iter()
        .map(|utterance| {
            let speaker = utterance
                .speaker
                .as_deref()
                .map(|speaker| format!("{speaker}: "))
                .unwrap_or_default();
            format!(
                "[{:.1} - {:.1}] {speaker}{}",
                utterance.start_sec, utterance.end_sec, utterance.text
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let hints = |times: &mut dyn Iterator<Item = f64>| {
        times
            .filter(|at_sec| *at_sec > coarse.start_sec && *at_sec < coarse.end_sec)
            .take(MAX_PROMPT_HINTS)
            .map(|at_sec| format!("{at_sec:.1}"))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let mut tera = Tera::default();
    tera.add_raw_template(
        "semantic_chunking",
        include_str!("../../../prompts/semantic_chunking.jinja"),
    )
    .map_err(|e| VidxError::Segment(format!("Failed to add template: {}", e)))?;

    let mut context = tera::Context::new();
    context.insert("transcript", &lines);
    context.insert("start_sec", &format!("{:.1}", coarse.start_sec));
    context.insert("end_sec", &format!("{:.1}", coarse.end_sec));
    context.insert("target_min", &target_min);
    context.insert("target_max", &target_max);
    context.insert(
        "speaker_turns",
        &hints(&mut signals.speaker_turns.iter().map(|turn| turn.at_sec)),
    );
    context.insert(
        "visual_transitions",
        &hints(&mut signals.visual_transitions.iter().copied()),
    );
    context.insert(
        "silences",
        &hints(
            &mut signals
                .silences
                .iter()
                .map(|silence| (silence.start_sec + silence.end_sec) / 2.0),
        ),
    );

    tera.render("semantic_chunking", &context)
        .map_err(|e| VidxError::Segment(format!("Failed to render template: {}", e)))
}

fn parse_and_validate_chunks(
    response: &serde_json::Value,
    coarse: &CoarseSegment,
    transcript: &TranscriptTimeline,
) -> Result<Vec<SemanticChunk>, VidxError> {
    let mut parsed: ChunkResponse = serde_json::from_value(response.clone())
        .map_err(|e| VidxError::Segment(format!("Failed to parse chunks: {}", e)))?;

    let (Some(first), Some(last)) = (parsed.chunks.first(), parsed.chunks.last()) else {
        return Err(VidxError::Segment("No chunks in response".to_string()));
    };
    if (first.start_sec - coarse.start_sec).abs() > BOUNDARY_TOLERANCE_SEC {
        return Err(VidxError::Segment(format!(
            "First chunk must start at {:.1}",
            coarse.start_sec
        )));
    }
    if (last.end_sec - coarse.end_sec).abs() > BOUNDARY_TOLERANCE_SEC {
        return Err(VidxError::Segment(format!(
            "Last chunk must end at {:.1}",
            coarse.end_sec
        )));
    }

    // Rounded values within tolerance are made exact so that chunks tile the segment.
    let count = parsed.chunks.len();
    parsed.chunks[0].start_sec = coarse.start_sec;
    parsed.chunks[count - 1].end_sec = coarse.end_sec;
    for index in 1..count {
        let previous_end = parsed.chunks[index - 1].end_sec;
        let gap = parsed.chunks[index].start_sec - previous_end;
        if gap.abs() > BOUNDARY_TOLERANCE_SEC {
            return Err(VidxError::Segment(format!(
                "Chunks must be continuous (gap of {gap:.1}s at {previous_end:.1})"
            )));
        }
        parsed.chunks[index].start_sec = previous_end;
    }
    if let Some(chunk) = parsed
        .chunks
        .iter()
        .find(|chunk| chunk.end_sec <= chunk.start_sec)
    {
        return Err(VidxError::Segment(format!(
            "Chunk end must be > start (at {:.1})",
            chunk.start_sec
        )));
    }

    Ok(parsed
        .chunks
        .into_iter()
        .map(|chunk| SemanticChunk {
            start_sec: chunk.start_sec,
            end_sec: chunk.end_sec,
            transcript_text: transcript.text_in_range(chunk.start_sec, chunk.end_sec),
            rationale: if chunk.rationale.trim().is_empty() {
                "llm".to_string()
            } else {
                chunk.rationale
            },
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Offline segmentation
// ---------------------------------------------------------------------------

/// A place where a chunk may end.
#[derive(Debug, Clone)]
struct Boundary {
    at_sec: f64,
    strength: f64,
    reason: String,
}

/// Kinds of evidence; each counts once per boundary no matter how often it fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Evidence {
    Silence,
    SpeakerTurn,
    SpeechGap,
    SentenceEnd,
    VisualTransition,
}

impl Evidence {
    fn weight(self) -> f64 {
        match self {
            Self::Silence => 0.5,
            Self::SpeakerTurn => 0.5,
            Self::VisualTransition => 0.4,
            Self::SpeechGap => 0.25,
            Self::SentenceEnd => 0.15,
        }
    }

    fn label(self) -> Option<&'static str> {
        match self {
            Self::Silence => Some("silence"),
            Self::SpeakerTurn => Some("speaker change"),
            Self::VisualTransition => Some("screen change"),
            Self::SpeechGap => Some("speech pause"),
            Self::SentenceEnd => None,
        }
    }
}

/// Segment `[start_sec, end_sec]` without an LLM.
///
/// Boundaries where silence, a speaker change and a screen change coincide are the strongest;
/// dynamic programming picks the set that best trades boundary strength against the target
/// chunk duration. Without any signal this degenerates to an equal division.
pub fn heuristic_chunks(
    start_sec: f64,
    end_sec: f64,
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
    target_min: f64,
    target_max: f64,
) -> Vec<SemanticChunk> {
    if end_sec <= start_sec {
        return Vec::new();
    }
    let mut boundaries = vec![Boundary {
        at_sec: start_sec,
        strength: 0.0,
        reason: "segment start".to_string(),
    }];
    boundaries.extend(candidate_boundaries(
        start_sec, end_sec, transcript, signals, target_min, target_max,
    ));
    boundaries.push(Boundary {
        at_sec: end_sec,
        strength: 0.0,
        reason: String::new(),
    });

    best_partition(&boundaries, target_min, target_max)
        .windows(2)
        .map(|pair| {
            let (from, to) = (&boundaries[pair[0]], &boundaries[pair[1]]);
            SemanticChunk {
                start_sec: from.at_sec,
                end_sec: to.at_sec,
                transcript_text: transcript.text_in_range(from.at_sec, to.at_sec),
                rationale: format!("heuristic: {}", from.reason),
            }
        })
        .collect()
}

fn candidate_boundaries(
    start_sec: f64,
    end_sec: f64,
    transcript: &TranscriptTimeline,
    signals: &BoundarySignals<'_>,
    target_min: f64,
    target_max: f64,
) -> Vec<Boundary> {
    let mut evidence: Vec<(f64, Evidence)> = Vec::new();
    evidence.extend(signals.silences.iter().map(|silence| {
        let middle = (silence.start_sec + silence.end_sec) / 2.0;
        (middle, Evidence::Silence)
    }));
    evidence.extend(
        signals
            .speaker_turns
            .iter()
            .map(|turn| (turn.at_sec, Evidence::SpeakerTurn)),
    );
    evidence.extend(
        signals
            .visual_transitions
            .iter()
            .copied()
            .chain(signals.scene_changes.iter().map(|change| change.at_sec))
            .map(|at_sec| (at_sec, Evidence::VisualTransition)),
    );
    let utterances = split_utterances(&transcript.slice(start_sec, end_sec));
    for pair in utterances.windows(2) {
        let middle = (pair[0].end_sec + pair[1].start_sec) / 2.0;
        if pair[1].start_sec - pair[0].end_sec >= SPEECH_GAP_SEC {
            evidence.push((middle, Evidence::SpeechGap));
        } else if ends_sentence(&pair[0].text) {
            evidence.push((middle, Evidence::SentenceEnd));
        }
    }
    evidence.retain(|(at_sec, _)| *at_sec > start_sec && *at_sec < end_sec);
    evidence.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut boundaries = Vec::new();
    let mut rest = evidence.as_slice();
    while let Some((first, _)) = rest.first() {
        let count = rest.partition_point(|(at_sec, _)| at_sec - first <= JOINT_SIGNAL_SEC);
        let (cluster, tail) = rest.split_at(count);
        boundaries.push(joint_boundary(cluster));
        rest = tail;
    }

    // An even grid keeps unstructured stretches (no speech, static screen) splittable.
    let duration = end_sec - start_sec;
    let target = ((target_min + target_max) / 2.0).max(1.0);
    let parts = (duration / target).ceil().max(1.0) as usize;
    boundaries.extend((1..parts).filter_map(|index| {
        let at_sec = start_sec + duration * index as f64 / parts as f64;
        let taken = evidence
            .iter()
            .any(|(other, _)| (other - at_sec).abs() < 1e-6);
        (!taken).then(|| Boundary {
            at_sec,
            strength: if utterances
                .iter()
                .any(|u| u.start_sec < at_sec && at_sec < u.end_sec)
            {
                -0.5
            } else {
                0.0
            },
            reason: "even time split".to_string(),
        })
    }));
    boundaries.sort_by(|a, b| a.at_sec.total_cmp(&b.at_sec));
    boundaries
}

/// Merge signals of one moment; the boundary sits at the one least likely to cut speech.
fn joint_boundary(cluster: &[(f64, Evidence)]) -> Boundary {
    let mut kinds = cluster.iter().map(|(_, kind)| *kind).collect::<Vec<_>>();
    kinds.sort_unstable();
    kinds.dedup();
    let position = cluster
        .iter()
        .min_by_key(|(_, kind)| *kind)
        .map_or(0.0, |(at_sec, _)| *at_sec);
    let labels = kinds
        .iter()
        .filter_map(|kind| kind.label())
        .collect::<Vec<_>>();
    Boundary {
        at_sec: position,
        strength: kinds.iter().map(|kind| kind.weight()).sum(),
        reason: if labels.is_empty() {
            "sentence end".to_string()
        } else {
            labels.join(" + ")
        },
    }
}

/// Indices of the cheapest chain of boundaries from the first to the last one.
fn best_partition(boundaries: &[Boundary], target_min: f64, target_max: f64) -> Vec<usize> {
    let middle = ((target_min + target_max) / 2.0).max(1.0);
    let length_cost = |length: f64| {
        let deviation = 0.3 * ((length - middle) / middle).abs().min(1.0);
        if length < target_min {
            deviation + 2.0 * (target_min - length) / target_min
        } else if length > target_max {
            deviation + 4.0 * (length - target_max) / target_max.max(1.0)
        } else {
            deviation
        }
    };

    let mut cost = vec![f64::INFINITY; boundaries.len()];
    let mut previous = vec![0; boundaries.len()];
    cost[0] = 0.0;
    for end in 1..boundaries.len() {
        for start in 0..end {
            let length = boundaries[end].at_sec - boundaries[start].at_sec;
            if length <= 0.0 {
                continue;
            }
            // The constant keeps weak signals from splitting more than the target asks for.
            let total = cost[start] + length_cost(length) + 0.5 - boundaries[end].strength;
            if total < cost[end] {
                cost[end] = total;
                previous[end] = start;
            }
        }
    }

    let mut chain = vec![boundaries.len() - 1];
    while let Some(&index) = chain.last().filter(|index| **index != 0) {
        chain.push(previous[index]);
    }
    chain.reverse();
    chain
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::testutil::{MockResponse, MockServer};
    use vidx_core::{SilenceInterval, SpeakerTurn, TranscriptSegment};

    fn coarse(start_sec: f64, end_sec: f64) -> CoarseSegment {
        CoarseSegment {
            index: 0,
            start_sec,
            end_sec,
            transcript_text: "test".to_string(),
        }
    }

    fn empty() -> TranscriptTimeline {
        TranscriptTimeline { segments: vec![] }
    }

    fn no_signals() -> BoundarySignals<'static> {
        BoundarySignals::default()
    }

    fn talk(start_sec: f64, end_sec: f64) -> TranscriptTimeline {
        let count = ((end_sec - start_sec) / 5.0) as usize;
        TranscriptTimeline {
            segments: (0..count)
                .map(|i| {
                    let at = start_sec + i as f64 * 5.0;
                    TranscriptSegment::new(at, at + 4.8, format!("sentence {i}"))
                })
                .collect(),
        }
    }

    #[test]
    fn test_heuristic_chunks_without_signals_divide_evenly() {
        let chunks = heuristic_chunks(0.0, 300.0, &empty(), &no_signals(), 50.0, 150.0);
        let bounds = chunks.iter().map(|c| c.end_sec).collect::<Vec<_>>();
        assert_eq!(bounds, vec![100.0, 200.0, 300.0]);

        let single = heuristic_chunks(0.0, 100.0, &empty(), &no_signals(), 50.0, 150.0);
        assert_eq!(single.len(), 1);
        assert!(heuristic_chunks(5.0, 5.0, &empty(), &no_signals(), 50.0, 150.0).is_empty());
    }

    #[test]
    fn test_heuristic_chunks_cover_interval() {
        let timeline = TranscriptTimeline {
            segments: vec![TranscriptSegment::new(0.0, 180.0, "text")],
        };
        let chunks = heuristic_chunks(0.0, 180.0, &timeline, &no_signals(), 30.0, 90.0);
        assert_eq!(chunks.first().unwrap().start_sec, 0.0);
        assert_eq!(chunks.last().unwrap().end_sec, 180.0);
        assert!(chunks.windows(2).all(|p| p[0].end_sec == p[1].start_sec));
    }

    #[test]
    fn test_heuristic_chunks_split_transcript_by_timeline() {
        let timeline = TranscriptTimeline {
            segments: vec![
                TranscriptSegment::new(0.0, 10.0, "intro"),
                TranscriptSegment::new(10.0, 20.0, "details"),
            ],
        };
        let chunks = heuristic_chunks(0.0, 20.0, &timeline, &no_signals(), 10.0, 10.0);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].transcript_text, "intro");
        assert_eq!(chunks[1].transcript_text, "details");
    }

    #[test]
    fn test_heuristic_chunks_prefer_joint_signals_over_isolated_ones() {
        // A lone pause sits nearer the ideal length than the moment where everything changes.
        let silences = [
            SilenceInterval {
                start_sec: 44.8,
                end_sec: 45.2,
            },
            SilenceInterval {
                start_sec: 64.6,
                end_sec: 65.2,
            },
        ];
        let turns = [SpeakerTurn {
            at_sec: 65.2,
            from_speaker: "speaker_0".to_string(),
            to_speaker: "speaker_1".to_string(),
        }];
        let signals = BoundarySignals {
            silences: &silences,
            speaker_turns: &turns,
            visual_transitions: &[65.8],
            scene_changes: &[],
        };

        let chunks = heuristic_chunks(0.0, 120.0, &talk(0.0, 120.0), &signals, 30.0, 90.0);

        assert_eq!(chunks.len(), 2, "{chunks:?}");
        assert!((chunks[0].end_sec - 64.9).abs() < 0.2, "{chunks:?}");
        assert!(
            chunks[1]
                .rationale
                .contains("silence + speaker change + speech pause + screen change")
                || chunks[1]
                    .rationale
                    .contains("silence + speaker change + screen change"),
            "{}",
            chunks[1].rationale
        );
    }

    #[test]
    fn test_parse_valid_chunks_uses_timeline_text_and_absolute_range() {
        let response = serde_json::json!({
            "chunks": [
                {"start_sec": 300.0, "end_sec": 350.0, "rationale": "Introduction"},
                {"start_sec": 350.4, "end_sec": 401.0, "rationale": "Main content"}
            ]
        });
        let transcript = TranscriptTimeline {
            segments: vec![
                TranscriptSegment::new(310.0, 320.0, "first"),
                TranscriptSegment::new(360.0, 370.0, "second"),
            ],
        };

        let chunks =
            parse_and_validate_chunks(&response, &coarse(300.0, 400.0), &transcript).unwrap();

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].transcript_text, "first");
        assert_eq!(chunks[1].transcript_text, "second");
        assert_eq!(chunks[1].start_sec, 350.0);
        assert_eq!(chunks[1].end_sec, 400.0);
    }

    #[test]
    fn test_parse_invalid_chunks_gap() {
        let response = serde_json::json!({
            "chunks": [
                {"start_sec": 0.0, "end_sec": 40.0, "rationale": "Introduction"},
                {"start_sec": 50.0, "end_sec": 100.0, "rationale": "Main content"}
            ]
        });
        assert!(parse_and_validate_chunks(&response, &coarse(0.0, 100.0), &empty()).is_err());
    }

    #[test]
    fn test_semantic_prompt_carries_times_speakers_and_visual_transitions() {
        let mut segment = TranscriptSegment::new(301.0, 304.0, "設定を開きます");
        segment.speaker = Some("speaker_1".to_string());
        let transcript = TranscriptTimeline {
            segments: vec![segment],
        };
        let signals = BoundarySignals {
            visual_transitions: &[12.0, 333.3],
            ..BoundarySignals::default()
        };
        let prompt =
            render_semantic_prompt(&coarse(300.0, 400.0), &transcript, &signals, 30.0, 90.0)
                .unwrap();
        assert!(prompt.contains("[301.0 - 304.0] speaker_1: 設定を開きます"));
        assert!(prompt.contains("The screen changed to a new view at (s): 333.3\n"));
        assert!(!prompt.contains("Speaker changes"));
    }

    fn client(server: &MockServer) -> LlmClient {
        LlmClient::new(vidx_llm::LlmClientConfig {
            provider: vidx_llm::LlmProvider::OpenAiCompatible,
            base_url: server.base_url.clone(),
            model: "test".to_string(),
            api_key: None,
            timeout: std::time::Duration::from_secs(5),
            retry_max: 0,
            retry_backoff: std::time::Duration::from_millis(1),
            max_concurrency: 1,
            max_tokens: 256,
            reasoning_effort: None,
            codex_binary: "codex".into(),
        })
        .unwrap()
    }

    fn reply(content: &str) -> MockResponse {
        MockResponse::json(
            200,
            serde_json::json!({"choices": [{"message": {"content": content}}]}),
        )
    }

    #[tokio::test]
    async fn test_semantic_chunk_retries_invalid_reply_once() {
        let server = MockServer::start(vec![
            reply(r#"{"chunks": []}"#),
            reply(r#"{"chunks": [{"start_sec": 0, "end_sec": 60, "rationale": "all"}]}"#),
        ])
        .await;
        let chunks = semantic_chunk(
            &client(&server),
            &coarse(0.0, 60.0),
            &talk(0.0, 60.0),
            &no_signals(),
            30.0,
            90.0,
        )
        .await
        .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].rationale, "all");
        assert_eq!(server.requests().len(), 2);
    }

    #[tokio::test]
    async fn test_semantic_chunk_reports_persistent_failure() {
        let server = MockServer::start(vec![reply(r#"{"chunks": []}"#)]).await;
        let result = semantic_chunk(
            &client(&server),
            &coarse(0.0, 60.0),
            &talk(0.0, 60.0),
            &no_signals(),
            30.0,
            90.0,
        )
        .await;
        assert!(result.unwrap_err().to_string().contains("No chunks"));
    }
}
