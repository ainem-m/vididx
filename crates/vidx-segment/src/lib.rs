//! Coarse, semantic and utterance-level segmentation, chunk annotation, and grounding of
//! speech to the screenshots that show it.

mod annotate;
mod coarse;
mod grounding;
mod normalize;
mod semantic;
mod signals;
mod text;

pub use annotate::{AnnotationContext, annotate_chunk, fallback_annotation};
pub use coarse::coarse_segment;
pub use grounding::{
    CandidateFrame, GroundingResult, SpokenCue, UtteranceSpan, find_cues, ground_utterances,
    split_utterances, split_wordless_segments,
};
pub use normalize::normalize;
pub use semantic::{heuristic_chunks, semantic_chunk};
pub use signals::BoundarySignals;
pub use text::{content_tokens, keyphrases, truncate_chars};
