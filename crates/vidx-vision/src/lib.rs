//! Computer vision: OCR, VLM, perceptual hashing.

pub mod caption;
pub mod dhash;
pub mod enrich;
pub mod frame_analysis;
pub mod frame_delta;
pub mod ocr;

pub use caption::{
    AnthropicVlmAdapter, CodexVlmAdapter, OpenAiCompatibleVlmAdapter, VlmCaptionAdapter,
    resolve_vlm_adapter,
};
pub use dhash::{dhash_from_image, dhash_from_path, hamming_distance};
pub use enrich::{EnrichedFrame, enrich_frames, enrich_with_vlm};
pub use frame_analysis::{ExtractedFrame, analyze_frames};
pub use frame_delta::{luma_thumb_from_image, luma_thumb_from_path, mean_abs_delta};
pub use ocr::{
    AppleVisionOcrAdapter, AutoOcrAdapter, OcrAdapter, OcrBatch, OcrOutcome, TesseractAdapter,
    WindowsOcrAdapter, build_ocr_adapter,
};
