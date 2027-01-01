//! Core types, errors, and utilities for vidx.

pub mod config;
pub mod error;
pub mod hash;
pub mod model;
#[cfg(feature = "test-util")]
pub mod testutil;
pub mod transcript;

pub use config::{
    AsrAdapterKind, Config, FrameDetail, LlmAdapterKind, OcrAdapterKind, VlmAdapterKind,
};
pub use error::VidxError;
pub use model::*;
pub use transcript::{is_cjk, join_transcript_pieces};

/// Per-user cache root (`~/.cache/vidx`) for downloaded models and compiled helpers.
pub fn cache_dir() -> Result<std::path::PathBuf, VidxError> {
    dirs::home_dir()
        .map(|home| home.join(".cache").join("vidx"))
        .ok_or_else(|| VidxError::Config("cannot determine home directory for cache".to_string()))
}
