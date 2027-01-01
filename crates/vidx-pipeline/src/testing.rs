//! Shared test helpers.

use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;
use vidx_core::{Config, LlmAdapterKind, OcrAdapterKind, VlmAdapterKind};

use crate::{JobContext, Manifest};

/// Context for a job that needs no model, server or download.
pub(crate) fn job_context(source_path: PathBuf, out_dir: PathBuf, config: Config) -> JobContext {
    let manifest = Manifest::new(
        "test_video",
        &source_path.to_string_lossy(),
        "sha256:src",
        "sha256:cfg",
    );
    JobContext {
        video_id: "test_video".to_string(),
        source_path,
        out_dir,
        config,
        time_range: None,
        cue_timestamps: Vec::new(),
        viewing_intent: None,
        manifest: Arc::new(Mutex::new(manifest)),
        force: false,
        from_stage: None,
        to_stage: None,
    }
}

/// Configuration that never touches the network, a model cache, or an API key.
pub(crate) fn offline_config() -> Config {
    let mut config = Config::default();
    config.asr.auto_download = false;
    config.asr.diarize = false;
    config.vision.ocr_adapter = OcrAdapterKind::None;
    config.vision.vlm_adapter = VlmAdapterKind::None;
    config.llm.adapter = LlmAdapterKind::Heuristic;
    config
}
