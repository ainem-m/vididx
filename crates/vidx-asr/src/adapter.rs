use async_trait::async_trait;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use vidx_core::{TranscriptTimeline, VidxError};

/// Trait for speech-to-text adapters.
#[async_trait]
pub trait AsrAdapter: Send + Sync {
    /// Transcribe audio from a WAV file.
    async fn transcribe(&self, wav_path: &Path) -> Result<TranscriptTimeline, VidxError>;

    /// Problems of past `transcribe` calls that did not cost the transcript, such as
    /// [`GPU_FALLBACK_WARNING`]. Returns each of them once.
    fn take_warnings(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Start of the warning left when a GPU failed and inference was repeated on the CPU.
pub const GPU_FALLBACK_WARNING: &str = "GPU inference failed, used the CPU instead";

/// Warnings collected behind a shared reference.
#[derive(Debug, Default)]
pub(crate) struct WarningLog(Mutex<Vec<String>>);

impl WarningLog {
    pub fn extend(&self, warnings: impl IntoIterator<Item = String>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(warnings);
    }

    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyAsrAdapter;

    #[async_trait]
    impl AsrAdapter for DummyAsrAdapter {
        async fn transcribe(&self, _wav_path: &Path) -> Result<TranscriptTimeline, VidxError> {
            Ok(TranscriptTimeline { segments: vec![] })
        }
    }

    #[tokio::test]
    async fn test_dummy_adapter() {
        let adapter = DummyAsrAdapter;
        let result = adapter.transcribe(Path::new("/tmp/audio.wav")).await;
        assert!(result.is_ok());
        assert!(result.unwrap().segments.is_empty());
    }
}
