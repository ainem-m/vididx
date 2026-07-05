//! Speech-to-text adapters: whisper.cpp and other ASR backends.

pub mod adapter;
pub mod subtitle;
pub mod whisper_cpp;

pub use adapter::AsrAdapter;
pub use subtitle::{SidecarTranscript, load_sidecar_transcript, parse_srt, parse_vtt};
pub use whisper_cpp::WhisperCppAdapter;
