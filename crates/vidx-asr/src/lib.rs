//! Speech-to-text adapters: in-process Cohere Transcribe, Parakeet TDT and whisper.cpp,
//! OpenAI-compatible APIs, whisper-cli; plus speaker diarization, VAD pre-segmentation,
//! model management, and hallucination filtering.

pub mod adapter;
pub mod cohere;
pub mod diarize;
pub mod hallucination;
pub mod models;
pub mod native;
mod onnx;
pub mod openai;
pub mod parakeet_tdt;
pub mod select;
pub mod subtitle;
pub mod vad;
pub mod wav;
pub mod whisper_cpp;
mod words;

pub use adapter::{AsrAdapter, GPU_FALLBACK_WARNING};
pub use cohere::{CohereOptions, CohereTranscribeAdapter};
pub use diarize::{
    DiarizationOptions, SortformerDiarizer, SpeakerDiarizer, attribute_speakers, select_diarizer,
    speaker_turns,
};
pub use hallucination::filter_hallucinations;
pub use models::{
    MODEL_PRESETS, ModelFamily, ModelFile, ModelPreset, ModelResolver, ONNX_MODEL_PRESETS,
    OnnxModelPreset, default_model_dir, find_onnx_preset, find_preset,
};
pub use native::{NativeWhisperAdapter, NativeWhisperOptions};
pub use openai::{OpenAiAsrOptions, OpenAiCompatibleAsrAdapter};
pub use parakeet_tdt::{ParakeetTdtAdapter, ParakeetTdtOptions};
pub use select::{SelectedAsr, asr_readiness, check_diarization_setting, select_asr_adapter};
pub use subtitle::{SidecarTranscript, load_sidecar_transcript, parse_srt, parse_vtt};
pub use vad::{SpeechIsland, VadConfig, detect_speech_islands};
pub use whisper_cpp::WhisperCppAdapter;
