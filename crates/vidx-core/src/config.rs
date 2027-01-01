use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::error::VidxError;
use crate::hash;

/// General configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    pub out_dir: String,
    pub log_level: String,
    pub parallelism: usize,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            out_dir: "./out".to_string(),
            log_level: "info".to_string(),
            parallelism: 4,
        }
    }
}

/// Media configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaConfig {
    pub ffmpeg_path: String,
    pub ffprobe_path: String,
    pub audio_sample_rate: u32,
}

impl Default for MediaConfig {
    fn default() -> Self {
        Self {
            ffmpeg_path: "ffmpeg".to_string(),
            ffprobe_path: "ffprobe".to_string(),
            audio_sample_rate: 16000,
        }
    }
}

/// Coarse segmentation config.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CoarseSegmentConfig {
    pub max_duration_sec: f64,
    pub snap_window_sec: f64,
}

impl Default for CoarseSegmentConfig {
    fn default() -> Self {
        Self {
            max_duration_sec: 300.0,
            snap_window_sec: 30.0,
        }
    }
}

/// Semantic segmentation config.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SemanticSegmentConfig {
    pub target_min_sec: f64,
    pub target_max_sec: f64,
    pub hard_min_sec: f64,
    pub hard_max_sec: f64,
}

impl Default for SemanticSegmentConfig {
    fn default() -> Self {
        Self {
            target_min_sec: 30.0,
            target_max_sec: 90.0,
            hard_min_sec: 15.0,
            hard_max_sec: 120.0,
        }
    }
}

/// Segment configuration container.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SegmentConfig {
    pub coarse: CoarseSegmentConfig,
    pub semantic: SemanticSegmentConfig,
}

/// Frame extraction configuration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum FrameDetail {
    Transcript,
    Efficient,
    #[default]
    Balanced,
    Complete,
}

impl fmt::Display for FrameDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self {
            Self::Transcript => "transcript",
            Self::Efficient => "efficient",
            Self::Balanced => "balanced",
            Self::Complete => "complete",
        };
        f.write_str(value)
    }
}

impl FromStr for FrameDetail {
    type Err = VidxError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "transcript" => Ok(Self::Transcript),
            "efficient" => Ok(Self::Efficient),
            "balanced" => Ok(Self::Balanced),
            "complete" => Ok(Self::Complete),
            _ => Err(VidxError::Config(format!(
                "Invalid frame detail: {value}. Expected transcript, efficient, balanced, or complete"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FramesConfig {
    pub detail: FrameDetail,
    pub periodic_interval_sec: f64,
    pub scene_change_threshold: f64,
    pub max_frames: usize,
    pub max_analyzed_per_chunk: usize,
    pub dhash_distance_threshold: usize,
}

impl Default for FramesConfig {
    fn default() -> Self {
        Self {
            detail: FrameDetail::Balanced,
            periodic_interval_sec: 5.0,
            scene_change_threshold: 0.4,
            max_frames: 100,
            max_analyzed_per_chunk: 8,
            dhash_distance_threshold: 10,
        }
    }
}

impl FramesConfig {
    /// Return the frame cap implied by the current detail profile and duration.
    pub fn frame_budget_for_duration(&self, duration_sec: f64) -> Option<usize> {
        match self.detail {
            FrameDetail::Transcript => Some(0),
            FrameDetail::Efficient => Some(self.max_frames.clamp(1, 50)),
            FrameDetail::Balanced => Some(Self::auto_frame_budget(duration_sec, self.max_frames)),
            FrameDetail::Complete => None,
        }
    }

    /// Duration-aware budget for balanced full-video scans.
    pub fn auto_frame_budget(duration_sec: f64, configured_max_frames: usize) -> usize {
        let target = if duration_sec <= 0.0 {
            1
        } else if duration_sec <= 30.0 {
            (duration_sec.round() as usize).max(12)
        } else if duration_sec <= 60.0 {
            40
        } else if duration_sec <= 180.0 {
            60
        } else if duration_sec <= 600.0 {
            80
        } else {
            configured_max_frames
        };

        target.min(configured_max_frames.max(1))
    }
}

/// Whisper.cpp specific config.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhisperCppConfig {
    pub binary_path: String,
    pub model_path: String,
    pub threads: usize,
}

impl Default for WhisperCppConfig {
    fn default() -> Self {
        Self {
            binary_path: "whisper-cli".to_string(),
            model_path: "~/.cache/whisper.cpp/ggml-large-v3.bin".to_string(),
            threads: 8,
        }
    }
}

/// Which speech-to-text backend to use.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum AsrAdapterKind {
    /// Best cached engine (Cohere, Parakeet TDT, native whisper), then whisper-cli, then
    /// download of `asr.model`.
    #[default]
    Auto,
    /// In-process Cohere Transcribe 2.0 (ONNX, 14 languages including Japanese).
    Cohere,
    /// In-process NVIDIA Parakeet TDT (ONNX, 25 European languages, glossary biasing).
    ParakeetTdt,
    /// Parakeet TDT run once per diarized speaker, so overlapping speech is kept apart.
    MultitalkerTdt,
    /// In-process whisper.cpp via `whisper-rs` (Metal / CUDA / Vulkan).
    NativeWhisper,
    /// Remote `/v1/audio/transcriptions` endpoint (OpenAI, Groq, local servers).
    OpenaiCompatible,
    /// External `whisper-cli` binary.
    WhisperCpp,
}

impl AsrAdapterKind {
    /// Stable snake_case name used in artifacts and metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cohere => "cohere",
            Self::ParakeetTdt => "parakeet_tdt",
            Self::MultitalkerTdt => "multitalker_tdt",
            Self::NativeWhisper => "native_whisper",
            Self::OpenaiCompatible => "openai_compatible",
            Self::WhisperCpp => "whisper_cpp",
        }
    }
}

/// ASR configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    pub adapter: AsrAdapterKind,
    /// Model preset name, or a path to a GGML `.bin` file / ONNX model directory.
    ///
    /// The default `cohere-transcribe-2.0-nano` (~732 MB, INT8) runs everywhere. With an
    /// 8 GB GPU prefer `cohere-transcribe-2.0` (~3.2 GB, INT8) for higher accuracy.
    pub model: String,
    /// ISO-639-1 language code, or `auto` for detection.
    pub language: String,
    /// Offload in-process engines to the GPU backend compiled in (Metal/CUDA/Vulkan).
    pub gpu: bool,
    /// Only transcribe VAD speech islands so silence/music cannot trigger hallucinations.
    pub vad_enabled: bool,
    pub word_timestamps: bool,
    /// Domain terms that bias spelling (Whisper initial prompt, Parakeet TDT hotwords).
    /// Cohere Transcribe has no biasing mechanism and ignores them.
    pub glossary: Vec<String>,
    /// Drop repetition loops and stock outro phrases produced by autoregressive decoders.
    pub hallucination_filter: bool,
    /// Base URL for the `openai_compatible` adapter (`.../v1`).
    pub api_base_url: String,
    /// Model name sent to the `openai_compatible` endpoint.
    pub api_model: String,
    /// Optional env var holding the API key for `api_base_url`; empty selects by host.
    pub api_key_env: String,
    /// Allow downloading a missing model preset into `~/.cache/vidx/models/`.
    pub auto_download: bool,
    /// CPU threads for in-process engines; `0` picks a value from available parallelism.
    pub threads: usize,
    /// Label who speaks when with a neural diarization model.
    pub diarize: bool,
    /// Diarization model preset name, or a path to a Sortformer v3 `.onnx` file.
    pub diarize_model: String,
    /// Speaker activity probability that starts a speaker segment.
    pub diarize_onset: f32,
    /// Speaker activity probability below which a speaker segment ends.
    pub diarize_offset: f32,
    /// `clean` drops fillers and repeats, `verbatim` keeps them (Cohere Transcribe only).
    pub transcript_mode: String,
    #[serde(default)]
    pub whisper_cpp: WhisperCppConfig,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            adapter: AsrAdapterKind::Auto,
            model: "cohere-transcribe-2.0-nano".to_string(),
            language: "auto".to_string(),
            gpu: true,
            vad_enabled: true,
            word_timestamps: true,
            glossary: Vec::new(),
            hallucination_filter: true,
            api_base_url: "https://api.openai.com/v1".to_string(),
            api_model: "whisper-1".to_string(),
            api_key_env: String::new(),
            auto_download: true,
            threads: 0,
            diarize: true,
            diarize_model: "nemotron-3-diarization".to_string(),
            diarize_onset: 0.55,
            diarize_offset: 0.45,
            transcript_mode: "clean".to_string(),
            whisper_cpp: WhisperCppConfig::default(),
        }
    }
}

/// OCR backend selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum OcrAdapterKind {
    /// Platform-native OCR first (Apple Vision / Windows.Media.Ocr), then Tesseract.
    #[default]
    Auto,
    AppleVision,
    WindowsOcr,
    Tesseract,
    None,
}

impl OcrAdapterKind {
    /// Stable snake_case name used in artifacts and metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::AppleVision => "apple_vision",
            Self::WindowsOcr => "windows_ocr",
            Self::Tesseract => "tesseract",
            Self::None => "none",
        }
    }
}

/// Vision-language model backend selection for frame captions.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum VlmAdapterKind {
    /// Local OpenAI-compatible server if it serves `vlm_model`, otherwise disabled.
    #[default]
    Auto,
    OpenaiCompatible,
    Ollama,
    Anthropic,
    /// Codex API when a Codex/OpenAI key is set, else the installed `codex` CLI.
    Codex,
    /// OpenAI Responses API (`POST /v1/responses`).
    CodexApi,
    /// Local `codex exec` process, using the CLI's own login.
    CodexCli,
    None,
}

impl VlmAdapterKind {
    /// Stable snake_case name used in artifacts and metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::OpenaiCompatible => "openai_compatible",
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::Codex => "codex",
            Self::CodexApi => "codex_api",
            Self::CodexCli => "codex_cli",
            Self::None => "none",
        }
    }
}

/// Vision configuration: settle-frame scanning, OCR and VLM captions.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionConfig {
    /// Frames per second decoded by the streaming visual scanner.
    pub scan_fps: f64,
    /// How long the screen must stay still after a transition to count as settled.
    pub settle_window_sec: f64,
    /// Extracted JPEGs are Lanczos-downscaled to at most this width.
    pub max_width: u32,
    /// Number of recent candidates a new frame is compared against for dedup.
    pub dedup_window: usize,
    pub ocr_adapter: OcrAdapterKind,
    /// Tesseract-style language codes (`jpn`, `eng`); mapped per backend.
    pub ocr_languages: Vec<String>,
    pub tesseract_path: String,
    pub vlm_adapter: VlmAdapterKind,
    pub vlm_base_url: String,
    pub vlm_model: String,
    /// Optional env var holding the API key for `vlm_base_url`; empty selects by host.
    pub vlm_api_key_env: String,
    pub vlm_max_per_chunk: usize,
    pub vlm_timeout_sec: u64,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            scan_fps: 4.0,
            settle_window_sec: 0.5,
            max_width: 1600,
            dedup_window: 12,
            ocr_adapter: OcrAdapterKind::Auto,
            ocr_languages: vec!["jpn".to_string(), "eng".to_string()],
            tesseract_path: "tesseract".to_string(),
            vlm_adapter: VlmAdapterKind::Auto,
            vlm_base_url: "http://127.0.0.1:11434/v1".to_string(),
            vlm_model: "qwen3-vl:4b".to_string(),
            vlm_api_key_env: String::new(),
            vlm_max_per_chunk: 3,
            vlm_timeout_sec: 120,
        }
    }
}

/// LLM backend selection for semantic segmentation and annotation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LlmAdapterKind {
    /// Anthropic when a key is set, else a reachable local OpenAI-compatible server,
    /// else heuristics.
    #[default]
    Auto,
    OpenaiCompatible,
    Ollama,
    Anthropic,
    /// Codex API when a Codex/OpenAI key is set, else the installed `codex` CLI.
    Codex,
    /// OpenAI Responses API (`POST /v1/responses`).
    CodexApi,
    /// Local `codex exec` process, using the CLI's own login.
    CodexCli,
    /// No LLM; deterministic heuristics only.
    Heuristic,
}

impl LlmAdapterKind {
    /// Stable snake_case name used in artifacts and metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::OpenaiCompatible => "openai_compatible",
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::Codex => "codex",
            Self::CodexApi => "codex_api",
            Self::CodexCli => "codex_cli",
            Self::Heuristic => "heuristic",
        }
    }
}

/// LLM configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    pub adapter: LlmAdapterKind,
    /// Provider base URL; empty selects the provider default
    /// (`https://api.anthropic.com`, `http://127.0.0.1:11434/v1`, ...).
    pub base_url: String,
    /// Model name; empty selects the provider default (Anthropic) or the first model
    /// served by an OpenAI-compatible endpoint.
    pub model: String,
    /// Optional env var holding the API key for `base_url`; empty selects by host.
    pub api_key_env: String,
    pub max_concurrency: usize,
    pub retry_max: usize,
    pub retry_backoff_ms: u64,
    pub timeout_sec: u64,
    pub max_tokens: u32,
    /// Reasoning effort sent to the Responses API; empty omits it.
    pub reasoning_effort: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            adapter: LlmAdapterKind::Auto,
            base_url: String::new(),
            model: String::new(),
            api_key_env: String::new(),
            max_concurrency: 4,
            retry_max: 3,
            retry_backoff_ms: 1000,
            timeout_sec: 120,
            max_tokens: 4096,
            reasoning_effort: "medium".to_string(),
        }
    }
}

/// Output configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    pub generate_markdown: bool,
    pub generate_jsonl: bool,
    pub embedding_text_fields: Vec<String>,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            generate_markdown: true,
            generate_jsonl: true,
            embedding_text_fields: vec![
                "title".to_string(),
                "summary".to_string(),
                "transcript".to_string(),
                "ocr_important".to_string(),
            ],
        }
    }
}

/// Secrets configuration (read from environment variables).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SecretsConfig {
    pub anthropic_api_key_env: String,
    pub openai_api_key_env: String,
    pub groq_api_key_env: String,
    /// Env var for the Codex key; `openai_api_key_env` is used when it is unset.
    pub codex_api_key_env: String,
    #[serde(skip)]
    pub anthropic_api_key: Option<String>,
    #[serde(skip)]
    pub openai_api_key: Option<String>,
    #[serde(skip)]
    pub groq_api_key: Option<String>,
    #[serde(skip)]
    pub codex_api_key: Option<String>,
}

impl Default for SecretsConfig {
    fn default() -> Self {
        Self {
            anthropic_api_key_env: "ANTHROPIC_API_KEY".to_string(),
            openai_api_key_env: "OPENAI_API_KEY".to_string(),
            groq_api_key_env: "GROQ_API_KEY".to_string(),
            codex_api_key_env: "CODEX_API_KEY".to_string(),
            anthropic_api_key: None,
            openai_api_key: None,
            groq_api_key: None,
            codex_api_key: None,
        }
    }
}

/// Main configuration struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub general: GeneralConfig,
    pub media: MediaConfig,
    pub segment: SegmentConfig,
    pub frames: FramesConfig,
    pub asr: AsrConfig,
    pub vision: VisionConfig,
    pub llm: LlmConfig,
    pub output: OutputConfig,
    #[serde(skip)]
    pub secrets: SecretsConfig,
}

impl Default for Config {
    fn default() -> Self {
        let mut secrets = SecretsConfig::default();
        secrets.load_from_env();

        Self {
            general: GeneralConfig::default(),
            media: MediaConfig::default(),
            segment: SegmentConfig::default(),
            frames: FramesConfig::default(),
            asr: AsrConfig::default(),
            vision: VisionConfig::default(),
            llm: LlmConfig::default(),
            output: OutputConfig::default(),
            secrets,
        }
    }
}

impl SecretsConfig {
    /// Load API keys from environment variables.
    fn load_from_env(&mut self) {
        self.anthropic_api_key = read_env_nonempty(&self.anthropic_api_key_env);
        self.openai_api_key = read_env_nonempty(&self.openai_api_key_env);
        self.groq_api_key = read_env_nonempty(&self.groq_api_key_env);
        self.codex_api_key =
            read_env_nonempty(&self.codex_api_key_env).or_else(|| self.openai_api_key.clone());
    }

    /// Pick the API key for an OpenAI-compatible `base_url`.
    ///
    /// An explicit `key_env` always wins. Otherwise a key is only attached for the `https`
    /// origin of the provider it belongs to, so cloud keys are never leaked to local or
    /// third-party servers, nor sent in clear text.
    pub fn api_key_for(&self, base_url: &str, key_env: &str) -> Option<String> {
        if !key_env.trim().is_empty() {
            return read_env_nonempty(key_env.trim());
        }
        match CloudProvider::of_url(base_url)? {
            CloudProvider::OpenAi => self.openai_api_key.clone(),
            CloudProvider::Groq => self.groq_api_key.clone(),
            CloudProvider::Anthropic => self.anthropic_api_key.clone(),
        }
    }

    /// Like [`Self::api_key_for`], for the Codex adapters: the implicit key is the Codex
    /// key (falling back to the OpenAI key), and only for `https://api.openai.com`.
    pub fn codex_api_key_for(&self, base_url: &str, key_env: &str) -> Option<String> {
        if !key_env.trim().is_empty() {
            return read_env_nonempty(key_env.trim());
        }
        (CloudProvider::of_url(base_url) == Some(CloudProvider::OpenAi))
            .then(|| self.codex_api_key.clone())
            .flatten()
    }

    /// Name of the variable [`Self::api_key_for`] would read for a cloud provider's URL.
    pub fn implicit_key_env(&self, base_url: &str) -> Option<&str> {
        Some(match CloudProvider::of_url(base_url)? {
            CloudProvider::OpenAi => self.openai_api_key_env.as_str(),
            CloudProvider::Groq => self.groq_api_key_env.as_str(),
            CloudProvider::Anthropic => self.anthropic_api_key_env.as_str(),
        })
    }
}

/// Cloud provider whose API key may be sent without the user naming it in the config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudProvider {
    Anthropic,
    OpenAi,
    Groq,
}

impl CloudProvider {
    /// The provider `url` belongs to: `https`, the exact API host, and the default port.
    ///
    /// The authority must match literally. Anything unusual (user info, backslashes, other
    /// ports) is foreign, so a difference between this check and the URL parser of the HTTP
    /// client can never send a key elsewhere.
    pub fn of_url(url: &str) -> Option<Self> {
        let (scheme, rest) = url.trim().split_once("://")?;
        if !scheme.eq_ignore_ascii_case("https") {
            return None;
        }
        let authority = rest.split(['/', '?', '#']).next()?.to_ascii_lowercase();
        match authority.strip_suffix(":443").unwrap_or(&authority) {
            "api.anthropic.com" => Some(Self::Anthropic),
            "api.openai.com" => Some(Self::OpenAi),
            "api.groq.com" => Some(Self::Groq),
            _ => None,
        }
    }
}

fn read_env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

impl Config {
    /// Load configuration from TOML file, with fallback to default.
    /// Tries: explicit path → ./vidx.toml → ~/.config/vidx/config.toml → default
    pub fn load(toml_path: Option<&Path>) -> Result<Self, VidxError> {
        let mut config = Self::default();

        let path_to_try = if let Some(p) = toml_path {
            Some(p.to_path_buf())
        } else {
            Self::find_default_config_path()
        };

        if let Some(path) = path_to_try.filter(|p| p.exists()) {
            let contents = std::fs::read_to_string(&path)?;
            let toml_value: toml::Table = toml::from_str(&contents)
                .map_err(|e| VidxError::Config(format!("Invalid TOML: {}", e)))?;

            Self::merge_toml(&mut config, toml_value)?;
        }

        config.secrets.load_from_env();
        Ok(config)
    }

    /// Find default config path: ./vidx.toml → ~/.config/vidx/config.toml
    fn find_default_config_path() -> Option<PathBuf> {
        let local = PathBuf::from("./vidx.toml");
        if local.exists() {
            return Some(local);
        }

        if let Some(home) = dirs::home_dir() {
            let home_config = home.join(".config/vidx/config.toml");
            if home_config.exists() {
                return Some(home_config);
            }
        }

        None
    }

    /// Merge TOML table into config (overwrites matching keys).
    /// Partial configs are allowed - only specified fields are overwritten.
    #[allow(clippy::collapsible_if)]
    fn merge_toml(config: &mut Config, toml: toml::Table) -> Result<(), VidxError> {
        if let Some(val) = toml.get("general") {
            if let Ok(partial) = val.clone().try_into::<GeneralConfig>() {
                config.general = partial;
            }
        }
        if let Some(val) = toml.get("media") {
            if let Ok(partial) = val.clone().try_into::<MediaConfig>() {
                config.media = partial;
            }
        }
        if let Some(val) = toml.get("segment") {
            if let Ok(partial) = val.clone().try_into::<SegmentConfig>() {
                config.segment = partial;
            }
        }
        if let Some(val) = toml.get("frames") {
            if let Ok(partial) = val.clone().try_into::<FramesConfig>() {
                config.frames = partial;
            }
        }
        if let Some(val) = toml.get("asr") {
            if let Ok(partial) = val.clone().try_into::<AsrConfig>() {
                config.asr = partial;
            }
        }
        if let Some(val) = toml.get("vision") {
            if let Ok(partial) = val.clone().try_into::<VisionConfig>() {
                config.vision = partial;
            }
        }
        if let Some(val) = toml.get("llm") {
            if let Ok(partial) = val.clone().try_into::<LlmConfig>() {
                config.llm = partial;
            }
        }
        if let Some(val) = toml.get("output") {
            if let Ok(partial) = val.clone().try_into::<OutputConfig>() {
                config.output = partial;
            }
        }
        Ok(())
    }

    /// Compute config hash for cache key validation as `sha256:<hex>`.
    /// Excludes `secrets` to avoid API key changes invalidating cache.
    pub fn config_hash(&self) -> String {
        hash::sha256_str(&self.canonical_json())
    }

    /// Canonical JSON (sorted keys, secrets excluded) that `config_hash` digests.
    fn canonical_json(&self) -> String {
        let hashable = serde_json::json!({
            "general": self.general,
            "media": self.media,
            "segment": self.segment,
            "frames": self.frames,
            "asr": self.asr,
            "vision": self.vision,
            "llm": self.llm,
            "output": self.output,
        });

        // Serializing plain config structs into a `Value` cannot fail (no non-string
        // map keys, no custom serializers), so an empty fallback is unreachable.
        serde_json::to_string(&hashable).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_default_config_values() {
        let cfg = Config::default();
        assert_eq!(cfg.segment.coarse.max_duration_sec, 300.0);
        assert_eq!(cfg.frames.detail, FrameDetail::Balanced);
        assert_eq!(cfg.frames.periodic_interval_sec, 5.0);
        assert_eq!(cfg.frames.max_frames, 100);
        assert_eq!(cfg.llm.max_concurrency, 4);
    }

    #[test]
    fn test_frame_detail_parse_and_display() {
        assert_eq!(
            "transcript".parse::<FrameDetail>().unwrap(),
            FrameDetail::Transcript
        );
        assert_eq!(
            "efficient".parse::<FrameDetail>().unwrap(),
            FrameDetail::Efficient
        );
        assert_eq!(FrameDetail::Balanced.to_string(), "balanced");
        assert!("heavy".parse::<FrameDetail>().is_err());
    }

    #[test]
    fn test_frame_budget_for_duration_by_detail() {
        let mut frames = FramesConfig {
            detail: FrameDetail::Transcript,
            ..FramesConfig::default()
        };
        assert_eq!(frames.frame_budget_for_duration(120.0), Some(0));

        frames.detail = FrameDetail::Efficient;
        assert_eq!(frames.frame_budget_for_duration(120.0), Some(50));

        frames.detail = FrameDetail::Balanced;
        assert_eq!(frames.frame_budget_for_duration(120.0), Some(60));

        frames.detail = FrameDetail::Complete;
        assert_eq!(frames.frame_budget_for_duration(120.0), None);
    }

    #[test]
    fn test_balanced_budget_is_duration_aware_and_capped() {
        assert_eq!(FramesConfig::auto_frame_budget(10.0, 100), 12);
        assert_eq!(FramesConfig::auto_frame_budget(45.0, 100), 40);
        assert_eq!(FramesConfig::auto_frame_budget(300.0, 70), 70);
        assert_eq!(FramesConfig::auto_frame_budget(900.0, 100), 100);
    }

    #[test]
    fn test_config_load_with_partial_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("vidx.toml");

        let toml_content = r#"
[general]
out_dir = "/custom/out"

[segment.coarse]
max_duration_sec = 600.0
"#;

        fs::write(&config_path, toml_content).unwrap();

        let cfg = Config::load(Some(&config_path)).unwrap();
        assert_eq!(cfg.general.out_dir, "/custom/out");
        assert_eq!(cfg.segment.coarse.max_duration_sec, 600.0);
        // Not overridden, should keep default
        assert_eq!(cfg.frames.periodic_interval_sec, 5.0);
    }

    #[test]
    fn test_config_load_invalid_toml() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("vidx.toml");

        fs::write(&config_path, "invalid [[[").unwrap();

        let result = Config::load(Some(&config_path));
        assert!(result.is_err());
        match result.unwrap_err() {
            VidxError::Config(_) => {}
            _ => panic!("Expected Config error"),
        }
    }

    #[test]
    fn test_config_hash_deterministic() {
        let cfg1 = Config::default();
        let hash1 = cfg1.config_hash();

        let cfg2 = Config::default();
        let hash2 = cfg2.config_hash();

        assert_eq!(hash1, hash2);
    }

    #[test]
    fn test_config_hash_changes_with_field() {
        let mut cfg1 = Config::default();
        let hash1 = cfg1.config_hash();

        cfg1.segment.coarse.max_duration_sec = 600.0;
        let hash2 = cfg1.config_hash();

        assert_ne!(hash1, hash2);
    }

    #[test]
    fn test_config_hash_excludes_secrets() {
        let mut cfg1 = Config::default();
        let hash1 = cfg1.config_hash();

        cfg1.secrets.anthropic_api_key = Some("new-key".to_string());
        let hash2 = cfg1.config_hash();

        assert_eq!(hash1, hash2, "secrets should not affect hash");
    }

    #[test]
    fn test_config_hash_is_sha256_hex_of_canonical_json() {
        let cfg = Config::default();
        let digest = cfg.config_hash();
        let hex = digest.strip_prefix("sha256:").expect("sha256: prefix");
        assert_eq!(hex.len(), 64);
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        use sha2::{Digest, Sha256};
        let expected = hex::encode(Sha256::digest(cfg.canonical_json().as_bytes()));
        assert_eq!(hex, expected);
    }

    #[test]
    fn test_default_v2_adapter_config() {
        let cfg = Config::default();
        assert_eq!(cfg.asr.adapter, AsrAdapterKind::Auto);
        assert_eq!(cfg.asr.model, "cohere-transcribe-2.0-nano");
        assert!(cfg.asr.vad_enabled && cfg.asr.word_timestamps && cfg.asr.hallucination_filter);
        assert_eq!(cfg.vision.scan_fps, 4.0);
        assert_eq!(cfg.vision.settle_window_sec, 0.5);
        assert_eq!(cfg.vision.max_width, 1600);
        assert_eq!(cfg.vision.dedup_window, 12);
        assert_eq!(cfg.vision.ocr_adapter, OcrAdapterKind::Auto);
        assert_eq!(cfg.vision.vlm_adapter, VlmAdapterKind::Auto);
        assert_eq!(cfg.vision.vlm_base_url, "http://127.0.0.1:11434/v1");
        assert_eq!(cfg.vision.vlm_model, "qwen3-vl:4b");
        assert_eq!(cfg.llm.adapter, LlmAdapterKind::Auto);
    }

    #[test]
    fn test_config_load_v2_adapter_tables() {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("vidx.toml");
        fs::write(
            &config_path,
            r#"
[asr]
adapter = "openai_compatible"
glossary = ["Kubernetes", "導入"]
api_base_url = "http://127.0.0.1:8080/v1"

[vision]
ocr_adapter = "tesseract"
vlm_adapter = "ollama"
scan_fps = 2.0

[llm]
adapter = "anthropic"
model = "claude-sonnet-4-6"
timeout_sec = 30
"#,
        )
        .unwrap();

        let cfg = Config::load(Some(&config_path)).unwrap();
        assert_eq!(cfg.asr.adapter, AsrAdapterKind::OpenaiCompatible);
        assert_eq!(cfg.asr.glossary, vec!["Kubernetes", "導入"]);
        assert_eq!(cfg.asr.model, "cohere-transcribe-2.0-nano");
        assert_eq!(cfg.vision.ocr_adapter, OcrAdapterKind::Tesseract);
        assert_eq!(cfg.vision.vlm_adapter, VlmAdapterKind::Ollama);
        assert_eq!(cfg.vision.scan_fps, 2.0);
        assert_eq!(cfg.vision.max_width, 1600);
        assert_eq!(cfg.llm.adapter, LlmAdapterKind::Anthropic);
        assert_eq!(cfg.llm.timeout_sec, 30);
    }

    #[test]
    fn test_default_diarization_transcript_mode_and_reasoning() {
        let cfg = Config::default();
        assert!(cfg.asr.diarize);
        assert_eq!(cfg.asr.diarize_model, "nemotron-3-diarization");
        assert_eq!(cfg.asr.diarize_onset, 0.55);
        assert_eq!(cfg.asr.diarize_offset, 0.45);
        assert_eq!(cfg.asr.transcript_mode, "clean");
        assert_eq!(cfg.llm.reasoning_effort, "medium");
    }

    #[test]
    fn test_new_adapter_kinds_roundtrip_as_snake_case() {
        for kind in [
            AsrAdapterKind::Cohere,
            AsrAdapterKind::ParakeetTdt,
            AsrAdapterKind::MultitalkerTdt,
        ] {
            let json = serde_json::to_value(kind).unwrap();
            assert_eq!(json, kind.as_str());
            assert_eq!(
                serde_json::from_value::<AsrAdapterKind>(json).unwrap(),
                kind
            );
        }
        for kind in [
            LlmAdapterKind::Codex,
            LlmAdapterKind::CodexApi,
            LlmAdapterKind::CodexCli,
        ] {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.as_str());
        }
        for kind in [
            VlmAdapterKind::Codex,
            VlmAdapterKind::CodexApi,
            VlmAdapterKind::CodexCli,
        ] {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.as_str());
        }
    }

    #[test]
    fn test_codex_api_key_prefers_codex_env_then_openai_env() {
        // Unique variable names keep this independent of the real environment and of
        // other tests running in parallel.
        let mut secrets = SecretsConfig {
            openai_api_key_env: "VIDX_TEST_CODEX_FALLBACK_OPENAI".to_string(),
            codex_api_key_env: "VIDX_TEST_CODEX_PRIMARY".to_string(),
            ..SecretsConfig::default()
        };
        secrets.load_from_env();
        assert_eq!(secrets.codex_api_key, None);

        unsafe { std::env::set_var("VIDX_TEST_CODEX_FALLBACK_OPENAI", "sk-openai") };
        secrets.load_from_env();
        assert_eq!(secrets.codex_api_key.as_deref(), Some("sk-openai"));

        unsafe { std::env::set_var("VIDX_TEST_CODEX_PRIMARY", "sk-codex") };
        secrets.load_from_env();
        assert_eq!(secrets.codex_api_key.as_deref(), Some("sk-codex"));
        assert_eq!(secrets.openai_api_key.as_deref(), Some("sk-openai"));

        unsafe {
            std::env::remove_var("VIDX_TEST_CODEX_FALLBACK_OPENAI");
            std::env::remove_var("VIDX_TEST_CODEX_PRIMARY");
        }
    }

    #[test]
    fn test_api_key_for_only_sends_cloud_keys_to_their_hosts() {
        let secrets = SecretsConfig {
            openai_api_key: Some("sk-openai".to_string()),
            groq_api_key: Some("gsk-groq".to_string()),
            ..SecretsConfig::default()
        };
        assert_eq!(
            secrets
                .api_key_for("https://api.openai.com/v1", "")
                .as_deref(),
            Some("sk-openai")
        );
        assert_eq!(
            secrets
                .api_key_for("https://api.groq.com/openai/v1", "")
                .as_deref(),
            Some("gsk-groq")
        );
        assert_eq!(secrets.api_key_for("http://127.0.0.1:11434/v1", ""), None);
    }

    #[test]
    fn test_implicit_keys_require_the_exact_https_origin() {
        let secrets = SecretsConfig {
            anthropic_api_key: Some("sk-ant".to_string()),
            openai_api_key: Some("sk-openai".to_string()),
            groq_api_key: Some("gsk".to_string()),
            codex_api_key: Some("sk-codex".to_string()),
            ..SecretsConfig::default()
        };
        for host in ["api.anthropic.com", "api.openai.com", "api.groq.com"] {
            assert!(
                secrets
                    .api_key_for(&format!("https://{host}"), "")
                    .is_some()
            );
            assert!(
                secrets
                    .api_key_for(&format!("HTTPS://{host}:443/v1"), "")
                    .is_some()
            );
            for foreign in [
                format!("http://{host}/v1"),
                format!("{host}/v1"),
                format!("https://{host}:8443/v1"),
                format!("https://{host}.evil.example/v1"),
                format!("https://evil.example/{host}"),
                format!("https://user@{host}/v1"),
                // URL parsers treat the backslash as a slash, so this goes to evil.example.
                format!("https://evil.example\\@{host}/v1"),
            ] {
                assert_eq!(secrets.api_key_for(&foreign, ""), None, "{foreign}");
                assert_eq!(secrets.codex_api_key_for(&foreign, ""), None, "{foreign}");
            }
        }
        assert_eq!(
            secrets
                .codex_api_key_for("https://api.openai.com/v1", "")
                .as_deref(),
            Some("sk-codex")
        );
        assert_eq!(
            secrets.codex_api_key_for("https://api.groq.com/openai/v1", ""),
            None
        );
    }

    #[test]
    fn test_explicit_key_env_is_used_for_any_url() {
        unsafe { std::env::set_var("VIDX_TEST_EXPLICIT_KEY", "sk-explicit") };
        let secrets = SecretsConfig::default();
        for url in ["https://proxy.example/v1", "http://127.0.0.1:1/v1"] {
            for key in [
                secrets.api_key_for(url, "VIDX_TEST_EXPLICIT_KEY"),
                secrets.codex_api_key_for(url, "VIDX_TEST_EXPLICIT_KEY"),
            ] {
                assert_eq!(key.as_deref(), Some("sk-explicit"));
            }
        }
        unsafe { std::env::remove_var("VIDX_TEST_EXPLICIT_KEY") };
    }

    #[test]
    fn test_config_load_env_var() {
        unsafe {
            std::env::set_var("ANTHROPIC_API_KEY", "test-api-key");
        }
        let cfg = Config::default();
        assert_eq!(
            cfg.secrets.anthropic_api_key,
            Some("test-api-key".to_string())
        );
        unsafe {
            std::env::remove_var("ANTHROPIC_API_KEY");
        }
    }
}
