//! ASR / diarization model presets: resolution, local cache lookup, and atomic download.
//!
//! Whisper presets are single GGML files. ONNX presets are directories
//! (`~/.cache/vidx/models/<preset>/`) that count as cached only once every file is there;
//! each file is renamed into place after a complete download, so an interrupted run
//! resumes with the files it is still missing.

use reqwest::Client;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

use vidx_core::VidxError;

/// Default Hugging Face endpoint; `HF_ENDPOINT` overrides it (mirrors, proxies).
pub const HF_DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// A downloadable GGML whisper model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPreset {
    pub name: &'static str,
    /// Hugging Face repository (`owner/name`).
    pub repo: &'static str,
    pub file_name: &'static str,
    pub approx_size_mb: u32,
}

impl ModelPreset {
    /// Download URL of this preset under `endpoint`.
    pub fn url(&self, endpoint: &str) -> String {
        format!(
            "{}/{}/resolve/main/{}",
            endpoint.trim_end_matches('/'),
            self.repo,
            self.file_name
        )
    }
}

/// Supported presets. `large-v3-turbo-q5_0` is the default: near large-v3 accuracy at
/// ~550 MB, small enough to sit next to a VLM on an 8 GB GPU.
pub const MODEL_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        name: "large-v3-turbo-q5_0",
        repo: "ggerganov/whisper.cpp",
        file_name: "ggml-large-v3-turbo-q5_0.bin",
        approx_size_mb: 547,
    },
    ModelPreset {
        name: "large-v3-turbo",
        repo: "ggerganov/whisper.cpp",
        file_name: "ggml-large-v3-turbo.bin",
        approx_size_mb: 1620,
    },
    ModelPreset {
        name: "kotoba-v2.0-q5_0",
        repo: "kotoba-tech/kotoba-whisper-v2.0-ggml",
        file_name: "ggml-kotoba-whisper-v2.0-q5_0.bin",
        approx_size_mb: 513,
    },
    ModelPreset {
        name: "small",
        repo: "ggerganov/whisper.cpp",
        file_name: "ggml-small.bin",
        approx_size_mb: 488,
    },
    ModelPreset {
        name: "base.en",
        repo: "ggerganov/whisper.cpp",
        file_name: "ggml-base.en.bin",
        approx_size_mb: 148,
    },
];

/// Inference engine a model belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    Whisper,
    Cohere,
    ParakeetTdt,
    MultitalkerTdt,
    Diarization,
}

impl ModelFamily {
    /// Preset used when the configured model belongs to another family.
    pub fn default_preset(self) -> &'static str {
        match self {
            Self::Whisper => "large-v3-turbo-q5_0",
            Self::Cohere => "cohere-transcribe-2.0-nano",
            Self::ParakeetTdt => "parakeet-tdt-0.6b-v3",
            Self::MultitalkerTdt => "multitalker-tdt-0.6b-v3",
            Self::Diarization => "nemotron-3-diarization",
        }
    }
}

/// A downloadable ONNX model made of several files in one directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnnxModelPreset {
    /// Preset name; also the directory name in the repository and in the local cache.
    pub name: &'static str,
    pub family: ModelFamily,
    /// Hugging Face repository (`owner/name`).
    pub repo: &'static str,
    pub files: &'static [&'static str],
    pub approx_size_mb: u32,
}

impl OnnxModelPreset {
    /// Download URL of `file` under `endpoint`.
    pub fn url(&self, endpoint: &str, file: &str) -> String {
        format!(
            "{}/{}/resolve/main/{}/{file}",
            endpoint.trim_end_matches('/'),
            self.repo,
            self.name,
        )
    }
}

const PARAKEET_RS_REPO: &str = "altunenes/parakeet-rs";

/// File name of the Sortformer v3 graph inside the diarization preset.
pub const DIARIZATION_MODEL_FILE: &str = "nemotron3_diar_v3.onnx";

/// INT8 graphs plus the alignment head. The repository also holds fp32 graphs (7.9 GB for
/// the 2B encoder); they are left out because the INT8 ones are what fits an 8 GB GPU.
const COHERE_FILES: &[&str] = &[
    "encoder_model_quantized.onnx",
    "encoder_model_quantized.onnx.data",
    "decoder_model_merged_quantized.onnx",
    "decoder_model_merged_quantized.onnx.data",
    "alignment_head.onnx",
    "alignment_head.onnx_data",
    "tokenizer.json",
    "alignment_tokenizer.json",
];

const TDT_FILES: &[&str] = &[
    "encoder-model.onnx",
    "encoder-model.onnx.data",
    "decoder_joint-model.onnx",
    "vocab.txt",
];

/// Supported ONNX presets, in order of preference within a family.
pub const ONNX_MODEL_PRESETS: &[OnnxModelPreset] = &[
    OnnxModelPreset {
        name: "cohere-transcribe-2.0",
        family: ModelFamily::Cohere,
        repo: PARAKEET_RS_REPO,
        files: COHERE_FILES,
        approx_size_mb: 3222,
    },
    OnnxModelPreset {
        name: "cohere-transcribe-2.0-nano",
        family: ModelFamily::Cohere,
        repo: PARAKEET_RS_REPO,
        files: COHERE_FILES,
        approx_size_mb: 732,
    },
    OnnxModelPreset {
        name: "parakeet-tdt-0.6b-v3",
        family: ModelFamily::ParakeetTdt,
        repo: PARAKEET_RS_REPO,
        files: TDT_FILES,
        approx_size_mb: 2552,
    },
    OnnxModelPreset {
        name: "multitalker-tdt-0.6b-v3",
        family: ModelFamily::MultitalkerTdt,
        repo: PARAKEET_RS_REPO,
        files: TDT_FILES,
        approx_size_mb: 2583,
    },
    OnnxModelPreset {
        name: "nemotron-3-diarization",
        family: ModelFamily::Diarization,
        repo: PARAKEET_RS_REPO,
        files: &[DIARIZATION_MODEL_FILE],
        approx_size_mb: 402,
    },
];

/// Look up an ONNX preset by name.
pub fn find_onnx_preset(name: &str) -> Option<&'static OnnxModelPreset> {
    ONNX_MODEL_PRESETS.iter().find(|preset| preset.name == name)
}

/// Look up a whisper preset by name.
pub fn find_preset(name: &str) -> Option<&'static ModelPreset> {
    MODEL_PRESETS.iter().find(|preset| preset.name == name)
}

/// Default model cache directory: `~/.cache/vidx/models`.
pub fn default_model_dir() -> Result<PathBuf, VidxError> {
    Ok(vidx_core::cache_dir()?.join("models"))
}

/// How a configured `asr.model` string should be interpreted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    Preset(&'static ModelPreset),
    Onnx(&'static OnnxModelPreset),
    Path(PathBuf),
}

/// Classify a model string as a preset name or a filesystem path.
pub fn classify_model(spec: &str) -> Result<ModelSpec, VidxError> {
    let spec = spec.trim();
    if let Some(preset) = find_preset(spec) {
        return Ok(ModelSpec::Preset(preset));
    }
    if let Some(preset) = find_onnx_preset(spec) {
        return Ok(ModelSpec::Onnx(preset));
    }
    let looks_like_path = spec.contains('/')
        || spec.contains('\\')
        || spec.starts_with('~')
        || spec.ends_with(".bin")
        || spec.ends_with(".onnx");
    if looks_like_path {
        return Ok(ModelSpec::Path(PathBuf::from(expand_tilde(spec))));
    }
    let known = MODEL_PRESETS
        .iter()
        .map(|preset| preset.name)
        .chain(ONNX_MODEL_PRESETS.iter().map(|preset| preset.name))
        .collect::<Vec<_>>()
        .join(", ");
    Err(VidxError::Config(format!(
        "unknown model preset '{spec}' (known: {known}; or give a path to a .bin file or an \
         ONNX model directory)"
    )))
}

/// Resolves model strings to local files, downloading presets when allowed.
pub struct ModelResolver {
    cache_dir: PathBuf,
    endpoint: String,
    allow_download: bool,
}

impl ModelResolver {
    /// Resolver over `cache_dir` using `HF_ENDPOINT` or the default Hugging Face host.
    pub fn new(cache_dir: PathBuf, allow_download: bool) -> Self {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| HF_DEFAULT_ENDPOINT.to_string());
        Self {
            cache_dir,
            endpoint,
            allow_download,
        }
    }

    /// Override the download endpoint.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Cached path a preset would occupy.
    pub fn preset_path(&self, preset: &ModelPreset) -> PathBuf {
        self.cache_dir.join(preset.file_name)
    }

    /// Cache directory an ONNX preset would occupy.
    pub fn onnx_preset_dir(&self, preset: &OnnxModelPreset) -> PathBuf {
        self.cache_dir.join(preset.name)
    }

    /// Resolve without touching the network; `None` when the model is not (fully) on disk.
    pub fn locate(&self, spec: &str) -> Result<Option<PathBuf>, VidxError> {
        Ok(match classify_model(spec)? {
            ModelSpec::Preset(preset) => {
                Some(self.preset_path(preset)).filter(|path| path.is_file())
            }
            ModelSpec::Onnx(preset) => {
                let dir = self.onnx_preset_dir(preset);
                missing_files(preset, &dir).is_empty().then_some(dir)
            }
            ModelSpec::Path(path) => path.exists().then_some(path),
        })
    }

    /// Locate the Sortformer graph for `spec`: a diarization preset, an `.onnx` file, or a
    /// directory containing [`DIARIZATION_MODEL_FILE`].
    pub fn locate_diarization_model(&self, spec: &str) -> Result<Option<PathBuf>, VidxError> {
        ensure_diarization_spec(spec)?;
        Ok(self
            .locate(spec)?
            .map(diarization_graph)
            .filter(|path| path.is_file()))
    }

    /// Like [`Self::locate_diarization_model`], downloading a missing preset when allowed.
    pub async fn resolve_diarization_model(&self, spec: &str) -> Result<PathBuf, VidxError> {
        ensure_diarization_spec(spec)?;
        let path = diarization_graph(self.resolve(spec).await?);
        if !path.is_file() {
            return Err(VidxError::ToolNotFound(format!(
                "diarization model not found: {}",
                path.display()
            )));
        }
        Ok(path)
    }

    async fn resolve_onnx(&self, preset: &OnnxModelPreset) -> Result<PathBuf, VidxError> {
        let dir = self.onnx_preset_dir(preset);
        let missing = missing_files(preset, &dir);
        if missing.is_empty() {
            return Ok(dir);
        }
        if !self.allow_download {
            return Err(VidxError::ToolNotFound(format!(
                "model '{}' is not fully cached at {} (missing: {}) and asr.auto_download is \
                 disabled",
                preset.name,
                dir.display(),
                missing.join(", ")
            )));
        }
        eprintln!(
            "downloading model '{}' (~{} MB, {} of {} files missing) to {}",
            preset.name,
            preset.approx_size_mb,
            missing.len(),
            preset.files.len(),
            dir.display()
        );
        for file in missing {
            download_file(&preset.url(&self.endpoint, file), &dir.join(file)).await?;
        }
        Ok(dir)
    }

    /// Resolve to a local model file (or ONNX model directory), downloading a missing
    /// preset when allowed.
    pub async fn resolve(&self, spec: &str) -> Result<PathBuf, VidxError> {
        match classify_model(spec)? {
            ModelSpec::Path(path) if path.exists() => Ok(path),
            ModelSpec::Path(path) => Err(VidxError::ToolNotFound(format!(
                "model not found: {}",
                path.display()
            ))),
            ModelSpec::Onnx(preset) => self.resolve_onnx(preset).await,
            ModelSpec::Preset(preset) => {
                let path = self.preset_path(preset);
                if path.is_file() {
                    return Ok(path);
                }
                if !self.allow_download {
                    return Err(VidxError::ToolNotFound(format!(
                        "whisper model '{}' not cached at {} and asr.auto_download is disabled",
                        preset.name,
                        path.display()
                    )));
                }
                eprintln!(
                    "downloading whisper model '{}' (~{} MB) to {}",
                    preset.name,
                    preset.approx_size_mb,
                    path.display()
                );
                download_file(&preset.url(&self.endpoint), &path).await?;
                Ok(path)
            }
        }
    }
}

fn missing_files(preset: &OnnxModelPreset, dir: &Path) -> Vec<&'static str> {
    preset
        .files
        .iter()
        .copied()
        .filter(|file| !dir.join(file).is_file())
        .collect()
}

fn ensure_diarization_spec(spec: &str) -> Result<(), VidxError> {
    match classify_model(spec)? {
        ModelSpec::Path(_) => Ok(()),
        ModelSpec::Onnx(preset) if preset.family == ModelFamily::Diarization => Ok(()),
        _ => Err(VidxError::Config(format!(
            "asr.diarize_model '{spec}' is a speech-to-text model, not a diarization model"
        ))),
    }
}

fn diarization_graph(path: PathBuf) -> PathBuf {
    if path.is_dir() {
        path.join(DIARIZATION_MODEL_FILE)
    } else {
        path
    }
}

/// Download `url` to `dest` atomically via a sibling `.part` file.
///
/// A crash or network error never leaves a truncated file at `dest`, so a later run
/// cannot mistake a partial download for a valid model.
pub async fn download_file(url: &str, dest: &Path) -> Result<(), VidxError> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let part = part_path(dest);
    let result = stream_to(url, &part).await;
    match result {
        Ok(()) => {
            tokio::fs::rename(&part, dest).await?;
            Ok(())
        }
        Err(err) => {
            let _ = tokio::fs::remove_file(&part).await;
            Err(err)
        }
    }
}

async fn stream_to(url: &str, part: &Path) -> Result<(), VidxError> {
    let client = Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| VidxError::Asr(format!("failed to build HTTP client: {e}")))?;
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|e| VidxError::Asr(format!("model download failed: {e}")))?;
    if !response.status().is_success() {
        return Err(VidxError::Asr(format!(
            "model download failed ({}): {url}",
            response.status()
        )));
    }

    let expected = response.content_length();
    let mut file = tokio::fs::File::create(part).await?;
    let mut written: u64 = 0;
    let mut next_report: u64 = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| VidxError::Asr(format!("model download interrupted: {e}")))?
    {
        file.write_all(&chunk).await?;
        written += chunk.len() as u64;
        if let Some(total) = expected.filter(|total| *total > 0)
            && written >= next_report
        {
            eprintln!(
                "  {:>3}% ({} / {} MB)",
                written * 100 / total,
                written >> 20,
                total >> 20
            );
            next_report = written + total / 10;
        }
    }
    file.flush().await?;
    file.sync_all().await?;

    if let Some(total) = expected
        && total != written
    {
        return Err(VidxError::Asr(format!(
            "model download truncated: got {written} of {total} bytes"
        )));
    }
    Ok(())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".part");
    dest.with_file_name(name)
}

/// Expand a leading `~` to the home directory.
pub fn expand_tilde(path: &str) -> String {
    if path == "~" {
        return dirs::home_dir()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| path.to_string());
    }
    if let Some(stripped) = path.strip_prefix("~/") {
        return dirs::home_dir()
            .map(|p| p.join(stripped).to_string_lossy().to_string())
            .unwrap_or_else(|| path.to_string());
    }
    path.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::testutil::{MockResponse, MockServer};

    #[test]
    fn test_all_required_presets_resolve_to_hf_urls() {
        for name in [
            "large-v3-turbo-q5_0",
            "large-v3-turbo",
            "kotoba-v2.0-q5_0",
            "small",
            "base.en",
        ] {
            let preset = find_preset(name).expect(name);
            let url = preset.url(HF_DEFAULT_ENDPOINT);
            assert!(url.starts_with("https://huggingface.co/"), "{url}");
            assert!(url.ends_with(preset.file_name), "{url}");
        }
        assert_eq!(
            find_preset("kotoba-v2.0-q5_0")
                .unwrap()
                .url("https://hf.example/"),
            "https://hf.example/kotoba-tech/kotoba-whisper-v2.0-ggml/resolve/main/ggml-kotoba-whisper-v2.0-q5_0.bin"
        );
    }

    #[test]
    fn test_classify_model_preset_path_and_unknown() {
        assert!(matches!(
            classify_model("small").unwrap(),
            ModelSpec::Preset(p) if p.name == "small"
        ));
        assert_eq!(
            classify_model("/models/custom.bin").unwrap(),
            ModelSpec::Path(PathBuf::from("/models/custom.bin"))
        );
        assert!(matches!(
            classify_model("not-a-model"),
            Err(VidxError::Config(_))
        ));
    }

    #[tokio::test]
    async fn test_resolve_prefers_cached_preset_without_network() {
        let dir = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(dir.path().to_path_buf(), false).with_endpoint("http://127.0.0.1:9");
        let cached = dir.path().join("ggml-base.en.bin");
        std::fs::write(&cached, b"ggml").unwrap();

        assert_eq!(resolver.resolve("base.en").await.unwrap(), cached);
        assert_eq!(resolver.locate("base.en").unwrap(), Some(cached));
        assert_eq!(resolver.locate("small").unwrap(), None);
    }

    #[tokio::test]
    async fn test_resolve_missing_without_download_is_tool_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        assert!(matches!(
            resolver.resolve("small").await,
            Err(VidxError::ToolNotFound(_))
        ));
        assert!(matches!(
            resolver.resolve("/nonexistent/model.bin").await,
            Err(VidxError::ToolNotFound(_))
        ));
    }

    #[tokio::test]
    async fn test_resolve_downloads_preset_atomically() {
        let payload = b"GGML-model-bytes".repeat(1000);
        let server = MockServer::start(vec![MockResponse::bytes(200, payload.clone())]).await;
        let dir = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(dir.path().to_path_buf(), true).with_endpoint(&server.base_url);

        let path = resolver.resolve("base.en").await.unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), payload);
        assert!(!part_path(&path).exists());
        assert_eq!(
            server.requests()[0].path,
            "/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
        );
    }

    #[test]
    fn test_cohere_presets_list_int8_files_only() {
        for name in ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"] {
            let preset = find_onnx_preset(name).unwrap();
            assert_eq!(preset.family, ModelFamily::Cohere);
            assert_eq!(preset.files.len(), 8);
            assert!(
                preset
                    .files
                    .iter()
                    .filter(|f| f.starts_with("encoder") || f.starts_with("decoder"))
                    .all(|f| f.contains("_quantized")),
                "fp32 graph listed in {name}"
            );
        }
        assert_eq!(
            find_onnx_preset("cohere-transcribe-2.0")
                .unwrap()
                .url("https://hf.example/", "encoder_model_quantized.onnx.data"),
            "https://hf.example/altunenes/parakeet-rs/resolve/main/cohere-transcribe-2.0/encoder_model_quantized.onnx.data"
        );
    }

    #[test]
    fn test_every_family_default_is_a_preset_of_that_family() {
        for family in [
            ModelFamily::Cohere,
            ModelFamily::ParakeetTdt,
            ModelFamily::MultitalkerTdt,
            ModelFamily::Diarization,
        ] {
            assert_eq!(
                find_onnx_preset(family.default_preset()).unwrap().family,
                family
            );
        }
        assert!(find_preset(ModelFamily::Whisper.default_preset()).is_some());
    }

    #[tokio::test]
    async fn test_resolve_downloads_every_onnx_file_into_preset_dir() {
        let server = MockServer::start(vec![MockResponse::bytes(200, b"onnx".to_vec())]).await;
        let cache = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(cache.path().to_path_buf(), true).with_endpoint(&server.base_url);

        let dir = resolver
            .resolve("cohere-transcribe-2.0-nano")
            .await
            .unwrap();

        assert_eq!(dir, cache.path().join("cohere-transcribe-2.0-nano"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), COHERE_FILES.len());
        let requested = server
            .requests()
            .into_iter()
            .map(|request| request.path)
            .collect::<Vec<_>>();
        let expected = COHERE_FILES
            .iter()
            .map(|file| {
                format!("/altunenes/parakeet-rs/resolve/main/cohere-transcribe-2.0-nano/{file}")
            })
            .collect::<Vec<_>>();
        assert_eq!(requested, expected);

        // Fully cached: no further requests.
        resolver
            .resolve("cohere-transcribe-2.0-nano")
            .await
            .unwrap();
        assert_eq!(server.requests().len(), COHERE_FILES.len());
    }

    #[tokio::test]
    async fn test_interrupted_onnx_download_is_not_cached_and_resumes_missing_files() {
        let server = MockServer::start(vec![
            MockResponse::bytes(200, b"first".to_vec()),
            MockResponse::bytes(503, b"busy".to_vec()),
            MockResponse::bytes(200, b"rest".to_vec()),
        ])
        .await;
        let cache = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(cache.path().to_path_buf(), true).with_endpoint(&server.base_url);
        let spec = "parakeet-tdt-0.6b-v3";

        assert!(resolver.resolve(spec).await.is_err());
        assert_eq!(resolver.locate(spec).unwrap(), None);
        let dir = cache.path().join(spec);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

        assert_eq!(resolver.resolve(spec).await.unwrap(), dir);
        assert_eq!(std::fs::read(dir.join(TDT_FILES[0])).unwrap(), b"first");
        assert_eq!(std::fs::read(dir.join(TDT_FILES[1])).unwrap(), b"rest");
        assert_eq!(server.requests().len(), 2 + TDT_FILES.len() - 1);
        assert_eq!(resolver.locate(spec).unwrap(), Some(dir));
    }

    #[tokio::test]
    async fn test_incomplete_onnx_dir_without_download_names_missing_files() {
        let cache = tempfile::tempdir().unwrap();
        let dir = cache.path().join("parakeet-tdt-0.6b-v3");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vocab.txt"), b"x").unwrap();
        let resolver = ModelResolver::new(cache.path().to_path_buf(), false);

        let err = resolver.resolve("parakeet-tdt-0.6b-v3").await.unwrap_err();

        assert!(matches!(err, VidxError::ToolNotFound(_)));
        let message = err.to_string();
        assert!(message.contains("encoder-model.onnx.data"), "{message}");
        assert!(!message.contains("vocab.txt"), "{message}");
    }

    #[tokio::test]
    async fn test_resolve_diarization_model_from_preset_file_and_wrong_family() {
        let server = MockServer::start(vec![MockResponse::bytes(200, b"onnx".to_vec())]).await;
        let cache = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(cache.path().to_path_buf(), true).with_endpoint(&server.base_url);
        let preset = "nemotron-3-diarization";
        assert_eq!(resolver.locate_diarization_model(preset).unwrap(), None);

        let graph = resolver.resolve_diarization_model(preset).await.unwrap();

        assert_eq!(
            graph,
            cache.path().join(preset).join(DIARIZATION_MODEL_FILE)
        );
        let as_path = graph.to_string_lossy().to_string();
        assert_eq!(
            resolver.locate_diarization_model(&as_path).unwrap(),
            Some(graph)
        );
        assert!(matches!(
            resolver.resolve_diarization_model("small").await,
            Err(VidxError::Config(_))
        ));
    }

    #[tokio::test]
    async fn test_failed_download_leaves_no_partial_files() {
        let server = MockServer::start(vec![MockResponse::bytes(404, b"missing".to_vec())]).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("ggml-small.bin");

        let result = download_file(&format!("{}/x", server.base_url), &dest).await;

        assert!(result.is_err());
        assert!(!dest.exists());
        assert!(!part_path(&dest).exists());
    }
}
