//! ASR / diarization model presets: resolution, local cache lookup, and verified download.
//!
//! Whisper presets are single GGML files. ONNX presets are directories
//! (`~/.cache/vidx/models/<preset>/`) that count as cached only once every file is there.
//! Each file is renamed into place after its checksum was verified, so an interrupted run
//! resumes with the files it is still missing.

use reqwest::Client;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

use vidx_core::{VidxError, hash};

/// Default Hugging Face endpoint; `HF_ENDPOINT` overrides it (mirrors, proxies).
pub const HF_DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// A Hugging Face repository at a fixed commit. Branches move, and a changed model would
/// silently change transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSource {
    /// `owner/name`
    pub repo: &'static str,
    pub revision: &'static str,
}

impl ModelSource {
    fn url(&self, endpoint: &str, path: &str) -> String {
        format!(
            "{}/{}/resolve/{}/{path}",
            endpoint.trim_end_matches('/'),
            self.repo,
            self.revision
        )
    }
}

const WHISPER_CPP: ModelSource = ModelSource {
    repo: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
};
const KOTOBA: ModelSource = ModelSource {
    repo: "kotoba-tech/kotoba-whisper-v2.0-ggml",
    revision: "e3a0cf6a62b95911703cfb97d819292e058f12c3",
};
const PARAKEET_RS: ModelSource = ModelSource {
    repo: "altunenes/parakeet-rs",
    revision: "e1edd6c413893ddcb0f188ef3980c5f25c30897e",
};

/// One file of a model, as published at the pinned revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    pub name: &'static str,
    pub size: u64,
    /// Lowercase hex digest.
    pub sha256: &'static str,
}

const fn file(name: &'static str, size: u64, sha256: &'static str) -> ModelFile {
    ModelFile { name, size, sha256 }
}

impl ModelFile {
    /// Fast inventory check for model selection and listings. Resolution also checks SHA-256.
    pub fn is_in(&self, dir: &Path) -> bool {
        std::fs::metadata(dir.join(self.name))
            .is_ok_and(|meta| meta.is_file() && meta.len() == self.size)
    }

    fn has_checksum(&self, path: &Path) -> Result<bool, VidxError> {
        Ok(hash::sha256_file(path)?.trim_start_matches("sha256:") == self.sha256)
    }
}

fn total_mb(files: &[ModelFile]) -> u64 {
    files.iter().map(|file| file.size).sum::<u64>() / 1_000_000
}

/// A downloadable GGML whisper model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPreset {
    pub name: &'static str,
    pub source: ModelSource,
    pub file: ModelFile,
}

impl ModelPreset {
    /// Download URL of this preset under `endpoint`.
    pub fn url(&self, endpoint: &str) -> String {
        self.source.url(endpoint, self.file.name)
    }

    /// Download size in MB.
    pub fn download_mb(&self) -> u64 {
        total_mb(&[self.file])
    }
}

/// Supported presets. `large-v3-turbo-q5_0` is the default: near large-v3 accuracy at
/// ~570 MB, small enough to sit next to a VLM on an 8 GB GPU.
pub const MODEL_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        name: "large-v3-turbo-q5_0",
        source: WHISPER_CPP,
        file: file(
            "ggml-large-v3-turbo-q5_0.bin",
            574_041_195,
            "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
        ),
    },
    ModelPreset {
        name: "large-v3-turbo",
        source: WHISPER_CPP,
        file: file(
            "ggml-large-v3-turbo.bin",
            1_624_555_275,
            "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
        ),
    },
    ModelPreset {
        name: "kotoba-v2.0-q5_0",
        source: KOTOBA,
        file: file(
            "ggml-kotoba-whisper-v2.0-q5_0.bin",
            537_819_875,
            "4a3b92192b5d3578ff854a5876213e2e27af0c2d357492c2d14271e82c303658",
        ),
    },
    ModelPreset {
        name: "small",
        source: WHISPER_CPP,
        file: file(
            "ggml-small.bin",
            487_601_967,
            "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
        ),
    },
    ModelPreset {
        name: "base.en",
        source: WHISPER_CPP,
        file: file(
            "ggml-base.en.bin",
            147_964_211,
            "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
        ),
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
    pub source: ModelSource,
    pub files: &'static [ModelFile],
}

impl OnnxModelPreset {
    /// Download URL of `file` under `endpoint`.
    pub fn url(&self, endpoint: &str, file: &str) -> String {
        self.source.url(endpoint, &format!("{}/{file}", self.name))
    }

    /// Download size in MB.
    pub fn download_mb(&self) -> u64 {
        total_mb(self.files)
    }
}

/// File name of the Sortformer v3 graph inside the diarization preset.
pub const DIARIZATION_MODEL_FILE: &str = "nemotron3_diar_v3.onnx";

/// Supported ONNX presets, in order of preference within a family.
///
/// The Cohere ones are the INT8 graphs plus the alignment head. The repository also holds
/// fp32 graphs (7.9 GB for the 2B encoder); they are left out because the INT8 ones are what
/// fits an 8 GB GPU.
pub const ONNX_MODEL_PRESETS: &[OnnxModelPreset] = &[
    OnnxModelPreset {
        name: "cohere-transcribe-2.0",
        family: ModelFamily::Cohere,
        source: PARAKEET_RS,
        files: &[
            file(
                "encoder_model_quantized.onnx",
                8_094_624,
                "b47800eb05db4347c5dd24b0c62b7ae2fa69b788047957b9a2e478f9adab8726",
            ),
            file(
                "encoder_model_quantized.onnx.data",
                2_905_942_016,
                "86ce9cd8d0f5231742d51d7254aa4d9b4e33b5374fca2b02d4c52cdf23d00c84",
            ),
            file(
                "decoder_model_merged_quantized.onnx",
                770_446,
                "90a7e0869ae174c2c5df7c73aae802be209889ee7162b2da0fbcedd21c595088",
            ),
            file(
                "decoder_model_merged_quantized.onnx.data",
                218_206_208,
                "ec729deef273e55bc3d3876f3c8cafd2c2d56859a2860450f43655a32f434095",
            ),
            file(
                "alignment_head.onnx",
                74_082,
                "5ba9aa4c6d426c00ffa63c031790887788f318fcc3cb3e92cf999157f1601a52",
            ),
            file(
                "alignment_head.onnx_data",
                84_966_868,
                "87431bb5af0c0f83d740f2b08d12e537616b5338044434568612506a0998ddc1",
            ),
            file(
                "tokenizer.json",
                1_816_684,
                "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
            ),
            file(
                "alignment_tokenizer.json",
                1_639_617,
                "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
            ),
        ],
    },
    OnnxModelPreset {
        name: "cohere-transcribe-2.0-nano",
        family: ModelFamily::Cohere,
        source: PARAKEET_RS,
        files: &[
            file(
                "encoder_model_quantized.onnx",
                4_118_404,
                "00e1834a4d7e55be457e2bee971c2cb3268f4d21482eb7cdd3a3c6f881318d99",
            ),
            file(
                "encoder_model_quantized.onnx.data",
                527_570_944,
                "b2e99e5d39c41d1d6868a8d7cab7f7533538eb72f05e5fd7fe86d12ec02a6272",
            ),
            file(
                "decoder_model_merged_quantized.onnx",
                404_086,
                "bc323463b455d7cdfb031a41b288f8c90f2df0587d553aefa3051528805041fc",
            ),
            file(
                "decoder_model_merged_quantized.onnx.data",
                142_659_584,
                "41ef98c07d8549598ab5c7cf16699a4673d45f1f0071f8ad0a59cbbb9d1fdab8",
            ),
            file(
                "alignment_head.onnx",
                74_361,
                "2e0ae5fdcd9d4516e4e29866170edb0d502ca3e5e93134d139e07db7df48f89a",
            ),
            file(
                "alignment_head.onnx_data",
                53_794_260,
                "8f1bc199e70849b6cca9fb3d67347461862bb29b186d1f2465c450a3148c5bf4",
            ),
            file(
                "tokenizer.json",
                1_816_684,
                "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
            ),
            file(
                "alignment_tokenizer.json",
                1_639_617,
                "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
            ),
        ],
    },
    OnnxModelPreset {
        name: "parakeet-tdt-0.6b-v3",
        family: ModelFamily::ParakeetTdt,
        source: PARAKEET_RS,
        files: &[
            file(
                "encoder-model.onnx",
                3_437_572,
                "8f72233edd8175da74950bbcec59f4fe8405455f6e038cdb2e530c54ab0d46ed",
            ),
            file(
                "encoder-model.onnx.data",
                2_476_376_064,
                "40c1f3a0455a376fe906eb6caab976231bf0420df1e4e70929b11fba1410ccbc",
            ),
            file(
                "decoder_joint-model.onnx",
                72_584_074,
                "9ce45c12b84c88366e259d51701eb6061bb40a8f3caee486fb7c3fe52ac131ac",
            ),
            file(
                "vocab.txt",
                93_939,
                "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            ),
        ],
    },
    OnnxModelPreset {
        name: "multitalker-tdt-0.6b-v3",
        family: ModelFamily::MultitalkerTdt,
        source: PARAKEET_RS,
        files: &[
            file(
                "encoder-model.onnx",
                3_908_774,
                "5bbad09060ef764e23e747bebe9f79e202d6174ce2b059fd77fdd23841b9e847",
            ),
            file(
                "encoder-model.onnx.data",
                2_505_949_184,
                "0964d537682c69c219a40d8bd87b286a5173c43ed9c947e134633f57dff0b419",
            ),
            file(
                "decoder_joint-model.onnx",
                72_584_074,
                "9ce45c12b84c88366e259d51701eb6061bb40a8f3caee486fb7c3fe52ac131ac",
            ),
            file(
                "vocab.txt",
                93_939,
                "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            ),
        ],
    },
    OnnxModelPreset {
        name: "nemotron-3-diarization",
        family: ModelFamily::Diarization,
        source: PARAKEET_RS,
        files: &[file(
            DIARIZATION_MODEL_FILE,
            402_176_334,
            "a2abf56eb067fb0799f6f5f998a572e1cbc75da5de215099da0973ff89d1921a",
        )],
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

/// The files of a preset and where they belong.
struct CachedModel {
    name: &'static str,
    dir: PathBuf,
    files: &'static [ModelFile],
    source: ModelSource,
    /// Path of the files below the repository root.
    prefix: String,
}

impl CachedModel {
    /// Files that are not there, or not what was published.
    async fn incomplete_files(&self) -> Result<Vec<ModelFile>, VidxError> {
        let (dir, files) = (self.dir.clone(), self.files);
        blocking(move || {
            let mut incomplete = Vec::new();
            for file in files {
                let good = file.is_in(&dir) && file.has_checksum(&dir.join(file.name))?;
                if !good {
                    incomplete.push(*file);
                }
            }
            Ok(incomplete)
        })
        .await
    }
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
        self.cache_dir.join(preset.file.name)
    }

    /// Cache directory an ONNX preset would occupy.
    pub fn onnx_preset_dir(&self, preset: &OnnxModelPreset) -> PathBuf {
        self.cache_dir.join(preset.name)
    }

    /// Resolve without touching the network; `None` when the model is not (fully) on disk.
    pub fn locate(&self, spec: &str) -> Result<Option<PathBuf>, VidxError> {
        Ok(match classify_model(spec)? {
            ModelSpec::Preset(preset) => preset
                .file
                .is_in(&self.cache_dir)
                .then(|| self.preset_path(preset)),
            ModelSpec::Onnx(preset) => {
                let dir = self.onnx_preset_dir(preset);
                preset
                    .files
                    .iter()
                    .all(|file| file.is_in(&dir))
                    .then_some(dir)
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

    /// Verify preset files before use, repairing missing or corrupt files when permitted.
    /// Explicit paths are user-managed and have no preset checksum.
    pub async fn resolve(&self, spec: &str) -> Result<PathBuf, VidxError> {
        match classify_model(spec)? {
            ModelSpec::Path(path) if path.exists() => Ok(path),
            ModelSpec::Path(path) => Err(VidxError::ToolNotFound(format!(
                "model not found: {}",
                path.display()
            ))),
            ModelSpec::Onnx(preset) => self.complete_onnx(preset).await,
            ModelSpec::Preset(preset) => self.complete_whisper(preset).await,
        }
    }

    async fn complete_onnx(&self, preset: &'static OnnxModelPreset) -> Result<PathBuf, VidxError> {
        let model = CachedModel {
            name: preset.name,
            dir: self.onnx_preset_dir(preset),
            files: preset.files,
            source: preset.source,
            prefix: format!("{}/", preset.name),
        };
        self.complete(&model).await?;
        Ok(model.dir)
    }

    async fn complete_whisper(&self, preset: &'static ModelPreset) -> Result<PathBuf, VidxError> {
        let model = CachedModel {
            name: preset.name,
            dir: self.cache_dir.clone(),
            files: std::slice::from_ref(&preset.file),
            source: preset.source,
            prefix: String::new(),
        };
        self.complete(&model).await?;
        Ok(self.preset_path(preset))
    }

    /// Download the files of `model` that are missing or damaged.
    async fn complete(&self, model: &CachedModel) -> Result<(), VidxError> {
        let incomplete = model.incomplete_files().await?;
        if incomplete.is_empty() {
            return Ok(());
        }
        if !self.allow_download {
            return Err(VidxError::ToolNotFound(format!(
                "model '{}' is not fully cached at {} (missing or damaged: {}) and \
                 asr.auto_download is disabled",
                model.name,
                model.dir.display(),
                incomplete
                    .iter()
                    .map(|file| file.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let _lock = self.lock(model.name).await?;
        // Another process may have downloaded them while this one waited for the lock.
        let incomplete = model.incomplete_files().await?;
        if incomplete.is_empty() {
            return Ok(());
        }
        eprintln!(
            "downloading model '{}' (~{} MB, {} of {} files) to {}",
            model.name,
            total_mb(&incomplete),
            incomplete.len(),
            model.files.len(),
            model.dir.display()
        );
        for file in &incomplete {
            let path = format!("{}{}", model.prefix, file.name);
            let url = model.source.url(&self.endpoint, &path);
            download_file(&url, file, &model.dir).await?;
        }
        Ok(())
    }

    /// Exclusive right to download model `name`, held until the returned file is closed.
    async fn lock(&self, name: &str) -> Result<std::fs::File, VidxError> {
        let path = self.cache_dir.join(format!(".{name}.lock"));
        let name = name.to_string();
        blocking(move || {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let file = std::fs::File::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)?;
            match file.try_lock() {
                Ok(()) => {}
                Err(std::fs::TryLockError::WouldBlock) => {
                    eprintln!("waiting for another process that is downloading '{name}'");
                    file.lock()?;
                }
                Err(std::fs::TryLockError::Error(err)) => return Err(err.into()),
            }
            Ok(file)
        })
        .await
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, VidxError> + Send + 'static,
) -> Result<T, VidxError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| VidxError::Asr(format!("model cache task failed: {e}")))?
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

/// Download `url` to `dir` as `file` via a sibling `.part` file.
///
/// The file only appears under its name once size and checksum are right, so neither a broken
/// transfer nor an error page can be mistaken for a model later.
async fn download_file(url: &str, file: &ModelFile, dir: &Path) -> Result<(), VidxError> {
    tokio::fs::create_dir_all(dir).await?;
    let (output, part) = tempfile::Builder::new()
        .suffix(".part")
        .tempfile_in(dir)?
        .into_parts();
    stream_to(url, file.size, tokio::fs::File::from_std(output)).await?;
    let path = part.to_path_buf();
    let expected = *file;
    if !blocking(move || expected.has_checksum(&path)).await? {
        return Err(VidxError::Asr(format!(
            "model download does not match its published checksum: {url}"
        )));
    }
    part.persist(dir.join(file.name)).map_err(|err| err.error)?;
    Ok(())
}

async fn stream_to(url: &str, size: u64, mut out: tokio::fs::File) -> Result<(), VidxError> {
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

    let mut written: u64 = 0;
    let mut next_report: u64 = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| VidxError::Asr(format!("model download interrupted: {e}")))?
    {
        written += chunk.len() as u64;
        if written > size {
            break;
        }
        out.write_all(&chunk).await?;
        if written >= next_report {
            eprintln!(
                "  {:>3}% ({} / {} MB)",
                written * 100 / size.max(1),
                written / 1_000_000,
                size / 1_000_000
            );
            next_report = written + size / 10;
        }
    }
    out.flush().await?;
    out.sync_all().await?;

    if written != size {
        return Err(VidxError::Asr(format!(
            "model download has the wrong size (expected {size} bytes, got {}): {url}",
            if written > size {
                "more".to_string()
            } else {
                written.to_string()
            }
        )));
    }
    Ok(())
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

    const SOURCE: ModelSource = ModelSource {
        repo: "owner/models",
        revision: "c0ffee",
    };
    /// Two files holding `first` and `second`.
    static TINY: OnnxModelPreset = OnnxModelPreset {
        name: "tiny",
        family: ModelFamily::ParakeetTdt,
        source: SOURCE,
        files: &[
            file(
                "encoder.onnx",
                5,
                "a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e",
            ),
            file(
                "vocab.txt",
                6,
                "16367aacb67a4a017c8da8ab95682ccb390863780f7114dda0a0e0c55644c7c4",
            ),
        ],
    };
    /// One file holding `first`.
    static TINY_WHISPER: ModelPreset = ModelPreset {
        name: "tiny-whisper",
        source: SOURCE,
        file: file(
            "ggml-tiny.bin",
            5,
            "a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e",
        ),
    };

    fn bytes(body: &[u8]) -> MockResponse {
        MockResponse::bytes(200, body.to_vec())
    }

    async fn serving(
        responses: Vec<MockResponse>,
    ) -> (MockServer, tempfile::TempDir, ModelResolver) {
        let server = MockServer::start(responses).await;
        let cache = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(cache.path().to_path_buf(), true).with_endpoint(&server.base_url);
        (server, cache, resolver)
    }

    /// File of the published size without its content, which takes no disk space.
    fn write_sized(dir: &Path, file: &ModelFile) {
        std::fs::create_dir_all(dir).unwrap();
        let target = std::fs::File::create(dir.join(file.name)).unwrap();
        target.set_len(file.size).unwrap();
    }

    fn visible_files(dir: &Path) -> Vec<String> {
        let mut names = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .filter(|name| !name.starts_with('.'))
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    #[test]
    fn test_presets_pin_a_commit_and_a_checksum() {
        let sources = MODEL_PRESETS.iter().map(|preset| preset.source);
        for source in sources.chain(ONNX_MODEL_PRESETS.iter().map(|preset| preset.source)) {
            assert_eq!(source.revision.len(), 40, "{}", source.repo);
        }
        let files = MODEL_PRESETS.iter().map(|preset| &preset.file);
        for file in files.chain(ONNX_MODEL_PRESETS.iter().flat_map(|preset| preset.files)) {
            assert_eq!(file.sha256.len(), 64, "{}", file.name);
            assert!(
                file.sha256
                    .chars()
                    .all(|c| matches!(c, '0'..='9' | 'a'..='f'))
            );
            assert!(file.size > 0);
        }
        assert_eq!(
            find_preset("base.en").unwrap().url("https://hf.example/"),
            format!(
                "https://hf.example/ggerganov/whisper.cpp/resolve/{}/ggml-base.en.bin",
                WHISPER_CPP.revision
            )
        );
        assert_eq!(
            find_onnx_preset("cohere-transcribe-2.0")
                .unwrap()
                .url("https://hf.example/", "encoder_model_quantized.onnx.data"),
            format!(
                "https://hf.example/altunenes/parakeet-rs/resolve/{}/cohere-transcribe-2.0/encoder_model_quantized.onnx.data",
                PARAKEET_RS.revision
            )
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
        write_sized(dir.path(), &find_preset("base.en").unwrap().file);

        let tiny = dir.path().join(TINY_WHISPER.file.name);
        std::fs::write(&tiny, b"first").unwrap();
        assert_eq!(
            resolver.complete_whisper(&TINY_WHISPER).await.unwrap(),
            tiny
        );
        assert_eq!(resolver.locate("base.en").unwrap(), Some(cached));
        assert_eq!(resolver.locate("small").unwrap(), None);
    }

    #[tokio::test]
    async fn test_resolve_rejects_same_size_damage_before_inference() {
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), &find_preset("base.en").unwrap().file);
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let error = resolver.resolve("base.en").await.unwrap_err();
        assert!(error.to_string().contains("damaged"), "{error}");
    }

    #[tokio::test]
    async fn test_resolve_missing_without_download_is_tool_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        for spec in ["small", "/nonexistent/model.bin"] {
            assert!(matches!(
                resolver.resolve(spec).await,
                Err(VidxError::ToolNotFound(_))
            ));
        }
    }

    #[tokio::test]
    async fn test_whisper_preset_is_downloaded_from_its_revision() {
        let (server, cache, resolver) = serving(vec![bytes(b"first")]).await;

        let path = resolver.complete_whisper(&TINY_WHISPER).await.unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        assert_eq!(visible_files(cache.path()), ["ggml-tiny.bin"]);
        assert_eq!(
            server.requests()[0].path,
            "/owner/models/resolve/c0ffee/ggml-tiny.bin"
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
                    .filter(|f| f.name.starts_with("encoder") || f.name.starts_with("decoder"))
                    .all(|f| f.name.contains("_quantized")),
                "fp32 graph listed in {name}"
            );
        }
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
    async fn test_every_onnx_file_is_downloaded_once_into_the_preset_dir() {
        let (server, cache, resolver) = serving(vec![bytes(b"first"), bytes(b"second")]).await;

        let dir = resolver.complete_onnx(&TINY).await.unwrap();

        assert_eq!(dir, cache.path().join("tiny"));
        assert_eq!(visible_files(&dir), ["encoder.onnx", "vocab.txt"]);
        let requested = server
            .requests()
            .into_iter()
            .map(|request| request.path)
            .collect::<Vec<_>>();
        assert_eq!(
            requested,
            [
                "/owner/models/resolve/c0ffee/tiny/encoder.onnx",
                "/owner/models/resolve/c0ffee/tiny/vocab.txt"
            ]
        );

        resolver.complete_onnx(&TINY).await.unwrap();
        assert_eq!(server.requests().len(), 2, "fully cached");
    }

    #[tokio::test]
    async fn test_interrupted_onnx_download_resumes_with_missing_files() {
        let (server, cache, resolver) = serving(vec![
            bytes(b"first"),
            MockResponse::bytes(503, b"busy".to_vec()),
            bytes(b"second"),
        ])
        .await;

        assert!(resolver.complete_onnx(&TINY).await.is_err());
        let dir = cache.path().join("tiny");
        assert_eq!(visible_files(&dir), ["encoder.onnx"]);

        resolver.complete_onnx(&TINY).await.unwrap();
        assert_eq!(std::fs::read(dir.join("vocab.txt")).unwrap(), b"second");
        assert_eq!(server.requests().len(), 3);
    }

    #[tokio::test]
    async fn test_wrong_payloads_are_refused_and_leave_nothing_behind() {
        for (payload, problem) in [
            (bytes(b""), "wrong size"),
            (bytes(b"<html>Sign in</html>"), "wrong size"),
            (bytes(b"fjrst"), "checksum"),
            (MockResponse::bytes(404, b"first".to_vec()), "404"),
        ] {
            let (_server, cache, resolver) = serving(vec![payload]).await;

            let error = resolver.complete_whisper(&TINY_WHISPER).await.unwrap_err();

            assert!(error.to_string().contains(problem), "{error}");
            assert!(visible_files(cache.path()).is_empty());
        }
    }

    #[tokio::test]
    async fn test_damaged_cache_entries_are_downloaded_again() {
        let (server, cache, resolver) = serving(vec![bytes(b"first")]).await;
        let path = cache.path().join("ggml-tiny.bin");

        // An empty file is noticed on every run.
        std::fs::write(&path, b"").unwrap();
        resolver.complete_whisper(&TINY_WHISPER).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first");

        std::fs::write(&path, b"fjrst").unwrap();
        resolver.complete_whisper(&TINY_WHISPER).await.unwrap();
        assert_eq!(server.requests().len(), 2);
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
    }

    #[tokio::test]
    async fn test_download_uses_its_own_temporary_file() {
        let (_server, cache, resolver) = serving(vec![bytes(b"first")]).await;
        let other = cache.path().join("ggml-tiny.bin.part");
        std::fs::write(&other, b"other").unwrap();
        resolver.complete_whisper(&TINY_WHISPER).await.unwrap();
        assert_eq!(std::fs::read(other).unwrap(), b"other");
    }

    #[tokio::test]
    async fn test_concurrent_downloads_of_a_model_wait_for_each_other() {
        let slow = bytes(b"first").with_delay(std::time::Duration::from_millis(200));
        let (server, cache, resolver) = serving(vec![slow, bytes(b"second")]).await;
        let other =
            ModelResolver::new(cache.path().to_path_buf(), true).with_endpoint(&server.base_url);

        let (first, second) =
            tokio::join!(resolver.complete_onnx(&TINY), other.complete_onnx(&TINY));

        assert_eq!(first.unwrap(), second.unwrap());
        assert_eq!(server.requests().len(), 2, "each file is fetched once");
    }

    #[tokio::test]
    async fn test_incomplete_onnx_dir_without_download_names_missing_files() {
        let cache = tempfile::tempdir().unwrap();
        let dir = cache.path().join(TINY.name);
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("vocab.txt"), b"second").unwrap();
        let resolver = ModelResolver::new(cache.path().to_path_buf(), false);

        let err = resolver.complete_onnx(&TINY).await.unwrap_err();

        assert!(matches!(err, VidxError::ToolNotFound(_)));
        let message = err.to_string();
        assert!(message.contains("encoder.onnx"), "{message}");
        assert!(!message.contains("vocab.txt"), "{message}");
    }

    #[tokio::test]
    async fn test_resolve_diarization_model_from_preset_file_and_wrong_family() {
        let cache = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(cache.path().to_path_buf(), false);
        let preset = find_onnx_preset("nemotron-3-diarization").unwrap();
        assert_eq!(
            resolver.locate_diarization_model(preset.name).unwrap(),
            None
        );
        write_sized(&cache.path().join(preset.name), &preset.files[0]);

        let graph = resolver
            .locate_diarization_model(preset.name)
            .unwrap()
            .unwrap();

        assert_eq!(
            graph,
            cache.path().join(preset.name).join(DIARIZATION_MODEL_FILE)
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
}
