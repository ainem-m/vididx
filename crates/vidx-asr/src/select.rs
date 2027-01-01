//! Choose and construct the ASR backend from `[asr]` configuration.

use std::path::{Path, PathBuf};
use std::time::Duration;

use vidx_core::config::{AsrConfig, SecretsConfig};
use vidx_core::{AsrAdapterKind, VidxError};

use crate::adapter::AsrAdapter;
use crate::cohere::{
    COHERE_LANGUAGES, CohereOptions, CohereTranscribeAdapter, parse_transcript_mode,
};
use crate::diarize::DiarizationOptions;
use crate::models::{
    MODEL_PRESETS, ModelFamily, ModelResolver, ModelSpec, ONNX_MODEL_PRESETS, classify_model,
    default_model_dir, expand_tilde,
};
use crate::native::{NativeWhisperAdapter, NativeWhisperOptions};
use crate::openai::{OpenAiAsrOptions, OpenAiCompatibleAsrAdapter};
use crate::parakeet_tdt::{PARAKEET_TDT_LANGUAGES, ParakeetTdtAdapter, ParakeetTdtOptions};
use crate::whisper_cpp::{WhisperCppAdapter, is_whisper_cli_available};

/// Remote transcription of one 10-minute window can take a while on busy servers.
const REMOTE_ASR_TIMEOUT: Duration = Duration::from_secs(600);

/// The backend chosen for a run.
pub struct SelectedAsr {
    pub adapter: Box<dyn AsrAdapter>,
    /// Concrete backend (never `Auto`).
    pub kind: AsrAdapterKind,
}

/// Select the ASR backend.
///
/// `auto` uses the configured model when it is already on disk, then any other cached model
/// (Cohere, Parakeet TDT, native whisper), then an installed `whisper-cli` with its model,
/// and only then downloads `asr.model` (if `asr.auto_download` allows it). Cached models
/// that do not cover `asr.language` are skipped.
///
/// An explicit in-process adapter whose `asr.model` names a preset of another engine uses
/// that adapter's default preset.
pub async fn select_asr_adapter(
    config: &AsrConfig,
    secrets: &SecretsConfig,
) -> Result<SelectedAsr, VidxError> {
    select_with_resolver(
        config,
        secrets,
        &ModelResolver::new(default_model_dir()?, config.auto_download),
    )
    .await
}

/// Whether [`select_asr_adapter`] would get a usable backend, found out without
/// downloading anything: what would be used, or what is missing.
///
/// Both go through the same [`plan`], so a model the run would not pick never counts.
pub async fn asr_readiness(
    config: &AsrConfig,
    secrets: &SecretsConfig,
    model_dir: &Path,
) -> Result<String, String> {
    let resolver = ModelResolver::new(model_dir.to_path_buf(), config.auto_download);
    match plan(config, &resolver)
        .await
        .map_err(|err| err.to_string())?
    {
        Plan::Remote => remote_readiness(config, secrets),
        Plan::WhisperCli => whisper_cli_readiness(config).await,
        Plan::InProcess { family, model, .. } => {
            in_process_readiness(family, &model, config, &resolver)
        }
    }
}

fn remote_readiness(config: &AsrConfig, secrets: &SecretsConfig) -> Result<String, String> {
    let url = &config.api_base_url;
    let key_env = match config.api_key_env.trim() {
        "" => secrets.implicit_key_env(url),
        explicit => Some(explicit),
    };
    match key_env {
        Some(name) if secrets.api_key_for(url, &config.api_key_env).is_none() => {
            Err(format!("{url} needs an API key, but {name} is not set"))
        }
        _ => Ok(format!("uses {url}")),
    }
}

async fn whisper_cli_readiness(config: &AsrConfig) -> Result<String, String> {
    let cli = &config.whisper_cpp;
    if !is_whisper_cli_available(&cli.binary_path).await {
        return Err(format!("whisper-cli ({}) does not run", cli.binary_path));
    }
    if !Path::new(&expand_tilde(&cli.model_path)).is_file() {
        return Err(format!("whisper-cli model not found: {}", cli.model_path));
    }
    Ok(format!("whisper-cli with {}", cli.model_path))
}

fn in_process_readiness(
    family: ModelFamily,
    model: &str,
    config: &AsrConfig,
    resolver: &ModelResolver,
) -> Result<String, String> {
    let describe = |err: VidxError| err.to_string();
    if family == ModelFamily::Cohere {
        parse_transcript_mode(&config.transcript_mode).map_err(describe)?;
    }
    let mut parts = vec![(model, resolver.locate(model).map_err(describe)?)];
    if let (Some(path), ModelSpec::Path(_)) =
        (&parts[0].1, classify_model(model).map_err(describe)?)
    {
        check_model_path(family, path)?;
    }
    if family == ModelFamily::MultitalkerTdt {
        let diarization = config.diarize_model.as_str();
        let located = resolver
            .locate_diarization_model(diarization)
            .map_err(describe)?;
        parts.push((diarization, located));
    }

    let mut downloads = Vec::new();
    for (name, located) in &parts {
        if located.is_some() {
            continue;
        }
        if matches!(classify_model(name), Ok(ModelSpec::Path(_))) {
            return Err(format!("model not found: {name}"));
        }
        if !config.auto_download {
            return Err(format!(
                "'{name}' is not downloaded and asr.auto_download is off; run \
                 `vidx models pull {name}`"
            ));
        }
        downloads.push(format!("'{name}'"));
    }
    Ok(if downloads.is_empty() {
        format!("uses {model}")
    } else {
        format!("{} is downloaded on first use", downloads.join(" and "))
    })
}

/// Files the engine of `family` cannot load without, each with the names it accepts.
fn required_files(family: ModelFamily) -> &'static [&'static [&'static str]] {
    match family {
        ModelFamily::Cohere => &[
            &["encoder_model_quantized.onnx", "encoder_model.onnx"],
            &[
                "decoder_model_merged_quantized.onnx",
                "decoder_model_merged.onnx",
            ],
            &["tokenizer.json"],
        ],
        ModelFamily::ParakeetTdt | ModelFamily::MultitalkerTdt => &[
            &["encoder-model.onnx", "encoder-model.int8.onnx"],
            &["decoder_joint-model.onnx", "decoder_joint-model.int8.onnx"],
            &["vocab.txt"],
        ],
        ModelFamily::Whisper | ModelFamily::Diarization => &[],
    }
}

/// Whether a model path holds what the engine of `family` loads.
fn check_model_path(family: ModelFamily, path: &Path) -> Result<(), String> {
    let required = required_files(family);
    if required.is_empty() {
        return if path.is_file() {
            Ok(())
        } else {
            Err(format!("{} is not a model file", path.display()))
        };
    }
    let missing = required
        .iter()
        .filter(|names| !names.iter().any(|name| path.join(name).is_file()))
        .map(|names| names.join(" or "))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} is not a complete model directory for this engine (missing: {})",
            path.display(),
            missing.join(", ")
        ))
    }
}

/// What a run would use, before anything is downloaded or loaded.
enum Plan {
    Remote,
    WhisperCli,
    InProcess {
        family: ModelFamily,
        model: String,
        /// Why this is not the configured model, if that may surprise.
        warning: Option<String>,
    },
}

impl Plan {
    fn in_process(family: ModelFamily, model: &str) -> Self {
        Self::InProcess {
            family,
            model: model.to_string(),
            warning: None,
        }
    }
}

async fn select_with_resolver(
    config: &AsrConfig,
    secrets: &SecretsConfig,
    resolver: &ModelResolver,
) -> Result<SelectedAsr, VidxError> {
    match plan(config, resolver).await? {
        Plan::Remote => Ok(SelectedAsr {
            adapter: Box::new(OpenAiCompatibleAsrAdapter::new(OpenAiAsrOptions {
                base_url: config.api_base_url.clone(),
                model: config.api_model.clone(),
                api_key: secrets.api_key_for(&config.api_base_url, &config.api_key_env),
                language: config.language.clone(),
                glossary: config.glossary.clone(),
                word_timestamps: config.word_timestamps,
                vad_enabled: config.vad_enabled,
                hallucination_filter: config.hallucination_filter,
                timeout: REMOTE_ASR_TIMEOUT,
            })?),
            kind: AsrAdapterKind::OpenaiCompatible,
        }),
        Plan::WhisperCli => Ok(whisper_cpp(config)),
        Plan::InProcess {
            family,
            model,
            warning,
        } => {
            if let Some(warning) = warning {
                eprintln!("warning: {warning}");
            }
            build(family, &model, config, resolver).await
        }
    }
}

/// Reject Multitalker without diarization: it decodes one stream per speaker, and the
/// diarization model is what tells it who speaks when.
pub fn check_diarization_setting(config: &AsrConfig) -> Result<(), VidxError> {
    let multitalker = match config.adapter {
        AsrAdapterKind::MultitalkerTdt => true,
        AsrAdapterKind::Auto => {
            matches!(model_family(&config.model), Ok(ModelFamily::MultitalkerTdt))
        }
        _ => false,
    };
    if multitalker && !config.diarize {
        return Err(VidxError::Config(
            "multitalker_tdt cannot run without speaker diarization; remove --no-diarize (or \
             asr.diarize = false), or use parakeet_tdt instead"
                .to_string(),
        ));
    }
    Ok(())
}

async fn plan(config: &AsrConfig, resolver: &ModelResolver) -> Result<Plan, VidxError> {
    check_diarization_setting(config)?;
    match config.adapter {
        AsrAdapterKind::Cohere => plan_explicit(ModelFamily::Cohere, config),
        AsrAdapterKind::ParakeetTdt => plan_explicit(ModelFamily::ParakeetTdt, config),
        AsrAdapterKind::MultitalkerTdt => plan_explicit(ModelFamily::MultitalkerTdt, config),
        AsrAdapterKind::NativeWhisper => plan_explicit(ModelFamily::Whisper, config),
        AsrAdapterKind::OpenaiCompatible => Ok(Plan::Remote),
        AsrAdapterKind::WhisperCpp => Ok(Plan::WhisperCli),
        AsrAdapterKind::Auto => plan_auto(config, resolver).await,
    }
}

async fn plan_auto(config: &AsrConfig, resolver: &ModelResolver) -> Result<Plan, VidxError> {
    let configured = model_family(&config.model)?;
    let configured_fits = family_supports(configured, &config.language);

    if configured_fits && is_cached(configured, &config.model, config, resolver)? {
        return Ok(Plan::in_process(configured, &config.model));
    }
    for (family, preset) in auto_presets(&config.language) {
        if is_cached(family, preset, config, resolver)? {
            return Ok(Plan::in_process(family, preset));
        }
    }

    let cli = &config.whisper_cpp;
    if Path::new(&expand_tilde(&cli.model_path)).is_file()
        && is_whisper_cli_available(&cli.binary_path).await
    {
        return Ok(Plan::WhisperCli);
    }

    let fallback = ModelFamily::Whisper.default_preset();
    if !config.auto_download {
        let pull = match classify_model(&config.model)? {
            ModelSpec::Path(_) => fallback,
            _ if !configured_fits => fallback,
            _ => config.model.as_str(),
        };
        return Err(VidxError::ToolNotFound(format!(
            "no ASR backend: no usable model is cached ('{}' is configured), whisper-cli ({}) \
             with its model was not found, and asr.auto_download is disabled; run \
             `vidx models pull {pull}`",
            config.model, cli.binary_path
        )));
    }
    if configured_fits {
        return Ok(Plan::in_process(configured, &config.model));
    }
    Ok(Plan::InProcess {
        family: ModelFamily::Whisper,
        model: fallback.to_string(),
        warning: Some(format!(
            "model '{}' does not support language '{}', using whisper '{fallback}'",
            config.model, config.language
        )),
    })
}

/// Presets `auto` may pick from the cache, best first.
fn auto_presets(language: &str) -> Vec<(ModelFamily, &'static str)> {
    let onnx = |family: ModelFamily| {
        ONNX_MODEL_PRESETS
            .iter()
            .filter(move |preset| preset.family == family && family_supports(family, language))
            .map(move |preset| (family, preset.name))
    };
    let code = language_code(language);
    let whisper = MODEL_PRESETS
        .iter()
        .filter(move |preset| match preset.name {
            name if name.ends_with(".en") => code.as_deref() == Some("en"),
            name if name.starts_with("kotoba") => code.as_deref() == Some("ja"),
            _ => true,
        })
        .map(|preset| (ModelFamily::Whisper, preset.name));
    onnx(ModelFamily::Cohere)
        .chain(onnx(ModelFamily::ParakeetTdt))
        .chain(whisper)
        .collect()
}

fn plan_explicit(family: ModelFamily, config: &AsrConfig) -> Result<Plan, VidxError> {
    if !family_supports(family, &config.language) {
        return Err(VidxError::Config(format!(
            "asr.adapter = \"{}\" does not support asr.language = \"{}\"",
            config.adapter.as_str(),
            config.language
        )));
    }
    let model = match classify_model(&config.model)? {
        ModelSpec::Path(_) => config.model.as_str(),
        _ if model_family(&config.model)? == family => config.model.as_str(),
        _ => family.default_preset(),
    };
    let replaced = model != config.model && config.model != AsrConfig::default().model;
    Ok(Plan::InProcess {
        family,
        model: model.to_string(),
        warning: replaced.then(|| {
            format!(
                "asr.model '{}' does not belong to asr.adapter '{}', using '{model}'",
                config.model,
                config.adapter.as_str()
            )
        }),
    })
}

/// Engine that runs `spec`; paths are recognized by what they contain.
fn model_family(spec: &str) -> Result<ModelFamily, VidxError> {
    Ok(match classify_model(spec)? {
        ModelSpec::Preset(_) => ModelFamily::Whisper,
        ModelSpec::Onnx(preset) if preset.family == ModelFamily::Diarization => {
            return Err(VidxError::Config(format!(
                "asr.model '{spec}' is a diarization model; set asr.diarize_model instead"
            )));
        }
        ModelSpec::Onnx(preset) => preset.family,
        ModelSpec::Path(path) if path.join("vocab.txt").is_file() => ModelFamily::ParakeetTdt,
        ModelSpec::Path(path) if path.join("tokenizer.json").is_file() => ModelFamily::Cohere,
        ModelSpec::Path(_) => ModelFamily::Whisper,
    })
}

/// Lowercase primary language subtag (`en-US` -> `en`), or `None` for auto detection.
fn language_code(language: &str) -> Option<String> {
    let code = language
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    (!code.is_empty() && code != "auto").then_some(code)
}

fn family_supports(family: ModelFamily, language: &str) -> bool {
    let supported = match family {
        ModelFamily::Cohere => COHERE_LANGUAGES,
        ModelFamily::ParakeetTdt | ModelFamily::MultitalkerTdt => PARAKEET_TDT_LANGUAGES,
        ModelFamily::Whisper | ModelFamily::Diarization => return true,
    };
    language_code(language).is_none_or(|code| supported.contains(&code.as_str()))
}

fn is_cached(
    family: ModelFamily,
    model: &str,
    config: &AsrConfig,
    resolver: &ModelResolver,
) -> Result<bool, VidxError> {
    if resolver.locate(model)?.is_none() {
        return Ok(false);
    }
    Ok(family != ModelFamily::MultitalkerTdt
        || resolver
            .locate_diarization_model(&config.diarize_model)?
            .is_some())
}

/// Local files of `model`, downloading when allowed.
async fn resolve_model(
    family: ModelFamily,
    model: &str,
    resolver: &ModelResolver,
) -> Result<PathBuf, VidxError> {
    let path = resolver.resolve(model).await?;
    if let ModelSpec::Path(_) = classify_model(model)? {
        check_model_path(family, &path).map_err(VidxError::ToolNotFound)?;
    }
    Ok(path)
}

/// Resolve `model` (downloading when allowed) and construct its adapter.
async fn build(
    family: ModelFamily,
    model: &str,
    config: &AsrConfig,
    resolver: &ModelResolver,
) -> Result<SelectedAsr, VidxError> {
    let (adapter, kind): (Box<dyn AsrAdapter>, _) = match family {
        ModelFamily::Cohere => {
            let transcript_mode = parse_transcript_mode(&config.transcript_mode)?;
            if !config.glossary.is_empty() {
                eprintln!(
                    "warning: asr.glossary is ignored by Cohere Transcribe (no term biasing)"
                );
            }
            let adapter = CohereTranscribeAdapter::new(CohereOptions {
                model_dir: resolve_model(family, model, resolver).await?,
                language: language_code(&config.language).unwrap_or_else(|| "auto".to_string()),
                transcript_mode,
                use_gpu: config.gpu,
                threads: config.threads,
                vad_enabled: config.vad_enabled,
                word_timestamps: config.word_timestamps,
                hallucination_filter: config.hallucination_filter,
            });
            (Box::new(adapter), AsrAdapterKind::Cohere)
        }
        ModelFamily::ParakeetTdt | ModelFamily::MultitalkerTdt => {
            let multitalker = family == ModelFamily::MultitalkerTdt;
            let model_dir = resolve_model(family, model, resolver).await?;
            let diarization = if multitalker {
                let path = resolver
                    .resolve_diarization_model(&config.diarize_model)
                    .await?;
                Some(DiarizationOptions::from_config(config, path))
            } else {
                None
            };
            let adapter = ParakeetTdtAdapter::new(ParakeetTdtOptions {
                model_dir,
                glossary: config.glossary.clone(),
                use_gpu: config.gpu,
                threads: config.threads,
                vad_enabled: config.vad_enabled,
                word_timestamps: config.word_timestamps,
                hallucination_filter: config.hallucination_filter,
                multitalker: diarization,
            });
            let kind = if multitalker {
                AsrAdapterKind::MultitalkerTdt
            } else {
                AsrAdapterKind::ParakeetTdt
            };
            (Box::new(adapter), kind)
        }
        ModelFamily::Whisper => {
            let adapter = NativeWhisperAdapter::new(NativeWhisperOptions {
                model_path: resolve_model(family, model, resolver).await?,
                language: config.language.clone(),
                use_gpu: config.gpu,
                threads: config.threads,
                vad_enabled: config.vad_enabled,
                word_timestamps: config.word_timestamps,
                glossary: config.glossary.clone(),
                hallucination_filter: config.hallucination_filter,
            });
            (Box::new(adapter), AsrAdapterKind::NativeWhisper)
        }
        ModelFamily::Diarization => {
            return Err(VidxError::Config(format!(
                "'{model}' is a diarization model, not a speech-to-text model"
            )));
        }
    };
    Ok(SelectedAsr { adapter, kind })
}

fn whisper_cpp(config: &AsrConfig) -> SelectedAsr {
    SelectedAsr {
        adapter: Box::new(WhisperCppAdapter::new(
            &config.whisper_cpp.binary_path,
            &config.whisper_cpp.model_path,
            config.whisper_cpp.threads,
            &config.language,
        )),
        kind: AsrAdapterKind::WhisperCpp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(adapter: AsrAdapterKind) -> AsrConfig {
        let mut config = AsrConfig {
            adapter,
            model: "base.en".to_string(),
            auto_download: false,
            ..AsrConfig::default()
        };
        config.whisper_cpp.binary_path = "nonexistent_whisper_cli".to_string();
        config
    }

    #[tokio::test]
    async fn test_auto_selects_native_whisper_for_a_local_model_file() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("my-model.bin");
        std::fs::write(&model, b"fixture").unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let mut config = config(AsrAdapterKind::Auto);
        config.model = model.to_string_lossy().into_owned();
        assert_eq!(
            select(&config, &resolver).await.unwrap(),
            AsrAdapterKind::NativeWhisper
        );
    }

    #[tokio::test]
    async fn test_auto_without_model_cli_or_download_is_tool_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);

        let result = select_with_resolver(
            &config(AsrAdapterKind::Auto),
            &SecretsConfig::default(),
            &resolver,
        )
        .await;

        assert!(matches!(result, Err(VidxError::ToolNotFound(_))));
    }

    #[tokio::test]
    async fn test_explicit_adapters_select_their_backend() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let secrets = SecretsConfig::default();

        let remote = select_with_resolver(
            &config(AsrAdapterKind::OpenaiCompatible),
            &secrets,
            &resolver,
        )
        .await
        .unwrap();
        assert_eq!(remote.kind, AsrAdapterKind::OpenaiCompatible);

        let cli = select_with_resolver(&config(AsrAdapterKind::WhisperCpp), &secrets, &resolver)
            .await
            .unwrap();
        assert_eq!(cli.kind, AsrAdapterKind::WhisperCpp);

        assert!(matches!(
            select_with_resolver(&config(AsrAdapterKind::NativeWhisper), &secrets, &resolver).await,
            Err(VidxError::ToolNotFound(_))
        ));
    }

    /// Create files of the right size, without content, so that `preset` counts as cached.
    fn cache_preset(cache: &Path, preset: &str) {
        let (dir, files) = match crate::models::find_onnx_preset(preset) {
            Some(onnx) => (cache.join(preset), onnx.files),
            None => {
                let whisper = crate::models::find_preset(preset).unwrap();
                (cache.to_path_buf(), std::slice::from_ref(&whisper.file))
            }
        };
        std::fs::create_dir_all(&dir).unwrap();
        for file in files {
            let target = std::fs::File::create(dir.join(file.name)).unwrap();
            target.set_len(file.size).unwrap();
        }
    }

    async fn select(
        config: &AsrConfig,
        resolver: &ModelResolver,
    ) -> Result<AsrAdapterKind, VidxError> {
        select_with_resolver(config, &SecretsConfig::default(), resolver)
            .await
            .map(|selected| selected.kind)
    }

    // Sparse files stand in for the inventory only. Loading a preset requires real weights.
    async fn planned_model(config: &AsrConfig, resolver: &ModelResolver) -> String {
        let Plan::InProcess { model, .. } = plan(config, resolver).await.unwrap() else {
            panic!("expected an in-process model");
        };
        model
    }

    #[tokio::test]
    async fn test_auto_prefers_cached_engines_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let mut config = config(AsrAdapterKind::Auto);
        config.model = AsrConfig::default().model;
        config.language = "en".to_string();

        for name in ["base.en", "parakeet-tdt-0.6b-v3", "cohere-transcribe-2.0"] {
            cache_preset(dir.path(), name);
            assert_eq!(planned_model(&config, &resolver).await, name);
        }

        config.model = "base.en".to_string();
        assert_eq!(planned_model(&config, &resolver).await, "base.en");
    }

    #[tokio::test]
    async fn test_auto_skips_cached_engines_that_lack_the_language() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let mut config = config(AsrAdapterKind::Auto);
        config.model = AsrConfig::default().model;
        cache_preset(dir.path(), "parakeet-tdt-0.6b-v3");
        cache_preset(dir.path(), "base.en");

        config.language = "ja".to_string();
        assert!(matches!(
            plan(&config, &resolver).await,
            Err(VidxError::ToolNotFound(_))
        ));

        cache_preset(dir.path(), "small");
        assert_eq!(planned_model(&config, &resolver).await, "small");
        config.language = "sv-SE".to_string();
        assert_eq!(
            planned_model(&config, &resolver).await,
            "parakeet-tdt-0.6b-v3"
        );
    }

    #[tokio::test]
    async fn test_auto_downloads_configured_model_when_nothing_is_cached() {
        use vidx_core::testutil::{MockResponse, MockServer};

        let server = MockServer::start(vec![MockResponse::bytes(200, b"onnx".to_vec())]).await;
        let dir = tempfile::tempdir().unwrap();
        let resolver =
            ModelResolver::new(dir.path().to_path_buf(), true).with_endpoint(&server.base_url);
        let mut config = config(AsrAdapterKind::Auto);
        config.model = AsrConfig::default().model;
        config.auto_download = true;

        // The mock cannot serve the real weights; what matters is which model is fetched.
        let error = select(&config, &resolver).await.unwrap_err();
        assert!(error.to_string().contains("wrong size"), "{error}");
        let requests = server.requests();
        assert!(requests[0].path.contains("/cohere-transcribe-2.0-nano/"));
    }

    #[tokio::test]
    async fn test_explicit_adapter_replaces_model_of_another_engine() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let mut native = config(AsrAdapterKind::NativeWhisper);
        native.model = AsrConfig::default().model;
        assert_eq!(
            planned_model(&native, &resolver).await,
            "large-v3-turbo-q5_0"
        );
        assert_eq!(
            planned_model(&config(AsrAdapterKind::Cohere), &resolver).await,
            "cohere-transcribe-2.0-nano"
        );
    }

    #[tokio::test]
    async fn test_multitalker_needs_its_diarization_model() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        let mut config = config(AsrAdapterKind::MultitalkerTdt);
        for file in [
            "vocab.txt",
            "encoder-model.onnx",
            "decoder_joint-model.onnx",
        ] {
            std::fs::write(dir.path().join(file), b"fixture").unwrap();
        }
        config.model = dir.path().to_string_lossy().into_owned();
        let graph = dir.path().join("diarization.onnx");
        config.diarize_model = graph.to_string_lossy().into_owned();
        assert!(matches!(
            select(&config, &resolver).await,
            Err(VidxError::ToolNotFound(_))
        ));
        std::fs::write(graph, b"fixture").unwrap();
        assert_eq!(
            select(&config, &resolver).await.unwrap(),
            AsrAdapterKind::MultitalkerTdt
        );
    }

    #[tokio::test]
    async fn test_invalid_language_mode_and_model_role_are_config_errors() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        cache_preset(dir.path(), "cohere-transcribe-2.0-nano");

        let mut tdt = config(AsrAdapterKind::ParakeetTdt);
        tdt.language = "ja".to_string();
        let mut mode = config(AsrAdapterKind::Cohere);
        mode.transcript_mode = "tidy".to_string();
        let mut role = config(AsrAdapterKind::Auto);
        role.model = "nemotron-3-diarization".to_string();
        let mut multitalker = config(AsrAdapterKind::Auto);
        multitalker.model = "multitalker-tdt-0.6b-v3".to_string();
        multitalker.diarize = false;
        for invalid in [tdt, mode, role, multitalker] {
            assert!(matches!(
                select(&invalid, &resolver).await,
                Err(VidxError::Config(_))
            ));
        }
    }

    #[test]
    fn test_model_family_recognizes_onnx_directories() {
        let dir = tempfile::tempdir().unwrap();
        let spec = dir.path().to_string_lossy().to_string();
        assert_eq!(model_family(&spec).unwrap(), ModelFamily::Whisper);
        std::fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
        assert_eq!(model_family(&spec).unwrap(), ModelFamily::Cohere);
        std::fs::write(dir.path().join("vocab.txt"), b"").unwrap();
        assert_eq!(model_family(&spec).unwrap(), ModelFamily::ParakeetTdt);
    }

    async fn readiness(config: &AsrConfig, cache: &Path) -> Result<String, String> {
        asr_readiness(config, &SecretsConfig::default(), cache).await
    }

    #[tokio::test]
    async fn test_readiness_ignores_cached_models_of_other_engines() {
        let dir = tempfile::tempdir().unwrap();
        cache_preset(dir.path(), "small");
        cache_preset(dir.path(), "multitalker-tdt-0.6b-v3");

        for (adapter, needed) in [
            (AsrAdapterKind::Cohere, "cohere-transcribe-2.0-nano"),
            (AsrAdapterKind::ParakeetTdt, "parakeet-tdt-0.6b-v3"),
            (AsrAdapterKind::MultitalkerTdt, "nemotron-3-diarization"),
            (AsrAdapterKind::NativeWhisper, "base.en"),
        ] {
            let mut config = config(adapter);
            let problem = readiness(&config, dir.path()).await.unwrap_err();
            assert!(
                problem.contains(&format!("vidx models pull {needed}")),
                "{problem}"
            );

            config.auto_download = true;
            let detail = readiness(&config, dir.path()).await.unwrap();
            assert_eq!(detail, format!("'{needed}' is downloaded on first use"));

            config.auto_download = false;
            cache_preset(dir.path(), needed);
            assert!(readiness(&config, dir.path()).await.is_ok());
        }
    }

    #[tokio::test]
    async fn test_readiness_agrees_with_selection() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            "vocab.txt",
            "encoder-model.onnx",
            "decoder_joint-model.onnx",
        ] {
            std::fs::write(dir.path().join(file), b"fixture").unwrap();
        }
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        for adapter in [
            AsrAdapterKind::Auto,
            AsrAdapterKind::Cohere,
            AsrAdapterKind::ParakeetTdt,
            AsrAdapterKind::NativeWhisper,
        ] {
            for language in ["auto", "en", "ja"] {
                let mut config = config(adapter);
                config.model = dir.path().to_string_lossy().into_owned();
                config.language = language.to_string();
                assert_eq!(
                    readiness(&config, dir.path()).await.is_ok(),
                    select(&config, &resolver).await.is_ok(),
                    "{adapter:?} {language}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_readiness_checks_model_paths() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("my-model");
        let mut config = config(AsrAdapterKind::Cohere);
        config.model = model.to_string_lossy().to_string();
        config.auto_download = true;
        let problem = readiness(&config, dir.path()).await.unwrap_err();
        assert!(problem.contains("model not found"), "{problem}");

        std::fs::create_dir(&model).unwrap();
        let resolver = ModelResolver::new(dir.path().to_path_buf(), false);
        for (adapter, files) in [
            (
                AsrAdapterKind::Cohere,
                [
                    "tokenizer.json",
                    "encoder_model_quantized.onnx",
                    "decoder_model_merged_quantized.onnx",
                ],
            ),
            (
                AsrAdapterKind::ParakeetTdt,
                [
                    "vocab.txt",
                    "encoder-model.onnx",
                    "decoder_joint-model.onnx",
                ],
            ),
        ] {
            config.adapter = adapter;
            // Graphs of something else do not make the directory usable.
            std::fs::write(model.join("encoder.onnx"), b"x").unwrap();
            for file in files {
                let problem = readiness(&config, dir.path()).await.unwrap_err();
                assert!(problem.contains(file), "{problem}");
                let error = select(&config, &resolver).await.unwrap_err();
                assert!(error.to_string().contains(file), "{error}");
                std::fs::write(model.join(file), b"x").unwrap();
            }
            assert!(readiness(&config, dir.path()).await.is_ok());
            assert_eq!(select(&config, &resolver).await.unwrap(), adapter);
        }

        config.adapter = AsrAdapterKind::NativeWhisper;
        assert!(readiness(&config, dir.path()).await.is_err());
    }

    #[tokio::test]
    async fn test_readiness_of_remote_api_needs_its_key() {
        let dir = tempfile::tempdir().unwrap();
        cache_preset(dir.path(), "small");
        let mut config = config(AsrAdapterKind::OpenaiCompatible);
        let problem = readiness(&config, dir.path()).await.unwrap_err();
        assert!(problem.contains("is not set"), "{problem}");

        config.api_base_url = "http://127.0.0.1:8000/v1".to_string();
        assert!(readiness(&config, dir.path()).await.is_ok());
        config.api_key_env = "VIDX_TEST_ASR_KEY_THAT_IS_NOT_SET".to_string();
        let problem = readiness(&config, dir.path()).await.unwrap_err();
        assert!(problem.contains("VIDX_TEST_ASR_KEY_THAT_IS_NOT_SET"));
    }

    #[tokio::test]
    async fn test_readiness_of_whisper_cli_needs_binary_and_model() {
        let dir = tempfile::tempdir().unwrap();
        cache_preset(dir.path(), "small");
        let mut config = config(AsrAdapterKind::WhisperCpp);
        assert!(readiness(&config, dir.path()).await.is_err());
        // Any program that exits cleanly stands in for the binary.
        config.whisper_cpp.binary_path = "true".to_string();
        config.whisper_cpp.model_path = dir.path().join("none.bin").to_string_lossy().to_string();
        let problem = readiness(&config, dir.path()).await.unwrap_err();
        assert!(problem.contains("model not found"), "{problem}");
    }
}
