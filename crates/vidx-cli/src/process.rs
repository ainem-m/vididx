//! `vidx process` / `vidx watch`: options, config overrides, and launching the pipeline.

use clap::Args;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;
use vidx_asr::models::{ModelSpec, classify_model};
use vidx_asr::{ModelFamily, check_diarization_setting};
use vidx_core::config::{LlmConfig, VisionConfig};
use vidx_core::{
    AsrAdapterKind, Config, FrameDetail, LlmAdapterKind, TimeRange, VidxError, VlmAdapterKind,
};
use vidx_output::VIEWER_FILE;
use vidx_pipeline::{JobContext, Manifest, STAGES, parse_stage, run_pipeline};

/// Options shared by `process` and `watch`.
#[derive(Debug, Args)]
pub struct RunArgs {
    /// Video ID (default: filename without extension)
    #[arg(long)]
    pub video_id: Option<String>,

    /// Force re-processing even if cached
    #[arg(long)]
    pub force: bool,

    /// Output directory
    #[arg(long, short = 'o')]
    pub output: Option<PathBuf>,

    /// Frame detail profile: transcript, efficient, balanced, or complete
    #[arg(long, value_parser = ["transcript", "efficient", "balanced", "complete"])]
    pub detail: Option<String>,

    /// Focus range start (SS, MM:SS, or HH:MM:SS)
    #[arg(long)]
    pub start: Option<String>,

    /// Focus range end (SS, MM:SS, or HH:MM:SS)
    #[arg(long)]
    pub end: Option<String>,

    /// Comma-separated absolute timestamps to pin as visual cue frames
    #[arg(long)]
    pub timestamps: Option<String>,

    /// Use Codex (API key, else the codex CLI) for segmentation, annotation and captions.
    /// Transcript text and screenshots are sent to OpenAI
    #[arg(long)]
    pub codex: bool,

    /// Speech-to-text engine: auto, cohere, parakeet_tdt, multitalker_tdt, native_whisper,
    /// openai_compatible, or whisper_cpp
    #[arg(long, value_name = "ADAPTER", value_parser = parse_asr_adapter)]
    pub asr: Option<AsrAdapterKind>,

    /// Speech-to-text model: preset name (see `vidx models list`), path, or API model name
    #[arg(long)]
    pub model: Option<String>,

    /// Do not label speakers
    #[arg(long)]
    pub no_diarize: bool,

    /// First stage to run (index or name); earlier results are reused
    #[arg(long, value_name = "STAGE", value_parser = parse_stage)]
    pub from: Option<usize>,

    /// Last stage to run (index or name); final outputs need the last stage
    #[arg(long, value_name = "STAGE", value_parser = parse_stage)]
    pub to: Option<usize>,
}

fn parse_asr_adapter(value: &str) -> Result<AsrAdapterKind, String> {
    const ADAPTERS: [AsrAdapterKind; 7] = [
        AsrAdapterKind::Auto,
        AsrAdapterKind::Cohere,
        AsrAdapterKind::ParakeetTdt,
        AsrAdapterKind::MultitalkerTdt,
        AsrAdapterKind::NativeWhisper,
        AsrAdapterKind::OpenaiCompatible,
        AsrAdapterKind::WhisperCpp,
    ];
    let wanted = value.trim().to_ascii_lowercase().replace('-', "_");
    ADAPTERS
        .into_iter()
        .find(|adapter| adapter.as_str() == wanted)
        .ok_or_else(|| {
            format!(
                "expected one of: {}",
                ADAPTERS.map(AsrAdapterKind::as_str).join(", ")
            )
        })
}

/// Where a run put its results.
#[derive(Debug)]
pub struct RunOutput {
    pub video_id: String,
    pub out_dir: PathBuf,
    /// False when `--to` ended the run before the final outputs.
    pub finished: bool,
}

/// Process `video` with the configured pipeline.
pub async fn run(
    video: &Path,
    args: RunArgs,
    viewing_intent: Option<String>,
) -> anyhow::Result<RunOutput> {
    check_video_exists(video)?;
    // Recorded in the outputs, where a path relative to this working directory is useless.
    let video = std::path::absolute(video)?;
    let video_id = infer_video_id(&video, args.video_id.clone())?;
    let mut config = Config::load(None)?;
    apply_overrides(&mut config, &args)?;
    let time_range = build_time_range(args.start.as_deref(), args.end.as_deref())?;
    let cue_timestamps = parse_timestamps(args.timestamps.as_deref())?;

    let out_dir = args
        .output
        .unwrap_or_else(|| Path::new("output").join(&video_id));
    std::fs::create_dir_all(&out_dir)?;
    let source_hash = vidx_core::hash::sha256_file(&video)?;
    let manifest = open_manifest(
        &out_dir.join("manifest.json"),
        Manifest::new(
            &video_id,
            &video.to_string_lossy(),
            &source_hash,
            &config.config_hash(),
        ),
    );
    let ctx = JobContext {
        video_id: video_id.clone(),
        source_path: video.clone(),
        out_dir: out_dir.clone(),
        config,
        time_range,
        cue_timestamps,
        viewing_intent: viewing_intent
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty()),
        manifest: Arc::new(Mutex::new(manifest)),
        force: args.force,
        from_stage: args.from,
        to_stage: args.to,
    };

    eprintln!("Processing video: {}", video.display());
    run_pipeline(ctx).await?;
    let finished = args.to.is_none_or(|stage| stage + 1 >= STAGES.len());
    if finished {
        eprintln!("✓ Processing complete");
        eprintln!("  viewer: {}", out_dir.join(VIEWER_FILE).display());
    }
    Ok(RunOutput {
        video_id,
        out_dir,
        finished,
    })
}

/// Continue the manifest of an earlier run of the same video, with current metadata.
///
/// Stage records of another video or a changed file describe artifacts that must not be
/// reused, so they are dropped.
fn open_manifest(path: &Path, current: Manifest) -> Manifest {
    if !path.exists() {
        return current;
    }
    match Manifest::load(path) {
        Ok(previous)
            if previous.source_hash == current.source_hash
                && previous.video_id == current.video_id =>
        {
            Manifest {
                stages: previous.stages,
                ..current
            }
        }
        Ok(_) => current,
        Err(err) => {
            eprintln!("warning: ignoring unreadable {}: {err}", path.display());
            current
        }
    }
}

fn apply_overrides(config: &mut Config, args: &RunArgs) -> anyhow::Result<()> {
    apply_detail_override(config, args.detail.as_deref())?;
    if args.codex {
        use_codex(config);
    }
    if let Some(adapter) = args.asr {
        config.asr.adapter = adapter;
    }
    if let Some(model) = &args.model {
        set_asr_model(config, model)?;
    }
    if args.no_diarize {
        config.asr.diarize = false;
    }
    check_diarization_setting(&config.asr)?;
    Ok(())
}

/// Route LLM and VLM work to Codex. Endpoint settings that belong to another provider are
/// reset, settings of an already configured Codex adapter are kept.
fn use_codex(config: &mut Config) {
    if !matches!(
        config.llm.adapter,
        LlmAdapterKind::Codex | LlmAdapterKind::CodexApi | LlmAdapterKind::CodexCli
    ) {
        let defaults = LlmConfig::default();
        config.llm.base_url = defaults.base_url;
        config.llm.model = defaults.model;
        config.llm.api_key_env = defaults.api_key_env;
    }
    if !matches!(
        config.vision.vlm_adapter,
        VlmAdapterKind::Codex | VlmAdapterKind::CodexApi | VlmAdapterKind::CodexCli
    ) {
        let defaults = VisionConfig::default();
        config.vision.vlm_base_url = defaults.vlm_base_url;
        config.vision.vlm_model = defaults.vlm_model;
        config.vision.vlm_api_key_env = defaults.vlm_api_key_env;
    }
    config.llm.adapter = LlmAdapterKind::Codex;
    config.vision.vlm_adapter = VlmAdapterKind::Codex;
}

fn set_asr_model(config: &mut Config, model: &str) -> anyhow::Result<()> {
    let asr = &mut config.asr;
    match asr.adapter {
        AsrAdapterKind::OpenaiCompatible => asr.api_model = model.to_string(),
        AsrAdapterKind::WhisperCpp => asr.whisper_cpp.model_path = model.to_string(),
        _ => {
            let family = match classify_model(model)? {
                ModelSpec::Preset(_) => Some(ModelFamily::Whisper),
                ModelSpec::Onnx(preset) => Some(preset.family),
                ModelSpec::Path(path) if path.exists() => None,
                ModelSpec::Path(path) => {
                    return Err(VidxError::Config(format!(
                        "--model {} does not exist",
                        path.display()
                    ))
                    .into());
                }
            };
            // `auto` prefers any cached model to downloading the one asked for here.
            if asr.adapter == AsrAdapterKind::Auto {
                asr.adapter = match family {
                    Some(ModelFamily::Whisper) => AsrAdapterKind::NativeWhisper,
                    Some(ModelFamily::Cohere) => AsrAdapterKind::Cohere,
                    Some(ModelFamily::ParakeetTdt) => AsrAdapterKind::ParakeetTdt,
                    Some(ModelFamily::MultitalkerTdt) => AsrAdapterKind::MultitalkerTdt,
                    Some(ModelFamily::Diarization) => {
                        return Err(VidxError::Config(format!(
                            "--model {model} is a diarization model, not a speech-to-text model"
                        ))
                        .into());
                    }
                    None => AsrAdapterKind::Auto,
                };
            }
            asr.model = model.to_string();
        }
    }
    Ok(())
}

/// The id names files and directories below the output directory.
fn infer_video_id(video: &Path, video_id: Option<String>) -> anyhow::Result<String> {
    let id = video_id.unwrap_or_else(|| {
        video
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("video")
            .to_string()
    });
    if id.trim().is_empty() || id.contains(['/', '\\']) || id == "." || id == ".." {
        anyhow::bail!("invalid video id '{id}': it must be usable as a file name");
    }
    Ok(id)
}

/// Whether a `watch` source is a URL rather than a path.
pub fn is_url_like(source: &str) -> bool {
    source.contains("://")
}

/// Apply `--detail`.
pub fn apply_detail_override(config: &mut Config, detail: Option<&str>) -> anyhow::Result<()> {
    if let Some(detail) = detail {
        config.frames.detail = detail.parse::<FrameDetail>()?;
    }
    Ok(())
}

fn build_time_range(start: Option<&str>, end: Option<&str>) -> anyhow::Result<Option<TimeRange>> {
    let start_sec = parse_optional_time(start)?;
    let end_sec = parse_optional_time(end)?;

    if start_sec.is_none() && end_sec.is_none() {
        return Ok(None);
    }

    let start_sec = start_sec.unwrap_or(0.0);
    if start_sec < 0.0 {
        anyhow::bail!("--start must be non-negative");
    }
    if let Some(end_sec) = end_sec
        && end_sec <= start_sec
    {
        anyhow::bail!("--end must be greater than --start");
    }

    Ok(Some(TimeRange { start_sec, end_sec }))
}

fn parse_optional_time(value: Option<&str>) -> anyhow::Result<Option<f64>> {
    value.map(parse_time).transpose()
}

fn parse_timestamps(value: Option<&str>) -> anyhow::Result<Vec<f64>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };

    let mut timestamps = value
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(parse_time)
        .collect::<Result<Vec<_>, _>>()?;
    if timestamps.iter().any(|timestamp| *timestamp < 0.0) {
        anyhow::bail!("--timestamps must be non-negative");
    }
    timestamps.sort_by(f64::total_cmp);
    timestamps.dedup();
    Ok(timestamps)
}

fn parse_time(value: &str) -> anyhow::Result<f64> {
    let parts = value.trim().split(':').collect::<Vec<_>>();
    let seconds = match parts.as_slice() {
        [seconds] => seconds.parse::<f64>()?,
        [minutes, seconds] => minutes.parse::<u64>()? as f64 * 60.0 + seconds.parse::<f64>()?,
        [hours, minutes, seconds] => {
            hours.parse::<u64>()? as f64 * 3600.0
                + minutes.parse::<u64>()? as f64 * 60.0
                + seconds.parse::<f64>()?
        }
        _ => anyhow::bail!("Cannot parse time value: {value}"),
    };
    if !seconds.is_finite() {
        anyhow::bail!("Time must be finite: {value}");
    }
    Ok(seconds)
}

/// Fail early with a clear message.
pub fn check_video_exists(path: &Path) -> anyhow::Result<()> {
    if !path.exists() {
        anyhow::bail!("Video file not found: {}", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Harness {
        #[command(flatten)]
        run: RunArgs,
    }

    fn overridden(mut config: Config, args: &[&str]) -> anyhow::Result<Config> {
        let parsed = Harness::try_parse_from(std::iter::once(&"vidx").chain(args))?;
        apply_overrides(&mut config, &parsed.run)?;
        Ok(config)
    }

    #[test]
    fn test_codex_flag_sets_both_adapters_and_drops_foreign_endpoints() {
        let mut config = Config::default();
        config.llm.adapter = LlmAdapterKind::Ollama;
        config.llm.base_url = "http://127.0.0.1:11434/v1".to_string();
        config.llm.model = "qwen3:8b".to_string();
        let config = overridden(config, &["--codex"]).unwrap();
        assert_eq!(config.llm.adapter, LlmAdapterKind::Codex);
        assert_eq!(config.vision.vlm_adapter, VlmAdapterKind::Codex);
        assert!(config.llm.base_url.is_empty() && config.llm.model.is_empty());

        let mut configured = Config::default();
        configured.llm.adapter = LlmAdapterKind::CodexApi;
        configured.llm.model = "my-codex-model".to_string();
        let config = overridden(configured, &["--codex"]).unwrap();
        assert_eq!(config.llm.model, "my-codex-model");
    }

    #[test]
    fn test_asr_model_and_diarize_flags() {
        let config = overridden(
            Config::default(),
            &["--asr", "parakeet-tdt", "--no-diarize"],
        )
        .unwrap();
        assert_eq!(config.asr.adapter, AsrAdapterKind::ParakeetTdt);
        assert!(!config.asr.diarize);

        let config = overridden(Config::default(), &["--model", "kotoba-v2.0-q5_0"]).unwrap();
        assert_eq!(config.asr.adapter, AsrAdapterKind::NativeWhisper);
        assert_eq!(config.asr.model, "kotoba-v2.0-q5_0");

        let config = overridden(
            Config::default(),
            &["--asr", "openai_compatible", "--model", "whisper-large-v3"],
        )
        .unwrap();
        assert_eq!(config.asr.api_model, "whisper-large-v3");

        // Multitalker cannot tell speakers apart without the diarization model.
        for multitalker in [
            ["--asr", "multitalker-tdt", "--no-diarize"],
            ["--model", "multitalker-tdt-0.6b-v3", "--no-diarize"],
        ] {
            let error = overridden(Config::default(), &multitalker).unwrap_err();
            assert!(error.to_string().contains("parakeet_tdt"), "{error}");
            assert!(overridden(Config::default(), &multitalker[..2]).is_ok());
        }

        for rejected in [
            ["--asr", "siri"],
            ["--model", "no-such-preset"],
            ["--model", "/no/such/file.bin"],
            ["--model", "nemotron-3-diarization"],
            ["--from", "99"],
        ] {
            assert!(
                overridden(Config::default(), &rejected).is_err(),
                "{rejected:?}"
            );
        }
    }

    #[test]
    fn test_stage_flags_accept_index_and_name() {
        let parsed =
            Harness::try_parse_from(["vidx", "--from", "asr", "--to", "stage8_normalize"]).unwrap();
        assert_eq!((parsed.run.from, parsed.run.to), (Some(2), Some(8)));
    }

    #[test]
    fn test_open_manifest_keeps_stages_only_for_the_same_source() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("manifest.json");
        let mut earlier = Manifest::new("v", "/old/path.mp4", "sha256:a", "old-config");
        earlier.mark_running("stage0_probe", "h");
        earlier.mark_done("stage0_probe", "x");
        earlier.save(&path).unwrap();

        let same = open_manifest(&path, Manifest::new("v", "/new.mp4", "sha256:a", "config"));
        assert_eq!(same.stages.len(), 1);
        assert_eq!(same.source_path, "/new.mp4");
        assert_eq!(same.config_hash, "config");

        let edited = open_manifest(&path, Manifest::new("v", "/new.mp4", "sha256:b", "config"));
        assert!(edited.stages.is_empty());

        std::fs::write(&path, "{").unwrap();
        let broken = open_manifest(&path, Manifest::new("v", "/new.mp4", "sha256:a", "config"));
        assert!(broken.stages.is_empty());
    }

    #[test]
    fn test_watch_url_guard_and_video_id_inference() {
        assert!(is_url_like("https://example.com/video.mp4"));
        assert!(is_url_like("s3://bucket/video.mp4"));
        assert!(!is_url_like("local/video.mp4"));
        let infer = |id: Option<&str>| {
            infer_video_id(Path::new("/tmp/my-video.mp4"), id.map(str::to_string))
        };
        assert_eq!(infer(None).unwrap(), "my-video");
        assert_eq!(infer(Some("custom")).unwrap(), "custom");
        assert!(infer(Some("../escape")).is_err());
    }

    #[test]
    fn test_apply_detail_override() {
        let mut config = Config::default();
        apply_detail_override(&mut config, Some("efficient")).unwrap();
        assert_eq!(config.frames.detail, FrameDetail::Efficient);
    }

    #[test]
    fn test_parse_time_formats() {
        assert_eq!(parse_time("30").unwrap(), 30.0);
        assert_eq!(parse_time("1:05").unwrap(), 65.0);
        assert_eq!(parse_time("1:02:03").unwrap(), 3723.0);
    }

    #[test]
    fn test_parse_timestamps_sorts_and_dedupes() {
        let timestamps = parse_timestamps(Some("90,30,30,1:05")).unwrap();
        assert_eq!(timestamps, vec![30.0, 65.0, 90.0]);
        assert!(parse_timestamps(Some("1,NaN")).is_err());
        assert!(parse_timestamps(Some("inf")).is_err());
        assert_eq!(parse_timestamps(Some("1,1.001,1")).unwrap(), [1.0, 1.001]);
    }

    #[test]
    fn test_build_time_range_validates_order() {
        let range = build_time_range(Some("1:00"), Some("1:30"))
            .unwrap()
            .expect("range");
        assert_eq!(range.start_sec, 60.0);
        assert_eq!(range.end_sec, Some(90.0));
        assert!(build_time_range(Some("2:00"), Some("1:00")).is_err());
    }
}
