//! `vidx doctor`: which tools, models and services are ready.

use serde::Serialize;
use std::path::Path;
use std::process::Command;
use std::time::Duration;
use vidx_asr::{ModelFamily, asr_readiness, default_model_dir};
use vidx_core::Config;
use vidx_llm::{
    OLLAMA_DEFAULT_BASE_URL, find_codex_binary, list_openai_compatible_models, model_is_served,
};

use crate::models::{CacheState, ModelStatus, model_statuses};

const SERVER_TIMEOUT: Duration = Duration::from_secs(2);

/// Readiness of everything vidx can use.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DoctorReport {
    /// All required checks passed.
    pub ok: bool,
    pub tools: Vec<DoctorCheck>,
    pub models: Vec<DoctorCheck>,
    pub ocr: Vec<DoctorCheck>,
    pub llm: Vec<DoctorCheck>,
    pub env: Vec<DoctorCheck>,
}

/// One thing that is or is not available.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DoctorCheck {
    pub name: String,
    pub target: String,
    pub ok: bool,
    /// Without it, processing cannot work at all; otherwise it only adds quality or choice.
    pub required: bool,
    pub detail: String,
}

impl DoctorCheck {
    fn optional(name: &str, target: &str, result: Result<String, String>) -> Self {
        let ok = result.is_ok();
        Self {
            name: name.to_string(),
            target: target.to_string(),
            ok,
            required: false,
            detail: result.unwrap_or_else(|problem| problem),
        }
    }

    fn required(self) -> Self {
        Self {
            required: true,
            ..self
        }
    }
}

/// Run all checks.
pub async fn build_report(config: &Config) -> anyhow::Result<DoctorReport> {
    let media = &config.media;
    let whisper_cli = &config.asr.whisper_cpp.binary_path;
    let tools = vec![
        check_tool("ffmpeg", &media.ffmpeg_path, "-version").required(),
        check_tool("ffprobe", &media.ffprobe_path, "-version").required(),
        check_tool("whisper-cli", whisper_cli, "--help"),
    ];

    let model_dir = default_model_dir()?;
    let mut models = vec![check_transcription(config, &model_dir).await];
    models.extend(model_statuses(&model_dir).iter().map(check_model));

    let ocr = vec![
        DoctorCheck::optional("apple-vision", "macOS Vision framework", apple_vision()),
        DoctorCheck::optional(
            "windows-ocr",
            "Windows.Media.Ocr",
            if cfg!(target_os = "windows") {
                Ok("built into Windows".to_string())
            } else {
                Err("only available on Windows".to_string())
            },
        ),
        DoctorCheck::optional(
            "tesseract",
            &config.vision.tesseract_path,
            tesseract_languages(&config.vision.tesseract_path, &config.vision.ocr_languages),
        ),
    ];

    let secrets = &config.secrets;
    let env = vec![
        check_key(&secrets.anthropic_api_key_env),
        check_key(&secrets.openai_api_key_env),
        check_key(&secrets.groq_api_key_env),
        check_key(&secrets.codex_api_key_env),
    ];
    Ok(DoctorReport::new(
        tools,
        models,
        ocr,
        check_llms(config).await,
        env,
    ))
}

impl DoctorReport {
    fn new(
        tools: Vec<DoctorCheck>,
        models: Vec<DoctorCheck>,
        ocr: Vec<DoctorCheck>,
        llm: Vec<DoctorCheck>,
        env: Vec<DoctorCheck>,
    ) -> Self {
        let ok = [&tools, &models, &ocr, &llm, &env]
            .into_iter()
            .flatten()
            .all(|check| check.ok || !check.required);
        Self {
            ok,
            tools,
            models,
            ocr,
            llm,
            env,
        }
    }

    /// Human-readable rendering.
    pub fn to_text(&self) -> String {
        let mut lines = vec!["vidx doctor".to_string()];
        for (title, checks) in [
            ("Tools", &self.tools),
            ("Models", &self.models),
            ("OCR", &self.ocr),
            ("LLM / VLM", &self.llm),
            ("Environment", &self.env),
        ] {
            lines.extend([String::new(), format!("{title}:")]);
            lines.extend(checks.iter().map(format_check));
        }
        lines.extend([
            String::new(),
            format!(
                "Overall: {}",
                if self.ok { "ready" } else { "needs attention" }
            ),
            String::new(),
        ]);
        lines.join("\n")
    }
}

fn format_check(check: &DoctorCheck) -> String {
    format!(
        "  {} {} ({}) - {}{}",
        if check.ok { "ok" } else { "missing" },
        check.name,
        check.target,
        check.detail,
        if check.ok || check.required {
            ""
        } else {
            " [optional]"
        }
    )
}

fn check_tool(name: &str, path: &str, probe_arg: &str) -> DoctorCheck {
    let result = match Command::new(path).arg(probe_arg).output() {
        Ok(output) if output.status.success() => Ok("available".to_string()),
        Ok(output) => Err(format!("exited with {}", output.status)),
        Err(err) => Err(err.to_string()),
    };
    DoctorCheck::optional(name, path, result)
}

/// Whether the engine and model that `[asr]` selects can transcribe speech.
async fn check_transcription(config: &Config, model_dir: &Path) -> DoctorCheck {
    let asr = &config.asr;
    let result = asr_readiness(asr, &config.secrets, model_dir).await;
    DoctorCheck::optional("speech-to-text", asr.adapter.as_str(), result).required()
}

fn check_model(status: &ModelStatus) -> DoctorCheck {
    let result = match status.state {
        CacheState::Cached => Ok(format!("cached ({} MB)", status.cached_bytes / 1_000_000)),
        CacheState::Partial => Err("partially downloaded".to_string()),
        CacheState::Missing => Err(format!("not downloaded (~{} MB)", status.download_mb)),
    };
    let target = if status.family == ModelFamily::Diarization {
        "speaker diarization"
    } else {
        "speech-to-text"
    };
    DoctorCheck::optional(status.name, target, result)
}

/// The OCR helper is compiled on first use. `xcode-select` tells whether that will work
/// without popping up the installer dialog that calling `swiftc` would.
fn apple_vision() -> Result<String, String> {
    if !cfg!(target_os = "macos") {
        return Err("only available on macOS".to_string());
    }
    match Command::new("xcode-select").arg("-p").output() {
        Ok(output) if output.status.success() => Ok("available".to_string()),
        _ => Err("needs the Xcode command line tools (xcode-select --install)".to_string()),
    }
}

fn tesseract_languages(binary: &str, wanted: &[String]) -> Result<String, String> {
    let output = Command::new(binary)
        .arg("--list-langs")
        .output()
        .map_err(|err| err.to_string())?;
    // Older tesseract versions print the list on stderr.
    let mut listing = String::from_utf8_lossy(&output.stdout).to_string();
    listing.push_str(&String::from_utf8_lossy(&output.stderr));
    describe_languages(&listing, wanted)
}

fn describe_languages(listing: &str, wanted: &[String]) -> Result<String, String> {
    let installed = listing.lines().map(str::trim).collect::<Vec<_>>();
    let (found, missing): (Vec<_>, Vec<_>) = wanted
        .iter()
        .map(String::as_str)
        .partition(|language| installed.contains(language));
    match (found.is_empty(), missing.is_empty()) {
        (_, true) => Ok(format!("languages: {}", found.join(", "))),
        (false, false) => Ok(format!(
            "languages: {} (not installed: {})",
            found.join(", "),
            missing.join(", ")
        )),
        (true, false) => Err(format!("languages not installed: {}", missing.join(", "))),
    }
}

async fn check_llms(config: &Config) -> Vec<DoctorCheck> {
    let secrets = &config.secrets;
    let codex_api = if secrets.codex_api_key.is_some() {
        Ok("API key set".to_string())
    } else {
        Err(format!(
            "neither {} nor {} is set",
            secrets.codex_api_key_env, secrets.openai_api_key_env
        ))
    };
    let codex_cli = find_codex_binary()
        .map(|path| path.display().to_string())
        .ok_or_else(|| "not found on PATH".to_string());

    let ollama =
        match list_openai_compatible_models(OLLAMA_DEFAULT_BASE_URL, None, SERVER_TIMEOUT).await {
            Ok(served) if served.is_empty() => {
                Err("running, but no model is installed (`ollama pull qwen3-vl:4b`)".to_string())
            }
            Ok(served) => Ok(format!("serves {}", served.join(", "))),
            Err(_) => Err("not running".to_string()),
        };

    let vision = &config.vision;
    let key = secrets.api_key_for(&vision.vlm_base_url, &vision.vlm_api_key_env);
    let vlm =
        match list_openai_compatible_models(&vision.vlm_base_url, key.as_deref(), SERVER_TIMEOUT)
            .await
        {
            Ok(served) if model_is_served(&served, &vision.vlm_model) => {
                Ok(format!("served by {}", vision.vlm_base_url))
            }
            Ok(_) => Err(format!("{} does not serve it", vision.vlm_base_url)),
            Err(_) => Err(format!("{} is not reachable", vision.vlm_base_url)),
        };

    vec![
        DoctorCheck::optional("codex-api", "OpenAI Responses API", codex_api),
        DoctorCheck::optional("codex-cli", "codex", codex_cli),
        DoctorCheck::optional("ollama", OLLAMA_DEFAULT_BASE_URL, ollama),
        check_tool("llama-server", "llama-server", "--version"),
        DoctorCheck::optional("caption-model", &vision.vlm_model, vlm),
    ]
}

/// Only whether the variable is set; its value is never shown.
fn check_key(name: &str) -> DoctorCheck {
    let is_set = std::env::var(name).is_ok_and(|value| !value.trim().is_empty());
    DoctorCheck::optional(
        name,
        name,
        if is_set {
            Ok("set".to_string())
        } else {
            Err("not set".to_string())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::AsrAdapterKind;

    fn sample_report(ffprobe_ok: bool) -> DoctorReport {
        let ffprobe = if ffprobe_ok {
            Ok("available".to_string())
        } else {
            Err("not found".to_string())
        };
        DoctorReport::new(
            vec![
                DoctorCheck::optional("ffmpeg", "ffmpeg", Ok("available".to_string())).required(),
                DoctorCheck::optional("ffprobe", "ffprobe", ffprobe).required(),
                DoctorCheck::optional("whisper-cli", "whisper-cli", Err("not found".to_string())),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![DoctorCheck::optional(
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_API_KEY",
                Err("not set".to_string()),
            )],
        )
    }

    #[test]
    fn test_report_text_lists_sections_and_status() {
        let output = sample_report(false).to_text();

        assert!(output.contains("vidx doctor"));
        assert!(output.contains("ok ffmpeg (ffmpeg) - available"));
        assert!(output.contains("missing ffprobe (ffprobe) - not found\n"));
        assert!(output.contains("missing whisper-cli (whisper-cli) - not found [optional]"));
        assert!(output.contains("Environment:"));
        assert!(output.contains("Overall: needs attention"));
    }

    #[test]
    fn test_report_is_ready_when_only_optional_parts_are_missing() {
        assert!(sample_report(true).ok);
        assert!(!sample_report(false).ok);
    }

    #[test]
    fn test_report_json_is_machine_readable() {
        let json = serde_json::to_value(sample_report(false)).unwrap();

        assert_eq!(json["ok"], false);
        assert_eq!(json["tools"][0]["name"], "ffmpeg");
        assert_eq!(json["tools"][1]["ok"], false);
        assert_eq!(json["tools"][2]["required"], false);
        assert_eq!(json["env"][0]["target"], "ANTHROPIC_API_KEY");
    }

    /// File of the published size, which is what makes the preset count as cached.
    fn cache_small(cache: &Path) {
        let file = vidx_asr::find_preset("small").unwrap().file;
        let target = std::fs::File::create(cache.join(file.name)).unwrap();
        target.set_len(file.size).unwrap();
    }

    #[tokio::test]
    async fn test_check_transcription_depends_on_cache_and_download_policy() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.asr.whisper_cpp.binary_path = "nonexistent_whisper_cli".to_string();
        assert!(check_transcription(&config, dir.path()).await.ok);
        config.asr.auto_download = false;
        let check = check_transcription(&config, dir.path()).await;
        assert!(!check.ok && check.required);
        assert!(check.detail.contains("vidx models pull"));

        cache_small(dir.path());
        let cached = check_transcription(&config, dir.path()).await;
        assert!(cached.ok && cached.detail.contains("small"));
    }

    #[tokio::test]
    async fn test_check_transcription_rejects_an_unrelated_cached_model() {
        let dir = tempfile::tempdir().unwrap();
        cache_small(dir.path());
        let mut config = Config::default();
        config.asr.adapter = AsrAdapterKind::Cohere;
        config.asr.auto_download = false;

        let check = check_transcription(&config, dir.path()).await;

        assert!(!check.ok && check.required);
        assert!(check.detail.contains("cohere-transcribe-2.0-nano"));
    }

    #[test]
    fn test_describe_languages_reports_missing_traineddata() {
        let listing = "List of available languages (2):\neng\nosd\n";
        let wanted = ["jpn".to_string(), "eng".to_string()];
        assert_eq!(
            describe_languages(listing, &wanted).unwrap(),
            "languages: eng (not installed: jpn)"
        );
        assert!(describe_languages(listing, &wanted[..1]).is_err());
    }
}
