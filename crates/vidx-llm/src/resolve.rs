//! Build an [`LlmClient`] from `[llm]` configuration.

use std::path::PathBuf;
use std::time::Duration;
use vidx_core::config::{CloudProvider, LlmConfig, SecretsConfig};
use vidx_core::{LlmAdapterKind, VidxError};

use crate::client::{
    ANTHROPIC_DEFAULT_BASE_URL, ANTHROPIC_DEFAULT_MODEL, CODEX_DEFAULT_MODEL, LlmClient,
    LlmClientConfig, LlmProvider, OLLAMA_DEFAULT_BASE_URL, OPENAI_DEFAULT_BASE_URL,
    list_openai_compatible_models,
};
use crate::codex_cli::find_codex_binary;

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Resolve the configured LLM.
///
/// Returns `Ok(None)` when heuristics should be used (explicit `heuristic`, or `auto`
/// with neither an Anthropic key nor a reachable local server). `auto` only considers
/// Anthropic when `llm.base_url` is empty or Anthropic's own. Explicit adapters that
/// cannot be constructed return an error so misconfiguration is not silently masked.
pub async fn resolve_llm_client(
    config: &LlmConfig,
    secrets: &SecretsConfig,
) -> Result<Option<LlmClient>, VidxError> {
    match config.adapter {
        LlmAdapterKind::Heuristic => Ok(None),
        LlmAdapterKind::Anthropic => anthropic_client(config, secrets).map(Some),
        LlmAdapterKind::Codex => codex_client(config, secrets, None).map(Some),
        LlmAdapterKind::CodexApi => {
            codex_client(config, secrets, Some(LlmProvider::OpenAiResponses)).map(Some)
        }
        LlmAdapterKind::CodexCli => {
            codex_client(config, secrets, Some(LlmProvider::CodexCli)).map(Some)
        }
        LlmAdapterKind::OpenaiCompatible => {
            openai_compatible_client(config, secrets, OPENAI_DEFAULT_BASE_URL)
                .await
                .map(Some)
        }
        LlmAdapterKind::Ollama => {
            openai_compatible_client(config, secrets, OLLAMA_DEFAULT_BASE_URL)
                .await
                .map(Some)
        }
        LlmAdapterKind::Auto => {
            // A configured URL says where the transcript may go; a key that happens to be
            // set must not redirect it.
            let for_anthropic = config.base_url.trim().is_empty()
                || CloudProvider::of_url(&config.base_url) == Some(CloudProvider::Anthropic);
            if for_anthropic && secrets.anthropic_api_key.is_some() {
                return anthropic_client(config, secrets).map(Some);
            }
            let base_url = base_url_or(config, OLLAMA_DEFAULT_BASE_URL);
            let api_key = secrets.api_key_for(&base_url, &config.api_key_env);
            match list_openai_compatible_models(&base_url, api_key.as_deref(), PROBE_TIMEOUT).await
            {
                Ok(models) if !models.is_empty() => {
                    let model = if config.model.trim().is_empty() {
                        models[0].clone()
                    } else {
                        config.model.clone()
                    };
                    LlmClient::new(client_config(
                        config,
                        LlmProvider::OpenAiCompatible,
                        base_url,
                        model,
                        api_key,
                    ))
                    .map(Some)
                }
                _ => Ok(None),
            }
        }
    }
}

/// How Codex is reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexBackend {
    /// Responses API with this key.
    Api { api_key: String },
    /// `codex exec` with this executable.
    Cli { binary: PathBuf },
}

/// Pick the Codex backend: the API when `api_key` is set, else the installed CLI.
///
/// `required` restricts the choice to one provider. `find_binary` is only consulted when
/// the CLI is a candidate. The error names what is missing.
pub fn resolve_codex_backend(
    api_key: Option<String>,
    required: Option<LlmProvider>,
    find_binary: impl FnOnce() -> Option<PathBuf>,
) -> Result<CodexBackend, String> {
    if required != Some(LlmProvider::CodexCli) {
        if let Some(api_key) = api_key {
            return Ok(CodexBackend::Api { api_key });
        }
        if required == Some(LlmProvider::OpenAiResponses) {
            return Err("codex_api requires CODEX_API_KEY or OPENAI_API_KEY to be set".to_string());
        }
    }
    find_binary()
        .map(|binary| CodexBackend::Cli { binary })
        .ok_or_else(|| match required {
            Some(_) => "codex_cli requires the codex executable on PATH".to_string(),
            None => "codex requires CODEX_API_KEY or OPENAI_API_KEY to be set, or the codex \
                     executable on PATH"
                .to_string(),
        })
}

/// API key for a Codex adapter talking to `base_url`, or `None` to use the CLI.
///
/// A custom URL without its own key is an error: the implicit key belongs to OpenAI, and
/// falling back to the CLI would send the data somewhere else than configured.
/// `key_setting` is the config key to name in that error.
pub fn codex_api_key(
    secrets: &SecretsConfig,
    base_url: &str,
    key_env: &str,
    key_setting: &str,
    required: Option<LlmProvider>,
) -> Result<Option<String>, String> {
    let api_key = secrets.codex_api_key_for(base_url, key_env);
    let is_openai = CloudProvider::of_url(base_url) == Some(CloudProvider::OpenAi);
    if api_key.is_none() && !is_openai && required != Some(LlmProvider::CodexCli) {
        return Err(missing_key_for_url(base_url, key_env, key_setting));
    }
    Ok(api_key)
}

/// Message for a custom URL that implicit cloud keys are not sent to.
pub fn missing_key_for_url(base_url: &str, key_env: &str, key_setting: &str) -> String {
    if key_env.trim().is_empty() {
        format!(
            "{base_url} is not the provider's own https address, so {key_setting} must name \
             the environment variable holding its API key"
        )
    } else {
        format!("{key_setting} names {}, which is not set", key_env.trim())
    }
}

fn codex_client(
    config: &LlmConfig,
    secrets: &SecretsConfig,
    required: Option<LlmProvider>,
) -> Result<LlmClient, VidxError> {
    let base_url = base_url_or(config, OPENAI_DEFAULT_BASE_URL);
    let model = config.model.trim().to_string();
    match codex_api_key(
        secrets,
        &base_url,
        &config.api_key_env,
        "llm.api_key_env",
        required,
    )
    .and_then(|api_key| resolve_codex_backend(api_key, required, find_codex_binary))
    .map_err(|e| VidxError::Llm(format!("llm.adapter: {e}")))?
    {
        CodexBackend::Api { api_key } => LlmClient::new(client_config(
            config,
            LlmProvider::OpenAiResponses,
            base_url,
            if model.is_empty() {
                CODEX_DEFAULT_MODEL.to_string()
            } else {
                model
            },
            Some(api_key),
        )),
        CodexBackend::Cli { binary } => LlmClient::new(LlmClientConfig {
            codex_binary: binary,
            ..client_config(config, LlmProvider::CodexCli, String::new(), model, None)
        }),
    }
}

fn anthropic_client(config: &LlmConfig, secrets: &SecretsConfig) -> Result<LlmClient, VidxError> {
    let base_url = base_url_or(config, ANTHROPIC_DEFAULT_BASE_URL);
    let api_key = secrets
        .api_key_for(&base_url, &config.api_key_env)
        .ok_or_else(|| {
            let problem = if CloudProvider::of_url(&base_url) == Some(CloudProvider::Anthropic)
                && config.api_key_env.trim().is_empty()
            {
                format!("{} is not set", secrets.anthropic_api_key_env)
            } else {
                missing_key_for_url(&base_url, &config.api_key_env, "llm.api_key_env")
            };
            VidxError::Llm(format!("llm.adapter = \"anthropic\": {problem}"))
        })?;
    let model = if config.model.trim().is_empty() {
        ANTHROPIC_DEFAULT_MODEL.to_string()
    } else {
        config.model.clone()
    };
    LlmClient::new(client_config(
        config,
        LlmProvider::Anthropic,
        base_url,
        model,
        Some(api_key),
    ))
}

async fn openai_compatible_client(
    config: &LlmConfig,
    secrets: &SecretsConfig,
    default_base_url: &str,
) -> Result<LlmClient, VidxError> {
    let base_url = base_url_or(config, default_base_url);
    let api_key = secrets.api_key_for(&base_url, &config.api_key_env);
    let model = if config.model.trim().is_empty() {
        list_openai_compatible_models(&base_url, api_key.as_deref(), PROBE_TIMEOUT)
            .await?
            .into_iter()
            .next()
            .ok_or_else(|| {
                VidxError::Llm(format!(
                    "llm.model is empty and {base_url} serves no models"
                ))
            })?
    } else {
        config.model.clone()
    };
    LlmClient::new(client_config(
        config,
        LlmProvider::OpenAiCompatible,
        base_url,
        model,
        api_key,
    ))
}

fn base_url_or(config: &LlmConfig, default: &str) -> String {
    if config.base_url.trim().is_empty() {
        default.to_string()
    } else {
        config.base_url.trim().to_string()
    }
}

fn client_config(
    config: &LlmConfig,
    provider: LlmProvider,
    base_url: String,
    model: String,
    api_key: Option<String>,
) -> LlmClientConfig {
    LlmClientConfig {
        provider,
        base_url,
        model,
        api_key,
        timeout: Duration::from_secs(config.timeout_sec.max(1)),
        retry_max: config.retry_max,
        retry_backoff: Duration::from_millis(config.retry_backoff_ms),
        max_concurrency: config.max_concurrency,
        max_tokens: config.max_tokens,
        reasoning_effort: Some(config.reasoning_effort.trim().to_string())
            .filter(|effort| !effort.is_empty()),
        codex_binary: PathBuf::from("codex"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn secrets(anthropic: Option<&str>) -> SecretsConfig {
        SecretsConfig {
            anthropic_api_key: anthropic.map(str::to_string),
            ..SecretsConfig::default()
        }
    }

    #[test]
    fn test_codex_backend_prefers_key_then_binary() {
        let key = || Some("sk-codex".to_string());
        let binary = || Some(PathBuf::from("/bin/codex"));
        let api = CodexBackend::Api {
            api_key: "sk-codex".to_string(),
        };
        let cli = CodexBackend::Cli {
            binary: PathBuf::from("/bin/codex"),
        };
        let responses = Some(LlmProvider::OpenAiResponses);
        let codex_cli = Some(LlmProvider::CodexCli);

        assert_eq!(resolve_codex_backend(key(), None, binary), Ok(api.clone()));
        assert_eq!(resolve_codex_backend(None, None, binary), Ok(cli.clone()));
        assert!(resolve_codex_backend(None, None, || None).is_err());

        assert_eq!(resolve_codex_backend(key(), responses, binary), Ok(api));
        assert!(resolve_codex_backend(None, responses, binary).is_err());
        assert_eq!(resolve_codex_backend(key(), codex_cli, binary), Ok(cli));
        assert!(resolve_codex_backend(key(), codex_cli, || None).is_err());
    }

    #[tokio::test]
    async fn test_codex_adapter_with_key_calls_responses_api_with_configured_effort() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"output": [{"type": "message", "content": [
                {"type": "output_text", "text": "{\"ok\": true}"}
            ]}]}),
        )])
        .await;
        unsafe { std::env::set_var("VIDX_TEST_LLM_CODEX_KEY", "sk-codex") };
        let config = LlmConfig {
            adapter: LlmAdapterKind::Codex,
            base_url: format!("{}/v1", server.base_url),
            api_key_env: "VIDX_TEST_LLM_CODEX_KEY".to_string(),
            ..LlmConfig::default()
        };
        let secrets = SecretsConfig::default();

        let client = resolve_llm_client(&config, &secrets)
            .await
            .unwrap()
            .unwrap();
        let value = client.call_with_json_mode("sys", "user").await.unwrap();

        assert_eq!(client.provider(), LlmProvider::OpenAiResponses);
        assert_eq!(client.model(), CODEX_DEFAULT_MODEL);
        assert_eq!(value["ok"], true);
        let request = &server.requests()[0];
        assert_eq!(request.path, "/v1/responses");
        assert_eq!(request.header("authorization"), Some("Bearer sk-codex"));
        assert_eq!(request.json()["reasoning"]["effort"], "medium");
    }

    #[tokio::test]
    async fn test_explicit_codex_api_without_key_is_an_error() {
        let config = LlmConfig {
            adapter: LlmAdapterKind::CodexApi,
            ..LlmConfig::default()
        };
        let secrets = SecretsConfig::default();
        assert!(resolve_llm_client(&config, &secrets).await.is_err());
    }

    #[tokio::test]
    async fn test_heuristic_adapter_resolves_to_none() {
        let config = LlmConfig {
            adapter: LlmAdapterKind::Heuristic,
            ..LlmConfig::default()
        };
        assert!(
            resolve_llm_client(&config, &secrets(Some("k")))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_auto_prefers_anthropic_when_key_present() {
        let config = LlmConfig::default();
        let client = resolve_llm_client(&config, &secrets(Some("k")))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(client.provider(), LlmProvider::Anthropic);
        assert_eq!(client.model(), ANTHROPIC_DEFAULT_MODEL);
    }

    #[tokio::test]
    async fn test_auto_uses_reachable_local_server_and_discovers_model() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"data": [{"id": "qwen3:8b"}]}),
        )])
        .await;
        let config = LlmConfig {
            base_url: server.base_url.clone(),
            ..LlmConfig::default()
        };
        let client = resolve_llm_client(&config, &secrets(None))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(client.provider(), LlmProvider::OpenAiCompatible);
        assert_eq!(client.model(), "qwen3:8b");
    }

    #[tokio::test]
    async fn test_auto_falls_back_to_heuristics_when_nothing_reachable() {
        let config = LlmConfig {
            base_url: "http://127.0.0.1:9/v1".to_string(),
            ..LlmConfig::default()
        };
        assert!(
            resolve_llm_client(&config, &secrets(None))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_explicit_anthropic_without_key_is_an_error() {
        let config = LlmConfig {
            adapter: LlmAdapterKind::Anthropic,
            ..LlmConfig::default()
        };
        assert!(resolve_llm_client(&config, &secrets(None)).await.is_err());
    }

    #[tokio::test]
    async fn test_explicit_openai_compatible_uses_configured_model_without_probe() {
        let config = LlmConfig {
            adapter: LlmAdapterKind::OpenaiCompatible,
            base_url: "http://127.0.0.1:9/v1".to_string(),
            model: "gpt-test".to_string(),
            ..LlmConfig::default()
        };
        let client = resolve_llm_client(&config, &secrets(None))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(client.model(), "gpt-test");
    }

    fn all_secrets() -> SecretsConfig {
        SecretsConfig {
            anthropic_api_key: Some("sk-ant".to_string()),
            openai_api_key: Some("sk-openai".to_string()),
            groq_api_key: Some("gsk".to_string()),
            codex_api_key: Some("sk-codex".to_string()),
            ..SecretsConfig::default()
        }
    }

    #[tokio::test]
    async fn test_implicit_cloud_keys_are_refused_for_foreign_and_plain_http_urls() {
        for (adapter, base_url) in [
            (LlmAdapterKind::Anthropic, "https://proxy.example"),
            (LlmAdapterKind::Anthropic, "http://api.anthropic.com"),
            (LlmAdapterKind::Codex, "https://proxy.example/v1"),
            (LlmAdapterKind::CodexApi, "https://proxy.example/v1"),
            (LlmAdapterKind::CodexApi, "http://api.openai.com/v1"),
        ] {
            let config = LlmConfig {
                adapter,
                base_url: base_url.to_string(),
                ..LlmConfig::default()
            };
            let error = resolve_llm_client(&config, &all_secrets())
                .await
                .err()
                .unwrap_or_else(|| panic!("{adapter:?} {base_url} got a key"));
            assert!(error.to_string().contains("api_key_env"), "{error}");
        }
    }

    #[tokio::test]
    async fn test_auto_with_explicit_base_url_is_not_redirected_to_anthropic() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"data": [{"id": "local-model"}]}),
        )])
        .await;
        let config = LlmConfig {
            base_url: format!("{}/v1", server.base_url),
            ..LlmConfig::default()
        };

        let client = resolve_llm_client(&config, &all_secrets())
            .await
            .unwrap()
            .unwrap();

        assert_eq!(client.provider(), LlmProvider::OpenAiCompatible);
        assert_eq!(client.model(), "local-model");
        let request = &server.requests()[0];
        assert!(request.header("authorization").is_none());
        assert!(request.header("x-api-key").is_none());

        let unreachable = LlmConfig {
            base_url: "http://127.0.0.1:9/v1".to_string(),
            ..LlmConfig::default()
        };
        assert!(
            resolve_llm_client(&unreachable, &all_secrets())
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_auto_uses_anthropic_for_its_own_explicit_origin() {
        let config = LlmConfig {
            base_url: "https://api.anthropic.com".to_string(),
            ..LlmConfig::default()
        };
        let client = resolve_llm_client(&config, &all_secrets())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(client.provider(), LlmProvider::Anthropic);
    }
}
