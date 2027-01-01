use async_trait::async_trait;
use base64::Engine;
use std::path::{Path, PathBuf};
use std::time::Duration;

use vidx_core::config::{CloudProvider, SecretsConfig, VisionConfig};
use vidx_core::{VidxError, VlmAdapterKind};
use vidx_llm::{
    ANTHROPIC_DEFAULT_BASE_URL, CODEX_DEFAULT_MODEL, CodexBackend, ContentPart, LlmClient,
    LlmClientConfig, LlmProvider, OLLAMA_DEFAULT_BASE_URL, OPENAI_DEFAULT_BASE_URL, codex_api_key,
    find_codex_binary, list_openai_compatible_models, missing_key_for_url, model_is_served,
    resolve_codex_backend,
};

/// System prompt shared by all VLM adapters: factual, retrieval-oriented frame captions.
pub const CAPTION_SYSTEM_PROMPT: &str = "You describe single frames from screen recordings \
and tutorial videos so they can be retrieved by text search. State only what is visible: \
the application or page, open dialogs or menus, highlighted or selected elements, and the \
state the user is in. Quote short on-screen labels verbatim. Do not speculate. \
Answer in 1-3 plain sentences without preamble.";

const CAPTION_USER_PROMPT: &str = "Describe this video frame.";
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const CAPTION_MAX_TOKENS: u32 = 300;
/// The Responses API counts reasoning towards the output limit, so the caption limit alone
/// would be used up before any text is written.
const CODEX_CAPTION_MAX_TOKENS: u32 = 2000;
/// Describing one frame needs little deliberation.
const CODEX_CAPTION_EFFORT: &str = "low";

/// Trait for visual caption adapters (VLM-based).
#[async_trait]
pub trait VlmCaptionAdapter: Send + Sync {
    /// Generate a visual caption for an image.
    async fn caption(&self, image_path: &Path) -> Result<String, VidxError>;

    /// Stable backend name for metadata.
    fn name(&self) -> &'static str;
}

/// Captions via an OpenAI-compatible vision chat endpoint (Ollama, llama-server,
/// vLLM, OpenAI) with the image inlined as a base64 data URL.
pub struct OpenAiCompatibleVlmAdapter {
    client: LlmClient,
}

impl OpenAiCompatibleVlmAdapter {
    /// Create an adapter for `base_url` (ending in `/v1`) and `model`.
    pub fn new(
        base_url: &str,
        model: &str,
        api_key: Option<String>,
        timeout: Duration,
    ) -> Result<Self, VidxError> {
        Ok(Self {
            client: LlmClient::new(vlm_client_config(
                LlmProvider::OpenAiCompatible,
                base_url,
                model,
                api_key,
                timeout,
            ))
            .map_err(to_vision)?,
        })
    }
}

#[async_trait]
impl VlmCaptionAdapter for OpenAiCompatibleVlmAdapter {
    async fn caption(&self, image_path: &Path) -> Result<String, VidxError> {
        caption_with(&self.client, image_path).await
    }

    fn name(&self) -> &'static str {
        "openai_compatible"
    }
}

/// Captions via the Anthropic Messages API with a base64 image block.
pub struct AnthropicVlmAdapter {
    client: LlmClient,
}

impl AnthropicVlmAdapter {
    /// Create an adapter; `base_url` defaults to the public Anthropic API when empty.
    pub fn new(
        api_key: &str,
        model: &str,
        base_url: Option<&str>,
        timeout: Duration,
    ) -> Result<Self, VidxError> {
        Ok(Self {
            client: LlmClient::new(vlm_client_config(
                LlmProvider::Anthropic,
                base_url.unwrap_or(ANTHROPIC_DEFAULT_BASE_URL),
                model,
                Some(api_key.to_string()),
                timeout,
            ))
            .map_err(to_vision)?,
        })
    }
}

#[async_trait]
impl VlmCaptionAdapter for AnthropicVlmAdapter {
    async fn caption(&self, image_path: &Path) -> Result<String, VidxError> {
        caption_with(&self.client, image_path).await
    }

    fn name(&self) -> &'static str {
        "anthropic"
    }
}

/// Captions via Codex: the OpenAI Responses API or a local `codex exec` process.
pub struct CodexVlmAdapter {
    client: LlmClient,
}

impl CodexVlmAdapter {
    /// Create an adapter calling `POST {base_url}/responses`.
    pub fn api(
        base_url: &str,
        model: &str,
        api_key: String,
        timeout: Duration,
    ) -> Result<Self, VidxError> {
        Self::new(vlm_client_config(
            LlmProvider::OpenAiResponses,
            base_url,
            model,
            Some(api_key),
            timeout,
        ))
    }

    /// Create an adapter running the `codex` executable at `binary`; an empty `model` uses
    /// the CLI's configured default.
    pub fn cli(binary: PathBuf, model: &str, timeout: Duration) -> Result<Self, VidxError> {
        Self::new(LlmClientConfig {
            codex_binary: binary,
            ..vlm_client_config(LlmProvider::CodexCli, "", model, None, timeout)
        })
    }

    fn new(config: LlmClientConfig) -> Result<Self, VidxError> {
        let client = LlmClient::new(LlmClientConfig {
            max_tokens: CODEX_CAPTION_MAX_TOKENS,
            reasoning_effort: Some(CODEX_CAPTION_EFFORT.to_string()),
            ..config
        })
        .map_err(to_vision)?;
        Ok(Self { client })
    }
}

#[async_trait]
impl VlmCaptionAdapter for CodexVlmAdapter {
    async fn caption(&self, image_path: &Path) -> Result<String, VidxError> {
        caption_with(&self.client, image_path).await
    }

    fn name(&self) -> &'static str {
        match self.client.provider() {
            LlmProvider::CodexCli => "codex_cli",
            _ => "codex_api",
        }
    }
}

/// A `[vision]` setting, unless it is empty or still the default.
///
/// The defaults point at a local Ollama model; left untouched they mean "not configured"
/// to cloud adapters rather than a server or model those could use.
fn configured(value: &str, default: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty() && value != default).then(|| value.to_string())
}

fn cloud_base_url(config: &VisionConfig, provider_default: &str) -> String {
    configured(&config.vlm_base_url, &VisionConfig::default().vlm_base_url)
        .unwrap_or_else(|| provider_default.to_string())
}

fn codex_vlm_adapter(
    config: &VisionConfig,
    secrets: &SecretsConfig,
    required: Option<LlmProvider>,
    timeout: Duration,
    find_binary: impl FnOnce() -> Option<PathBuf>,
) -> Result<CodexVlmAdapter, VidxError> {
    let base_url = cloud_base_url(config, OPENAI_DEFAULT_BASE_URL);
    let model = configured(&config.vlm_model, &VisionConfig::default().vlm_model);

    match codex_api_key(
        secrets,
        &base_url,
        &config.vlm_api_key_env,
        "vision.vlm_api_key_env",
        required,
    )
    .and_then(|api_key| resolve_codex_backend(api_key, required, find_binary))
    .map_err(|e| VidxError::Vision(format!("vision.vlm_adapter: {e}")))?
    {
        CodexBackend::Api { api_key } => CodexVlmAdapter::api(
            &base_url,
            model.as_deref().unwrap_or(CODEX_DEFAULT_MODEL),
            api_key,
            timeout,
        ),
        CodexBackend::Cli { binary } => {
            CodexVlmAdapter::cli(binary, model.as_deref().unwrap_or_default(), timeout)
        }
    }
}

fn vlm_client_config(
    provider: LlmProvider,
    base_url: &str,
    model: &str,
    api_key: Option<String>,
    timeout: Duration,
) -> LlmClientConfig {
    LlmClientConfig {
        provider,
        base_url: base_url.to_string(),
        model: model.to_string(),
        api_key,
        timeout,
        retry_max: 1,
        retry_backoff: Duration::from_millis(500),
        max_concurrency: 2,
        max_tokens: CAPTION_MAX_TOKENS,
        reasoning_effort: None,
        codex_binary: PathBuf::from("codex"),
    }
}

async fn caption_with(client: &LlmClient, image_path: &Path) -> Result<String, VidxError> {
    let bytes = tokio::fs::read(image_path).await.map_err(|e| {
        VidxError::Vision(format!("Image not found: {} ({e})", image_path.display()))
    })?;
    let parts = [
        ContentPart::Text(CAPTION_USER_PROMPT.to_string()),
        ContentPart::Image {
            media_type: image_media_type(image_path).to_string(),
            data_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        },
    ];
    let text = client
        .complete(CAPTION_SYSTEM_PROMPT, &parts, false)
        .await
        .map_err(to_vision)?;
    let text = text.trim();
    if text.is_empty() {
        return Err(VidxError::Vision(
            "VLM returned an empty caption".to_string(),
        ));
    }
    Ok(text.to_string())
}

fn to_vision(err: VidxError) -> VidxError {
    match err {
        VidxError::Llm(message) => VidxError::Vision(message),
        other => other,
    }
}

/// MIME type for an image path based on its extension.
pub fn image_media_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/jpeg",
    }
}

/// Resolve the configured VLM adapter; `Ok(None)` disables captioning.
///
/// `auto` uses the local OpenAI-compatible server only if it actually serves
/// `vlm_model`, so a missing Ollama model silently disables captions instead of failing
/// every frame. Explicit adapters that cannot be built return an error.
pub async fn resolve_vlm_adapter(
    config: &VisionConfig,
    secrets: &SecretsConfig,
) -> Result<Option<Box<dyn VlmCaptionAdapter>>, VidxError> {
    let timeout = Duration::from_secs(config.vlm_timeout_sec.max(1));
    let base_url = |default: &str| {
        if config.vlm_base_url.trim().is_empty() {
            default.to_string()
        } else {
            config.vlm_base_url.trim().to_string()
        }
    };
    match config.vlm_adapter {
        VlmAdapterKind::None => Ok(None),
        VlmAdapterKind::OpenaiCompatible | VlmAdapterKind::Ollama => {
            let url = base_url(OLLAMA_DEFAULT_BASE_URL);
            let key = secrets.api_key_for(&url, &config.vlm_api_key_env);
            Ok(Some(Box::new(OpenAiCompatibleVlmAdapter::new(
                &url,
                &config.vlm_model,
                key,
                timeout,
            )?)))
        }
        VlmAdapterKind::Anthropic => {
            let url = cloud_base_url(config, ANTHROPIC_DEFAULT_BASE_URL);
            let key = secrets
                .api_key_for(&url, &config.vlm_api_key_env)
                .ok_or_else(|| {
                    let problem = if CloudProvider::of_url(&url) == Some(CloudProvider::Anthropic)
                        && config.vlm_api_key_env.trim().is_empty()
                    {
                        format!("{} is not set", secrets.anthropic_api_key_env)
                    } else {
                        missing_key_for_url(&url, &config.vlm_api_key_env, "vision.vlm_api_key_env")
                    };
                    VidxError::Vision(format!("vision.vlm_adapter = \"anthropic\": {problem}"))
                })?;
            Ok(Some(Box::new(AnthropicVlmAdapter::new(
                &key,
                &config.vlm_model,
                Some(&url),
                timeout,
            )?)))
        }
        VlmAdapterKind::Codex | VlmAdapterKind::CodexApi | VlmAdapterKind::CodexCli => {
            let required = match config.vlm_adapter {
                VlmAdapterKind::CodexApi => Some(LlmProvider::OpenAiResponses),
                VlmAdapterKind::CodexCli => Some(LlmProvider::CodexCli),
                _ => None,
            };
            Ok(Some(Box::new(codex_vlm_adapter(
                config,
                secrets,
                required,
                timeout,
                find_codex_binary,
            )?)))
        }
        VlmAdapterKind::Auto => {
            let url = base_url(OLLAMA_DEFAULT_BASE_URL);
            let key = secrets.api_key_for(&url, &config.vlm_api_key_env);
            match list_openai_compatible_models(&url, key.as_deref(), PROBE_TIMEOUT).await {
                Ok(models) if model_is_served(&models, &config.vlm_model) => Ok(Some(Box::new(
                    OpenAiCompatibleVlmAdapter::new(&url, &config.vlm_model, key, timeout)?,
                ))),
                _ => Ok(None),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn write_image(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("frame.png");
        image::RgbImage::from_pixel(4, 4, image::Rgb([10, 20, 30]))
            .save(&path)
            .unwrap();
        path
    }

    #[tokio::test]
    async fn test_openai_compatible_vlm_sends_base64_image_and_returns_caption() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"choices": [{"message": {"content": " A settings dialog is open. "}}]}),
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let image = write_image(dir.path());
        let adapter = OpenAiCompatibleVlmAdapter::new(
            &format!("{}/v1", server.base_url),
            "qwen3-vl:4b",
            None,
            Duration::from_secs(5),
        )
        .unwrap();

        let caption = adapter.caption(&image).await.unwrap();

        assert_eq!(caption, "A settings dialog is open.");
        let request = &server.requests()[0];
        assert_eq!(request.path, "/v1/chat/completions");
        assert!(request.header("authorization").is_none());
        let body = request.json();
        assert_eq!(body["model"], "qwen3-vl:4b");
        let url = body["messages"][1]["content"][1]["image_url"]["url"]
            .as_str()
            .unwrap();
        let expected =
            base64::engine::general_purpose::STANDARD.encode(std::fs::read(&image).unwrap());
        assert_eq!(url, format!("data:image/png;base64,{expected}"));
    }

    #[tokio::test]
    async fn test_anthropic_vlm_sends_image_block() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"content": [{"type": "text", "text": "Terminal window running kubectl."}]}),
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let image = write_image(dir.path());
        let adapter = AnthropicVlmAdapter::new(
            "key",
            "claude-sonnet-4-6",
            Some(&server.base_url),
            Duration::from_secs(5),
        )
        .unwrap();

        let caption = adapter.caption(&image).await.unwrap();

        assert_eq!(caption, "Terminal window running kubectl.");
        let body = server.requests()[0].json();
        let block = &body["messages"][0]["content"][1];
        assert_eq!(block["type"], "image");
        assert_eq!(block["source"]["media_type"], "image/png");
    }

    #[tokio::test]
    async fn test_codex_api_vlm_posts_input_image_and_ignores_ollama_model_default() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"output": [{"type": "message", "content": [
                {"type": "output_text", "text": "An editor window."}
            ]}]}),
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let image = write_image(dir.path());
        let config = VisionConfig {
            vlm_adapter: VlmAdapterKind::CodexApi,
            vlm_base_url: format!("{}/v1", server.base_url),
            vlm_api_key_env: "VIDX_TEST_VLM_CODEX_KEY".to_string(),
            ..VisionConfig::default()
        };
        unsafe { std::env::set_var("VIDX_TEST_VLM_CODEX_KEY", "sk-codex") };
        let secrets = SecretsConfig::default();

        let adapter = resolve_vlm_adapter(&config, &secrets)
            .await
            .unwrap()
            .unwrap();
        let caption = adapter.caption(&image).await.unwrap();

        assert_eq!(adapter.name(), "codex_api");
        assert_eq!(caption, "An editor window.");
        let request = &server.requests()[0];
        assert_eq!(request.path, "/v1/responses");
        assert_eq!(request.header("authorization"), Some("Bearer sk-codex"));
        let body = request.json();
        assert_eq!(body["model"], CODEX_DEFAULT_MODEL);
        assert_eq!(body["reasoning"]["effort"], "low");
        let part = &body["input"][0]["content"][1];
        assert_eq!(part["type"], "input_image");
        assert!(
            part["image_url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_codex_vlm_falls_back_to_cli_without_key() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let image = write_image(dir.path());
        let binary = dir.path().join("codex");
        std::fs::write(
            &binary,
            "#!/bin/sh\ncat > /dev/null\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    \
             -i) image=\"$2\"; shift ;;\n    -o) out=\"$2\"; shift ;;\n  esac\n  shift\ndone\n\
             cmp -s \"$image\" \"$(dirname \"$0\")/frame.png\" && echo 'A terminal.' > \"$out\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = VisionConfig {
            vlm_adapter: VlmAdapterKind::Codex,
            ..VisionConfig::default()
        };
        let secrets = SecretsConfig {
            codex_api_key: None,
            ..SecretsConfig::default()
        };
        let timeout = Duration::from_secs(20);

        let adapter = codex_vlm_adapter(&config, &secrets, None, timeout, || Some(binary)).unwrap();

        assert_eq!(adapter.name(), "codex_cli");
        assert_eq!(adapter.caption(&image).await.unwrap(), "A terminal.");
        assert!(matches!(
            codex_vlm_adapter(&config, &secrets, None, timeout, || None),
            Err(VidxError::Vision(_))
        ));
    }

    #[tokio::test]
    async fn test_vlm_missing_image_is_vision_error() {
        let adapter = OpenAiCompatibleVlmAdapter::new(
            "http://127.0.0.1:9/v1",
            "m",
            None,
            Duration::from_secs(1),
        )
        .unwrap();
        let result = adapter.caption(Path::new("/nonexistent/image.jpg")).await;
        assert!(matches!(result, Err(VidxError::Vision(_))));
    }

    #[tokio::test]
    async fn test_vlm_server_error_is_reported_not_faked() {
        let server = MockServer::start(vec![MockResponse::json(500, json!({}))]).await;
        let dir = tempfile::tempdir().unwrap();
        let image = write_image(dir.path());
        let adapter =
            OpenAiCompatibleVlmAdapter::new(&server.base_url, "m", None, Duration::from_secs(5))
                .unwrap();
        assert!(matches!(
            adapter.caption(&image).await,
            Err(VidxError::Vision(_))
        ));
    }

    #[tokio::test]
    async fn test_resolve_auto_requires_model_to_be_served() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"data": [{"id": "qwen3-vl:4b"}]}),
        )])
        .await;
        let mut config = VisionConfig {
            vlm_base_url: server.base_url.clone(),
            ..VisionConfig::default()
        };
        let secrets = SecretsConfig::default();

        let adapter = resolve_vlm_adapter(&config, &secrets).await.unwrap();
        assert_eq!(adapter.map(|a| a.name()), Some("openai_compatible"));

        config.vlm_model = "llava:13b".to_string();
        assert!(
            resolve_vlm_adapter(&config, &secrets)
                .await
                .unwrap()
                .is_none()
        );

        config.vlm_base_url = "http://127.0.0.1:9/v1".to_string();
        assert!(
            resolve_vlm_adapter(&config, &secrets)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_resolve_explicit_none_and_keyless_anthropic() {
        let secrets = SecretsConfig::default();
        let none = VisionConfig {
            vlm_adapter: VlmAdapterKind::None,
            ..VisionConfig::default()
        };
        assert!(
            resolve_vlm_adapter(&none, &secrets)
                .await
                .unwrap()
                .is_none()
        );
        let anthropic = VisionConfig {
            vlm_adapter: VlmAdapterKind::Anthropic,
            ..VisionConfig::default()
        };
        assert!(resolve_vlm_adapter(&anthropic, &secrets).await.is_err());
    }

    #[test]
    fn test_image_media_type() {
        assert_eq!(image_media_type(Path::new("a.JPG")), "image/jpeg");
        assert_eq!(image_media_type(Path::new("a.png")), "image/png");
    }

    #[tokio::test]
    async fn test_implicit_cloud_keys_are_refused_for_foreign_and_plain_http_vlm_urls() {
        let secrets = SecretsConfig {
            anthropic_api_key: Some("sk-ant".to_string()),
            openai_api_key: Some("sk-openai".to_string()),
            codex_api_key: Some("sk-codex".to_string()),
            ..SecretsConfig::default()
        };
        for (vlm_adapter, url) in [
            (VlmAdapterKind::Anthropic, "https://proxy.example"),
            (VlmAdapterKind::Anthropic, "http://api.anthropic.com"),
            (VlmAdapterKind::Codex, "https://proxy.example/v1"),
            (VlmAdapterKind::CodexApi, "https://proxy.example/v1"),
            (VlmAdapterKind::CodexApi, "http://api.openai.com/v1"),
        ] {
            let config = VisionConfig {
                vlm_adapter,
                vlm_base_url: url.to_string(),
                ..VisionConfig::default()
            };
            let error = resolve_vlm_adapter(&config, &secrets)
                .await
                .err()
                .unwrap_or_else(|| panic!("{vlm_adapter:?} {url} got a key"));
            assert!(error.to_string().contains("vlm_api_key_env"), "{error}");
        }

        // The untouched Ollama default means "not configured" for cloud adapters.
        for vlm_adapter in [VlmAdapterKind::Anthropic, VlmAdapterKind::CodexApi] {
            let config = VisionConfig {
                vlm_adapter,
                ..VisionConfig::default()
            };
            assert!(
                resolve_vlm_adapter(&config, &secrets)
                    .await
                    .unwrap()
                    .is_some()
            );
        }
    }

    #[tokio::test]
    async fn test_openai_compatible_vlm_sends_no_cloud_key_to_custom_url() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"choices": [{"message": {"content": "A page."}}]}),
        )])
        .await;
        let dir = tempfile::tempdir().unwrap();
        let config = VisionConfig {
            vlm_adapter: VlmAdapterKind::OpenaiCompatible,
            vlm_base_url: format!("{}/v1", server.base_url),
            ..VisionConfig::default()
        };
        let secrets = SecretsConfig {
            anthropic_api_key: Some("sk-ant".to_string()),
            openai_api_key: Some("sk-openai".to_string()),
            ..SecretsConfig::default()
        };
        let adapter = resolve_vlm_adapter(&config, &secrets)
            .await
            .unwrap()
            .unwrap();
        adapter.caption(&write_image(dir.path())).await.unwrap();
        assert!(server.requests()[0].header("authorization").is_none());
    }
}
