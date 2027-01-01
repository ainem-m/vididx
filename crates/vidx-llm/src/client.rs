use reqwest::{Client, StatusCode, redirect};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use vidx_core::VidxError;

use crate::codex_cli;

/// Default Anthropic Messages API base URL.
pub const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
/// Default local Ollama OpenAI-compatible base URL.
pub const OLLAMA_DEFAULT_BASE_URL: &str = "http://127.0.0.1:11434/v1";
/// Default OpenAI API base URL.
pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
/// Responses API model used when none is configured.
pub const CODEX_DEFAULT_MODEL: &str = "gpt-6.2-sol";
/// Anthropic model used when none is configured.
pub const ANTHROPIC_DEFAULT_MODEL: &str = "claude-sonnet-4-6";

const ANTHROPIC_VERSION: &str = "2023-06-01";
const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// Wire protocol spoken by an [`LlmClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmProvider {
    /// `POST {base}/chat/completions` (OpenAI, Groq, Ollama, llama-server, vLLM, ...).
    OpenAiCompatible,
    /// `POST {base}/v1/messages`.
    Anthropic,
    /// `POST {base}/responses` (OpenAI Responses API, used by Codex models).
    OpenAiResponses,
    /// Local `codex exec` process; `base_url` and `api_key` are unused.
    CodexCli,
}

impl LlmProvider {
    /// Stable snake_case name used in artifacts and metadata.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiCompatible => "openai_compatible",
            Self::Anthropic => "anthropic",
            Self::OpenAiResponses => "openai_responses",
            Self::CodexCli => "codex_cli",
        }
    }
}

/// Fully resolved client settings.
#[derive(Debug, Clone)]
pub struct LlmClientConfig {
    pub provider: LlmProvider,
    pub base_url: String,
    /// Model name; may be empty only for [`LlmProvider::CodexCli`], which then uses the
    /// model from the user's Codex configuration.
    pub model: String,
    pub api_key: Option<String>,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Retries after the first attempt for transient failures.
    pub retry_max: usize,
    pub retry_backoff: Duration,
    pub max_concurrency: usize,
    pub max_tokens: u32,
    /// Reasoning effort for [`LlmProvider::OpenAiResponses`]; `None` omits it.
    pub reasoning_effort: Option<String>,
    /// Executable run by [`LlmProvider::CodexCli`].
    pub codex_binary: PathBuf,
}

/// One part of a multimodal user message.
#[derive(Debug, Clone)]
pub enum ContentPart {
    Text(String),
    /// Base64-encoded image with its MIME type (e.g. `image/jpeg`).
    Image {
        media_type: String,
        data_base64: String,
    },
}

/// Provider-agnostic chat client with timeouts, retries, and concurrency control.
pub struct LlmClient {
    config: LlmClientConfig,
    http_client: Client,
    semaphore: Arc<Semaphore>,
}

impl LlmClient {
    /// Create a client from resolved settings.
    pub fn new(config: LlmClientConfig) -> Result<Self, VidxError> {
        if config.model.trim().is_empty() && config.provider != LlmProvider::CodexCli {
            return Err(VidxError::Llm("model name must not be empty".to_string()));
        }
        if config.provider == LlmProvider::Anthropic && config.api_key.is_none() {
            return Err(VidxError::Llm(
                "Anthropic provider requires an API key".to_string(),
            ));
        }
        let http_client = authenticated_http_client(config.timeout)?;
        let semaphore = Arc::new(Semaphore::new(config.max_concurrency.max(1)));
        Ok(Self {
            config,
            http_client,
            semaphore,
        })
    }

    /// Provider protocol of this client.
    pub fn provider(&self) -> LlmProvider {
        self.config.provider
    }

    /// Model name sent with each request.
    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Ask for a JSON object and parse it from the reply.
    pub async fn call_with_json_mode(
        &self,
        system_prompt: &str,
        user_message: &str,
    ) -> Result<Value, VidxError> {
        let text = self
            .complete(
                system_prompt,
                &[ContentPart::Text(user_message.to_string())],
                true,
            )
            .await?;
        extract_json(&text)
    }

    /// Send a (possibly multimodal) user message and return the reply text.
    pub async fn complete(
        &self,
        system_prompt: &str,
        parts: &[ContentPart],
        json_mode: bool,
    ) -> Result<String, VidxError> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| VidxError::Llm("concurrency limiter closed".to_string()))?;

        let mut attempt = 0usize;
        loop {
            match self.send_once(system_prompt, parts, json_mode).await {
                Ok(text) => return Ok(text),
                Err(err) if err.retryable && attempt < self.config.retry_max => {
                    tokio::time::sleep(backoff_delay(self.config.retry_backoff, attempt)).await;
                    attempt += 1;
                }
                Err(err) => return Err(VidxError::Llm(err.message)),
            }
        }
    }

    async fn send_once(
        &self,
        system_prompt: &str,
        parts: &[ContentPart],
        json_mode: bool,
    ) -> Result<String, AttemptError> {
        let (url, body) = match self.config.provider {
            LlmProvider::CodexCli => {
                // The CLI already retries transient API failures itself.
                return codex_cli::run(&self.config, system_prompt, parts, json_mode)
                    .await
                    .map_err(|message| AttemptError {
                        retryable: false,
                        message,
                    });
            }
            LlmProvider::OpenAiResponses => (
                join_url(&self.config.base_url, "responses"),
                responses_request_body(&self.config, system_prompt, parts, json_mode),
            ),
            LlmProvider::OpenAiCompatible => (
                join_url(&self.config.base_url, "chat/completions"),
                openai_request_body(&self.config, system_prompt, parts, json_mode),
            ),
            LlmProvider::Anthropic => (
                join_url(&anthropic_v1_base(&self.config.base_url), "messages"),
                anthropic_request_body(&self.config, system_prompt, parts),
            ),
        };

        let mut request = self.http_client.post(&url).json(&body);
        request = match (self.config.provider, self.config.api_key.as_deref()) {
            (LlmProvider::Anthropic, Some(key)) => request
                .header("x-api-key", key)
                .header("anthropic-version", ANTHROPIC_VERSION),
            (_, Some(key)) => request.bearer_auth(key),
            (_, None) => request,
        };

        let response = request.send().await.map_err(|e| AttemptError {
            retryable: e.is_timeout() || e.is_connect() || e.is_request(),
            message: if e.is_timeout() {
                format!(
                    "request timed out after {}s: {url}",
                    self.config.timeout.as_secs_f64()
                )
            } else {
                format!("HTTP request failed: {e}")
            },
        })?;

        let status = response.status();
        let text = response.text().await.map_err(|e| AttemptError {
            retryable: e.is_timeout(),
            message: format!("failed to read response body: {e}"),
        })?;
        if !status.is_success() {
            return Err(AttemptError {
                retryable: is_retryable_status(status),
                message: format!("API error ({status}): {}", truncate(&text, 500)),
            });
        }

        let body: Value = serde_json::from_str(&text).map_err(|e| AttemptError {
            retryable: false,
            message: format!("response is not JSON: {e}"),
        })?;
        let reply = match self.config.provider {
            LlmProvider::Anthropic => parse_anthropic_reply(&body),
            LlmProvider::OpenAiResponses => parse_responses_reply(&body),
            LlmProvider::OpenAiCompatible | LlmProvider::CodexCli => parse_openai_reply(&body),
        };
        reply.ok_or_else(|| AttemptError {
            retryable: false,
            message: format!("no text in response: {}", truncate(&text, 300)),
        })
    }
}

/// HTTP client for requests that carry credentials.
///
/// Redirects are not followed: reqwest drops `Authorization` when the host changes, but not
/// `x-api-key`, and the request body (transcript, screenshots) is private as well.
fn authenticated_http_client(timeout: Duration) -> Result<Client, VidxError> {
    Client::builder()
        .timeout(timeout)
        .redirect(redirect::Policy::none())
        .build()
        .map_err(|e| VidxError::Llm(format!("failed to build HTTP client: {e}")))
}

struct AttemptError {
    retryable: bool,
    message: String,
}

fn is_retryable_status(status: StatusCode) -> bool {
    status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::REQUEST_TIMEOUT
        || status.is_server_error()
        || status.as_u16() == 529
}

fn backoff_delay(base: Duration, attempt: usize) -> Duration {
    let factor = 1u32 << attempt.min(16) as u32;
    base.saturating_mul(factor).min(MAX_BACKOFF)
}

fn openai_request_body(
    config: &LlmClientConfig,
    system_prompt: &str,
    parts: &[ContentPart],
    json_mode: bool,
) -> Value {
    let content = if let [ContentPart::Text(text)] = parts {
        Value::String(text.clone())
    } else {
        Value::Array(
            parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text(text) => json!({"type": "text", "text": text}),
                    ContentPart::Image {
                        media_type,
                        data_base64,
                    } => json!({
                        "type": "image_url",
                        "image_url": {"url": format!("data:{media_type};base64,{data_base64}")}
                    }),
                })
                .collect(),
        )
    };

    let mut body = json!({
        "model": config.model,
        "max_tokens": config.max_tokens,
        "temperature": 0.0,
        "stream": false,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]
    });
    if json_mode {
        body["response_format"] = json!({"type": "json_object"});
    }
    body
}

fn anthropic_request_body(
    config: &LlmClientConfig,
    system_prompt: &str,
    parts: &[ContentPart],
) -> Value {
    let content = parts
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => json!({"type": "text", "text": text}),
            ContentPart::Image {
                media_type,
                data_base64,
            } => json!({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data_base64}
            }),
        })
        .collect::<Vec<_>>();

    json!({
        "model": config.model,
        "max_tokens": config.max_tokens,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": content}]
    })
}

/// Body of a Responses API call.
///
/// `temperature` is left out because reasoning models reject it, and `store` is off so
/// transcripts and frames are not retained server-side.
fn responses_request_body(
    config: &LlmClientConfig,
    system_prompt: &str,
    parts: &[ContentPart],
    json_mode: bool,
) -> Value {
    let mut content = parts
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => json!({"type": "input_text", "text": text}),
            ContentPart::Image {
                media_type,
                data_base64,
            } => json!({
                "type": "input_image",
                "image_url": format!("data:{media_type};base64,{data_base64}")
            }),
        })
        .collect::<Vec<_>>();
    // `json_object` output is rejected unless the input itself mentions JSON.
    let mentions_json = parts.iter().any(
        |part| matches!(part, ContentPart::Text(text) if text.to_lowercase().contains("json")),
    );
    if json_mode && !mentions_json {
        content.push(json!({"type": "input_text", "text": "Respond with a JSON object."}));
    }

    let mut body = json!({
        "model": config.model,
        "instructions": system_prompt,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": config.max_tokens,
        "store": false,
        "stream": false
    });
    if let Some(effort) = &config.reasoning_effort {
        body["reasoning"] = json!({"effort": effort});
    }
    if json_mode {
        body["text"] = json!({"format": {"type": "json_object"}});
    }
    body
}

fn parse_responses_reply(body: &Value) -> Option<String> {
    let text = body
        .get("output")?
        .as_array()?
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<String>();
    (!text.trim().is_empty()).then(|| text.trim().to_string())
}

fn parse_openai_reply(body: &Value) -> Option<String> {
    let message = body.get("choices")?.get(0)?.get("message")?;
    let content = message.get("content")?;
    let text = match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => return None,
    };
    let text = strip_think_blocks(&text);
    (!text.trim().is_empty()).then(|| text.trim().to_string())
}

fn parse_anthropic_reply(body: &Value) -> Option<String> {
    let text = body
        .get("content")?
        .as_array()?
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");
    (!text.trim().is_empty()).then(|| text.trim().to_string())
}

/// Remove `<think>...</think>` reasoning blocks emitted by local reasoning models.
fn strip_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        match rest[start..].find("</think>") {
            Some(end) => rest = &rest[start + end + "</think>".len()..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Parse a JSON value from model output, tolerating code fences and surrounding prose.
pub fn extract_json(text: &str) -> Result<Value, VidxError> {
    let cleaned = strip_think_blocks(text);
    let trimmed = cleaned.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Ok(value);
    }

    let unfenced = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|rest| rest.trim_end().strip_suffix("```"))
        .map(str::trim);
    if let Some(inner) = unfenced
        && let Ok(value) = serde_json::from_str::<Value>(inner)
    {
        return Ok(value);
    }

    for (open, close) in [('{', '}'), ('[', ']')] {
        if let (Some(start), Some(end)) = (trimmed.find(open), trimmed.rfind(close))
            && end > start
            && let Ok(value) = serde_json::from_str::<Value>(&trimmed[start..=end])
        {
            return Ok(value);
        }
    }

    Err(VidxError::Llm(format!(
        "failed to parse JSON from response: {}",
        truncate(trimmed, 200)
    )))
}

/// List model ids served by an OpenAI-compatible endpoint (`GET {base}/models`).
pub async fn list_openai_compatible_models(
    base_url: &str,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>, VidxError> {
    let client = authenticated_http_client(timeout)?;
    let mut request = client.get(join_url(base_url, "models"));
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .map_err(|e| VidxError::Llm(format!("model listing failed: {e}")))?;
    if !response.status().is_success() {
        return Err(VidxError::Llm(format!(
            "model listing failed ({})",
            response.status()
        )));
    }
    let body: Value = response
        .json()
        .await
        .map_err(|e| VidxError::Llm(format!("model listing is not JSON: {e}")))?;
    Ok(body
        .get("data")
        .and_then(Value::as_array)
        .map(|models| {
            models
                .iter()
                .filter_map(|model| model.get("id").and_then(Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default())
}

/// Whether `wanted` is among `served`, treating Ollama's implicit `:latest` tag as equal.
pub fn model_is_served(served: &[String], wanted: &str) -> bool {
    let normalize = |name: &str| name.strip_suffix(":latest").unwrap_or(name).to_string();
    let wanted = normalize(wanted);
    served.iter().any(|model| normalize(model) == wanted)
}

/// Join a base URL and a relative path with exactly one slash.
pub fn join_url(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

fn anthropic_v1_base(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/v1") {
        base.to_string()
    } else {
        format!("{base}/v1")
    }
}

pub(crate) fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        format!("{}...", text.chars().take(limit).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vidx_core::testutil::{MockResponse, MockServer};

    fn config(provider: LlmProvider, base_url: &str) -> LlmClientConfig {
        LlmClientConfig {
            provider,
            base_url: base_url.to_string(),
            model: "test-model".to_string(),
            api_key: Some("secret".to_string()),
            timeout: Duration::from_secs(5),
            retry_max: 2,
            retry_backoff: Duration::from_millis(1),
            max_concurrency: 2,
            max_tokens: 256,
            reasoning_effort: None,
            codex_binary: PathBuf::from("codex"),
        }
    }

    fn openai_reply(text: &str) -> MockResponse {
        MockResponse::json(
            200,
            json!({"choices": [{"message": {"role": "assistant", "content": text}}]}),
        )
    }

    #[tokio::test]
    async fn test_openai_compatible_json_mode_request_and_parse() {
        let server = MockServer::start(vec![openai_reply("{\"title\": \"Setup\"}")]).await;
        let client = LlmClient::new(config(
            LlmProvider::OpenAiCompatible,
            &format!("{}/v1", server.base_url),
        ))
        .unwrap();

        let value = client.call_with_json_mode("sys", "user").await.unwrap();

        assert_eq!(value["title"], "Setup");
        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].path, "/v1/chat/completions");
        assert_eq!(requests[0].header("authorization"), Some("Bearer secret"));
        let body = requests[0].json();
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["content"], "user");
    }

    #[tokio::test]
    async fn test_anthropic_messages_request_and_parse() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"content": [{"type": "text", "text": "```json\n{\"ok\": true}\n```"}]}),
        )])
        .await;
        let client = LlmClient::new(config(LlmProvider::Anthropic, &server.base_url)).unwrap();

        let value = client.call_with_json_mode("sys", "user").await.unwrap();

        assert_eq!(value["ok"], true);
        let request = &server.requests()[0];
        assert_eq!(request.path, "/v1/messages");
        assert_eq!(request.header("x-api-key"), Some("secret"));
        assert_eq!(request.header("anthropic-version"), Some(ANTHROPIC_VERSION));
        assert_eq!(request.json()["system"], "sys");
    }

    #[tokio::test]
    async fn test_redirects_never_forward_credentials_to_another_origin() {
        for provider in [
            LlmProvider::Anthropic,
            LlmProvider::OpenAiCompatible,
            LlmProvider::OpenAiResponses,
        ] {
            for status in [302, 307] {
                let target = MockServer::start(vec![openai_reply("stolen")]).await;
                let origin = MockServer::start(vec![MockResponse::redirect(
                    status,
                    format!("{}/collect", target.base_url),
                )])
                .await;
                let client = LlmClient::new(config(provider, &origin.base_url)).unwrap();

                let error = client.call_with_json_mode("s", "u").await.unwrap_err();

                assert!(error.to_string().contains(&status.to_string()), "{error}");
                let sent = origin.requests();
                assert_eq!(sent.len(), 1);
                assert!(
                    sent[0].header("x-api-key").is_some()
                        || sent[0].header("authorization").is_some()
                );
                assert!(target.requests().is_empty(), "{provider:?} {status}");
            }
        }
    }

    #[tokio::test]
    async fn test_model_listing_does_not_follow_redirects() {
        let target = MockServer::start(vec![MockResponse::json(200, json!({"data": []}))]).await;
        let origin = MockServer::start(vec![MockResponse::redirect(
            302,
            format!("{}/models", target.base_url),
        )])
        .await;

        let result =
            list_openai_compatible_models(&origin.base_url, Some("secret"), Duration::from_secs(2))
                .await;

        assert!(result.unwrap_err().to_string().contains("302"));
        assert_eq!(
            origin.requests()[0].header("authorization"),
            Some("Bearer secret")
        );
        assert!(target.requests().is_empty());
    }

    #[tokio::test]
    async fn test_multimodal_parts_encode_images_per_provider() {
        let server = MockServer::start(vec![openai_reply("a dialog")]).await;
        let client =
            LlmClient::new(config(LlmProvider::OpenAiCompatible, &server.base_url)).unwrap();
        let parts = [
            ContentPart::Text("describe".to_string()),
            ContentPart::Image {
                media_type: "image/jpeg".to_string(),
                data_base64: "QUJD".to_string(),
            },
        ];

        let text = client.complete("sys", &parts, false).await.unwrap();

        assert_eq!(text, "a dialog");
        let body = server.requests()[0].json();
        assert_eq!(
            body["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,QUJD"
        );
        assert!(body.get("response_format").is_none());

        let anthropic = anthropic_request_body(&config(LlmProvider::Anthropic, ""), "s", &parts);
        assert_eq!(
            anthropic["messages"][0]["content"][1]["source"]["data"],
            "QUJD"
        );
    }

    fn responses_reply(text: &str) -> MockResponse {
        MockResponse::json(
            200,
            json!({
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "role": "assistant", "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ]}
                ]
            }),
        )
    }

    #[tokio::test]
    async fn test_responses_multimodal_request_and_parse() {
        let server = MockServer::start(vec![responses_reply(" a dialog ")]).await;
        let mut cfg = config(
            LlmProvider::OpenAiResponses,
            &format!("{}/v1", server.base_url),
        );
        cfg.reasoning_effort = Some("low".to_string());
        let client = LlmClient::new(cfg).unwrap();
        let parts = [
            ContentPart::Text("describe".to_string()),
            ContentPart::Image {
                media_type: "image/png".to_string(),
                data_base64: "QUJD".to_string(),
            },
        ];

        let text = client.complete("sys", &parts, false).await.unwrap();

        assert_eq!(text, "a dialog");
        let request = &server.requests()[0];
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/responses");
        assert_eq!(request.header("authorization"), Some("Bearer secret"));
        let body = request.json();
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["instructions"], "sys");
        assert_eq!(body["max_output_tokens"], 256);
        assert_eq!(body["store"], false);
        assert_eq!(body["reasoning"]["effort"], "low");
        assert_eq!(
            body["input"][0]["content"],
            json!([
                {"type": "input_text", "text": "describe"},
                {"type": "input_image", "image_url": "data:image/png;base64,QUJD"}
            ])
        );
        assert!(body.get("text").is_none());
        assert!(body.get("temperature").is_none());
    }

    #[tokio::test]
    async fn test_responses_json_mode_requests_json_object_and_omits_unset_reasoning() {
        let server = MockServer::start(vec![responses_reply("{\"title\": \"Setup\"}")]).await;
        let client =
            LlmClient::new(config(LlmProvider::OpenAiResponses, &server.base_url)).unwrap();

        let value = client
            .call_with_json_mode("sys", "summarize")
            .await
            .unwrap();

        assert_eq!(value["title"], "Setup");
        let body = server.requests()[0].json();
        assert_eq!(body["text"]["format"]["type"], "json_object");
        assert!(body.get("reasoning").is_none());
        let content = body["input"][0]["content"].as_array().unwrap();
        assert!(content[1]["text"].as_str().unwrap().contains("JSON"));

        let prompt = [ContentPart::Text("Return JSON".to_string())];
        let body = responses_request_body(&client.config, "sys", &prompt, true);
        assert_eq!(body["input"][0]["content"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_responses_joins_text_parts_and_reports_missing_text() {
        let server = MockServer::start(vec![
            MockResponse::json(503, json!({"error": "busy"})),
            MockResponse::json(
                200,
                json!({"output": [{"type": "message", "content": [
                    {"type": "output_text", "text": "one "},
                    {"type": "output_text", "text": "two"}
                ]}]}),
            ),
            MockResponse::json(
                200,
                json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [{"type": "reasoning", "summary": []}]
                }),
            ),
        ])
        .await;
        let client =
            LlmClient::new(config(LlmProvider::OpenAiResponses, &server.base_url)).unwrap();
        let parts = [ContentPart::Text("hi".to_string())];

        assert_eq!(
            client.complete("s", &parts, false).await.unwrap(),
            "one two"
        );
        let err = client.complete("s", &parts, false).await.unwrap_err();
        assert!(err.to_string().contains("max_output_tokens"), "{err}");
    }

    #[tokio::test]
    async fn test_retries_transient_errors_up_to_retry_max() {
        let server = MockServer::start(vec![
            MockResponse::json(503, json!({"error": "busy"})),
            MockResponse::json(429, json!({"error": "slow down"})),
            openai_reply("{\"done\": 1}"),
        ])
        .await;
        let client =
            LlmClient::new(config(LlmProvider::OpenAiCompatible, &server.base_url)).unwrap();

        let value = client.call_with_json_mode("s", "u").await.unwrap();

        assert_eq!(value["done"], 1);
        assert_eq!(server.requests().len(), 3);
    }

    #[tokio::test]
    async fn test_gives_up_after_retry_max_and_skips_retry_on_client_error() {
        let server = MockServer::start(vec![MockResponse::json(500, json!({}))]).await;
        let mut cfg = config(LlmProvider::OpenAiCompatible, &server.base_url);
        cfg.retry_max = 1;
        let client = LlmClient::new(cfg).unwrap();
        assert!(client.call_with_json_mode("s", "u").await.is_err());
        assert_eq!(server.requests().len(), 2);

        let server = MockServer::start(vec![MockResponse::json(401, json!({}))]).await;
        let client =
            LlmClient::new(config(LlmProvider::OpenAiCompatible, &server.base_url)).unwrap();
        let err = client.call_with_json_mode("s", "u").await.unwrap_err();
        assert!(err.to_string().contains("401"));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn test_honors_configured_timeout() {
        let server = MockServer::start(vec![
            openai_reply("{}").with_delay(Duration::from_millis(1500)),
        ])
        .await;
        let mut cfg = config(LlmProvider::OpenAiCompatible, &server.base_url);
        cfg.timeout = Duration::from_millis(200);
        cfg.retry_max = 0;
        let client = LlmClient::new(cfg).unwrap();

        let started = std::time::Instant::now();
        let err = client.call_with_json_mode("s", "u").await.unwrap_err();

        assert!(err.to_string().contains("timed out"), "{err}");
        assert!(started.elapsed() < Duration::from_millis(1400));
    }

    #[tokio::test]
    async fn test_list_models_and_served_match() {
        let server = MockServer::start(vec![MockResponse::json(
            200,
            json!({"data": [{"id": "qwen3-vl:4b"}, {"id": "llama3:latest"}]}),
        )])
        .await;
        let models = list_openai_compatible_models(&server.base_url, None, Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(models, vec!["qwen3-vl:4b", "llama3:latest"]);
        assert!(model_is_served(&models, "llama3"));
        assert!(model_is_served(&models, "qwen3-vl:4b"));
        assert!(!model_is_served(&models, "qwen3-vl:8b"));
    }

    #[test]
    fn test_extract_json_tolerates_fences_prose_and_think_blocks() {
        assert_eq!(extract_json("{\"a\":1}").unwrap()["a"], 1);
        assert_eq!(extract_json("```json\n{\"a\":2}\n```").unwrap()["a"], 2);
        assert_eq!(
            extract_json("Here you go: {\"a\":3} hope it helps").unwrap()["a"],
            3
        );
        assert_eq!(
            extract_json("<think>reasoning {x}</think>{\"a\":4}").unwrap()["a"],
            4
        );
        assert!(extract_json("no json here").is_err());
    }

    #[test]
    fn test_new_rejects_empty_model_and_keyless_anthropic() {
        let mut cfg = config(LlmProvider::OpenAiCompatible, "http://x");
        cfg.model = " ".to_string();
        assert!(LlmClient::new(cfg).is_err());
        let mut cfg = config(LlmProvider::Anthropic, "http://x");
        cfg.api_key = None;
        assert!(LlmClient::new(cfg).is_err());
        let mut cfg = config(LlmProvider::CodexCli, "");
        cfg.model = String::new();
        assert!(LlmClient::new(cfg).is_ok());
    }

    #[test]
    fn test_backoff_grows_and_caps() {
        let base = Duration::from_millis(100);
        assert_eq!(backoff_delay(base, 0), Duration::from_millis(100));
        assert_eq!(backoff_delay(base, 2), Duration::from_millis(400));
        assert_eq!(backoff_delay(base, 40), MAX_BACKOFF);
    }

    #[test]
    fn test_join_url_and_anthropic_base() {
        assert_eq!(join_url("http://h/v1/", "/models"), "http://h/v1/models");
        assert_eq!(
            anthropic_v1_base("https://api.anthropic.com"),
            "https://api.anthropic.com/v1"
        );
        assert_eq!(anthropic_v1_base("http://proxy/v1/"), "http://proxy/v1");
    }
}
