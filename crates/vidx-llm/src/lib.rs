//! LLM clients for OpenAI-compatible (`/v1/chat/completions`), OpenAI Responses
//! (`/v1/responses`), Anthropic (`/v1/messages`), and Codex CLI (`codex exec`) providers.

mod client;
mod codex_cli;
mod resolve;

pub use client::{
    ANTHROPIC_DEFAULT_BASE_URL, ANTHROPIC_DEFAULT_MODEL, CODEX_DEFAULT_MODEL, ContentPart,
    LlmClient, LlmClientConfig, LlmProvider, OLLAMA_DEFAULT_BASE_URL, OPENAI_DEFAULT_BASE_URL,
    extract_json, join_url, list_openai_compatible_models, model_is_served,
};
pub use codex_cli::find_codex_binary;
pub use resolve::{
    CodexBackend, codex_api_key, missing_key_for_url, resolve_codex_backend, resolve_llm_client,
};
