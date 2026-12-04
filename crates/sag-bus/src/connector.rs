//! Multi-provider BYOAI (Bring Your Own AI) connector for `sag-bus`.
//!
//! Supports local and cloud LLM providers:
//! - Ollama (`/api/tags`, `/api/chat`)
//! - LM Studio / OpenAI / Custom OpenAI-compatible (`/models`, `/chat/completions`)
//! - Anthropic (`/v1/messages`)
//! - Google Gemini (`/v1beta/models`, `/v1beta/models/{model}:generateContent`)
//! - External Agent (CLI / MCP daemon-only mode)
//!
//! Connector settings (including optional API keys) are stored strictly in a
//! user-local directory (`%APPDATA%\SagittariusEngine\ai_connector.json` on Windows,
//! `$HOME/.config/sagittarius/ai_connector.json` elsewhere) and NEVER inside a game repository.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Supported AI provider backends for built-in Engine Chat and Reviser Dispatch.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default, Serialize, Deserialize)]
pub enum AiProviderKind {
    #[default]
    Ollama,
    LmStudio,
    OpenAi,
    Anthropic,
    Gemini,
    CustomOpenAi,
    ExternalAgent,
}

impl AiProviderKind {
    /// Ordered list of all supported providers for UI selectors and discovery.
    pub const ALL: &'static [AiProviderKind] = &[
        Self::Ollama,
        Self::LmStudio,
        Self::OpenAi,
        Self::Anthropic,
        Self::Gemini,
        Self::CustomOpenAi,
        Self::ExternalAgent,
    ];

    /// Human-readable display label for menus and status bars.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Ollama => "Ollama (Local)",
            Self::LmStudio => "LM Studio (Local)",
            Self::OpenAi => "OpenAI",
            Self::Anthropic => "Anthropic (Claude)",
            Self::Gemini => "Google Gemini",
            Self::CustomOpenAi => "Custom OpenAI-Compatible",
            Self::ExternalAgent => "External Agent (CLI/MCP)",
        }
    }

    /// Default HTTP base URL for this provider.
    pub fn default_endpoint(&self) -> &'static str {
        match self {
            Self::Ollama => "http://localhost:11434",
            Self::LmStudio => "http://localhost:1234/v1",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::CustomOpenAi => "http://localhost:8080/v1",
            Self::ExternalAgent => "",
        }
    }

    /// Recommended default model identifier for this provider.
    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Ollama => "qwen2.5-coder:14b",
            Self::LmStudio => "local-model",
            Self::OpenAi => "gpt-4o-mini",
            Self::Anthropic => "claude-sonnet-4-20250514",
            Self::Gemini => "gemini-2.5-flash",
            Self::CustomOpenAi => "default",
            Self::ExternalAgent => "external-cli",
        }
    }

    /// Returns `true` when this provider requires a non-empty API key.
    pub fn requires_api_key(&self) -> bool {
        matches!(self, Self::OpenAi | Self::Anthropic | Self::Gemini)
    }

    /// Returns `true` when this provider supports live or curated model discovery.
    pub fn supports_model_discovery(&self) -> bool {
        !matches!(self, Self::ExternalAgent)
    }
}

fn default_max_attempts() -> u32 {
    3
}

fn default_temp() -> f32 {
    0.2
}

/// User-local AI provider connection configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiConnectorConfig {
    pub provider: AiProviderKind,
    pub endpoint: String,
    pub model: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    #[serde(default = "default_temp")]
    pub temperature: f32,
}

impl Default for AiConnectorConfig {
    fn default() -> Self {
        let provider = AiProviderKind::Ollama;
        Self {
            provider,
            endpoint: provider.default_endpoint().to_string(),
            model: provider.default_model().to_string(),
            api_key: String::new(),
            max_attempts: default_max_attempts(),
            temperature: default_temp(),
        }
    }
}

impl AiConnectorConfig {
    /// Switches to `provider` and resets `endpoint` and `model` to that provider's clean defaults.
    pub fn switch_provider(&mut self, provider: AiProviderKind) {
        self.provider = provider;
        self.endpoint = provider.default_endpoint().to_string();
        self.model = provider.default_model().to_string();
    }
}

/// Returns the user-local path where `AiConnectorConfig` is persisted.
///
/// - Windows: `%APPDATA%\SagittariusEngine\ai_connector.json`
/// - Elsewhere: `$HOME/.config/sagittarius/ai_connector.json`
pub fn connector_config_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            let trimmed = appdata.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("SagittariusEngine")
                    .join("ai_connector.json");
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let trimmed = profile.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("AppData")
                    .join("Roaming")
                    .join("SagittariusEngine")
                    .join("ai_connector.json");
            }
        }
        PathBuf::from("SagittariusEngine").join("ai_connector.json")
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".config")
                    .join("sagittarius")
                    .join("ai_connector.json");
            }
        }
        PathBuf::from(".config")
            .join("sagittarius")
            .join("ai_connector.json")
    }
}

/// Loads `AiConnectorConfig` from the user-local path, falling back to `Default` if missing or corrupt.
pub fn load_connector_config() -> AiConnectorConfig {
    load_connector_config_from(&connector_config_path())
}

/// Saves `AiConnectorConfig` to the user-local path (creating parent directories if needed).
pub fn save_connector_config(cfg: &AiConnectorConfig) -> Result<PathBuf, String> {
    let path = connector_config_path();
    save_connector_config_to(&path, cfg)?;
    Ok(path)
}

pub(crate) fn load_connector_config_from(path: &Path) -> AiConnectorConfig {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return AiConnectorConfig::default();
    };
    serde_json::from_str::<AiConnectorConfig>(&raw).unwrap_or_default()
}

pub(crate) fn save_connector_config_to(path: &Path, cfg: &AiConnectorConfig) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create connector config directory '{}': {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed to serialize AI connector config: {e}"))?;
    std::fs::write(path, json)
        .map_err(|e| format!("Failed to write AI connector config '{}': {e}", path.display()))
}

fn build_discovery_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(4))
        .timeout(Duration::from_secs(4))
        .build()
}

fn build_chat_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(90))
        .timeout_write(Duration::from_secs(30))
        .build()
}

fn redact_secret(text: &str, secret: &str) -> String {
    let key = secret.trim();
    if key.is_empty() {
        text.to_string()
    } else {
        text.replace(key, "***")
    }
}

fn format_ureq_error(provider: &str, url: &str, err: ureq::Error, secret: &str) -> String {
    let safe_url = redact_secret(url, secret);
    let raw_msg = match err {
        ureq::Error::Status(code, resp) => {
            let status_text = resp.status_text().to_string();
            let body = resp.into_string().unwrap_or_default();
            let snippet = extract_error_snippet(&body);
            if snippet.is_empty() {
                format!("{provider} HTTP {code} {status_text} ({safe_url})")
            } else {
                format!("{provider} HTTP {code} {status_text} ({safe_url}): {snippet}")
            }
        }
        ureq::Error::Transport(transport) => {
            format!("{provider} connection error ({safe_url}): {transport}")
        }
    };
    redact_secret(&raw_msg, secret)
}

fn extract_error_snippet(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message").or_else(|| e.as_str().map(|_| e)))
            .and_then(|m| m.as_str())
            .or_else(|| val.get("message").and_then(|m| m.as_str()))
        {
            return truncate_chars(msg.trim(), 260);
        }
    }
    truncate_chars(trimmed, 260)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn clean_endpoint<'a>(cfg: &'a AiConnectorConfig) -> Result<&'a str, String> {
    let base = cfg.endpoint.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err(format!("{} endpoint cannot be empty", cfg.provider.label()));
    }
    Ok(base)
}

fn require_api_key<'a>(cfg: &'a AiConnectorConfig) -> Result<&'a str, String> {
    let key = cfg.api_key.trim();
    if key.is_empty() {
        return Err(format!(
            "{} requires an API key. Enter your key in AI Settings.",
            cfg.provider.label()
        ));
    }
    Ok(key)
}

/// Discovers available models for the configured AI provider (4-second timeout).
pub fn discover_provider_models(cfg: &AiConnectorConfig) -> Result<Vec<String>, String> {
    match cfg.provider {
        AiProviderKind::ExternalAgent => Ok(vec!["external-cli".to_string()]),

        AiProviderKind::Ollama => {
            let base = clean_endpoint(cfg)?;
            let url = if base.ends_with("/api/tags") {
                base.to_string()
            } else if let Some(prefix) = base.strip_suffix("/api/chat") {
                format!("{prefix}/api/tags")
            } else {
                format!("{base}/api/tags")
            };
            let agent = build_discovery_agent();
            let resp = agent
                .get(&url)
                .call()
                .map_err(|e| format_ureq_error("Ollama", &url, e, ""))?;
            let json: serde_json::Value = resp
                .into_json()
                .map_err(|e| format!("Ollama /api/tags JSON decode error: {e}"))?;

            let mut models: Vec<String> = json
                .get("models")
                .and_then(|m| m.as_array())
                .ok_or_else(|| format!("Ollama /api/tags response missing 'models' array: {json}"))?
                .iter()
                .filter_map(|entry| {
                    entry
                        .get("name")
                        .or_else(|| entry.get("model"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                })
                .collect();
            models.sort();
            models.dedup();
            Ok(models)
        }

        AiProviderKind::LmStudio | AiProviderKind::OpenAi | AiProviderKind::CustomOpenAi => {
            if cfg.provider == AiProviderKind::OpenAi {
                let _ = require_api_key(cfg)?;
            }
            let base = clean_endpoint(cfg)?;
            let url = if base.ends_with("/models") {
                base.to_string()
            } else if let Some(prefix) = base.strip_suffix("/chat/completions") {
                format!("{prefix}/models")
            } else {
                format!("{base}/models")
            };
            let agent = build_discovery_agent();
            let mut req = agent.get(&url);
            let key = cfg.api_key.trim();
            if !key.is_empty() {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
            let resp = req
                .call()
                .map_err(|e| format_ureq_error(cfg.provider.label(), &url, e, key))?;
            let json: serde_json::Value = resp
                .into_json()
                .map_err(|e| format!("{} /models JSON decode error: {e}", cfg.provider.label()))?;

            let arr = json
                .get("data")
                .and_then(|d| d.as_array())
                .or_else(|| json.get("models").and_then(|m| m.as_array()))
                .or_else(|| json.as_array())
                .ok_or_else(|| {
                    format!(
                        "{} /models response missing 'data' array: {json}",
                        cfg.provider.label()
                    )
                })?;

            let mut models: Vec<String> = arr
                .iter()
                .filter_map(|entry| {
                    entry
                        .get("id")
                        .or_else(|| entry.get("name"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                })
                .collect();
            models.sort();
            models.dedup();
            Ok(models)
        }

        AiProviderKind::Anthropic => {
            let _ = require_api_key(cfg)?;
            Ok(vec![
                "claude-sonnet-4-20250514".to_string(),
                "claude-3-7-sonnet-latest".to_string(),
                "claude-3-5-haiku-latest".to_string(),
                "claude-opus-4-20250514".to_string(),
            ])
        }

        AiProviderKind::Gemini => {
            let key = require_api_key(cfg)?;
            let base = clean_endpoint(cfg)?;
            let root = base
                .strip_suffix("/v1beta/models")
                .or_else(|| base.strip_suffix("/v1beta"))
                .unwrap_or(base);
            let url = format!("{root}/v1beta/models?key={key}");
            let agent = build_discovery_agent();
            let resp = agent
                .get(&url)
                .call()
                .map_err(|e| format_ureq_error("Gemini", &url, e, key))?;
            let json: serde_json::Value = resp
                .into_json()
                .map_err(|e| format!("Gemini /v1beta/models JSON decode error: {e}"))?;

            let arr = json
                .get("models")
                .and_then(|m| m.as_array())
                .ok_or_else(|| format!("Gemini /v1beta/models response missing 'models' array: {json}"))?;

            let mut models: Vec<String> = arr
                .iter()
                .filter(|entry| {
                    entry
                        .get("supportedGenerationMethods")
                        .and_then(|m| m.as_array())
                        .is_some_and(|methods| {
                            methods
                                .iter()
                                .any(|v| v.as_str() == Some("generateContent"))
                        })
                })
                .filter_map(|entry| {
                    entry
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .map(|s| s.strip_prefix("models/").unwrap_or(s))
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                })
                .collect();
            models.sort();
            models.dedup();
            Ok(models)
        }
    }
}

/// Tests connectivity and credentials for the configured AI provider, returning a crisp status message.
pub fn test_connector(cfg: &AiConnectorConfig) -> Result<String, String> {
    match cfg.provider {
        AiProviderKind::ExternalAgent => Ok(
            "External Agent mode ready — connect Claude Code, Codex, Cursor, or any CLI/MCP agent to the local sag-bus daemon."
                .to_string(),
        ),

        AiProviderKind::Ollama => {
            let models = discover_provider_models(cfg)?;
            if models.is_empty() {
                Ok("Connected to Ollama (0 models installed — run `ollama pull <model>`).".to_string())
            } else if models.iter().any(|m| m == cfg.model.trim()) {
                Ok(format!(
                    "Connected to Ollama ({} model(s) found; '{}' ready).",
                    models.len(),
                    cfg.model.trim()
                ))
            } else {
                Ok(format!(
                    "Connected to Ollama ({} model(s) found; '{}' not in local list).",
                    models.len(),
                    cfg.model.trim()
                ))
            }
        }

        AiProviderKind::LmStudio | AiProviderKind::OpenAi | AiProviderKind::CustomOpenAi => {
            let models = discover_provider_models(cfg)?;
            Ok(format!(
                "Connected to {} ({} model(s) available).",
                cfg.provider.label(),
                models.len()
            ))
        }

        AiProviderKind::Gemini => {
            let models = discover_provider_models(cfg)?;
            Ok(format!(
                "Connected to Google Gemini ({} generateContent model(s) available).",
                models.len()
            ))
        }

        AiProviderKind::Anthropic => {
            let key = require_api_key(cfg)?;
            let base = clean_endpoint(cfg)?;
            let root = base
                .strip_suffix("/v1/messages")
                .or_else(|| base.strip_suffix("/v1"))
                .unwrap_or(base);
            let url = format!("{root}/v1/models");
            let agent = build_discovery_agent();
            match agent
                .get(&url)
                .set("x-api-key", key)
                .set("anthropic-version", "2023-06-01")
                .call()
            {
                Ok(resp) => {
                    let count = resp
                        .into_json::<serde_json::Value>()
                        .ok()
                        .and_then(|v| v.get("data").and_then(|d| d.as_array()).map(Vec::len));
                    match count {
                        Some(n) => Ok(format!("Connected to Anthropic API ({n} model(s) verified).")),
                        None => Ok("Connected to Anthropic API (API key verified).".to_string()),
                    }
                }
                Err(ureq::Error::Status(404, _)) => {
                    // Older proxies may not expose /v1/models even though /v1/messages works.
                    Ok(format!(
                        "Anthropic endpoint reachable (API key present; model '{}').",
                        cfg.model.trim()
                    ))
                }
                Err(e) => Err(format_ureq_error("Anthropic", &url, e, key)),
            }
        }
    }
}

/// Calls the configured provider's live HTTP chat API with a system prompt and `(role, content)` message history.
///
/// Uses a 90-second read timeout and returns the assistant's text response or a clear HTTP error message.
pub fn call_provider_chat(
    cfg: &AiConnectorConfig,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<String, String> {
    if cfg.provider == AiProviderKind::ExternalAgent {
        return Err(
            "External Agent mode does not run built-in HTTP chat. Select Ollama, LM Studio, OpenAI, Anthropic, Gemini, or Custom OpenAI in AI Settings."
                .to_string(),
        );
    }

    let model = cfg.model.trim();
    if model.is_empty() {
        return Err(format!("{} model name cannot be empty", cfg.provider.label()));
    }
    if cfg.provider.requires_api_key() {
        let _ = require_api_key(cfg)?;
    }

    let agent = build_chat_agent();
    match cfg.provider {
        AiProviderKind::Ollama => call_ollama_chat(&agent, cfg, model, system_prompt, messages),
        AiProviderKind::LmStudio | AiProviderKind::OpenAi | AiProviderKind::CustomOpenAi => {
            call_openai_chat(&agent, cfg, model, system_prompt, messages)
        }
        AiProviderKind::Anthropic => call_anthropic_chat(&agent, cfg, model, system_prompt, messages),
        AiProviderKind::Gemini => call_gemini_chat(&agent, cfg, model, system_prompt, messages),
        AiProviderKind::ExternalAgent => unreachable!(),
    }
}

fn call_ollama_chat(
    agent: &ureq::Agent,
    cfg: &AiConnectorConfig,
    model: &str,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<String, String> {
    let base = clean_endpoint(cfg)?;
    let url = if base.ends_with("/api/chat") {
        base.to_string()
    } else if let Some(prefix) = base.strip_suffix("/api/tags") {
        format!("{prefix}/api/chat")
    } else {
        format!("{base}/api/chat")
    };

    let mut wire_msgs = Vec::with_capacity(messages.len() + 1);
    if !system_prompt.trim().is_empty() {
        wire_msgs.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for (role, content) in messages {
        wire_msgs.push(serde_json::json!({
            "role": normalize_openai_role(role),
            "content": content,
        }));
    }

    let payload = serde_json::json!({
        "model": model,
        "stream": false,
        "options": {
            "temperature": cfg.temperature,
        },
        "messages": wire_msgs,
    });

    let resp = agent
        .post(&url)
        .send_json(payload)
        .map_err(|e| format_ureq_error("Ollama", &url, e, ""))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("Ollama /api/chat JSON decode error: {e}"))?;

    json.get("message")
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("Ollama /api/chat response missing message.content: {json}"))
}

fn call_openai_chat(
    agent: &ureq::Agent,
    cfg: &AiConnectorConfig,
    model: &str,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<String, String> {
    let base = clean_endpoint(cfg)?;
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else if let Some(prefix) = base.strip_suffix("/models") {
        format!("{prefix}/chat/completions")
    } else {
        format!("{base}/chat/completions")
    };

    let mut wire_msgs = Vec::with_capacity(messages.len() + 1);
    if !system_prompt.trim().is_empty() {
        wire_msgs.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for (role, content) in messages {
        wire_msgs.push(serde_json::json!({
            "role": normalize_openai_role(role),
            "content": content,
        }));
    }

    let payload = serde_json::json!({
        "model": model,
        "temperature": cfg.temperature,
        "messages": wire_msgs,
    });

    let key = cfg.api_key.trim();
    let mut req = agent.post(&url);
    if !key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }

    let resp = req
        .send_json(payload)
        .map_err(|e| format_ureq_error(cfg.provider.label(), &url, e, key))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("{} JSON decode error: {e}", cfg.provider.label()))?;

    let content_val = json
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"));

    if let Some(s) = content_val.and_then(|v| v.as_str()) {
        return Ok(s.to_string());
    }
    if let Some(parts) = content_val.and_then(|v| v.as_array()) {
        let joined: String = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return Ok(joined);
        }
    }

    Err(format!(
        "{} response missing choices[0].message.content: {json}",
        cfg.provider.label()
    ))
}

fn call_anthropic_chat(
    agent: &ureq::Agent,
    cfg: &AiConnectorConfig,
    model: &str,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<String, String> {
    let key = require_api_key(cfg)?;
    let base = clean_endpoint(cfg)?;
    let url = if base.ends_with("/v1/messages") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    };

    // Anthropic requires strictly alternating user/assistant messages starting with "user".
    let mut wire_msgs: Vec<(String, String)> = Vec::with_capacity(messages.len());
    for (role, content) in messages {
        if content.trim().is_empty() {
            continue;
        }
        let norm_role = if role.eq_ignore_ascii_case("assistant") || role.eq_ignore_ascii_case("agent") || role.eq_ignore_ascii_case("model") {
            "assistant"
        } else {
            "user"
        };
        if let Some(last) = wire_msgs.last_mut() {
            if last.0 == norm_role {
                last.1.push_str("\n\n");
                last.1.push_str(content);
                continue;
            }
        }
        wire_msgs.push((norm_role.to_string(), content.clone()));
    }
    if wire_msgs.is_empty() {
        wire_msgs.push(("user".to_string(), "Hello".to_string()));
    } else if wire_msgs[0].0 != "user" {
        wire_msgs.insert(0, ("user".to_string(), "(continuing session)".to_string()));
    }

    let wire_json: Vec<serde_json::Value> = wire_msgs
        .into_iter()
        .map(|(r, c)| serde_json::json!({ "role": r, "content": c }))
        .collect();

    let mut payload = serde_json::json!({
        "model": model,
        "max_tokens": 4096,
        "temperature": cfg.temperature,
        "messages": wire_json,
    });
    if !system_prompt.trim().is_empty() {
        payload["system"] = serde_json::Value::String(system_prompt.to_string());
    }

    let resp = agent
        .post(&url)
        .set("x-api-key", key)
        .set("anthropic-version", "2023-06-01")
        .send_json(payload)
        .map_err(|e| format_ureq_error("Anthropic", &url, e, key))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("Anthropic /v1/messages JSON decode error: {e}"))?;

    let text: String = json
        .get("content")
        .and_then(|c| c.as_array())
        .map(|blocks| {
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();

    if !text.is_empty() {
        Ok(text)
    } else {
        Err(format!("Anthropic /v1/messages response missing content text: {json}"))
    }
}

fn call_gemini_chat(
    agent: &ureq::Agent,
    cfg: &AiConnectorConfig,
    model: &str,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<String, String> {
    let key = require_api_key(cfg)?;
    let base = clean_endpoint(cfg)?;
    let root = base
        .strip_suffix("/v1beta/models")
        .or_else(|| base.strip_suffix("/v1beta"))
        .unwrap_or(base);
    let clean_model = model.strip_prefix("models/").unwrap_or(model);
    let url = format!("{root}/v1beta/models/{clean_model}:generateContent?key={key}");

    let mut contents: Vec<serde_json::Value> = Vec::with_capacity(messages.len());
    for (role, content) in messages {
        if content.trim().is_empty() {
            continue;
        }
        let gemini_role = if role.eq_ignore_ascii_case("assistant")
            || role.eq_ignore_ascii_case("agent")
            || role.eq_ignore_ascii_case("model")
        {
            "model"
        } else {
            "user"
        };
        contents.push(serde_json::json!({
            "role": gemini_role,
            "parts": [{ "text": content }],
        }));
    }
    if contents.is_empty() {
        contents.push(serde_json::json!({
            "role": "user",
            "parts": [{ "text": "Hello" }],
        }));
    }

    let mut payload = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "temperature": cfg.temperature,
        },
    });
    if !system_prompt.trim().is_empty() {
        payload["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system_prompt }],
        });
    }

    let resp = agent
        .post(&url)
        .send_json(payload)
        .map_err(|e| format_ureq_error("Gemini", &url, e, key))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("Gemini generateContent JSON decode error: {e}"))?;

    let text: String = json
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();

    if !text.is_empty() {
        Ok(text)
    } else {
        Err(format!(
            "Gemini generateContent response missing candidates[0].content.parts text: {json}"
        ))
    }
}

fn normalize_openai_role(role: &str) -> &'static str {
    if role.eq_ignore_ascii_case("system") {
        "system"
    } else if role.eq_ignore_ascii_case("assistant")
        || role.eq_ignore_ascii_case("agent")
        || role.eq_ignore_ascii_case("model")
    {
        "assistant"
    } else {
        "user"
    }
}
