//! Optional Built-In Reviser Dispatcher routing human Reviser tickets to local Ollama
//! (`/api/chat`) or OpenAI-compatible HTTP endpoints via `ureq`.

use crate::connector::{call_provider_chat, AiConnectorConfig, AiProviderKind};
use crate::protocol::{ActorKind, BatchExecutionReport, CommandBatch, StructuredDiagnostic};
use crate::revisers::{save_reviser_to_project, ReviserMessage, ReviserStatus, ReviserTarget};
use crate::state::ProjectRuntime;
use crate::volumes::{load_volume_brief, load_volume_ref_captions};
use parking_lot::RwLock;
use sag_world::EntityId;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Configuration for the optional built-in LLM Reviser Dispatcher (`.sag_cache/dispatcher.local.toml`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DispatcherConfig {
    /// `"ollama"` or `"openai"` (OpenAI-compatible `/chat/completions`).
    pub provider: String,
    /// Base URL, e.g. `"http://127.0.0.1:11434"` or `"https://api.openai.com/v1"`.
    pub endpoint: String,
    /// Model identifier, e.g. `"qwen2.5-coder:14b"` or `"gpt-4o-mini"`.
    pub model: String,
    /// Hard retry cap per Reviser ticket (TDD-002 Risk #5 recommends `3`).
    pub max_attempts: u32,
}

impl Default for DispatcherConfig {
    fn default() -> Self {
        Self {
            provider: "ollama".to_string(),
            endpoint: "http://127.0.0.1:11434".to_string(),
            model: "qwen2.5-coder:14b".to_string(),
            max_attempts: 3,
        }
    }
}

/// Queries a local Ollama server (`GET {endpoint}/api/tags`) with a 3-second timeout
/// and returns the sorted list of installed model names.
pub fn list_ollama_models(endpoint: &str) -> Result<Vec<String>, String> {
    let base = endpoint.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err("Ollama endpoint cannot be empty".to_string());
    }
    let url = if base.ends_with("/api/tags") {
        base.to_string()
    } else if let Some(prefix) = base.strip_suffix("/api/chat") {
        format!("{prefix}/api/tags")
    } else {
        format!("{base}/api/tags")
    };

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout(Duration::from_secs(3))
        .build();

    let resp = agent
        .get(&url)
        .call()
        .map_err(|e| format!("Ollama /api/tags HTTP error ({url}): {e}"))?;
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

/// Builds a compact progressive-context prompt for a single Reviser ticket suitable for 7B–14B models.
pub fn build_reviser_prompt(
    runtime: &ProjectRuntime,
    reviser_id: &str,
    budget_tokens: usize,
) -> Result<String, String> {
    let ticket = runtime
        .revisers
        .get(reviser_id)
        .ok_or_else(|| format!("Reviser '{reviser_id}' not found"))?;

    let target_vol_id: Option<String> = match &ticket.target {
        ReviserTarget::Volume(v) => Some(v.clone()),
        ReviserTarget::Entity(raw) => runtime
            .world
            .get_semantic_meta(EntityId(*raw))
            .and_then(|m| m.volume_id.clone())
            .or_else(|| ticket.volume_id.clone()),
        _ => ticket.volume_id.clone(),
    };

    let world_slice = runtime.query_world(target_vol_id.as_deref(), budget_tokens, false);
    let mut prompt = String::with_capacity(3072);

    prompt.push_str("You are an AI game-engine operator for Sagittarius Engine.\n");
    prompt.push_str(
        "Return ONLY one valid JSON object matching the CommandBatch schema (no markdown fences, no prose).\n",
    );
    prompt.push_str(
        "Rules:\n\
         - Never edit HumanLocked entities or human_tuned configs unless the ticket has allow_lock_override=true (and set \"override_locks\": true).\n\
         - Each entry in \"ops\" MUST be an externally-tagged JSON object: {\"OpName\": { ... }}.\n\
         - Use exact numeric entity_id values from World Context or the Reviser target.\n\
         - \"ops\" MUST contain at least one operation addressing the ticket.\n\n",
    );

    prompt.push_str("## Reviser Ticket\n");
    prompt.push_str(
        &serde_json::to_string_pretty(ticket).unwrap_or_else(|_| format!("{ticket:?}")),
    );
    prompt.push_str("\n\n");

    if let Some(ref vid) = target_vol_id {
        if let Some(vol) = runtime.resolve_volume(vid) {
            prompt.push_str("## Target Volume\n");
            prompt.push_str(&serde_json::to_string(vol).unwrap_or_default());
            prompt.push('\n');
            if let Some(brief) = load_volume_brief(&runtime.project_root, vol) {
                prompt.push_str("Brief:\n");
                let capped: String = brief.chars().take(800).collect();
                prompt.push_str(&capped);
                prompt.push('\n');
            }
            let captions = load_volume_ref_captions(&runtime.project_root, vol);
            if !captions.is_empty() {
                prompt.push_str("Reference Image Captions:\n");
                for (img, cap) in captions {
                    prompt.push_str(&format!("- {img}: {}\n", cap.trim()));
                }
            }
            prompt.push('\n');
        }
    }

    let slot_ids: Vec<&str> = runtime.assets.slot_ids().take(24).collect();
    if !slot_ids.is_empty() {
        prompt.push_str("## Available Asset Slots\n");
        prompt.push_str(&slot_ids.join(", "));
        prompt.push_str("\n\n");
    }

    let config_docs: Vec<(&String, &sag_config::ConfigDocument)> =
        runtime.configs.all_docs().take(8).collect();
    if !config_docs.is_empty() {
        prompt.push_str("## Available Configs\n");
        for (doc_name, doc) in config_docs {
            let fields: Vec<String> = doc
                .fields
                .iter()
                .take(12)
                .map(|(k, f)| {
                    let lock = if f.human_tuned { " [human_tuned]" } else { "" };
                    format!("{k}: {}{lock}", f.value.type_name())
                })
                .collect();
            prompt.push_str(&format!("- {doc_name}: {}\n", fields.join(", ")));
        }
        prompt.push('\n');
    }

    prompt.push_str("## World Context (Token-Budgeted)\n");
    prompt.push_str(&serde_json::to_string(&world_slice).unwrap_or_default());
    prompt.push_str("\n\n");

    prompt.push_str(
        r#"## Valid CommandBatch JSON Examples

Example 1 (SpawnEntity + SetTransform):
{
  "reason": "Add mid-lane cover crate and reposition pillar",
  "override_locks": false,
  "verify": { "ticks": 30, "check_clipping": true },
  "ops": [
    {
      "SpawnEntity": {
        "name": "MidCover",
        "role": "cover",
        "slot_id": "slot://env/crate",
        "position": [0.0, 0.5, -10.0],
        "scale": [1.5, 1.0, 1.5]
      }
    },
    {
      "SetTransform": {
        "entity_id": 4294967296,
        "position": [4.0, 0.0, -8.0],
        "rotation_deg": [0.0, 45.0, 0.0]
      }
    }
  ]
}

Example 2 (SetConfig — note ConfigValue is externally tagged: Float, Int, Bool, String, Vec3):
{
  "reason": "Increase player move speed per reviser note",
  "override_locks": false,
  "verify": { "ticks": 0, "check_clipping": false },
  "ops": [
    {
      "SetConfig": {
        "config": "movement",
        "field": "move_speed",
        "value": { "Float": 9.5 }
      }
    }
  ]
}

Supported BusOp variants: SpawnEntity, DespawnEntity, SetTransform, SetSemanticMeta, SetHealth, AddTag, SetParent, SetConfig, UpsertBlueprint, UpsertVolume, UpdateReviserStatus.
"#,
    );

    Ok(prompt)
}

/// Extracts and parses a structured [`CommandBatch`] from raw LLM text (stripping Markdown fences if present).
pub fn extract_command_batch_json(raw: &str) -> Result<CommandBatch, String> {
    let trimmed = raw.trim();
    if let Ok(batch) = serde_json::from_str::<CommandBatch>(trimmed) {
        return Ok(batch);
    }

    // Strip optional ```json ... ``` fenced block.
    let unfenced = if let Some(start) = trimmed.find("```") {
        let after_ticks = &trimmed[start + 3..];
        let body_start = after_ticks.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after_ticks[body_start..];
        if let Some(end) = body.find("```") {
            body[..end].trim()
        } else {
            body.trim()
        }
    } else {
        trimmed
    };

    if let Ok(batch) = serde_json::from_str::<CommandBatch>(unfenced) {
        return Ok(batch);
    }

    // Last resort: slice from first '{' to last '}'.
    if let (Some(first), Some(last)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if first < last {
            let candidate = &unfenced[first..=last];
            return serde_json::from_str::<CommandBatch>(candidate)
                .map_err(|e| format!("failed to parse CommandBatch JSON: {e}"));
        }
    }

    Err("LLM response did not contain a valid CommandBatch JSON object".to_string())
}

/// Dispatches an open Reviser ticket to a configured Ollama or OpenAI-compatible LLM endpoint
/// using `ureq`, retrying up to `config.max_attempts` times to parse a valid [`CommandBatch`].
pub fn dispatch_reviser_to_llm(
    config: &DispatcherConfig,
    runtime: &ProjectRuntime,
    reviser_id: &str,
) -> Result<CommandBatch, String> {
    let base_prompt = build_reviser_prompt(runtime, reviser_id, 1500)?;
    let max_attempts = config.max_attempts.max(1);
    let agent = build_http_agent();

    let mut last_error = String::new();
    let mut messages = initial_messages(base_prompt);

    for attempt in 1..=max_attempts {
        let content = call_llm(&agent, config, &messages);

        match content {
            Ok(raw_text) => match extract_command_batch_json(&raw_text) {
                Ok(mut batch) => {
                    if batch.ops.is_empty() {
                        last_error = format!(
                            "attempt {attempt}/{max_attempts}: CommandBatch 'ops' array was empty"
                        );
                        push_retry_feedback(
                            &mut messages,
                            raw_text,
                            "Your CommandBatch had an empty \"ops\" array. Include at least one BusOp (e.g. SpawnEntity, SetTransform, SetConfig) and reply ONLY with valid JSON.".to_string(),
                        );
                        continue;
                    }
                    batch.actor = ActorKind::Dispatcher(config.model.clone());
                    batch.reviser_id = Some(reviser_id.to_string());
                    return Ok(batch);
                }
                Err(parse_err) => {
                    last_error = format!("attempt {attempt}/{max_attempts}: {parse_err}");
                    push_retry_feedback(
                        &mut messages,
                        raw_text,
                        format!(
                            "Invalid CommandBatch JSON: {parse_err}. Reply ONLY with a single valid CommandBatch JSON object matching the examples."
                        ),
                    );
                }
            },
            Err(http_err) => {
                last_error = format!("attempt {attempt}/{max_attempts}: {http_err}");
            }
        }
    }

    Err(format!(
        "Dispatcher exhausted {max_attempts} attempt(s) for reviser '{reviser_id}': {last_error}"
    ))
}

/// Full end-to-end Reviser dispatch loop against a live shared [`ProjectRuntime`]:
/// 1. Marks the Reviser ticket `InProgress` and builds a progressive-context prompt.
/// 2. Queries the configured LLM up to `cfg.max_attempts` times (without holding the runtime lock).
/// 3. Executes each candidate [`CommandBatch`] via `runtime.write().execute_batch(batch)`.
/// 4. Feeds any JSON parse errors or [`StructuredDiagnostic`] rejections back to the LLM on retry.
/// 5. Sets ticket status to `ReadyForReview` on commit or `NeedsHumanInput` if all attempts fail.
pub fn dispatch_reviser_with_retries(
    cfg: &DispatcherConfig,
    runtime: &Arc<RwLock<ProjectRuntime>>,
    reviser_id: &str,
) -> Result<BatchExecutionReport, String> {
    let base_prompt = {
        let mut rt = runtime.write();
        if !rt.revisers.contains_key(reviser_id) {
            return Err(format!("Reviser '{reviser_id}' not found"));
        }
        let project_root = rt.project_root.clone();
        if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
            ticket.status = ReviserStatus::InProgress;
            if project_root.is_dir() {
                let _ = save_reviser_to_project(&project_root, ticket);
            }
        }
        build_reviser_prompt(&rt, reviser_id, 1500)?
    };

    let max_attempts = cfg.max_attempts.max(1);
    let agent = build_http_agent();
    let actor_label = ActorKind::Dispatcher(cfg.model.clone()).label();

    let mut last_error = String::new();
    let mut messages = initial_messages(base_prompt);

    for attempt in 1..=max_attempts {
        let content = call_llm(&agent, cfg, &messages);

        match content {
            Ok(raw_text) => match extract_command_batch_json(&raw_text) {
                Ok(mut batch) => {
                    if batch.ops.is_empty() {
                        last_error = format!(
                            "attempt {attempt}/{max_attempts}: CommandBatch 'ops' array was empty"
                        );
                        push_retry_feedback(
                            &mut messages,
                            raw_text,
                            "Your CommandBatch had an empty \"ops\" array. Include at least one BusOp to address the Reviser ticket and reply ONLY with valid JSON.".to_string(),
                        );
                        continue;
                    }

                    let batch_reason = batch.reason.clone();
                    batch.actor = ActorKind::Dispatcher(cfg.model.clone());
                    batch.reviser_id = Some(reviser_id.to_string());

                    let exec_res = {
                        let mut rt = runtime.write();
                        let res = rt.execute_batch(batch);
                        if let Ok(ref report) = res {
                            let project_root = rt.project_root.clone();
                            if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
                                ticket.status = ReviserStatus::ReadyForReview;
                                let summary = if batch_reason.trim().is_empty() {
                                    format!(
                                        "Committed Batch #{} ({} entity change(s)).",
                                        report.batch_id,
                                        report.affected_entities.len()
                                    )
                                } else {
                                    format!("Batch #{}: {}", report.batch_id, batch_reason.trim())
                                };
                                ticket.thread.push(ReviserMessage {
                                    author: actor_label.clone(),
                                    timestamp_utc: unix_timestamp_secs(),
                                    body: summary,
                                });
                                if project_root.is_dir() {
                                    let _ = save_reviser_to_project(&project_root, ticket);
                                }
                            }
                        }
                        res
                    };

                    match exec_res {
                        Ok(report) => return Ok(report),
                        Err(diagnostics) => {
                            let diag_summary = format_diagnostics_summary(&diagnostics);
                            let diag_json = serde_json::to_string_pretty(&diagnostics)
                                .unwrap_or_else(|_| diag_summary.clone());
                            last_error =
                                format!("attempt {attempt}/{max_attempts}: {diag_summary}");
                            push_retry_feedback(
                                &mut messages,
                                raw_text,
                                format!(
                                    "CommandBatch was rejected by sag-bus with StructuredDiagnostic error(s):\n{diag_json}\nFix every diagnostic and reply ONLY with a valid CommandBatch JSON object."
                                ),
                            );
                        }
                    }
                }
                Err(parse_err) => {
                    last_error = format!("attempt {attempt}/{max_attempts}: {parse_err}");
                    push_retry_feedback(
                        &mut messages,
                        raw_text,
                        format!(
                            "Invalid CommandBatch JSON: {parse_err}. Reply ONLY with a single valid CommandBatch JSON object matching the schema examples."
                        ),
                    );
                }
            },
            Err(http_err) => {
                last_error = format!("attempt {attempt}/{max_attempts}: {http_err}");
            }
        }
    }

    let final_err = format!(
        "Dispatcher exhausted {max_attempts} attempt(s) for reviser '{reviser_id}': {last_error}"
    );

    {
        let mut rt = runtime.write();
        let project_root = rt.project_root.clone();
        if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
            ticket.status = ReviserStatus::NeedsHumanInput;
            ticket.thread.push(ReviserMessage {
                author: actor_label,
                timestamp_utc: unix_timestamp_secs(),
                body: format!("NeedsHumanInput: {final_err}"),
            });
            if project_root.is_dir() {
                let _ = save_reviser_to_project(&project_root, ticket);
            }
        }
    }

    Err(final_err)
}

/// Multi-provider end-to-end Reviser dispatch loop using [`AiConnectorConfig`] and [`call_provider_chat`].
///
/// Works seamlessly with Ollama, LM Studio, OpenAI, Anthropic, Gemini, and Custom OpenAI-compatible
/// providers while preserving the exact Reviser lifecycle (`InProgress` -> `ReadyForReview` or
/// `NeedsHumanInput`) and feeding `StructuredDiagnostic` errors back on retry.
pub fn dispatch_reviser_with_connector(
    cfg: &AiConnectorConfig,
    runtime: &Arc<RwLock<ProjectRuntime>>,
    reviser_id: &str,
) -> Result<BatchExecutionReport, String> {
    if cfg.provider == AiProviderKind::ExternalAgent {
        return Err(
            "External Agent mode cannot auto-dispatch Revisers via HTTP. Switch to a live AI provider or let your external CLI/MCP agent pick up the Reviser."
                .to_string(),
        );
    }

    let base_prompt = {
        let mut rt = runtime.write();
        if !rt.revisers.contains_key(reviser_id) {
            return Err(format!("Reviser '{reviser_id}' not found"));
        }
        let project_root = rt.project_root.clone();
        if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
            ticket.status = ReviserStatus::InProgress;
            if project_root.is_dir() {
                let _ = save_reviser_to_project(&project_root, ticket);
            }
        }
        build_reviser_prompt(&rt, reviser_id, 1500)?
    };

    let system_prompt = "You output strictly valid JSON CommandBatch objects for Sagittarius Engine with no markdown fences and no extra commentary.";
    let max_attempts = cfg.max_attempts.max(1);
    let actor_label = ActorKind::Dispatcher(cfg.model.clone()).label();

    let mut last_error = String::new();
    let mut messages: Vec<(String, String)> = vec![("user".to_string(), base_prompt)];

    for attempt in 1..=max_attempts {
        let content = call_provider_chat(cfg, system_prompt, &messages);

        match content {
            Ok(raw_text) => match extract_command_batch_json(&raw_text) {
                Ok(mut batch) => {
                    if batch.ops.is_empty() {
                        last_error = format!(
                            "attempt {attempt}/{max_attempts}: CommandBatch 'ops' array was empty"
                        );
                        messages.push(("assistant".to_string(), raw_text));
                        messages.push((
                            "user".to_string(),
                            "Your CommandBatch had an empty \"ops\" array. Include at least one BusOp to address the Reviser ticket and reply ONLY with valid JSON.".to_string(),
                        ));
                        continue;
                    }

                    let batch_reason = batch.reason.clone();
                    batch.actor = ActorKind::Dispatcher(cfg.model.clone());
                    batch.reviser_id = Some(reviser_id.to_string());

                    let exec_res = {
                        let mut rt = runtime.write();
                        let res = rt.execute_batch(batch);
                        if let Ok(ref report) = res {
                            let project_root = rt.project_root.clone();
                            if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
                                ticket.status = ReviserStatus::ReadyForReview;
                                let summary = if batch_reason.trim().is_empty() {
                                    format!(
                                        "Committed Batch #{} ({} entity change(s)).",
                                        report.batch_id,
                                        report.affected_entities.len()
                                    )
                                } else {
                                    format!("Batch #{}: {}", report.batch_id, batch_reason.trim())
                                };
                                ticket.thread.push(ReviserMessage {
                                    author: actor_label.clone(),
                                    timestamp_utc: unix_timestamp_secs(),
                                    body: summary,
                                });
                                if project_root.is_dir() {
                                    let _ = save_reviser_to_project(&project_root, ticket);
                                }
                            }
                        }
                        res
                    };

                    match exec_res {
                        Ok(report) => return Ok(report),
                        Err(diagnostics) => {
                            let diag_summary = format_diagnostics_summary(&diagnostics);
                            let diag_json = serde_json::to_string_pretty(&diagnostics)
                                .unwrap_or_else(|_| diag_summary.clone());
                            last_error =
                                format!("attempt {attempt}/{max_attempts}: {diag_summary}");
                            messages.push(("assistant".to_string(), raw_text));
                            messages.push((
                                "user".to_string(),
                                format!(
                                    "CommandBatch was rejected by sag-bus with StructuredDiagnostic error(s):\n{diag_json}\nFix every diagnostic and reply ONLY with a valid CommandBatch JSON object."
                                ),
                            ));
                        }
                    }
                }
                Err(parse_err) => {
                    last_error = format!("attempt {attempt}/{max_attempts}: {parse_err}");
                    messages.push(("assistant".to_string(), raw_text));
                    messages.push((
                        "user".to_string(),
                        format!(
                            "Invalid CommandBatch JSON: {parse_err}. Reply ONLY with a single valid CommandBatch JSON object matching the schema examples."
                        ),
                    ));
                }
            },
            Err(http_err) => {
                last_error = format!("attempt {attempt}/{max_attempts}: {http_err}");
                if http_err.contains("requires an API key")
                    || http_err.contains("HTTP 401")
                    || http_err.contains("HTTP 403")
                {
                    break;
                }
            }
        }
    }

    let final_err = format!(
        "Dispatcher ({}) exhausted {max_attempts} attempt(s) for reviser '{reviser_id}': {last_error}",
        cfg.provider.label()
    );

    {
        let mut rt = runtime.write();
        let project_root = rt.project_root.clone();
        if let Some(ticket) = rt.revisers.get_mut(reviser_id) {
            ticket.status = ReviserStatus::NeedsHumanInput;
            ticket.thread.push(ReviserMessage {
                author: actor_label,
                timestamp_utc: unix_timestamp_secs(),
                body: format!("NeedsHumanInput: {final_err}"),
            });
            if project_root.is_dir() {
                let _ = save_reviser_to_project(&project_root, ticket);
            }
        }
    }

    Err(final_err)
}

fn build_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(90))
        .build()
}

fn initial_messages(base_prompt: String) -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "role": "system",
            "content": "You output strictly valid JSON CommandBatch objects for Sagittarius Engine with no markdown fences and no extra commentary."
        }),
        serde_json::json!({
            "role": "user",
            "content": base_prompt
        }),
    ]
}

fn push_retry_feedback(
    messages: &mut Vec<serde_json::Value>,
    assistant_raw: String,
    feedback: String,
) {
    messages.push(serde_json::json!({
        "role": "assistant",
        "content": assistant_raw
    }));
    messages.push(serde_json::json!({
        "role": "user",
        "content": feedback
    }));
}

fn format_diagnostics_summary(diagnostics: &[StructuredDiagnostic]) -> String {
    diagnostics
        .iter()
        .map(|d| format!("[{}] {}", d.code, d.message))
        .collect::<Vec<_>>()
        .join("; ")
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn call_llm(
    agent: &ureq::Agent,
    config: &DispatcherConfig,
    messages: &[serde_json::Value],
) -> Result<String, String> {
    if config.provider.eq_ignore_ascii_case("ollama") {
        call_ollama(agent, config, messages)
    } else {
        call_openai_compatible(agent, config, messages)
    }
}

fn call_ollama(
    agent: &ureq::Agent,
    config: &DispatcherConfig,
    messages: &[serde_json::Value],
) -> Result<String, String> {
    let base = config.endpoint.trim().trim_end_matches('/');
    let url = if base.ends_with("/api/chat") {
        base.to_string()
    } else {
        format!("{base}/api/chat")
    };
    let payload = serde_json::json!({
        "model": config.model,
        "stream": false,
        "format": "json",
        "options": {
            "temperature": 0.1
        },
        "messages": messages,
    });
    let resp = agent
        .post(&url)
        .send_json(payload)
        .map_err(|e| format!("Ollama HTTP error ({url}): {e}"))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("Ollama JSON decode error: {e}"))?;
    json.get("message")
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("Ollama response missing message.content: {json}"))
}

fn call_openai_compatible(
    agent: &ureq::Agent,
    config: &DispatcherConfig,
    messages: &[serde_json::Value],
) -> Result<String, String> {
    let base = config.endpoint.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    let payload = serde_json::json!({
        "model": config.model,
        "temperature": 0.1,
        "messages": messages,
    });

    let mut req = agent.post(&url);
    if let Ok(key) = std::env::var("SAG_DISPATCHER_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
    {
        if !key.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", key.trim()));
        }
    }

    let resp = req
        .send_json(payload)
        .map_err(|e| format!("OpenAI-compatible HTTP error ({url}): {e}"))?;
    let json: serde_json::Value = resp
        .into_json()
        .map_err(|e| format!("OpenAI-compatible JSON decode error: {e}"))?;
    json.get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("OpenAI-compatible response missing choices[0].message.content: {json}"))
}
