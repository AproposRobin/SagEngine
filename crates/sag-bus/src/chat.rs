//! Context-aware live Engine Chat backed by the multi-provider BYOAI connector (`connector.rs`)
//! and atomic transactional `sag-bus` execution (`ProjectRuntime::execute_batch`).

use crate::connector::{call_provider_chat, AiConnectorConfig};
use crate::protocol::{ActorKind, BatchExecutionReport, CommandBatch, StructuredDiagnostic};
use crate::state::ProjectRuntime;
use crate::volumes::load_volume_brief;
use glam::EulerRot;
use parking_lot::RwLock;
use sag_world::EntityId;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Snapshot of the editor viewport and selection context sent alongside each Engine Chat turn.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineChatContext {
    pub selected_entity: Option<u64>,
    pub selected_volume: Option<String>,
    pub camera_pos: [f32; 3],
    pub camera_target: [f32; 3],
    pub active_mode: String,
}

/// Author role for an [`EngineChatMessage`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ChatRole {
    User,
    Agent,
    System,
}

/// Persistent UI message entry in the Engine Chat transcript.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineChatMessage {
    pub id: u64,
    pub role: ChatRole,
    pub text: String,
    pub context_tag: Option<String>,
    pub batch_id: Option<u64>,
    pub affected_count: usize,
    pub verified_ticks: u32,
    pub timestamp_utc: u64,
}

/// Output of a single completed [`run_engine_chat_turn`] execution.
#[derive(Clone, Debug)]
pub struct EngineChatTurnResult {
    pub reply_text: String,
    pub report: Option<BatchExecutionReport>,
    pub context_tag: String,
}

/// Formats a crisp single-line context tag describing the active selection and camera look-at point,
/// e.g. `"Selected ExitGate (#15) · Looking at (0.0, 0.0, -24.0)"`.
pub fn format_context_tag(runtime: &ProjectRuntime, ctx: &EngineChatContext) -> String {
    let focus = if let Some(raw) = ctx.selected_entity {
        let eid = EntityId(raw);
        let name = runtime
            .world
            .get_semantic_meta(eid)
            .filter(|m| !m.name.is_empty())
            .map(|m| m.name.as_str())
            .unwrap_or("Entity");
        format!("Selected {name} (#{})", eid.index())
    } else if let Some(ref vid) = ctx.selected_volume {
        if let Some(vol) = runtime.resolve_volume(vid) {
            format!("Selected Volume {} ({})", vol.name, vol.id)
        } else {
            format!("Selected Volume {vid}")
        }
    } else if !ctx.active_mode.trim().is_empty() {
        format!("Mode: {}", ctx.active_mode.trim())
    } else {
        "Scene Overview".to_string()
    };

    format!(
        "{focus} · Looking at ({:.1}, {:.1}, {:.1})",
        ctx.camera_target[0], ctx.camera_target[1], ctx.camera_target[2]
    )
}

/// Builds a compact live engine-context system prompt (with entity list kept <= 1200 tokens)
/// instructing the AI to reply with `{"reply": "...", "batch": <CommandBatch or null>}`.
pub fn build_engine_context_system_prompt(
    runtime: &ProjectRuntime,
    ctx: &EngineChatContext,
) -> String {
    let mut prompt = String::with_capacity(4096);

    prompt.push_str(
        "You are the built-in AI copilot for Sagittarius Engine (a live 3D game engine).\n\
         Always reply with a SINGLE JSON object using this exact envelope:\n\
         {\"reply\": \"short, helpful explanation\", \"batch\": <optional CommandBatch JSON or null>}\n\n\
         Rules:\n\
         - If the user asks an informational question (no world edit needed), set \"batch\": null and answer concisely in \"reply\".\n\
         - If the user asks to create, move, edit, delete, or tune anything in the engine, include a valid CommandBatch in \"batch\".\n\
         - Use exact 64-bit numeric `entity_id` values from context (NEVER `#index`).\n\
         - When the user says \"here\" or \"where I'm looking\", use `camera_target`. When they say \"this\" or \"selected\", use `selected_entity`.\n\
         - Respect `HumanLocked` entities and `human_tuned` config fields; do NOT attempt to mutate locked items unless authorized by an open Reviser.\n\
         - Each entry in `batch.ops` MUST be an externally-tagged JSON object: {\"OpName\": { ... }}.\n\
         - `ConfigValue` is externally tagged: {\"Float\": 9.5}, {\"Int\": 3}, {\"Bool\": true}, {\"String\": \"...\"}, {\"Vec3\": [0.0, 1.0, 0.0]}.\n\n",
    );

    // Viewport & mode header
    prompt.push_str("## Viewport & Focus\n");
    prompt.push_str(&format!(
        "- context_tag: {}\n- active_mode: {}\n- camera_pos: [{:.2}, {:.2}, {:.2}]\n- camera_target: [{:.2}, {:.2}, {:.2}]\n",
        format_context_tag(runtime, ctx),
        if ctx.active_mode.trim().is_empty() {
            "Editor"
        } else {
            ctx.active_mode.trim()
        },
        ctx.camera_pos[0],
        ctx.camera_pos[1],
        ctx.camera_pos[2],
        ctx.camera_target[0],
        ctx.camera_target[1],
        ctx.camera_target[2],
    ));

    let mut focus_volume: Option<String> = ctx.selected_volume.clone();

    // Selected entity full details
    if let Some(raw) = ctx.selected_entity {
        let eid = EntityId(raw);
        if runtime.world.is_alive(eid) {
            let meta = runtime.world.get_semantic_meta(eid);
            let tf = runtime.world.get_local_transform(eid);
            let locked = runtime.world.is_human_locked(eid);
            let unreviewed = runtime.world.is_unreviewed(eid);
            let health = runtime.world.get_health(eid);
            let tags = runtime.world.sparse().tags_of(eid);

            if focus_volume.is_none() {
                focus_volume = meta.and_then(|m| m.volume_id.clone());
            }

            let mut detail = serde_json::Map::new();
            detail.insert("entity_id".to_string(), serde_json::json!(eid.raw()));
            detail.insert("index".to_string(), serde_json::json!(eid.index()));
            detail.insert("locked".to_string(), serde_json::json!(locked));
            if unreviewed {
                detail.insert("unreviewed".to_string(), serde_json::json!(true));
            }
            if let Some(m) = meta {
                detail.insert("name".to_string(), serde_json::json!(m.name));
                detail.insert("role".to_string(), serde_json::json!(m.role));
                detail.insert("slot_id".to_string(), serde_json::json!(m.slot_id));
                if let Some(ref vid) = m.volume_id {
                    detail.insert("volume_id".to_string(), serde_json::json!(vid));
                }
                if let Some(ref bp) = m.blueprint_id {
                    detail.insert("blueprint_id".to_string(), serde_json::json!(bp));
                }
                if !m.config_refs.is_empty() {
                    detail.insert("config_refs".to_string(), serde_json::json!(m.config_refs));
                }
            }
            if let Some(t) = tf {
                let (y, x, z) = t.rotation.to_euler(EulerRot::YXZ);
                detail.insert(
                    "position".to_string(),
                    serde_json::json!([round2(t.position.x), round2(t.position.y), round2(t.position.z)]),
                );
                detail.insert(
                    "rotation_deg".to_string(),
                    serde_json::json!([
                        round2(x.to_degrees()),
                        round2(y.to_degrees()),
                        round2(z.to_degrees())
                    ]),
                );
                detail.insert(
                    "scale".to_string(),
                    serde_json::json!([round2(t.scale.x), round2(t.scale.y), round2(t.scale.z)]),
                );
            }
            if let Some(h) = health {
                detail.insert("health".to_string(), serde_json::json!([h.current, h.max]));
            }
            if !tags.is_empty() {
                detail.insert("tags".to_string(), serde_json::json!(tags));
            }

            prompt.push_str("\n## Selected Entity\n");
            prompt.push_str(
                &serde_json::to_string(&serde_json::Value::Object(detail)).unwrap_or_default(),
            );
            prompt.push('\n');
        }
    }

    // Selected volume (and brief)
    if let Some(ref vid) = focus_volume {
        if let Some(vol) = runtime.resolve_volume(vid) {
            prompt.push_str("\n## Selected Volume\n");
            prompt.push_str(&serde_json::to_string(vol).unwrap_or_default());
            prompt.push('\n');
            if let Some(brief) = load_volume_brief(&runtime.project_root, vol) {
                let capped: String = brief.chars().take(600).collect();
                prompt.push_str("Brief:\n");
                prompt.push_str(capped.trim());
                prompt.push('\n');
            }
        }
    }

    // Available Asset Slots
    let slot_ids: Vec<&str> = runtime.assets.slot_ids().collect();
    if !slot_ids.is_empty() {
        prompt.push_str("\n## Available Asset Slots\n");
        prompt.push_str(&slot_ids.join(", "));
        prompt.push('\n');
    }

    // Configs + human_tuned flags
    let config_docs: Vec<(&String, &sag_config::ConfigDocument)> =
        runtime.configs.all_docs().collect();
    if !config_docs.is_empty() {
        prompt.push_str("\n## Configs\n");
        for (doc_name, doc) in config_docs {
            let fields: Vec<String> = doc
                .fields
                .iter()
                .map(|(k, f)| {
                    let lock = if f.human_tuned { " [human_tuned]" } else { "" };
                    format!("{k} ({})={:?}{lock}", f.value.type_name(), f.value)
                })
                .collect();
            prompt.push_str(&format!("- {doc_name}: {}\n", fields.join(", ")));
        }
    }

    // Volumes overview
    if !runtime.volumes.is_empty() {
        prompt.push_str("\n## Volumes\n");
        for vol in runtime.volumes.values() {
            let c = vol.shape.center();
            let lock = if vol.locked { " [locked]" } else { "" };
            prompt.push_str(&format!(
                "- {} ({}) center=[{:.1}, {:.1}, {:.1}]{lock}\n",
                vol.id, vol.name, c.x, c.y, c.z
            ));
        }
    }

    // Compact entity list (<= 1200 tokens)
    let world_slice = runtime.query_world(ctx.selected_volume.as_deref(), 1100, false);
    prompt.push_str("\n## Live World Entities (Token-Budgeted <= 1200 tokens)\n");
    prompt.push_str(&serde_json::to_string(&world_slice).unwrap_or_default());
    prompt.push_str("\n\n");

    // 2 concise valid examples
    prompt.push_str(
        r#"## Response Format Examples

Example 1 (Scene edit — SpawnEntity + SetTransform):
{
  "reply": "Spawned a cover crate at your camera target and rotated the pillar 45 degrees.",
  "batch": {
    "reason": "Add cover crate at camera target and rotate pillar",
    "override_locks": false,
    "verify": { "ticks": 30, "check_clipping": true },
    "ops": [
      {
        "SpawnEntity": {
          "name": "TargetCoverCrate",
          "role": "cover",
          "slot_id": "slot://env/crate",
          "position": [0.0, 0.5, -10.0],
          "scale": [1.2, 1.0, 1.2]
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
}

Example 2 (Config tune — or set "batch": null for pure questions):
{
  "reply": "Increased movement.move_speed to 9.5 m/s.",
  "batch": {
    "reason": "Increase player move_speed",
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
}

Supported BusOp variants: SpawnEntity, DespawnEntity, SetTransform, SetSemanticMeta, SetHealth, AddTag, SetParent, SetConfig, UpsertBlueprint, SetHumanLock, UpsertVolume, DeleteVolume, CreateReviser, UpdateReviserStatus, DeleteReviser.
"#,
    );

    prompt
}

enum ParsedChatOutcome {
    Ok(String, Option<CommandBatch>),
    InvalidBatch {
        #[allow(dead_code)]
        reply: String,
        error: String,
    },
}

/// Parses an AI Engine Chat response into `(reply_text, Option<CommandBatch>)`.
///
/// Accepts:
/// 1. JSON envelope `{"reply": "...", "batch": <CommandBatch or null>}` (raw or inside ```` ```json ```` fences)
/// 2. Raw `CommandBatch` JSON (raw or fenced)
/// 3. Plain text informational reply (returns `(text, None)`)
pub fn parse_engine_chat_response(raw: &str) -> (String, Option<CommandBatch>) {
    match parse_engine_chat_response_internal(raw) {
        ParsedChatOutcome::Ok(reply, batch) => (reply, batch),
        ParsedChatOutcome::InvalidBatch { reply, .. } => (reply, None),
    }
}

fn parse_engine_chat_response_internal(raw: &str) -> ParsedChatOutcome {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ParsedChatOutcome::Ok(String::new(), None);
    }

    let mut candidates: Vec<&str> = Vec::with_capacity(3);
    candidates.push(trimmed);

    // Extract first fenced code block if present
    if let Some(unfenced) = extract_fenced_block(trimmed) {
        if unfenced != trimmed {
            candidates.push(unfenced);
        }
    }

    // Extract outermost {...} slice if present
    let base_for_braces = candidates.last().copied().unwrap_or(trimmed);
    if let (Some(first), Some(last)) = (base_for_braces.find('{'), base_for_braces.rfind('}')) {
        if first < last {
            let slice = &base_for_braces[first..=last];
            if !candidates.contains(&slice) {
                candidates.push(slice);
            }
        }
    }

    for candidate in candidates {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };

        // 1. Envelope format: { "reply": ..., "batch": ... }
        if obj.contains_key("reply") || obj.contains_key("batch") {
            let reply_str = obj
                .get("reply")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");

            match obj.get("batch") {
                None | Some(serde_json::Value::Null) => {
                    let final_reply = if !reply_str.is_empty() {
                        reply_str.to_string()
                    } else {
                        trimmed.to_string()
                    };
                    return ParsedChatOutcome::Ok(final_reply, None);
                }
                Some(batch_val) => match serde_json::from_value::<CommandBatch>(batch_val.clone()) {
                    Ok(batch) => {
                        let final_reply = if !reply_str.is_empty() {
                            reply_str.to_string()
                        } else if !batch.reason.trim().is_empty() {
                            batch.reason.trim().to_string()
                        } else {
                            format!("Applied {} engine operation(s).", batch.ops.len())
                        };
                        return ParsedChatOutcome::Ok(final_reply, Some(batch));
                    }
                    Err(e) => {
                        let fallback_reply = if !reply_str.is_empty() {
                            reply_str.to_string()
                        } else {
                            trimmed.to_string()
                        };
                        return ParsedChatOutcome::InvalidBatch {
                            reply: fallback_reply,
                            error: format!("invalid CommandBatch inside 'batch': {e}"),
                        };
                    }
                },
            }
        }

        // 2. Raw CommandBatch format: { "ops": [...], ... }
        if obj.contains_key("ops") {
            if let Ok(batch) = serde_json::from_value::<CommandBatch>(val) {
                let final_reply = if !batch.reason.trim().is_empty() {
                    batch.reason.trim().to_string()
                } else {
                    format!("Applied {} engine operation(s).", batch.ops.len())
                };
                return ParsedChatOutcome::Ok(final_reply, Some(batch));
            }
        }
    }

    // 3. Plain-text fallback
    ParsedChatOutcome::Ok(trimmed.to_string(), None)
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let start = text.find("```")?;
    let after_ticks = &text[start + 3..];
    let body_start = after_ticks.find('\n').map(|i| i + 1).unwrap_or(0);
    let body = &after_ticks[body_start..];
    let inner = if let Some(end) = body.find("```") {
        &body[..end]
    } else {
        body
    };
    Some(inner.trim())
}

/// Runs one live Engine Chat turn off-lock against the configured AI provider, executing any
/// returned [`CommandBatch`] via `runtime.write().execute_batch(batch)` (actor: `Dispatcher(model)`)
/// and retrying up to `cfg.max_attempts` times with exact [`StructuredDiagnostic`] feedback on validation errors.
pub fn run_engine_chat_turn(
    cfg: &AiConnectorConfig,
    runtime: &Arc<RwLock<ProjectRuntime>>,
    ctx: &EngineChatContext,
    history: &[EngineChatMessage],
    user_text: &str,
) -> Result<EngineChatTurnResult, String> {
    let (context_tag, system_prompt) = {
        let rt = runtime.read();
        (
            format_context_tag(&rt, ctx),
            build_engine_context_system_prompt(&rt, ctx),
        )
    };

    // Build compact recent history (last 12 User/Agent turns) + current user turn.
    let mut messages: Vec<(String, String)> = history
        .iter()
        .filter(|m| matches!(m.role, ChatRole::User | ChatRole::Agent) && !m.text.trim().is_empty())
        .rev()
        .take(12)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|m| {
            let role = match m.role {
                ChatRole::User => "user",
                ChatRole::Agent => "assistant",
                ChatRole::System => "user",
            };
            (role.to_string(), m.text.clone())
        })
        .collect();

    messages.push((
        "user".to_string(),
        format!("[Context: {context_tag}]\n{}", user_text.trim()),
    ));

    let max_attempts = cfg.max_attempts.max(1);
    let mut last_error = String::new();

    for attempt in 1..=max_attempts {
        let raw_text = match call_provider_chat(cfg, &system_prompt, &messages) {
            Ok(text) => text,
            Err(http_err) => {
                // Fail fast on non-retryable configuration / authentication errors.
                if is_fatal_connector_error(&http_err) {
                    return Err(http_err);
                }
                last_error = format!("attempt {attempt}/{max_attempts}: {http_err}");
                continue;
            }
        };

        match parse_engine_chat_response_internal(&raw_text) {
            ParsedChatOutcome::InvalidBatch { error, .. } => {
                last_error = format!("attempt {attempt}/{max_attempts}: {error}");
                messages.push(("assistant".to_string(), raw_text));
                messages.push((
                    "user".to_string(),
                    format!(
                        "Your response contained an invalid 'batch' field: {error}. Fix the CommandBatch JSON and reply with valid {{\"reply\": \"...\", \"batch\": ...}} JSON."
                    ),
                ));
            }
            ParsedChatOutcome::Ok(reply_text, None) => {
                return Ok(EngineChatTurnResult {
                    reply_text,
                    report: None,
                    context_tag,
                });
            }
            ParsedChatOutcome::Ok(reply_text, Some(mut batch)) => {
                if batch.ops.is_empty() {
                    return Ok(EngineChatTurnResult {
                        reply_text,
                        report: None,
                        context_tag,
                    });
                }

                batch.actor = ActorKind::Dispatcher(cfg.model.clone());

                let exec_res = {
                    let mut rt = runtime.write();
                    rt.execute_batch(batch)
                };

                match exec_res {
                    Ok(report) => {
                        return Ok(EngineChatTurnResult {
                            reply_text,
                            report: Some(report),
                            context_tag,
                        });
                    }
                    Err(diagnostics) => {
                        let diag_summary = format_diagnostics_summary(&diagnostics);
                        let diag_json = serde_json::to_string_pretty(&diagnostics)
                            .unwrap_or_else(|_| diag_summary.clone());
                        last_error = format!("attempt {attempt}/{max_attempts}: {diag_summary}");
                        messages.push(("assistant".to_string(), raw_text));
                        messages.push((
                            "user".to_string(),
                            format!(
                                "Your CommandBatch was rejected by sag-bus with StructuredDiagnostic error(s):\n{diag_json}\nFix every diagnostic and reply with valid {{\"reply\": \"...\", \"batch\": ...}} JSON (or set \"batch\": null and explain if blocked by a lock)."
                            ),
                        ));
                    }
                }
            }
        }
    }

    Err(format!(
        "Engine Chat exhausted {max_attempts} attempt(s): {last_error}"
    ))
}

fn is_fatal_connector_error(err: &str) -> bool {
    err.contains("requires an API key")
        || err.contains("External Agent mode")
        || err.contains("endpoint cannot be empty")
        || err.contains("model name cannot be empty")
        || err.contains("HTTP 401")
        || err.contains("HTTP 403")
}

fn format_diagnostics_summary(diagnostics: &[StructuredDiagnostic]) -> String {
    diagnostics
        .iter()
        .map(|d| format!("[{}] {}", d.code, d.message))
        .collect::<Vec<_>>()
        .join("; ")
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}
