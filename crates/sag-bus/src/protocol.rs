//! Wire protocol, atomic `CommandBatch` operations, structured LLM diagnostics,
//! and JSON-RPC 2.0 request/response envelopes for `sag-bus`.

use crate::ledger::EntityChangeRecord;
use crate::revisers::{CameraPose, ReviserStatus, ReviserTarget};
use crate::volumes::InformativeVolume;
use sag_config::ConfigValue;
use sag_world::{PhysicsBody, SemanticMeta};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Top-level errors returned by `sag-bus` project loading, IPC, and client calls.
#[derive(Debug, Error)]
pub enum BusError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("RON error: {0}")]
    Ron(String),

    #[error("world error: {0}")]
    World(#[from] sag_world::WorldError),

    #[error("config error: {0}")]
    Config(#[from] sag_config::ConfigError),

    #[error("blueprint error: {0}")]
    Blueprint(#[from] sag_blueprints::BlueprintError),

    #[error("asset error: {0}")]
    Asset(#[from] sag_assets::AssetError),

    #[error("daemon not running or unreachable: {0}")]
    DaemonUnavailable(String),

    #[error("RPC error ({code}): {message}")]
    Rpc {
        code: i32,
        message: String,
        data: Option<serde_json::Value>,
    },

    #[error("{0}")]
    Message(String),
}

/// Identity of the operator submitting a [`CommandBatch`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ActorKind {
    ExternalAgent(String),
    Dispatcher(String),
    Human,
}

impl Default for ActorKind {
    fn default() -> Self {
        Self::ExternalAgent("cli".to_string())
    }
}

impl ActorKind {
    /// Returns `true` if the batch originated from a human director.
    #[inline]
    pub fn is_human(&self) -> bool {
        matches!(self, Self::Human)
    }

    /// Compact label stored in Change-Ledger entries and Reviser threads.
    pub fn label(&self) -> String {
        match self {
            Self::ExternalAgent(name) => format!("ExternalAgent({name})"),
            Self::Dispatcher(model) => format!("Dispatcher({model})"),
            Self::Human => "Human".to_string(),
        }
    }
}

/// Headless verification specification run on a Copy-on-Write world fork before committing a batch.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct VerifySpec {
    /// Number of deterministic fixed ticks to simulate headlessly before committing.
    #[serde(default)]
    pub ticks: u32,
    /// When `true`, rejects the batch if collider interpenetration is detected.
    #[serde(default)]
    pub check_clipping: bool,
    /// Optional per-tick wall-clock budget in milliseconds.
    #[serde(default)]
    pub max_tick_ms: Option<f32>,
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_true() -> bool {
    true
}

/// Atomic mutation operation inside a [`CommandBatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BusOp {
    SpawnEntity {
        name: String,
        #[serde(default)]
        role: String,
        #[serde(default)]
        slot_id: String,
        position: [f32; 3],
        #[serde(default)]
        rotation_deg: [f32; 3],
        #[serde(default = "default_scale")]
        scale: [f32; 3],
        #[serde(default)]
        volume_id: Option<String>,
        #[serde(default)]
        blueprint_id: Option<String>,
        #[serde(default)]
        physics: Option<PhysicsBody>,
        #[serde(default)]
        health: Option<f32>,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default = "default_true")]
        persistent: bool,
    },
    DespawnEntity {
        entity_id: u64,
    },
    SetTransform {
        entity_id: u64,
        position: [f32; 3],
        #[serde(default)]
        rotation_deg: Option<[f32; 3]>,
        #[serde(default)]
        scale: Option<[f32; 3]>,
    },
    SetSemanticMeta {
        entity_id: u64,
        meta: SemanticMeta,
    },
    SetHealth {
        entity_id: u64,
        current: f32,
        #[serde(default)]
        max: Option<f32>,
    },
    AddTag {
        entity_id: u64,
        tag: String,
    },
    SetParent {
        child_id: u64,
        parent_id: Option<u64>,
    },
    SetConfig {
        config: String,
        field: String,
        value: ConfigValue,
    },
    UpsertBlueprint {
        ron_source: String,
    },
    SetHumanLock {
        entity_id: u64,
        locked: bool,
    },
    AcknowledgeBatch {
        batch_id: u64,
    },
    RevertBatch {
        batch_id: u64,
    },
    UpsertVolume {
        volume: InformativeVolume,
        #[serde(default)]
        brief_markdown: Option<String>,
    },
    DeleteVolume {
        volume_id: String,
    },
    CreateReviser {
        target: ReviserTarget,
        message: String,
        #[serde(default)]
        author: Option<String>,
        #[serde(default)]
        allow_lock_override: bool,
        #[serde(default)]
        camera_pose: Option<CameraPose>,
    },
    UpdateReviserStatus {
        reviser_id: String,
        status: ReviserStatus,
        #[serde(default)]
        reply: Option<String>,
    },
    DeleteReviser {
        reviser_id: String,
    },
}

/// Canonical list of all supported [`BusOp`] variant names for progressive discovery and typo hints.
pub const KNOWN_BUS_OP_NAMES: &[&str] = &[
    "SpawnEntity",
    "DespawnEntity",
    "SetTransform",
    "SetSemanticMeta",
    "SetHealth",
    "AddTag",
    "SetParent",
    "SetConfig",
    "UpsertBlueprint",
    "SetHumanLock",
    "AcknowledgeBatch",
    "RevertBatch",
    "UpsertVolume",
    "DeleteVolume",
    "CreateReviser",
    "UpdateReviserStatus",
    "DeleteReviser",
];

/// Atomic transaction submitted to `sag-bus` for lock enforcement, CoW verification, and commit.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct CommandBatch {
    /// Monotonic batch ID (`0` lets `ProjectRuntime` auto-assign the next ID).
    #[serde(default)]
    pub batch_id: u64,
    /// Optional optimistic concurrency check against `ProjectRuntime::world_rev`.
    #[serde(default)]
    pub expected_world_rev: Option<u64>,
    #[serde(default)]
    pub actor: ActorKind,
    #[serde(default)]
    pub reviser_id: Option<String>,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub override_locks: bool,
    #[serde(default)]
    pub verify: VerifySpec,
    pub ops: Vec<BusOp>,
}

/// Severity level for a [`StructuredDiagnostic`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    PerfBudget,
}

/// Target object or subsystem referenced by a [`StructuredDiagnostic`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum DiagnosticTarget {
    Entity(u64),
    Component(String),
    Config(String),
    Blueprint(String),
    Volume(String),
    Reviser(String),
    Batch(u64),
    Protocol(String),
}

/// LLM-actionable diagnostic with machine-readable code, inline mini-schema, and fix suggestion.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StructuredDiagnostic {
    pub severity: DiagnosticSeverity,
    pub code: String,
    pub target: DiagnosticTarget,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_fix: Option<String>,
}

impl StructuredDiagnostic {
    pub fn error(
        code: impl Into<String>,
        target: DiagnosticTarget,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: DiagnosticSeverity::Error,
            code: code.into(),
            target,
            message: message.into(),
            expected_schema: None,
            suggested_fix: None,
        }
    }

    pub fn with_expected_schema(mut self, schema: impl Into<String>) -> Self {
        self.expected_schema = Some(schema.into());
        self
    }

    pub fn with_suggested_fix(mut self, fix: impl Into<String>) -> Self {
        self.suggested_fix = Some(fix.into());
        self
    }
}

/// Summary returned after an atomic [`CommandBatch`] successfully passes verification and commits.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BatchExecutionReport {
    pub batch_id: u64,
    pub committed: bool,
    pub world_rev: u64,
    pub pre_snapshot_tick: u64,
    pub verified_ticks: u32,
    pub spawned_entities: Vec<u64>,
    pub affected_entities: Vec<EntityChangeRecord>,
    pub created_revisers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<StructuredDiagnostic>,
}

/// JSON-RPC 2.0 request envelope over the local `sag-bus` IPC transport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusRequest {
    #[serde(default = "jsonrpc_version")]
    pub jsonrpc: String,
    pub id: serde_json::Value,
    pub method: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl BusRequest {
    pub fn new(
        id: impl Into<serde_json::Value>,
        method: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            jsonrpc: jsonrpc_version(),
            id: id.into(),
            method: method.into(),
            params,
        }
    }
}

/// JSON-RPC 2.0 error payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// JSON-RPC 2.0 response envelope over the local `sag-bus` IPC transport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusResponse {
    #[serde(default = "jsonrpc_version")]
    pub jsonrpc: String,
    pub id: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl BusResponse {
    pub fn ok(id: serde_json::Value, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: jsonrpc_version(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: serde_json::Value, error: RpcError) -> Self {
        Self {
            jsonrpc: jsonrpc_version(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

fn jsonrpc_version() -> String {
    "2.0".to_string()
}

/// Returns a compact JSON schema + minimal example for a named [`BusOp`] variant.
pub fn bus_op_schema_json(name: &str) -> Option<serde_json::Value> {
    let (fields, example) = match name {
        "SpawnEntity" => (
            serde_json::json!({
                "name": "String",
                "role": "String (optional)",
                "slot_id": "String (e.g. 'slot://env/pillar')",
                "position": "[f32; 3]",
                "rotation_deg": "[f32; 3] (optional)",
                "scale": "[f32; 3] (optional, default [1,1,1])",
                "volume_id": "Option<String>",
                "blueprint_id": "Option<String>",
                "physics": "Option<PhysicsBody>",
                "health": "Option<f32>",
                "tags": "Vec<String>",
                "persistent": "bool (default true)"
            }),
            r#"SpawnEntity(name: "CoverPillar", role: "cover", slot_id: "slot://env/pillar", position: (2.0, 0.0, -10.0))"#,
        ),
        "DespawnEntity" => (
            serde_json::json!({ "entity_id": "u64" }),
            r#"DespawnEntity(entity_id: 4294967296)"#,
        ),
        "SetTransform" => (
            serde_json::json!({
                "entity_id": "u64",
                "position": "[f32; 3]",
                "rotation_deg": "Option<[f32; 3]>",
                "scale": "Option<[f32; 3]>"
            }),
            r#"SetTransform(entity_id: 4294967296, position: (4.0, 0.0, -12.0))"#,
        ),
        "SetSemanticMeta" => (
            serde_json::json!({ "entity_id": "u64", "meta": "SemanticMeta" }),
            r#"SetSemanticMeta(entity_id: 4294967296, meta: SemanticMeta(name: "Gate", role: "exit", slot_id: "slot://env/gate", volume_id: Some("vol/north_exit"), blueprint_id: None))"#,
        ),
        "SetHealth" => (
            serde_json::json!({ "entity_id": "u64", "current": "f32", "max": "Option<f32>" }),
            r#"SetHealth(entity_id: 4294967296, current: 75.0, max: Some(100.0))"#,
        ),
        "AddTag" => (
            serde_json::json!({ "entity_id": "u64", "tag": "String" }),
            r#"AddTag(entity_id: 4294967296, tag: "Player")"#,
        ),
        "SetParent" => (
            serde_json::json!({ "child_id": "u64", "parent_id": "Option<u64>" }),
            r#"SetParent(child_id: 4294967297, parent_id: Some(4294967296))"#,
        ),
        "SetConfig" => (
            serde_json::json!({ "config": "String", "field": "String", "value": "ConfigValue" }),
            r#"SetConfig(config: "movement", field: "move_speed", value: Float(8.5))"#,
        ),
        "UpsertBlueprint" => (
            serde_json::json!({ "ron_source": "String (valid Blueprint RON)" }),
            r#"UpsertBlueprint(ron_source: "Blueprint(id: \"bp/idle\", schema_version: 1, state_machine: StateMachine(initial: \"Idle\", states: { \"Idle\": State() }))")"#,
        ),
        "SetHumanLock" => (
            serde_json::json!({ "entity_id": "u64", "locked": "bool" }),
            r#"SetHumanLock(entity_id: 4294967296, locked: true)"#,
        ),
        "AcknowledgeBatch" => (
            serde_json::json!({ "batch_id": "u64" }),
            r#"AcknowledgeBatch(batch_id: 1)"#,
        ),
        "RevertBatch" => (
            serde_json::json!({ "batch_id": "u64" }),
            r#"RevertBatch(batch_id: 1)"#,
        ),
        "UpsertVolume" => (
            serde_json::json!({ "volume": "InformativeVolume", "brief_markdown": "Option<String>" }),
            r#"UpsertVolume(volume: InformativeVolume(id: "vol/arena", name: "Arena", shape: OrientedBox(center: (0.0, 2.0, 0.0), half_extents: (10.0, 4.0, 10.0), yaw_deg: 0.0)), brief_markdown: Some("Main arena"))"#,
        ),
        "DeleteVolume" => (
            serde_json::json!({ "volume_id": "String" }),
            r#"DeleteVolume(volume_id: "vol/arena")"#,
        ),
        "CreateReviser" => (
            serde_json::json!({
                "target": "Entity(u64) | Volume(String) | WorldPoint([f32;3]) | AssetSlot(String)",
                "message": "String",
                "author": "Option<String>",
                "allow_lock_override": "bool",
                "camera_pose": "Option<CameraPose>"
            }),
            r#"CreateReviser(target: Volume("vol/sunken_courtyard"), message: "Add mid-lane cover pillar")"#,
        ),
        "UpdateReviserStatus" => (
            serde_json::json!({ "reviser_id": "String", "status": "ReviserStatus", "reply": "Option<String>" }),
            r#"UpdateReviserStatus(reviser_id: "rev_0001", status: Resolved, reply: Some("Looks great"))"#,
        ),
        "DeleteReviser" => (
            serde_json::json!({ "reviser_id": "String" }),
            r#"DeleteReviser(reviser_id: "rev_0001")"#,
        ),
        "all" => {
            return Some(serde_json::json!({
                "title": "BusOp",
                "kind": "op",
                "variants": KNOWN_BUS_OP_NAMES,
            }));
        }
        _ => return None,
    };

    Some(serde_json::json!({
        "title": name,
        "kind": "op",
        "fields": fields,
        "example": example,
    }))
}
