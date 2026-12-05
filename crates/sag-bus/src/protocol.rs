//! Wire protocol, atomic `CommandBatch` operations, structured LLM diagnostics,
//! and JSON-RPC 2.0 request/response envelopes for `sag-bus` (`TDD-002` §3).

use crate::ledger::EntityChangeRecord;
use crate::revisers::{CameraPose, ReviserStatus, ReviserTarget};
use crate::shm::BulkPayloadRef;
use crate::volumes::InformativeVolume;
use glam::Vec3;
use sag_assets::ObjectBundleManifest;
use sag_config::ConfigValue;
use sag_world::{GameModeRules, PhysicsBody, SemanticMeta, WorldPos};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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

/// Entity reference inside a [`CommandBatch`] resolving either a pre-existing `EntityId`
/// or a `BatchLocal` handle spawned earlier in the same atomic batch (`TDD-002` §3).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum EntityRef {
    Existing(u64),
    BatchLocal(String),
}

/// `256m` cell-relative or flat world-origin `[f32; 3]` position specifier (`TDD-002` §3).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WorldPosSpec {
    Flat([f32; 3]),
    CellRelative { cell: [i32; 3], local: [f32; 3] },
}

impl Default for WorldPosSpec {
    fn default() -> Self {
        Self::Flat([0.0, 0.0, 0.0])
    }
}

impl WorldPosSpec {
    pub fn to_world_pos_and_local(self) -> (Option<WorldPos>, Vec3) {
        match self {
            Self::Flat(p) => (None, Vec3::from_array(p)),
            Self::CellRelative { cell, local } => {
                let wp = WorldPos::new(cell, local);
                (Some(wp), Vec3::from_array(wp.local))
            }
        }
    }

    pub fn approx_flat_vec3(self) -> Vec3 {
        match self {
            Self::Flat(p) => Vec3::from_array(p),
            Self::CellRelative { cell, local } => {
                let f = WorldPos::new(cell, local).to_f64();
                Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32)
            }
        }
    }
}

/// Terrain or procedural foliage edit operation kind for [`BusOp::SculptTerrainOrFoliage`] (`TDD-002` §3 / `TDD-007`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TerrainBusOpKind {
    RaiseLower,
    Flatten,
    Smooth,
    PaintSplatLayer,
    PaintFoliageDensity,
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_true() -> bool {
    true
}

/// Atomic mutation operation inside a [`CommandBatch`] (`TDD-002` §3).
///
/// All Euler rotations use intrinsic **`EulerRot::YXZ` (`[yaw_deg, pitch_deg, roll_deg]`)**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BusOp {
    /// v2.0: Create or update `objects/<archetype_id>/archetype.ron` and propagate non-overridden defaults.
    UpsertArchetype {
        manifest: Box<ObjectBundleManifest>,
    },
    /// v2.0: Delete an `ObjectArchetype` and optionally cascade-despawn instances.
    DeleteArchetype {
        archetype_id: String,
        #[serde(default)]
        cascade_instances: bool,
    },
    /// v2.0: Spawn an instance of an `ObjectArchetype` with optional `BatchLocal` prefab hierarchy ref.
    SpawnInstance {
        #[serde(default)]
        local_ref: Option<String>,
        name: String,
        archetype_id: String,
        #[serde(default)]
        pos: WorldPosSpec,
        #[serde(default)]
        rotation_ypr_deg: [f32; 3],
        #[serde(default = "default_scale")]
        scale: [f32; 3],
        #[serde(default)]
        parent: Option<(EntityRef, Option<u32>)>,
        #[serde(default)]
        volume_id: Option<String>,
        #[serde(default)]
        overrides: BTreeMap<String, serde_json::Value>,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default = "default_true")]
        persistent: bool,
    },
    /// v2.0: Bulk-spawn up to `50,000+` instances via `memmap2` shared-memory or inline `Pod` slice (`0` JSON float parsing).
    SpawnBulkSoA {
        archetype_id: String,
        count: u32,
        payload: BulkPayloadRef,
    },
    /// Legacy/direct entity spawn (`slot_id` or `archetype_id`).
    SpawnEntity {
        name: String,
        #[serde(default)]
        role: String,
        #[serde(default)]
        slot_id: String,
        position: [f32; 3],
        #[serde(default, alias = "rotation_ypr_deg")]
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
        #[serde(default, alias = "rotation_ypr_deg")]
        rotation_deg: Option<[f32; 3]>,
        #[serde(default)]
        scale: Option<[f32; 3]>,
    },
    /// v2.0: Patch built-in or dynamic `#[repr(C)] Pod` component fields and record per-instance override bitmask.
    PatchComponent {
        entity_id: EntityRef,
        component: String,
        fields: BTreeMap<String, serde_json::Value>,
    },
    /// v2.0: Remove a component from an entity.
    RemoveComponent {
        entity_id: EntityRef,
        component: String,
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
    /// v2.0: Remove a sparse tag from an entity (`Existing` or `BatchLocal`).
    RemoveTag {
        entity_id: EntityRef,
        tag: String,
    },
    SetParent {
        child_id: u64,
        parent_id: Option<u64>,
    },
    /// v2.0: Set parent-child hierarchy with optional `SocketHash` attachment and `EntityRef` support.
    SetParentSocket {
        child: EntityRef,
        parent: Option<(EntityRef, Option<u32>)>,
    },
    /// v2.0: Independently toggle `FLAG16_TRANSFORM_LOCKED` vs `FLAG16_INSTANCE_LOCKED` (`TDD-002` §3 & §7).
    SetEntityLocks {
        entity_id: u64,
        #[serde(default)]
        transform_locked: Option<bool>,
        #[serde(default)]
        instance_locked: Option<bool>,
    },
    SetHumanLock {
        entity_id: u64,
        locked: bool,
    },
    /// v2.0: Configure level `GameModeRules` (`default_pawn_archetype`, `max_players`, respawn rules).
    SetGameMode {
        #[serde(default)]
        level_id: Option<String>,
        rules: GameModeRules,
    },
    SetConfig {
        config: String,
        field: String,
        value: ConfigValue,
    },
    UpsertBlueprint {
        ron_source: String,
    },
    /// v2.0: Remove a blueprint asset from memory and `blueprints/<slug>.bp.ron`.
    DeleteBlueprint {
        path: String,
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
    /// v2.0: Terrain heightfield / splat / foliage scatter brush patch (`TDD-002` §3 / `TDD-007`).
    SculptTerrainOrFoliage {
        cell: [i32; 2],
        op_kind: TerrainBusOpKind,
        payload: BulkPayloadRef,
    },
}

/// Canonical list of all supported [`BusOp`] variant names for progressive discovery and typo hints.
pub const KNOWN_BUS_OP_NAMES: &[&str] = &[
    "UpsertArchetype",
    "DeleteArchetype",
    "SpawnInstance",
    "SpawnBulkSoA",
    "SpawnEntity",
    "DespawnEntity",
    "SetTransform",
    "PatchComponent",
    "RemoveComponent",
    "SetSemanticMeta",
    "SetHealth",
    "AddTag",
    "RemoveTag",
    "SetParent",
    "SetParentSocket",
    "SetEntityLocks",
    "SetHumanLock",
    "SetGameMode",
    "SetConfig",
    "UpsertBlueprint",
    "DeleteBlueprint",
    "AcknowledgeBatch",
    "RevertBatch",
    "UpsertVolume",
    "DeleteVolume",
    "CreateReviser",
    "UpdateReviserStatus",
    "DeleteReviser",
    "SculptTerrainOrFoliage",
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
    /// Sequence numbers on `.sag/board.jsonl` addressed by this batch (`TDD-002` §3).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub linked_board_seqs: Vec<u64>,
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
    Archetype(String),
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

/// JSON-RPC 2.0 request envelope over the local `sag-bus` IPC transport (`TDD-002` §2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BusRequest {
    #[serde(default = "jsonrpc_version")]
    pub jsonrpc: String,
    pub id: serde_json::Value,
    pub method: String,
    /// Per-session bearer token from `.sag_cache/daemon.json` (`TDD-002` §1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<String>,
    /// Optional target `WorldInstance` (`"editor"`, `"pie-standalone"`, `"pie-server"`, `"pie-client-0..3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance: Option<String>,
    /// Optional CLI agent identifier used to renew its `90s` session lease automatically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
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
            auth: None,
            instance: None,
            agent_id: None,
            params,
        }
    }

    pub fn with_auth(mut self, token: Option<String>) -> Self {
        self.auth = token;
        self
    }

    pub fn with_instance(mut self, instance: Option<String>) -> Self {
        self.instance = instance;
        self
    }

    pub fn with_agent(mut self, agent_id: Option<String>) -> Self {
        self.agent_id = agent_id;
        self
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
        "UpsertArchetype" => (
            serde_json::json!({ "manifest": "ObjectArchetypeManifest" }),
            r#"UpsertArchetype(manifest: ObjectArchetypeManifest(schema_version: 2, archetype_id: "turret_guard", display_name: "Turret Guard", semantic_role: Character))"#,
        ),
        "DeleteArchetype" => (
            serde_json::json!({ "archetype_id": "String", "cascade_instances": "bool" }),
            r#"DeleteArchetype(archetype_id: "turret_guard", cascade_instances: false)"#,
        ),
        "SpawnInstance" => (
            serde_json::json!({
                "local_ref": "Option<String>",
                "name": "String",
                "archetype_id": "String",
                "pos": "[f32; 3] | { cell: [i32; 3], local: [f32; 3] }",
                "rotation_ypr_deg": "[f32; 3] (EulerRot::YXZ [yaw, pitch, roll] deg)",
                "scale": "[f32; 3]",
                "parent": "Option<(EntityRef, Option<u32>)>",
                "volume_id": "Option<String>",
                "overrides": "BTreeMap<String, Value>",
                "tags": "Vec<String>",
                "persistent": "bool"
            }),
            r#"SpawnInstance(local_ref: Some("t1"), name: "NorthTurret", archetype_id: "turret_guard", pos: (0.0, 0.0, -14.0), rotation_ypr_deg: (180.0, 0.0, 0.0))"#,
        ),
        "SpawnBulkSoA" => (
            serde_json::json!({
                "archetype_id": "String",
                "count": "u32",
                "payload": "InlineBytes(Vec<u8>) | SharedMem { shm_name, offset, byte_len, blake3 }"
            }),
            r#"SpawnBulkSoA(archetype_id: "courtyard_pillar", count: 50000, payload: SharedMem(shm_name: ".sag_cache/shm/bus_1.shm", offset: 0, byte_len: 2400000, blake3: [0; 32]))"#,
        ),
        "SpawnEntity" => (
            serde_json::json!({
                "name": "String",
                "role": "String (optional)",
                "slot_id": "String (e.g. 'slot://env/pillar')",
                "position": "[f32; 3]",
                "rotation_deg": "[f32; 3] (EulerRot::YXZ [yaw, pitch, roll])",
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
                "rotation_deg": "Option<[f32; 3]> ([yaw, pitch, roll] deg)",
                "scale": "Option<[f32; 3]>"
            }),
            r#"SetTransform(entity_id: 4294967296, position: (4.0, 0.0, -12.0))"#,
        ),
        "PatchComponent" => (
            serde_json::json!({
                "entity_id": "Existing(u64) | BatchLocal(String)",
                "component": "String",
                "fields": "BTreeMap<String, Value>"
            }),
            r#"PatchComponent(entity_id: Existing(4294967296), component: "Health", fields: { "current": 150.0, "max": 150.0 })"#,
        ),
        "RemoveComponent" => (
            serde_json::json!({ "entity_id": "EntityRef", "component": "String" }),
            r#"RemoveComponent(entity_id: Existing(4294967296), component: "Health")"#,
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
        "RemoveTag" => (
            serde_json::json!({ "entity_id": "EntityRef", "tag": "String" }),
            r#"RemoveTag(entity_id: Existing(4294967296), tag: "Player")"#,
        ),
        "SetParent" => (
            serde_json::json!({ "child_id": "u64", "parent_id": "Option<u64>" }),
            r#"SetParent(child_id: 4294967297, parent_id: Some(4294967296))"#,
        ),
        "SetParentSocket" => (
            serde_json::json!({ "child": "EntityRef", "parent": "Option<(EntityRef, Option<u32>)>" }),
            r#"SetParentSocket(child: BatchLocal("gun"), parent: Some((BatchLocal("turret"), None)))"#,
        ),
        "SetEntityLocks" => (
            serde_json::json!({
                "entity_id": "u64",
                "transform_locked": "Option<bool>",
                "instance_locked": "Option<bool>"
            }),
            r#"SetEntityLocks(entity_id: 4294967296, transform_locked: Some(true), instance_locked: Some(false))"#,
        ),
        "SetHumanLock" => (
            serde_json::json!({ "entity_id": "u64", "locked": "bool" }),
            r#"SetHumanLock(entity_id: 4294967296, locked: true)"#,
        ),
        "SetGameMode" => (
            serde_json::json!({ "level_id": "Option<String>", "rules": "GameModeRules" }),
            r#"SetGameMode(level_id: None, rules: GameModeRules(mode_id: "arena", default_pawn_archetype: "player_avatar", player_count_min: 1, player_count_max: 4, respawn_delay_sec: 2.5, allow_spectator_fallback: true))"#,
        ),
        "SetConfig" => (
            serde_json::json!({ "config": "String", "field": "String", "value": "ConfigValue" }),
            r#"SetConfig(config: "movement", field: "move_speed", value: Float(8.5))"#,
        ),
        "UpsertBlueprint" => (
            serde_json::json!({ "ron_source": "String (valid BlueprintDoc v2 RON)" }),
            r#"UpsertBlueprint(ron_source: "BlueprintDoc(id: \"bp/idle\", schema_version: 2, target_archetype: \"turret_guard\", state_machine: StateMachineDef(initial: \"Idle\", states: { \"Idle\": StateDef() }))")"#,
        ),
        "DeleteBlueprint" => (
            serde_json::json!({ "path": "String" }),
            r#"DeleteBlueprint(path: "blueprints/turret_guard.bp.ron")"#,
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
                "target": "Entity(u64) | Archetype { archetype_id, slot } | Volume(String) | WorldPoint([f32;3])",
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
        "SculptTerrainOrFoliage" => (
            serde_json::json!({
                "cell": "[i32; 2]",
                "op_kind": "RaiseLower | Flatten | Smooth | PaintSplatLayer | PaintFoliageDensity",
                "payload": "BulkPayloadRef"
            }),
            r#"SculptTerrainOrFoliage(cell: (0, 0), op_kind: Flatten, payload: InlineBytes([]))"#,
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
