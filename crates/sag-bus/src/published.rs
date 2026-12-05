//! Wait-free `ArcSwap<PublishedWorldView>`, `O(log N + K)` spatial query index with `--cursor`
//! pagination, Multi-World `InstanceRouter`, bounded Stage-1 `BusIngestQueue`, and coalesced
//! background atomic `temp + rename` RON persistence (`TDD-002` §2–§6).

#![allow(clippy::result_large_err)]

use crate::connect::ActiveLeaseSummary;
use crate::ledger::{ChangeLedgerEntry, ReviewState};
use crate::protocol::{
    bus_op_schema_json, BatchExecutionReport, CommandBatch, DiagnosticTarget, StructuredDiagnostic,
    KNOWN_BUS_OP_NAMES,
};
use crate::revisers::{ReviserTarget, ReviserTicket};
use crate::state::{closest_match, ProjectRuntime};
use crate::volumes::{load_volume_brief, volume_schema_json, InformativeVolume};
use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use glam::{EulerRot, Quat, Vec3};
use parking_lot::{Condvar, Mutex, RwLock};
use sag_blueprints::{blueprint_schema_json, KNOWN_ACTION_NAMES};
use sag_kernel::FramePerfDigest;
use sag_world::{
    save_level_ron, EntityId, PhysicsWorld, World, FLAG16_INSTANCE_LOCKED, FLAG16_TRANSFORM_LOCKED,
    FLAG_HUMAN_LOCKED, FLAG_PERSISTENT, FLAG_REPLICATED, FLAG_UNREVIEWED,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Spatial grid cell size (`16m`) for `O(1 + K)` volume and area queries on `1M+`-entity worlds.
const SPATIAL_BUCKET_METERS: f32 = 16.0;

#[inline]
fn pos_to_bucket16(p: Vec3) -> [i32; 3] {
    [
        (p.x / SPATIAL_BUCKET_METERS).floor() as i32,
        (p.y / SPATIAL_BUCKET_METERS).floor() as i32,
        (p.z / SPATIAL_BUCKET_METERS).floor() as i32,
    ]
}

/// Lazily materialized spatial & volume lookup index cached per immutable `world_rev`.
pub struct SpatialQueryIndex {
    by_volume: HashMap<String, Vec<EntityId>>,
    grid_16m: HashMap<[i32; 3], Vec<EntityId>>,
    by_world_cell: HashMap<[i32; 3], Vec<EntityId>>,
}

impl SpatialQueryIndex {
    pub fn build(world: &World) -> Self {
        let mut by_volume: HashMap<String, Vec<EntityId>> = HashMap::new();
        let mut grid_16m: HashMap<[i32; 3], Vec<EntityId>> = HashMap::new();
        let mut by_world_cell: HashMap<[i32; 3], Vec<EntityId>> = HashMap::new();

        for eid in world.entities() {
            if let Some(meta) = world.get_semantic_meta(eid) {
                if let Some(ref vid) = meta.volume_id {
                    by_volume.entry(vid.clone()).or_default().push(eid);
                }
            }
            if let Some(wp) = world.get_world_pos(eid) {
                by_world_cell
                    .entry(wp.cell)
                    .or_default()
                    .push(eid);
            }
            if let Some(tf) = world.get_local_transform(eid) {
                let world_p = world
                    .get_world_pos(eid)
                    .map(|wp| {
                        let f = wp.to_f64();
                        Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32)
                    })
                    .unwrap_or(tf.position);
                grid_16m
                    .entry(pos_to_bucket16(world_p))
                    .or_default()
                    .push(eid);
            }
        }

        Self {
            by_volume,
            grid_16m,
            by_world_cell,
        }
    }
}

/// Keyset pagination cursor (`rank:dist_mm:raw_entity_id` or legacy integer offset).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum QueryCursor {
    Offset(usize),
    Keyset {
        rev_rank: u8,
        dist_mm: u64,
        entity_raw: u64,
    },
}

impl QueryCursor {
    pub fn parse(raw: Option<&str>) -> Option<Self> {
        let s = raw?.trim();
        if s.is_empty() {
            return None;
        }
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() == 3 {
            if let (Ok(rev_rank), Ok(dist_mm), Ok(entity_raw)) = (
                parts[0].parse::<u8>(),
                parts[1].parse::<u64>(),
                parts[2].parse::<u64>(),
            ) {
                return Some(Self::Keyset {
                    rev_rank,
                    dist_mm,
                    entity_raw,
                });
            }
        }
        s.parse::<usize>().ok().map(Self::Offset)
    }

    pub fn format_keyset(rev_rank: u8, dist_mm: u64, entity_raw: u64) -> String {
        format!("{rev_rank}:{dist_mm}:{entity_raw}")
    }
}

/// Immutable wait-free world snapshot published via [`ArcSwap`] at Stage 7 (`ReplicationAndObs`)
/// or after committed bus transactions (`0.00 ms` simulation lock contention for CLI read floods).
pub struct PublishedWorldView {
    pub instance_id: String,
    pub project_name: String,
    pub project_root: PathBuf,
    pub start_level: String,
    pub world_rev: u64,
    pub tick: u64,
    pub world: World,
    pub physics: PhysicsWorld,
    pub volumes: Arc<BTreeMap<String, InformativeVolume>>,
    pub volume_briefs: Arc<BTreeMap<String, String>>,
    pub revisers: Arc<BTreeMap<String, ReviserTicket>>,
    pub ledger: Arc<Vec<ChangeLedgerEntry>>,
    pub config_names: Arc<Vec<String>>,
    pub config_schemas: Arc<BTreeMap<String, serde_json::Value>>,
    pub blueprint_ids: Arc<Vec<String>>,
    pub blueprint_docs: Arc<BTreeMap<String, serde_json::Value>>,
    pub archetype_manifests: Arc<BTreeMap<String, serde_json::Value>>,
    pub slot_schemas: Arc<BTreeMap<String, serde_json::Value>>,
    pub enabled_plugins: Arc<Vec<String>>,
    pub last_perf: FramePerfDigest,
    spatial_index: Arc<OnceLock<SpatialQueryIndex>>,
}

impl PublishedWorldView {
    /// Captures an `O(1)` CoW [`PublishedWorldView`] from a [`ProjectRuntime`].
    /// Reuses `prev`'s spatial index and static metadata `Arc`s whenever `world_rev` is unchanged!
    pub fn from_runtime(
        rt: &ProjectRuntime,
        instance_id: impl Into<String>,
        prev: Option<&PublishedWorldView>,
    ) -> Self {
        let instance_id = instance_id.into();
        let reuse_static = prev.is_some_and(|p| p.world_rev == rt.world_rev);

        let (
            volumes,
            volume_briefs,
            revisers,
            ledger,
            config_names,
            config_schemas,
            blueprint_ids,
            blueprint_docs,
            archetype_manifests,
            slot_schemas,
            enabled_plugins,
            spatial_index,
        ) = if let (true, Some(p)) = (reuse_static, prev) {
            (
                Arc::clone(&p.volumes),
                Arc::clone(&p.volume_briefs),
                Arc::clone(&p.revisers),
                Arc::clone(&p.ledger),
                Arc::clone(&p.config_names),
                Arc::clone(&p.config_schemas),
                Arc::clone(&p.blueprint_ids),
                Arc::clone(&p.blueprint_docs),
                Arc::clone(&p.archetype_manifests),
                Arc::clone(&p.slot_schemas),
                Arc::clone(&p.enabled_plugins),
                Arc::clone(&p.spatial_index),
            )
        } else {
            let mut briefs = BTreeMap::new();
            if rt.project_root.is_dir() {
                for (vid, vol) in &rt.volumes {
                    if let Some(md) = load_volume_brief(&rt.project_root, vol) {
                        briefs.insert(vid.clone(), md.chars().take(240).collect());
                    }
                }
            }
            let cfg_names: Vec<String> = rt.configs.all_docs().map(|(k, _)| k.clone()).collect();
            let mut cfg_schemas = BTreeMap::new();
            for name in &cfg_names {
                if let Some(s) = rt.configs.schema_json(name) {
                    cfg_schemas.insert(name.clone(), s);
                }
            }
            let bp_ids: Vec<String> = rt.blueprints.blueprints().keys().cloned().collect();
            let mut bp_docs = BTreeMap::new();
            for (id, doc) in rt.blueprints.blueprints() {
                bp_docs.insert(
                    id.clone(),
                    serde_json::json!({
                        "kind": "blueprint",
                        "id": doc.id,
                        "schema_version": doc.schema_version,
                        "target_archetype": doc.target_archetype,
                        "initial_state": doc.state_machine.initial,
                        "states": doc.state_machine.states.keys().collect::<Vec<_>>(),
                    }),
                );
            }
            let mut arch_manifests = BTreeMap::new();
            for (aid, bundle) in rt.assets.bundles() {
                arch_manifests.insert(
                    aid.clone(),
                    serde_json::to_value(bundle).unwrap_or_default(),
                );
            }
            let mut slots = BTreeMap::new();
            for sid in rt.assets.slot_ids() {
                if let Some(slot) = rt.assets.get_slot(sid) {
                    slots.insert(
                        sid.to_string(),
                        serde_json::json!({
                            "kind": "slot",
                            "slot_id": sid,
                            "slot": slot,
                        }),
                    );
                }
            }
            (
                Arc::new(rt.volumes.clone()),
                Arc::new(briefs),
                Arc::new(rt.revisers.clone()),
                Arc::new(rt.ledger.clone()),
                Arc::new(cfg_names),
                Arc::new(cfg_schemas),
                Arc::new(bp_ids),
                Arc::new(bp_docs),
                Arc::new(arch_manifests),
                Arc::new(slots),
                Arc::new(rt.enabled_plugins.clone()),
                Arc::new(OnceLock::new()),
            )
        };

        Self {
            instance_id,
            project_name: rt.project_name.clone(),
            project_root: rt.project_root.clone(),
            start_level: rt.start_level.clone(),
            world_rev: rt.world_rev,
            tick: rt.world.tick(),
            world: rt.world.fork_snapshot(),
            physics: rt.physics.fork_for_pie(),
            volumes,
            volume_briefs,
            revisers,
            ledger,
            config_names,
            config_schemas,
            blueprint_ids,
            blueprint_docs,
            archetype_manifests,
            slot_schemas,
            enabled_plugins,
            last_perf: rt.last_perf.clone(),
            spatial_index,
        }
    }

    /// Creates a lightweight PIE/Mesh world view for an active `WorldInstance` sharing metadata `Arc`s.
    pub fn from_world_instance(
        instance_id: impl Into<String>,
        world: &World,
        physics: &PhysicsWorld,
        editor_view: &PublishedWorldView,
    ) -> Self {
        Self {
            instance_id: instance_id.into(),
            project_name: editor_view.project_name.clone(),
            project_root: editor_view.project_root.clone(),
            start_level: editor_view.start_level.clone(),
            world_rev: editor_view.world_rev,
            tick: world.tick(),
            world: world.fork_snapshot(),
            physics: physics.fork_for_pie(),
            volumes: Arc::clone(&editor_view.volumes),
            volume_briefs: Arc::clone(&editor_view.volume_briefs),
            revisers: Arc::clone(&editor_view.revisers),
            ledger: Arc::clone(&editor_view.ledger),
            config_names: Arc::clone(&editor_view.config_names),
            config_schemas: Arc::clone(&editor_view.config_schemas),
            blueprint_ids: Arc::clone(&editor_view.blueprint_ids),
            blueprint_docs: Arc::clone(&editor_view.blueprint_docs),
            archetype_manifests: Arc::clone(&editor_view.archetype_manifests),
            slot_schemas: Arc::clone(&editor_view.slot_schemas),
            enabled_plugins: Arc::clone(&editor_view.enabled_plugins),
            last_perf: editor_view.last_perf.clone(),
            spatial_index: Arc::new(OnceLock::new()),
        }
    }

    #[inline]
    pub fn spatial_index(&self) -> &SpatialQueryIndex {
        self.spatial_index
            .get_or_init(|| SpatialQueryIndex::build(&self.world))
    }

    pub fn resolve_volume(&self, id: &str) -> Option<&InformativeVolume> {
        if let Some(v) = self.volumes.get(id) {
            return Some(v);
        }
        let prefixed = format!("vol/{}", id.trim_start_matches("vol/"));
        self.volumes.get(&prefixed)
    }

    /// `< 1 KB` capability discovery index served wait-free from [`PublishedWorldView`].
    pub fn discover_json(&self) -> serde_json::Value {
        let volumes: Vec<&str> = self.volumes.keys().map(String::as_str).take(12).collect();
        let configs: Vec<&str> = self.config_names.iter().map(String::as_str).take(12).collect();
        let blueprints: Vec<&str> = self.blueprint_ids.iter().map(String::as_str).take(10).collect();
        let archetypes: Vec<&str> = self
            .archetype_manifests
            .keys()
            .map(String::as_str)
            .take(10)
            .collect();
        let open_revisers = self.revisers.values().filter(|r| r.status.is_open()).count();
        let unreviewed = self
            .ledger
            .iter()
            .filter(|e| e.review_state == ReviewState::Unreviewed)
            .count();
        let game_mode = self
            .world
            .game_mode_rules()
            .map(|g| g.mode_id.as_str())
            .unwrap_or("default");

        serde_json::json!({
            "project": self.project_name,
            "ver": "2.0.0",
            "instance": self.instance_id,
            "rev": self.world_rev,
            "tick": self.tick,
            "game_mode": game_mode,
            "entities": self.world.entity_count(),
            "archetypes": archetypes,
            "volumes": volumes,
            "configs": configs,
            "blueprints": blueprints,
            "plugins": *self.enabled_plugins,
            "open_revisers": open_revisers,
            "unreviewed": unreviewed,
            "verbs": [
                "connect", "status", "board.list", "discover", "schema",
                "archetype.list", "archetype.inspect", "world.query", "world.tx", "probe",
                "reviser.list", "ledger.list", "pie.verify", "net.verify"
            ]
        })
    }

    /// Wait-free progressive schema lookup (`component`, `archetype`, `blueprint`, `config`, `gamemode`, `ui`, `volume`, `op`, `slot`).
    pub fn schema_json(&self, kind: &str, name: &str) -> Result<serde_json::Value, StructuredDiagnostic> {
        match kind.to_ascii_lowercase().as_str() {
            "component" | "comp" => {
                if let Some(schema) = self.world.schemas().get(name) {
                    let mut example_obj = serde_json::Map::new();
                    for f in &schema.fields {
                        example_obj.insert(f.name.clone(), f.default_value.clone());
                    }
                    Ok(serde_json::json!({
                        "kind": "component",
                        "name": schema.name,
                        "version": schema.version,
                        "schema_hash": schema.schema_hash(),
                        "replicate": schema.replicate,
                        "fields": schema.fields,
                        "example": serde_json::Value::Object(example_obj),
                    }))
                } else {
                    let candidates: Vec<&str> = self
                        .world
                        .schemas()
                        .list()
                        .into_iter()
                        .map(|s| s.name.as_str())
                        .collect();
                    let suggestion = closest_match(name, candidates.iter().copied());
                    Err(StructuredDiagnostic::error(
                        "SAG_E004_UNKNOWN_SCHEMA",
                        DiagnosticTarget::Component(name.to_string()),
                        format!("Unknown component schema '{name}'"),
                    )
                    .with_expected_schema(format!("Known components: {}", candidates.join(", ")))
                    .with_suggested_fix(
                        suggestion
                            .map(|s| format!("Did you mean '{s}'?"))
                            .unwrap_or_else(|| "Run `sag discover` to inspect project capabilities.".to_string()),
                    ))
                }
            }
            "archetype" | "object" => {
                if name.is_empty() || name.eq_ignore_ascii_case("all") || name.eq_ignore_ascii_case("ObjectArchetypeManifest") {
                    return Ok(serde_json::json!({
                        "kind": "archetype",
                        "title": "ObjectArchetypeManifest",
                        "archetypes": self.archetype_manifests.keys().collect::<Vec<_>>(),
                        "example": "ObjectArchetypeManifest(schema_version: 2, archetype_id: \"turret_guard\", display_name: \"Turret Guard\", semantic_role: Character)",
                    }));
                }
                if let Some(m) = self.archetype_manifests.get(name) {
                    return Ok(serde_json::json!({
                        "kind": "archetype",
                        "archetype_id": name,
                        "manifest": m,
                    }));
                }
                let candidates: Vec<&str> = self.archetype_manifests.keys().map(String::as_str).collect();
                let suggestion = closest_match(name, candidates.iter().copied());
                Err(StructuredDiagnostic::error(
                    "SAG_E004_UNKNOWN_SCHEMA",
                    DiagnosticTarget::Protocol(name.to_string()),
                    format!("Unknown ObjectArchetype '{name}'"),
                )
                .with_expected_schema(format!("Known archetypes: {}", candidates.join(", ")))
                .with_suggested_fix(
                    suggestion
                        .map(|s| format!("Did you mean '{s}'?"))
                        .unwrap_or_else(|| "Check objects/<id>/archetype.ron.".to_string()),
                ))
            }
            "config" | "cfg" => {
                if let Some(schema) = self.config_schemas.get(name) {
                    Ok(schema.clone())
                } else {
                    let candidates: Vec<&str> = self.config_names.iter().map(String::as_str).collect();
                    let suggestion = closest_match(name, candidates.iter().copied());
                    Err(StructuredDiagnostic::error(
                        "SAG_E004_UNKNOWN_SCHEMA",
                        DiagnosticTarget::Config(name.to_string()),
                        format!("Unknown config '{name}'"),
                    )
                    .with_expected_schema(format!("Known configs: {}", candidates.join(", ")))
                    .with_suggested_fix(
                        suggestion
                            .map(|s| format!("Did you mean '{s}'?"))
                            .unwrap_or_else(|| "Check configs/*.ron files.".to_string()),
                    ))
                }
            }
            "blueprint" | "bp" => {
                if name.is_empty()
                    || name.eq_ignore_ascii_case("doc")
                    || name.eq_ignore_ascii_case("Blueprint")
                    || name.eq_ignore_ascii_case("BlueprintDoc")
                    || name.eq_ignore_ascii_case("all")
                {
                    return Ok(blueprint_schema_json());
                }
                if KNOWN_ACTION_NAMES.contains(&name) {
                    return Ok(serde_json::json!({
                        "kind": "blueprint_action",
                        "name": name,
                    }));
                }
                if let Some(doc) = self.blueprint_docs.get(name) {
                    return Ok(doc.clone());
                }
                let mut candidates: Vec<&str> = vec!["BlueprintDoc"];
                candidates.extend_from_slice(KNOWN_ACTION_NAMES);
                candidates.extend(self.blueprint_ids.iter().map(String::as_str));
                let suggestion = closest_match(name, candidates.iter().copied());
                Err(StructuredDiagnostic::error(
                    "SAG_E004_UNKNOWN_SCHEMA",
                    DiagnosticTarget::Blueprint(name.to_string()),
                    format!("Unknown blueprint schema or action '{name}'"),
                )
                .with_expected_schema(format!(
                    "Use 'BlueprintDoc' or an action: {}",
                    KNOWN_ACTION_NAMES.join(", ")
                ))
                .with_suggested_fix(
                    suggestion
                        .map(|s| format!("Did you mean '{s}'?"))
                        .unwrap_or_else(|| "Try `sag schema blueprint BlueprintDoc`.".to_string()),
                ))
            }
            "gamemode" | "game_mode" => Ok(serde_json::json!({
                "kind": "gamemode",
                "title": "GameModeRules",
                "active": self.world.game_mode_rules(),
                "example": "GameModeRules(mode_id: \"arena\", default_pawn_archetype: \"player_avatar\", player_count_min: 1, player_count_max: 4, respawn_delay_sec: 2.5, allow_spectator_fallback: true)",
            })),
            "ui" | "hud" => Ok(serde_json::json!({
                "kind": "ui",
                "title": "HudLayoutAsset",
                "widgets": ["AnchorContainer", "FlexStack", "TextLabel", "ProgressBar", "ReticleCrosshair", "MinimapView"],
            })),
            "volume" | "vol" => Ok(volume_schema_json()),
            "op" | "bus_op" => {
                if let Some(schema) = bus_op_schema_json(name) {
                    Ok(schema)
                } else {
                    let suggestion = closest_match(name, KNOWN_BUS_OP_NAMES.iter().copied());
                    Err(StructuredDiagnostic::error(
                        "SAG_E004_UNKNOWN_SCHEMA",
                        DiagnosticTarget::Protocol(name.to_string()),
                        format!("Unknown BusOp '{name}'"),
                    )
                    .with_expected_schema(format!("Known BusOps: {}", KNOWN_BUS_OP_NAMES.join(", ")))
                    .with_suggested_fix(
                        suggestion
                            .map(|s| format!("Did you mean '{s}'?"))
                            .unwrap_or_else(|| "Try `sag schema op all`.".to_string()),
                    ))
                }
            }
            "slot" | "asset_slot" => {
                if let Some(slot) = self.slot_schemas.get(name) {
                    Ok(slot.clone())
                } else {
                    let candidates: Vec<&str> = self.slot_schemas.keys().map(String::as_str).collect();
                    let suggestion = closest_match(name, candidates.iter().copied());
                    Err(StructuredDiagnostic::error(
                        "SAG_E004_UNKNOWN_SCHEMA",
                        DiagnosticTarget::Protocol(name.to_string()),
                        format!("Unknown asset slot '{name}'"),
                    )
                    .with_expected_schema(format!("Known slots: {}", candidates.join(", ")))
                    .with_suggested_fix(
                        suggestion
                            .map(|s| format!("Did you mean '{s}'?"))
                            .unwrap_or_else(|| "Check objects/<id>/archetype.ron or assets/slots.ron.".to_string()),
                    ))
                }
            }
            other => {
                let valid_kinds = [
                    "component",
                    "archetype",
                    "config",
                    "blueprint",
                    "gamemode",
                    "ui",
                    "volume",
                    "op",
                    "slot",
                ];
                let suggestion = closest_match(other, valid_kinds.iter().copied());
                Err(StructuredDiagnostic::error(
                    "SAG_E003_UNKNOWN_SCHEMA_KIND",
                    DiagnosticTarget::Protocol(other.to_string()),
                    format!("Unknown schema kind '{other}'"),
                )
                .with_expected_schema(format!("Valid kinds: {}", valid_kinds.join(", ")))
                .with_suggested_fix(
                    suggestion
                        .map(|s| format!("Did you mean '{s}'?"))
                        .unwrap_or_else(|| "Use component, archetype, config, blueprint, gamemode, ui, volume, op, or slot.".to_string()),
                ))
            }
        }
    }

    /// Lists all registered `ObjectArchetype`s and their live instance counts (`sag archetype list`).
    pub fn list_archetypes_json(&self) -> serde_json::Value {
        let items: Vec<serde_json::Value> = self
            .archetype_manifests
            .iter()
            .map(|(slug, manifest)| {
                let target_id = sag_world::ObjectArchetypeId::from_slug(slug);
                let count = self.world.entities_of_object_archetype(target_id).len();
                serde_json::json!({
                    "archetype_id": slug,
                    "display_name": manifest.get("display_name").and_then(|v| v.as_str()).unwrap_or(slug),
                    "semantic_role": manifest.get("semantic_role").cloned().unwrap_or(serde_json::Value::Null),
                    "instance_count": count,
                })
            })
            .collect();
        serde_json::json!({
            "instance": self.instance_id,
            "count": items.len(),
            "archetypes": items,
        })
    }

    /// Inspects an `ObjectArchetype` (`sag archetype inspect <id>`), including live instance count.
    pub fn inspect_archetype_json(&self, archetype_id: &str) -> Result<serde_json::Value, StructuredDiagnostic> {
        let Some(manifest) = self.archetype_manifests.get(archetype_id) else {
            let candidates: Vec<&str> = self.archetype_manifests.keys().map(String::as_str).collect();
            let suggestion = closest_match(archetype_id, candidates.iter().copied());
            return Err(StructuredDiagnostic::error(
                "SAG_E004_UNKNOWN_SCHEMA",
                DiagnosticTarget::Protocol(archetype_id.to_string()),
                format!("ObjectArchetype '{archetype_id}' not found"),
            )
            .with_suggested_fix(
                suggestion
                    .map(|s| format!("Did you mean '{s}'?"))
                    .unwrap_or_else(|| "Run `sag discover` to list archetypes.".to_string()),
            ));
        };

        let target_id = sag_world::ObjectArchetypeId::from_slug(archetype_id);
        let instance_count = self.world.entities_of_object_archetype(target_id).len();

        Ok(serde_json::json!({
            "archetype_id": archetype_id,
            "instance_count": instance_count,
            "manifest": manifest,
        }))
    }

    /// `O(1 + K)` spatial-bucketed world query with `--volume`, `--cell`, and `--cursor` keyset pagination.
    pub fn query_world_ext(
        &self,
        volume_id: Option<&str>,
        cell_filter: Option<[i32; 3]>,
        budget_tokens: usize,
        include_components: bool,
        cursor: Option<&str>,
    ) -> serde_json::Value {
        let resolved_vol = volume_id.and_then(|vid| self.resolve_volume(vid));
        let vol_center = resolved_vol.map(|v| v.shape.center());
        let parsed_cursor = QueryCursor::parse(cursor);

        let mut reviser_entities: BTreeSet<EntityId> = BTreeSet::new();
        for rev in self.revisers.values() {
            if rev.status.is_open() {
                if let ReviserTarget::Entity(raw) = rev.target {
                    reviser_entities.insert(EntityId::upgrade_legacy_v1_raw(raw).canonical());
                }
            }
        }

        let budget = budget_tokens.max(64);
        let max_chars = ((budget as f64) * 3.8).floor() as usize;

        // Fast spatial path when `--volume` or `--cell` is specified (`O(1 + K)` via 16m spatial buckets!).
        let matched: Vec<(u8, u64, EntityId)> = if volume_id.is_some() || cell_filter.is_some() {
            let idx = self.spatial_index();
            let mut candidates: BTreeSet<EntityId> = BTreeSet::new();

            if let Some(cell) = cell_filter {
                if let Some(list) = idx.by_world_cell.get(&cell) {
                    candidates.extend(list.iter().copied());
                } else if cell == [0, 0, 0] {
                    // Entities without explicit WorldPos default to Cell (0,0,0).
                    for list in idx.grid_16m.values() {
                        for &eid in list {
                            if self.world.get_world_pos(eid).is_none_or(|wp| wp.cell == [0, 0, 0]) {
                                candidates.insert(eid);
                            }
                        }
                    }
                }
            } else if let Some(vid) = volume_id {
                if let Some(list) = idx.by_volume.get(vid) {
                    candidates.extend(list.iter().copied());
                }
                if let Some(rv) = resolved_vol {
                    if let Some(list) = idx.by_volume.get(&rv.id) {
                        candidates.extend(list.iter().copied());
                    }
                    let (lo, hi) = rv.shape.aabb();
                    let min_b = pos_to_bucket16(lo);
                    let max_b = pos_to_bucket16(hi);
                    for bx in min_b[0]..=max_b[0] {
                        for by in min_b[1]..=max_b[1] {
                            for bz in min_b[2]..=max_b[2] {
                                if let Some(bucket) = idx.grid_16m.get(&[bx, by, bz]) {
                                    for &eid in bucket {
                                        if self
                                            .world
                                            .get_local_transform(eid)
                                            .is_some_and(|tf| rv.shape.contains_point(tf.position))
                                        {
                                            candidates.insert(eid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut ranked: Vec<(u8, u64, EntityId)> = candidates
                .into_iter()
                .filter(|&eid| {
                    if let Some(cell) = cell_filter {
                        let c = self
                            .world
                            .get_world_pos(eid)
                            .map(|w| w.cell)
                            .unwrap_or([0, 0, 0]);
                        if c != cell {
                            return false;
                        }
                    }
                    if let Some(vid) = volume_id {
                        let meta_ok = self
                            .world
                            .get_semantic_meta(eid)
                            .and_then(|m| m.volume_id.as_deref())
                            .is_some_and(|ev| ev == vid || resolved_vol.is_some_and(|rv| ev == rv.id));
                        let spatial_ok = resolved_vol.is_some_and(|rv| {
                            self.world
                                .get_local_transform(eid)
                                .is_some_and(|tf| rv.shape.contains_point(tf.position))
                        });
                        if !meta_ok && !spatial_ok {
                            return false;
                        }
                    }
                    true
                })
                .map(|eid| {
                    let rev_rank = u8::from(!reviser_entities.contains(&eid.canonical()));
                    let dist_mm = match (vol_center, self.world.get_local_transform(eid)) {
                        (Some(c), Some(tf)) => ((tf.position - c).length_squared() * 1000.0) as u64,
                        (Some(_), None) => u64::MAX / 2,
                        (None, _) => 0,
                    };
                    (rev_rank, dist_mm, eid)
                })
                .collect();
            ranked.sort_unstable();
            ranked
        } else {
            // Unfiltered world query: avoid sorting 1M entities when token budget only fits ~K rows!
            let max_needed = (max_chars / 32).max(64);
            let mut out = Vec::with_capacity(max_needed.min(self.world.entity_count()));
            for &eid in &reviser_entities {
                if self.world.is_alive(eid) {
                    out.push((0u8, 0u64, eid));
                }
            }
            let offset_skip = match parsed_cursor {
                Some(QueryCursor::Offset(n)) => n,
                _ => 0,
            };
            let mut seen_non_rev = 0usize;
            for eid in self.world.entities() {
                if reviser_entities.contains(&eid.canonical()) {
                    continue;
                }
                if let Some(QueryCursor::Keyset {
                    rev_rank: 1,
                    entity_raw,
                    ..
                }) = parsed_cursor
                {
                    if eid.raw() <= entity_raw {
                        continue;
                    }
                } else if seen_non_rev < offset_skip {
                    seen_non_rev += 1;
                    continue;
                }
                seen_non_rev += 1;
                out.push((1u8, 0u64, eid));
                if out.len() >= max_needed {
                    break;
                }
            }
            return self.finish_query_payload(
                out,
                self.world.entity_count(),
                None,
                None,
                budget,
                max_chars,
                include_components,
                None, // cursor already applied above
            );
        };

        let total_matched = matched.len();
        self.finish_query_payload(
            matched,
            total_matched,
            resolved_vol,
            volume_id,
            budget,
            max_chars,
            include_components,
            parsed_cursor,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_query_payload(
        &self,
        matched: Vec<(u8, u64, EntityId)>,
        total_matched: usize,
        resolved_vol: Option<&InformativeVolume>,
        volume_id: Option<&str>,
        budget: usize,
        max_chars: usize,
        include_components: bool,
        cursor: Option<QueryCursor>,
    ) -> serde_json::Value {
        let mut used_chars = 180usize;
        let mut serialized_entities = Vec::new();
        let mut last_key: Option<(u8, u64, u64)> = None;
        let mut skipped = 0usize;

        for (idx, &(rev_rank, dist_mm, eid)) in matched.iter().enumerate() {
            match cursor {
                Some(QueryCursor::Offset(off)) if idx < off => {
                    skipped += 1;
                    continue;
                }
                Some(QueryCursor::Keyset {
                    rev_rank: cr,
                    dist_mm: cd,
                    entity_raw: ce,
                }) if (rev_rank, dist_mm, eid.raw()) <= (cr, cd, ce) => {
                    skipped += 1;
                    continue;
                }
                _ => {}
            }

            let entry = self.serialize_entity_summary(eid, include_components);
            let entry_len = serde_json::to_string(&entry).map(|s| s.len() + 1).unwrap_or(64);
            if used_chars + entry_len > max_chars {
                break;
            }
            used_chars += entry_len;
            last_key = Some((rev_rank, dist_mm, eid.raw()));
            serialized_entities.push(entry);
        }

        let returned_count = serialized_entities.len();
        let remaining_count = total_matched.saturating_sub(skipped + returned_count);
        let estimated_tokens = ((used_chars as f64) / 3.8).ceil() as usize;
        let next_cursor = if remaining_count > 0 {
            last_key.map(|(r, d, e)| QueryCursor::format_keyset(r, d, e))
        } else {
            None
        };

        let mut payload = serde_json::json!({
            "instance": self.instance_id,
            "world_rev": self.world_rev,
            "tick": self.tick,
            "volume": resolved_vol.map(|v| v.id.as_str()).or(volume_id),
            "budget_tokens": budget,
            "estimated_tokens": estimated_tokens,
            "total_matched": total_matched,
            "returned_count": returned_count,
            "remaining_count": remaining_count,
            "next_cursor": next_cursor,
            "entities": serialized_entities,
        });

        if let Some(vol) = resolved_vol {
            if let Some(brief) = self.volume_briefs.get(&vol.id) {
                payload["volume_brief_preview"] = serde_json::Value::String(brief.clone());
            }
        }
        payload
    }

    /// Runs a deterministic spatial probe wait-free against `PublishedWorldView`'s `SharedStaticPhysics`.
    pub fn run_probe(
        &self,
        kind: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, StructuredDiagnostic> {
        match kind.to_ascii_lowercase().as_str() {
            "reachability" => {
                let from = self.resolve_vec3_param(&params, "from")?;
                let to = self.resolve_vec3_param(&params, "to")?;
                let radius = params
                    .get("agent_radius")
                    .or_else(|| params.get("radius"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.4) as f32;
                let report = self.physics.check_reachability(&self.world, from, to, radius);
                Ok(serde_json::to_value(report).unwrap_or_default())
            }
            "sightline" => {
                let from = self.resolve_vec3_param(&params, "from")?;
                let to = self.resolve_vec3_param(&params, "to")?;
                let report = self.physics.check_sightline(from, to);
                Ok(serde_json::to_value(report).unwrap_or_default())
            }
            "clearance" => {
                let point = self
                    .resolve_vec3_param(&params, "point")
                    .or_else(|_| self.resolve_vec3_param(&params, "pos"))?;
                let radius = params
                    .get("radius")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.4) as f32;
                let height = params
                    .get("height")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.8) as f32;
                let report = self.physics.check_clearance(point, radius, height);
                Ok(serde_json::to_value(report).unwrap_or_default())
            }
            "clipping" => {
                let pairs = self.physics.check_clipping(&self.world);
                Ok(serde_json::json!({
                    "count": pairs.len(),
                    "pairs": pairs,
                }))
            }
            "slice" => {
                let (default_min, default_max) = if let Some(vid) =
                    params.get("volume").and_then(|v| v.as_str())
                {
                    if let Some(vol) = self.resolve_volume(vid) {
                        let (lo, hi) = vol.shape.aabb();
                        ([lo.x, lo.z], [hi.x, hi.z])
                    } else {
                        ([-16.0, -16.0], [16.0, 16.0])
                    }
                } else {
                    ([-16.0, -16.0], [16.0, 16.0])
                };
                let min_xz = parse_vec2_opt(params.get("min_xz")).unwrap_or(default_min);
                let max_xz = parse_vec2_opt(params.get("max_xz")).unwrap_or(default_max);
                let grid_res = params
                    .get("grid_res")
                    .or_else(|| params.get("res"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(24)
                    .clamp(1, 64) as usize;
                let slice = self
                    .physics
                    .elevation_slice_ascii(&self.world, min_xz, max_xz, grid_res);
                Ok(serde_json::to_value(slice).unwrap_or_default())
            }
            other => {
                let valid = ["reachability", "sightline", "clearance", "clipping", "slice"];
                let suggestion = closest_match(other, valid.iter().copied());
                Err(StructuredDiagnostic::error(
                    "SAG_E007_UNKNOWN_PROBE",
                    DiagnosticTarget::Protocol(other.to_string()),
                    format!("Unknown spatial probe '{other}'"),
                )
                .with_expected_schema(format!("Valid probes: {}", valid.join(", ")))
                .with_suggested_fix(
                    suggestion
                        .map(|s| format!("Did you mean '{s}'?"))
                        .unwrap_or_else(|| "Use reachability, sightline, clearance, clipping, or slice.".to_string()),
                ))
            }
        }
    }

    /// Wait-free `sag status` digest enriched with active leases, PIE worlds, and `board_head_seq`.
    pub fn status_json(
        &self,
        board_head_seq: u64,
        active_instances: &[String],
        active_leases: &[ActiveLeaseSummary],
    ) -> serde_json::Value {
        let open_revisers = self.revisers.values().filter(|r| r.status.is_open()).count();
        let unreviewed_batches = self
            .ledger
            .iter()
            .filter(|e| e.review_state == ReviewState::Unreviewed)
            .count();

        serde_json::json!({
            "project": self.project_name,
            "project_root": self.project_root.display().to_string(),
            "instance": self.instance_id,
            "active_instances": active_instances,
            "active_leases": active_leases,
            "board_head_seq": board_head_seq,
            "world_rev": self.world_rev,
            "tick": self.tick,
            "entity_count": self.world.entity_count(),
            "physics_bodies": self.physics.body_count(),
            "volumes": self.volumes.len(),
            "configs": self.config_names.len(),
            "blueprints": self.blueprint_ids.len(),
            "archetypes": self.archetype_manifests.len(),
            "open_revisers": open_revisers,
            "total_revisers": self.revisers.len(),
            "unreviewed_batches": unreviewed_batches,
            "ledger_entries": self.ledger.len(),
            "perf": self.last_perf,
        })
    }

    fn serialize_entity_summary(&self, eid: EntityId, include_components: bool) -> serde_json::Value {
        let meta = self.world.get_semantic_meta(eid);
        let pos = self
            .world
            .get_local_transform(eid)
            .map(|t| [round2(t.position.x), round2(t.position.y), round2(t.position.z)])
            .unwrap_or([0.0, 0.0, 0.0]);

        let mut flags = Vec::new();
        if self.world.has_flag(eid, FLAG_HUMAN_LOCKED) {
            flags.push("HumanLocked");
        }
        if (self.world.flags_u16(eid) & FLAG16_TRANSFORM_LOCKED) != 0 {
            flags.push("TransformLocked");
        }
        if (self.world.flags_u16(eid) & FLAG16_INSTANCE_LOCKED) != 0 {
            flags.push("InstanceLocked");
        }
        if self.world.has_flag(eid, FLAG_UNREVIEWED) {
            flags.push("Unreviewed");
        }
        if self.world.has_flag(eid, FLAG_PERSISTENT) {
            flags.push("Persistent");
        }
        if self.world.has_flag(eid, FLAG_REPLICATED) {
            flags.push("Replicated");
        }

        let mut obj = serde_json::Map::new();
        obj.insert("id".to_string(), serde_json::json!(eid.raw()));
        if let Some(arch) = self.world.get_archetype_instance(eid) {
            obj.insert("archetype_id".to_string(), serde_json::json!(arch.archetype_id.0));
        }
        if let Some(m) = meta {
            if !m.name.is_empty() {
                obj.insert("name".to_string(), serde_json::json!(m.name));
            }
            if !m.role.is_empty() {
                obj.insert("role".to_string(), serde_json::json!(m.role));
            }
            if !m.slot_id.is_empty() {
                obj.insert("slot".to_string(), serde_json::json!(m.slot_id));
            }
            if let Some(ref vid) = m.volume_id {
                obj.insert("vol".to_string(), serde_json::json!(vid));
            }
        }
        obj.insert("pos".to_string(), serde_json::json!(pos));
        if let Some(wp) = self.world.get_world_pos(eid) {
            if wp.cell != [0, 0, 0] {
                obj.insert("cell".to_string(), serde_json::json!(wp.cell));
            }
        }
        if !flags.is_empty() {
            obj.insert("flags".to_string(), serde_json::json!(flags));
        }

        if include_components {
            let mut comps = serde_json::Map::new();
            if let Some(tf) = self.world.get_local_transform(eid) {
                if tf.scale != Vec3::ONE {
                    comps.insert(
                        "scale".to_string(),
                        serde_json::json!([round2(tf.scale.x), round2(tf.scale.y), round2(tf.scale.z)]),
                    );
                }
                if tf.rotation != Quat::IDENTITY {
                    let (yaw, pitch, roll) = tf.rotation.to_euler(EulerRot::YXZ);
                    comps.insert(
                        "rot_ypr_deg".to_string(),
                        serde_json::json!([
                            round2(yaw.to_degrees()),
                            round2(pitch.to_degrees()),
                            round2(roll.to_degrees())
                        ]),
                    );
                }
            }
            if let Some(h) = self.world.get_health(eid) {
                comps.insert("health".to_string(), serde_json::json!([h.current, h.max]));
            }
            if let Some(pb) = self.world.get_physics_body(eid) {
                comps.insert("physics".to_string(), serde_json::to_value(pb).unwrap_or_default());
            }
            if let Some(ps) = self.world.get_player_start(eid) {
                comps.insert("player_start".to_string(), serde_json::to_value(ps).unwrap_or_default());
            }
            if let Some(pc) = self.world.get_player_controller(eid) {
                comps.insert(
                    "player_controller".to_string(),
                    serde_json::to_value(pc).unwrap_or_default(),
                );
            }
            if let Some(pawn) = self.world.get_pawn(eid) {
                comps.insert("pawn".to_string(), serde_json::to_value(pawn).unwrap_or_default());
            }
            let tags = self.world.sparse().tags_of(eid);
            if !tags.is_empty() {
                comps.insert("tags".to_string(), serde_json::json!(tags));
            }
            if !comps.is_empty() {
                obj.insert("components".to_string(), serde_json::Value::Object(comps));
            }
        }

        serde_json::Value::Object(obj)
    }

    fn resolve_vec3_param(
        &self,
        params: &serde_json::Value,
        key: &str,
    ) -> Result<Vec3, StructuredDiagnostic> {
        let Some(val) = params.get(key) else {
            return Err(StructuredDiagnostic::error(
                "SAG_E008_MISSING_PARAM",
                DiagnosticTarget::Protocol(key.to_string()),
                format!("Missing required spatial parameter '{key}'"),
            ));
        };
        if let Some(arr) = val.as_array() {
            if arr.len() == 3 {
                if let (Some(x), Some(y), Some(z)) =
                    (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
                {
                    return Ok(Vec3::new(x as f32, y as f32, z as f32));
                }
            }
        }
        if let Some(s) = val.as_str() {
            let trimmed = s.trim();
            let parts: Vec<&str> = trimmed.split(',').collect();
            if parts.len() == 3 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    parts[0].trim().parse::<f32>(),
                    parts[1].trim().parse::<f32>(),
                    parts[2].trim().parse::<f32>(),
                ) {
                    return Ok(Vec3::new(x, y, z));
                }
            }
            for eid in self.world.entities() {
                if let Some(meta) = self.world.get_semantic_meta(eid) {
                    if meta.name.eq_ignore_ascii_case(trimmed) {
                        if let Some(tf) = self.world.get_local_transform(eid) {
                            return Ok(tf.position);
                        }
                    }
                }
            }
            for vol in self.volumes.values() {
                for portal in &vol.constraints.portals {
                    if portal.name.eq_ignore_ascii_case(trimmed) {
                        return Ok(Vec3::from_array(portal.pos));
                    }
                }
                if vol.id.eq_ignore_ascii_case(trimmed) || vol.name.eq_ignore_ascii_case(trimmed) {
                    return Ok(vol.shape.center());
                }
            }
        }
        Err(StructuredDiagnostic::error(
            "SAG_E009_INVALID_VEC3",
            DiagnosticTarget::Protocol(key.to_string()),
            format!("Invalid 3D point for '{key}': {val}"),
        ))
    }
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn parse_vec2_opt(val: Option<&serde_json::Value>) -> Option<[f32; 2]> {
    let v = val?;
    if let Some(arr) = v.as_array() {
        if arr.len() == 2 {
            return Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32]);
        }
    }
    if let Some(s) = v.as_str() {
        let parts: Vec<&str> = s.split(',').collect();
        if parts.len() == 2 {
            return Some([
                parts[0].trim().parse::<f32>().ok()?,
                parts[1].trim().parse::<f32>().ok()?,
            ]);
        }
    }
    None
}

/// Multi-world wait-free read router (`editor`, `pie-standalone`, `pie-server`, `pie-client-0..3`, `mesh-node-0..N`).
#[derive(Clone)]
pub struct InstanceRouter {
    editor: Arc<ArcSwap<PublishedWorldView>>,
    others: Arc<RwLock<BTreeMap<String, Arc<ArcSwap<PublishedWorldView>>>>>,
}

impl InstanceRouter {
    pub fn new(initial_editor: PublishedWorldView) -> Self {
        Self {
            editor: Arc::new(ArcSwap::from_pointee(initial_editor)),
            others: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    /// Publishes an updated `editor` [`PublishedWorldView`] atomically (`0.00 ms` reader blocking).
    pub fn publish_editor(&self, rt: &ProjectRuntime) {
        let prev = self.editor.load();
        let next = PublishedWorldView::from_runtime(rt, "editor", Some(&prev));
        self.editor.store(Arc::new(next));
    }

    /// Stores a pre-built `editor` [`PublishedWorldView`] directly.
    pub fn store_editor_view(&self, view: PublishedWorldView) {
        self.editor.store(Arc::new(view));
    }

    /// Publishes or updates a secondary PIE / Mesh [`PublishedWorldView`].
    pub fn publish_instance(&self, id: &str, view: PublishedWorldView) {
        if id == "editor" || id.is_empty() {
            self.editor.store(Arc::new(view));
            return;
        }
        if let Some(slot) = self.others.read().get(id) {
            slot.store(Arc::new(view));
            return;
        }
        self.others
            .write()
            .insert(id.to_string(), Arc::new(ArcSwap::from_pointee(view)));
    }

    /// Removes all transient PIE / LocalMesh instances when `Stop PIE` tears down playtest forks.
    pub fn clear_pie_instances(&self) {
        self.others
            .write()
            .retain(|k, _| !k.starts_with("pie-") && !k.starts_with("mesh-node-"));
    }

    /// Wait-free `ArcSwap::load_full` for `"editor"` (zero RwLock touch!) or a named PIE/Mesh world.
    pub fn load(&self, instance: Option<&str>) -> Result<Arc<PublishedWorldView>, StructuredDiagnostic> {
        let key = instance.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("editor");
        if key == "editor" {
            return Ok(self.editor.load_full());
        }
        if let Some(slot) = self.others.read().get(key) {
            return Ok(slot.load_full());
        }
        let active = self.active_instance_ids();
        Err(StructuredDiagnostic::error(
            "SAG_E028_INSTANCE_NOT_FOUND",
            DiagnosticTarget::Protocol(key.to_string()),
            format!("WorldInstance '{key}' is not currently active"),
        )
        .with_suggested_fix(format!("Active instances: {}", active.join(", "))))
    }

    pub fn active_instance_ids(&self) -> Vec<String> {
        let mut ids = vec!["editor".to_string()];
        ids.extend(self.others.read().keys().cloned());
        ids
    }
}

/// Queued Stage-1 commit item for `BusIngest` (`crossbeam_channel::bounded(64)`).
pub struct QueuedBusBatch {
    pub batch: CommandBatch,
    pub reply_tx: Sender<Result<BatchExecutionReport, Vec<StructuredDiagnostic>>>,
}

/// Bounded SPSC/MPSC `BusIngest` commit queue drained in `<= 0.25 ms` during Stage 1 (`BusAndNetIngest`).
#[derive(Clone)]
pub struct BusIngestQueue {
    tx: Sender<QueuedBusBatch>,
    rx: Receiver<QueuedBusBatch>,
}

impl Default for BusIngestQueue {
    fn default() -> Self {
        Self::new(64)
    }
}

impl BusIngestQueue {
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = crossbeam_channel::bounded(capacity.max(1));
        Self { tx, rx }
    }

    /// Submits a `CommandBatch` to be drained on the simulation thread's Stage 1 `BusIngest` step.
    pub fn submit_and_wait(
        &self,
        batch: CommandBatch,
        timeout: Duration,
    ) -> Result<BatchExecutionReport, Vec<StructuredDiagnostic>> {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.tx
            .send_timeout(QueuedBusBatch { batch, reply_tx }, timeout)
            .map_err(|_| {
                vec![StructuredDiagnostic::error(
                    "SAG_E026_BUS_QUEUE_FULL",
                    DiagnosticTarget::Protocol("BusIngest".to_string()),
                    "Stage 1 BusIngest queue timed out under backpressure",
                )]
            })?;
        reply_rx.recv_timeout(timeout).map_err(|_| {
            vec![StructuredDiagnostic::error(
                "SAG_E026_BUS_QUEUE_TIMEOUT",
                DiagnosticTarget::Protocol("BusIngest".to_string()),
                "Timed out awaiting Stage 1 BusIngest commit",
            )]
        })?
    }

    /// Drains queued `BusIngest` batches within `max_budget` (`<= 0.25 ms` nominal) at Stage 1.
    pub fn drain_stage1(
        &self,
        runtime: &mut ProjectRuntime,
        router: Option<&InstanceRouter>,
        max_budget: Duration,
    ) -> usize {
        let start = Instant::now();
        let mut drained = 0usize;
        while let Ok(item) = self.rx.try_recv() {
            let res = runtime.execute_batch(item.batch);
            if res.is_ok() {
                if let Some(r) = router {
                    r.publish_editor(runtime);
                }
            }
            let _ = item.reply_tx.send(res);
            drained += 1;
            if start.elapsed() >= max_budget {
                break;
            }
        }
        drained
    }
}

struct PersistState {
    dirty_world: Option<(PathBuf, World)>,
    shutdown: bool,
}

/// Coalesced background persistence worker writing `<level>.ron.tmp` + atomic `std::fs::rename`
/// (`250 ms` debounce during live editing + deterministic flush on drop/shutdown; `TDD-002` Risk #3).
pub struct AsyncPersistenceWorker {
    state: Arc<(Mutex<PersistState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncPersistenceWorker {
    pub fn new(debounce: Duration) -> Self {
        let state = Arc::new((
            Mutex::new(PersistState {
                dirty_world: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let shared = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("sag-bus-persist".to_string())
            .spawn(move || {
                loop {
                    let job = {
                        let (lock, cvar) = &*shared;
                        let mut guard = lock.lock();
                        while guard.dirty_world.is_none() && !guard.shutdown {
                            cvar.wait(&mut guard);
                        }
                        if guard.dirty_world.is_some() && !guard.shutdown && !debounce.is_zero() {
                            let _ = cvar.wait_for(&mut guard, debounce);
                        }
                        if let Some(pair) = guard.dirty_world.take() {
                            Some(pair)
                        } else if guard.shutdown {
                            break;
                        } else {
                            None
                        }
                    };
                    if let Some((target_path, world_snap)) = job {
                        let _ = atomic_save_level_ron(&world_snap, &target_path);
                    }
                }
            })
            .ok();

        Self {
            state,
            worker: handle,
        }
    }

    /// Enqueues an `O(1)` CoW snapshot of `world` to be flushed atomically to `level_path`.
    pub fn enqueue_world_save(&self, level_path: PathBuf, world: &World) {
        let snap = world.fork_snapshot();
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock();
        guard.dirty_world = Some((level_path, snap));
        cvar.notify_one();
    }

    /// Flushes any pending dirty snapshot immediately and stops the background worker.
    pub fn flush_and_stop(&mut self) {
        let pending = {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock();
            guard.shutdown = true;
            cvar.notify_all();
            guard.dirty_world.take()
        };
        if let Some((path, world_snap)) = pending {
            let _ = atomic_save_level_ron(&world_snap, &path);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncPersistenceWorker {
    fn drop(&mut self) {
        self.flush_and_stop();
    }
}

/// Writes `<path>.tmp` and atomically renames it over `<path>` (`TDD-002` §6).
pub fn atomic_save_level_ron(world: &World, path: &Path) -> Result<(), sag_world::WorldError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("level.ron");
    let tmp_path = path.with_file_name(format!("{file_name}.tmp"));
    save_level_ron(world, &tmp_path)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}
