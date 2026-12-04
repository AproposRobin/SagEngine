//! Stateful `ProjectRuntime` owning world, physics, configs, assets, blueprints, volumes,
//! revisers, semantic Change-Ledger, LockGuard, CoW atomic transactions, progressive discovery,
//! token-budgeted world queries, and symbolic spatial probes.

#![allow(clippy::result_large_err)]

use crate::ledger::{
    append_ledger_jsonl, load_ledger_jsonl, ChangeLedgerEntry, EntityChangeKind,
    EntityChangeRecord, ReviewState,
};
use crate::protocol::{
    bus_op_schema_json, BatchExecutionReport, BusError, BusOp, CommandBatch, DiagnosticSeverity,
    DiagnosticTarget, StructuredDiagnostic, KNOWN_BUS_OP_NAMES,
};
use crate::revisers::{
    delete_reviser_from_project, load_revisers_from_project, save_reviser_to_project,
    ReviserMessage, ReviserStatus, ReviserTarget, ReviserTicket,
};
use crate::volumes::{
    delete_volume_from_project, load_volume_brief, load_volumes_from_project,
    save_volume_to_project, volume_schema_json, InformativeVolume,
};
use glam::{EulerRot, Quat, Vec3};
use sag_assets::AssetRegistry;
use sag_blueprints::{
    blueprint_schema_json, levenshtein, validate_blueprint_ron, BlueprintVm, KNOWN_ACTION_NAMES,
};
use sag_config::{ConfigError, ConfigStore};
use sag_kernel::{FixedClock, FramePerfDigest};
use sag_world::{
    load_level_ron, save_level_ron, EntityId, Health, LocalTransform, PhysicsWorld, SemanticMeta,
    World, WorldError, WorldSnapshot, FLAG_HUMAN_LOCKED, FLAG_PERSISTENT, FLAG_REPLICATED,
    FLAG_UNREVIEWED,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// On-disk `project.sag.ron` metadata manifest.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProjectManifest {
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    #[serde(default = "default_start_level")]
    pub start_level: String,
    #[serde(default)]
    pub enabled_plugins: Vec<String>,
    #[serde(default)]
    pub target_mode: String,
}

fn default_engine_version() -> String {
    "0.1.0".to_string()
}

fn default_start_level() -> String {
    "world/levels/arena_01.ron".to_string()
}

/// Complete live runtime state of a Sagittarius project operated via `sag-bus`.
pub struct ProjectRuntime {
    pub project_root: PathBuf,
    pub project_name: String,
    pub start_level: String,
    pub enabled_plugins: Vec<String>,
    pub world: World,
    pub physics: PhysicsWorld,
    pub configs: ConfigStore,
    pub assets: AssetRegistry,
    pub blueprints: BlueprintVm,
    pub volumes: BTreeMap<String, InformativeVolume>,
    pub revisers: BTreeMap<String, ReviserTicket>,
    pub ledger: Vec<ChangeLedgerEntry>,
    pub world_rev: u64,
    pub clock: FixedClock,
    pub last_perf: FramePerfDigest,
    next_batch_id: u64,
    next_reviser_seq: u64,
    batch_snapshots: BTreeMap<u64, WorldSnapshot>,
    batch_config_snapshots: BTreeMap<u64, ConfigStore>,
}

impl ProjectRuntime {
    /// Creates an empty in-memory [`ProjectRuntime`] rooted at `project_root`.
    pub fn new_empty(project_root: impl Into<PathBuf>) -> Self {
        let root = project_root.into();
        let project_name = root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sagittarius_project")
            .to_string();
        let mut world = World::new();
        world.commit_snapshot();
        Self {
            configs: ConfigStore::new(root.join("configs")),
            assets: AssetRegistry::new(&root),
            project_root: root,
            project_name,
            start_level: default_start_level(),
            enabled_plugins: Vec::new(),
            world,
            physics: PhysicsWorld::new(),
            blueprints: BlueprintVm::new(),
            volumes: BTreeMap::new(),
            revisers: BTreeMap::new(),
            ledger: Vec::new(),
            world_rev: 0,
            clock: FixedClock::new(),
            last_perf: FramePerfDigest {
                tick: 0,
                total_us: 0,
                arena_high_water_bytes: 0,
                systems: Vec::new(),
            },
            next_batch_id: 1,
            next_reviser_seq: 1,
            batch_snapshots: BTreeMap::new(),
            batch_config_snapshots: BTreeMap::new(),
        }
    }

    /// Loads a Sagittarius project directory (`project.sag.ron`, `configs/`, `assets/slots.ron`,
    /// `blueprints/`, `volumes/`, `world/revisers/`, and level manifest) deterministically.
    pub fn load_project(root: &Path) -> Result<Self, BusError> {
        let manifest_path = root.join("project.sag.ron");
        let manifest: ProjectManifest = if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)?;
            ron::de::from_str(&raw).map_err(|e| BusError::Ron(format!("project.sag.ron: {e}")))?
        } else {
            ProjectManifest {
                name: root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sagittarius_project")
                    .to_string(),
                engine_version: default_engine_version(),
                start_level: default_start_level(),
                enabled_plugins: Vec::new(),
                target_mode: "3d-first".to_string(),
            }
        };

        let mut configs = ConfigStore::new(root.join("configs"));
        let _ = configs.load_dir()?;

        let mut assets = AssetRegistry::new(root);
        if assets.slots_path().is_file() {
            assets.load_all()?;
        }

        let mut blueprints = BlueprintVm::new();
        let _ = blueprints.load_dir(root.join("blueprints"))?;

        let volumes = load_volumes_from_project(root).map_err(BusError::Message)?;
        let mut revisers = load_revisers_from_project(root).map_err(BusError::Message)?;

        // Load start level manifest if present, else first sorted *.ron in world/levels/, else empty World.
        let level_path = root.join(&manifest.start_level);
        let mut world = if level_path.is_file() {
            load_level_ron(&level_path)?
        } else if let Some(fallback) = find_first_level_manifest(root) {
            load_level_ron(&fallback)?
        } else {
            World::new()
        };

        world.sync_hierarchy();
        let mut physics = PhysicsWorld::new();
        physics.rebuild_from_world(&world);

        // Attach blueprints declared in SemanticMeta.
        for eid in world.entities() {
            if let Some(meta) = world.get_semantic_meta(eid) {
                if let Some(ref bp_id) = meta.blueprint_id {
                    if blueprints.blueprint(bp_id).is_some() {
                        let _ = blueprints.attach(eid, bp_id);
                    }
                }
            }
        }

        world.commit_snapshot();

        let mut ledger = load_ledger_jsonl(root);
        // Auto-upgrade legacy v1 `generation == 0` entity references in `revisers` and `ledger`
        // so companion files (such as `rev_0001.ron` and `ledger.jsonl` alongside `arena_01.ron`)
        // match the upgraded `NonZero` generation `EntityId`s in `world`.
        for ticket in revisers.values_mut() {
            if let ReviserTarget::Entity(ref mut raw) = ticket.target {
                *raw = EntityId::upgrade_legacy_v1_raw(*raw).raw();
            }
        }
        for entry in &mut ledger {
            for rec in &mut entry.affected_entities {
                rec.entity_id = EntityId::upgrade_legacy_v1_raw(rec.entity_id).raw();
            }
        }

        let next_batch_id = ledger.iter().map(|e| e.batch_id).max().unwrap_or(0) + 1;
        let next_reviser_seq = compute_next_reviser_seq(&revisers);

        let project_name = if manifest.name.is_empty() {
            root.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("sagittarius_project")
                .to_string()
        } else {
            manifest.name
        };

        let start_level = if manifest.start_level.is_empty() {
            default_start_level()
        } else {
            manifest.start_level
        };

        let tick = world.tick();
        Ok(Self {
            project_root: root.to_path_buf(),
            project_name,
            start_level,
            enabled_plugins: manifest.enabled_plugins,
            world,
            physics,
            configs,
            assets,
            blueprints,
            volumes,
            revisers,
            ledger,
            world_rev: 0,
            clock: FixedClock::new(),
            last_perf: FramePerfDigest {
                tick,
                total_us: 0,
                arena_high_water_bytes: 0,
                systems: Vec::new(),
            },
            next_batch_id,
            next_reviser_seq,
            batch_snapshots: BTreeMap::new(),
            batch_config_snapshots: BTreeMap::new(),
        })
    }

    /// Saves the current [`World`] deterministically to `<project_root>/<start_level>`.
    pub fn save_world_manifest(&self) -> Result<PathBuf, BusError> {
        let path = self.project_root.join(&self.start_level);
        save_level_ron(&self.world, &path)?;
        Ok(path)
    }

    /// Looks up an [`InformativeVolume`] by exact ID (`"vol/south_entry"`) or short slug (`"south_entry"`).
    pub fn resolve_volume(&self, id: &str) -> Option<&InformativeVolume> {
        if let Some(v) = self.volumes.get(id) {
            return Some(v);
        }
        let prefixed = format!("vol/{}", id.trim_start_matches("vol/"));
        self.volumes.get(&prefixed)
    }

    /// Toggles `FLAG_HUMAN_LOCKED` on a live entity.
    pub fn set_entity_lock(
        &mut self,
        entity_id: EntityId,
        locked: bool,
    ) -> Result<EntityId, StructuredDiagnostic> {
        let res = if locked {
            self.world.set_flag(entity_id, FLAG_HUMAN_LOCKED)
        } else {
            self.world.clear_flag(entity_id, FLAG_HUMAN_LOCKED)
        };
        match res {
            Ok(updated) => {
                self.world_rev += 1;
                Ok(updated)
            }
            Err(err) => Err(StructuredDiagnostic::error(
                "SAG_E010_ENTITY_NOT_FOUND",
                DiagnosticTarget::Entity(entity_id.raw()),
                err.to_string(),
            )),
        }
    }

    /// Marks a committed [`ChangeLedgerEntry`] as `Acknowledged` and clears `FLAG_UNREVIEWED`
    /// on all still-alive entities touched by that batch.
    /// If the batch is linked to a Reviser (`reviser_id: Some(rev_id)`), automatically resolves
    /// that Reviser, appends a confirmation message, and persists `world/revisers/<id>.ron`.
    pub fn acknowledge_batch(&mut self, batch_id: u64) -> Result<(), StructuredDiagnostic> {
        let Some(entry_idx) = self.ledger.iter().position(|e| e.batch_id == batch_id) else {
            return Err(StructuredDiagnostic::error(
                "SAG_E030_BATCH_NOT_FOUND",
                DiagnosticTarget::Batch(batch_id),
                format!("ChangeLedger batch #{batch_id} not found"),
            ));
        };

        if self.ledger[entry_idx].review_state == ReviewState::Reverted {
            return Err(StructuredDiagnostic::error(
                "SAG_E032_BATCH_ALREADY_REVERTED",
                DiagnosticTarget::Batch(batch_id),
                format!("Batch #{batch_id} was already reverted and cannot be acknowledged"),
            ));
        }

        let affected: Vec<u64> = self.ledger[entry_idx]
            .affected_entities
            .iter()
            .map(|r| r.entity_id)
            .collect();
        for raw in affected {
            let eid = EntityId::upgrade_legacy_v1_raw(raw);
            if self.world.is_alive(eid) {
                let _ = self.world.clear_flag(eid, FLAG_UNREVIEWED);
            }
        }
        self.ledger[entry_idx].review_state = ReviewState::Acknowledged;

        if let Some(rev_id) = self.ledger[entry_idx].reviser_id.clone() {
            if let Some(ticket) = self.revisers.get_mut(&rev_id) {
                if ticket.status != ReviserStatus::Resolved {
                    ticket.status = ReviserStatus::Resolved;
                    ticket.thread.push(ReviserMessage {
                        author: "Human".to_string(),
                        timestamp_utc: unix_timestamp_secs(),
                        body: format!("Auto-resolved upon acknowledging Batch #{batch_id}"),
                    });
                    if self.project_root.is_dir() {
                        let _ = save_reviser_to_project(&self.project_root, ticket);
                    }
                }
            }
        }

        self.world_rev += 1;
        Ok(())
    }

    /// Marks a Reviser ticket as `Resolved`, appends a confirmation message, and persists it to disk.
    pub fn resolve_reviser(&mut self, reviser_id: &str) -> Result<(), StructuredDiagnostic> {
        let Some(ticket) = self.revisers.get_mut(reviser_id) else {
            let suggestion = closest_match(reviser_id, self.revisers.keys().map(String::as_str))
                .map(|s| format!("Did you mean '{s}'?"))
                .unwrap_or_else(|| "Run `sag reviser list` to inspect valid IDs.".to_string());
            return Err(StructuredDiagnostic::error(
                "SAG_E018_REVISER_NOT_FOUND",
                DiagnosticTarget::Reviser(reviser_id.to_string()),
                format!("Reviser '{reviser_id}' not found"),
            )
            .with_suggested_fix(suggestion));
        };

        if ticket.status != ReviserStatus::Resolved {
            ticket.status = ReviserStatus::Resolved;
            ticket.thread.push(ReviserMessage {
                author: "Human".to_string(),
                timestamp_utc: unix_timestamp_secs(),
                body: "Resolved by human director".to_string(),
            });
        }
        if self.project_root.is_dir() {
            let _ = save_reviser_to_project(&self.project_root, ticket);
        }
        self.world_rev += 1;
        Ok(())
    }

    /// Removes a Reviser ticket from memory and deletes `world/revisers/<id>.ron` from disk.
    pub fn delete_reviser(&mut self, reviser_id: &str) -> Result<(), StructuredDiagnostic> {
        if self.revisers.remove(reviser_id).is_none() {
            let suggestion = closest_match(reviser_id, self.revisers.keys().map(String::as_str))
                .map(|s| format!("Did you mean '{s}'?"))
                .unwrap_or_else(|| "Run `sag reviser list` to inspect valid IDs.".to_string());
            return Err(StructuredDiagnostic::error(
                "SAG_E018_REVISER_NOT_FOUND",
                DiagnosticTarget::Reviser(reviser_id.to_string()),
                format!("Reviser '{reviser_id}' not found"),
            )
            .with_suggested_fix(suggestion));
        }

        if self.project_root.is_dir() {
            let _ = delete_reviser_from_project(&self.project_root, reviser_id);
        }
        self.world_rev += 1;
        Ok(())
    }

    /// Deletes all `ReviserStatus::Resolved` tickets from memory and disk, returning how many were removed.
    pub fn clear_resolved_revisers(&mut self) -> usize {
        let resolved_ids: Vec<String> = self
            .revisers
            .iter()
            .filter(|(_, ticket)| ticket.status == ReviserStatus::Resolved)
            .map(|(id, _)| id.clone())
            .collect();

        for id in &resolved_ids {
            self.revisers.remove(id);
            if self.project_root.is_dir() {
                let _ = delete_reviser_from_project(&self.project_root, id);
            }
        }

        if !resolved_ids.is_empty() {
            self.world_rev += 1;
        }
        resolved_ids.len()
    }

    /// Removes an [`InformativeVolume`] from memory and deletes its directory under `volumes/`.
    pub fn delete_volume(&mut self, volume_id: &str) -> Result<(), StructuredDiagnostic> {
        let key = if self.volumes.contains_key(volume_id) {
            volume_id.to_string()
        } else {
            let prefixed = format!("vol/{}", volume_id.trim_start_matches("vol/"));
            if self.volumes.contains_key(&prefixed) {
                prefixed
            } else {
                let suggestion = closest_match(volume_id, self.volumes.keys().map(String::as_str))
                    .map(|s| format!("Did you mean '{s}'?"))
                    .unwrap_or_else(|| "Run `sag discover` to list volumes.".to_string());
                return Err(StructuredDiagnostic::error(
                    "SAG_E025_VOLUME_NOT_FOUND",
                    DiagnosticTarget::Volume(volume_id.to_string()),
                    format!("InformativeVolume '{volume_id}' not found"),
                )
                .with_suggested_fix(suggestion));
            }
        };

        self.volumes.remove(&key);
        if self.project_root.is_dir() {
            let _ = delete_volume_from_project(&self.project_root, &key);
        }
        self.world_rev += 1;
        Ok(())
    }

    /// Directly updates an entity's [`LocalTransform`] as a human director, optionally sets
    /// `FLAG_HUMAN_LOCKED`, syncs hierarchy, rebuilds physics, bumps `world_rev`, and persists
    /// the level manifest via [`Self::save_world_manifest`].
    pub fn set_entity_transform_human(
        &mut self,
        entity_id: EntityId,
        position: Vec3,
        rotation_deg: [f32; 3],
        scale: Vec3,
        auto_lock: bool,
    ) -> Result<(), StructuredDiagnostic> {
        if !self.world.is_alive(entity_id) {
            return Err(StructuredDiagnostic::error(
                "SAG_E010_ENTITY_NOT_FOUND",
                DiagnosticTarget::Entity(entity_id.raw()),
                format!("Entity {} does not exist or was despawned", entity_id.raw()),
            ));
        }

        let tf = LocalTransform {
            position,
            rotation: euler_deg_to_quat(rotation_deg),
            scale,
        };
        if let Err(err) = self.world.set_local_transform(entity_id, tf) {
            return Err(StructuredDiagnostic::error(
                "SAG_E010_ENTITY_NOT_FOUND",
                DiagnosticTarget::Entity(entity_id.raw()),
                err.to_string(),
            ));
        }
        if auto_lock {
            let _ = self.world.set_flag(entity_id, FLAG_HUMAN_LOCKED);
        }

        self.world.sync_hierarchy();
        self.physics.rebuild_from_world(&self.world);
        self.world_rev += 1;

        if self.project_root.is_dir() {
            let _ = self.save_world_manifest();
        }
        Ok(())
    }

    /// Rewinds `self.world` (and `self.configs` if snapshotted) back to the exact pre-batch CoW snapshot
    /// captured before `batch_id` committed, and marks `batch_id` (and any later batches) as `Reverted`.
    pub fn revert_batch(&mut self, batch_id: u64) -> Result<(), StructuredDiagnostic> {
        let Some(entry_idx) = self.ledger.iter().position(|e| e.batch_id == batch_id) else {
            return Err(StructuredDiagnostic::error(
                "SAG_E030_BATCH_NOT_FOUND",
                DiagnosticTarget::Batch(batch_id),
                format!("ChangeLedger batch #{batch_id} not found"),
            ));
        };

        if self.ledger[entry_idx].review_state == ReviewState::Reverted {
            return Err(StructuredDiagnostic::error(
                "SAG_E032_BATCH_ALREADY_REVERTED",
                DiagnosticTarget::Batch(batch_id),
                format!("Batch #{batch_id} has already been reverted"),
            ));
        }

        let pre_tick = self.ledger[entry_idx].pre_snapshot_tick;
        if let Some(snap) = self.batch_snapshots.get(&batch_id).cloned() {
            self.world.restore_from_snapshot(&snap);
        } else {
            self.world.restore_snapshot(pre_tick).map_err(|err| {
                StructuredDiagnostic::error(
                    "SAG_E033_SNAPSHOT_UNAVAILABLE",
                    DiagnosticTarget::Batch(batch_id),
                    format!("Unable to restore snapshot tick {pre_tick} for batch #{batch_id}: {err}"),
                )
            })?;
        }

        if let Some(cfg_snap) = self.batch_config_snapshots.get(&batch_id).cloned() {
            self.configs = cfg_snap;
            if self.configs.root_dir().is_dir() {
                let names: Vec<String> = self.configs.all_docs().map(|(k, _)| k.clone()).collect();
                for name in names {
                    let _ = self.configs.save_config(&name);
                }
            }
        }

        self.world.sync_hierarchy();
        self.physics.rebuild_from_world(&self.world);

        for entry in &mut self.ledger[entry_idx..] {
            if entry.review_state != ReviewState::Reverted {
                entry.review_state = ReviewState::Reverted;
            }
        }

        self.world_rev += 1;
        Ok(())
    }

    /// Executes an atomic [`CommandBatch`]:
    /// 1. Checks optimistic `expected_world_rev` (`SAG_E019_REV_CONFLICT`).
    /// 2. Runs `LockGuard` validation against `HumanLocked` entities, `human_tuned` configs,
    ///    and locked volumes unless authorized by an open Reviser ticket with `allow_lock_override: true`.
    /// 3. Forks a CoW world snapshot, applies all `BusOp`s speculatively, and runs headless
    ///    verification (`verify.ticks`, clipping checks, NaN/Inf stability, blueprint faults, perf budget).
    /// 4. Commits atomically (stamping `FLAG_UNREVIEWED` for AI mutations and recording a
    ///    [`ChangeLedgerEntry`]) OR automatically rolls back with zero side effects on failure!
    pub fn execute_batch(
        &mut self,
        batch: CommandBatch,
    ) -> Result<BatchExecutionReport, Vec<StructuredDiagnostic>> {
        if let Some(expected) = batch.expected_world_rev {
            if expected != self.world_rev {
                return Err(vec![StructuredDiagnostic::error(
                    "SAG_E019_REV_CONFLICT",
                    DiagnosticTarget::Protocol("world_rev".to_string()),
                    format!(
                        "Optimistic concurrency conflict: expected world_rev {expected}, current is {}",
                        self.world_rev
                    ),
                )
                .with_suggested_fix(format!(
                    "Re-query world state and resubmit with expected_world_rev: {}",
                    self.world_rev
                ))]);
            }
        }

        let batch_id = if batch.batch_id == 0 {
            self.next_batch_id
        } else {
            batch.batch_id
        };

        // -----------------------------------------------------------------
        // 1. Pre-validation & LockGuard enforcement (before any mutation)
        // -----------------------------------------------------------------
        let mut pre_errors = Vec::new();
        self.validate_batch_locks_and_inputs(&batch, &mut pre_errors);
        if !pre_errors.is_empty() {
            return Err(pre_errors);
        }

        // Handle pure meta-batches (`RevertBatch` / `AcknowledgeBatch`) directly when mixed or solo.
        // We capture pre-snapshot first so normal ops remain 100% atomic.
        let pre_snapshot = self.world.commit_snapshot();
        let pre_snapshot_tick = pre_snapshot.tick;
        let pre_configs = self.configs.clone();

        // -----------------------------------------------------------------
        // 2. Speculative CoW fork application
        // -----------------------------------------------------------------
        let mut fork_world = self.world.fork_snapshot();
        let mut fork_configs = clone_configs_in_memory(&self.configs);
        let mut fork_blueprints = self.blueprints.clone();
        let mut fork_volumes = self.volumes.clone();
        let mut fork_revisers = self.revisers.clone();
        let mut next_rev_seq = self.next_reviser_seq;

        let mut spawned_entities = Vec::new();
        let mut affected_entities = Vec::new();
        let mut created_revisers = Vec::new();
        let mut warnings = Vec::new();
        let mut touched_config_fields: Vec<(String, String)> = Vec::new();
        let mut touched_volumes: Vec<(String, Option<String>)> = Vec::new();
        let mut deleted_volumes: Vec<String> = Vec::new();
        let mut touched_revisers: BTreeSet<String> = BTreeSet::new();
        let mut deleted_revisers: Vec<String> = Vec::new();
        let mut touched_blueprints: Vec<(String, String)> = Vec::new();
        let mut post_ack_batches = Vec::new();
        let mut post_revert_batches = Vec::new();

        let is_ai = !batch.actor.is_human();
        let now = unix_timestamp_secs();

        for op in &batch.ops {
            match op {
                BusOp::SpawnEntity {
                    name,
                    role,
                    slot_id,
                    position,
                    rotation_deg,
                    scale,
                    volume_id,
                    blueprint_id,
                    physics,
                    health,
                    tags,
                    persistent,
                } => {
                    let mut flags = 0u8;
                    if *persistent {
                        flags |= FLAG_PERSISTENT;
                    }
                    if is_ai {
                        flags |= FLAG_UNREVIEWED;
                    }
                    let eid = fork_world.spawn_in_partition(0, flags);
                    let rot = euler_deg_to_quat(*rotation_deg);
                    let tf = LocalTransform {
                        position: Vec3::from_array(*position),
                        rotation: rot,
                        scale: Vec3::from_array(*scale),
                    };
                    let _ = fork_world.set_local_transform(eid, tf);

                    let resolved_vol = volume_id
                        .clone()
                        .or_else(|| find_containing_volume(&fork_volumes, tf.position));
                    let meta = SemanticMeta {
                        name: name.clone(),
                        role: role.clone(),
                        slot_id: slot_id.clone(),
                        volume_id: resolved_vol,
                        blueprint_id: blueprint_id.clone(),
                        config_refs: Vec::new(),
                    };
                    let _ = fork_world.set_semantic_meta(eid, meta);

                    if let Some(pb) = *physics {
                        let _ = fork_world.set_physics_body(eid, pb);
                    }
                    if let Some(hp) = *health {
                        let _ = fork_world.set_health(eid, Health::new(hp));
                    }
                    for tag in tags {
                        let _ = fork_world.add_tag(eid, tag.clone());
                    }
                    if let Some(ref bp_id) = blueprint_id {
                        if let Err(err) = fork_blueprints.attach(eid, bp_id) {
                            warnings.push(StructuredDiagnostic {
                                severity: DiagnosticSeverity::Warning,
                                code: "SAG_W011_UNKNOWN_BLUEPRINT".to_string(),
                                target: DiagnosticTarget::Blueprint(bp_id.clone()),
                                message: format!("Entity '{name}' references unregistered blueprint '{bp_id}': {err}"),
                                expected_schema: None,
                                suggested_fix: closest_match(
                                    bp_id,
                                    fork_blueprints.blueprints().keys().map(String::as_str),
                                )
                                .map(|s| format!("Did you mean '{s}'?")),
                            });
                        }
                    }

                    spawned_entities.push(eid.raw());
                    affected_entities.push(EntityChangeRecord {
                        entity_id: eid.raw(),
                        name: name.clone(),
                        kind: EntityChangeKind::Added,
                        field_diffs: vec![format!(
                            "spawned at [{:.2}, {:.2}, {:.2}] slot='{}'",
                            position[0], position[1], position[2], slot_id
                        )],
                    });
                }

                BusOp::DespawnEntity { entity_id } => {
                    let eid = EntityId(*entity_id);
                    let name = fork_world
                        .get_semantic_meta(eid)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| format!("entity_{entity_id}"));
                    let last_pos = fork_world
                        .get_local_transform(eid)
                        .map(|t| t.position.to_array())
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let last_vol = fork_world
                        .get_semantic_meta(eid)
                        .and_then(|m| m.volume_id.clone());

                    if !fork_world.despawn(eid) {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            format!("Cannot despawn entity {entity_id}: not alive"),
                        )]);
                    }
                    fork_blueprints.detach(eid);

                    // TDD-003 Risk #3: re-anchor any open Reviser targeting this deleted entity.
                    for (rev_id, ticket) in &mut fork_revisers {
                        if ticket.status.is_open() {
                            if let ReviserTarget::Entity(target_raw) = ticket.target {
                                if EntityId::upgrade_legacy_v1_raw(target_raw).canonical()
                                    == eid.canonical()
                                {
                                    ticket.target = ReviserTarget::WorldPoint(last_pos);
                                    ticket.volume_id = last_vol.clone();
                                    ticket.target_deleted = true;
                                    ticket.thread.push(ReviserMessage {
                                        author: "sag-bus".to_string(),
                                        timestamp_utc: now,
                                        body: format!(
                                            "TargetDeleted: entity '{}' ({}) was deleted in batch #{}; re-anchored to world point [{:.2}, {:.2}, {:.2}]",
                                            name, entity_id, batch_id, last_pos[0], last_pos[1], last_pos[2]
                                        ),
                                    });
                                    touched_revisers.insert(rev_id.clone());
                                }
                            }
                        }
                    }

                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name,
                        kind: EntityChangeKind::Deleted,
                        field_diffs: vec!["despawned".to_string()],
                    });
                }

                BusOp::SetTransform {
                    entity_id,
                    position,
                    rotation_deg,
                    scale,
                } => {
                    let eid = EntityId(*entity_id);
                    let old_tf = fork_world
                        .get_local_transform(eid)
                        .copied()
                        .unwrap_or_default();
                    let new_tf = LocalTransform {
                        position: Vec3::from_array(*position),
                        rotation: rotation_deg
                            .map(euler_deg_to_quat)
                            .unwrap_or(old_tf.rotation),
                        scale: scale.map(Vec3::from_array).unwrap_or(old_tf.scale),
                    };
                    if let Err(err) = fork_world.set_local_transform(eid, new_tf) {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            err.to_string(),
                        )]);
                    }
                    if is_ai {
                        let _ = fork_world.set_flag(eid, FLAG_UNREVIEWED);
                    }
                    let name = entity_display_name(&fork_world, eid);
                    let mut diffs = vec![format!(
                        "position: [{:.2}, {:.2}, {:.2}] -> [{:.2}, {:.2}, {:.2}]",
                        old_tf.position.x,
                        old_tf.position.y,
                        old_tf.position.z,
                        new_tf.position.x,
                        new_tf.position.y,
                        new_tf.position.z
                    )];
                    if let Some(r) = rotation_deg {
                        diffs.push(format!("rotation_deg: [{:.1}, {:.1}, {:.1}]", r[0], r[1], r[2]));
                    }
                    if let Some(s) = scale {
                        diffs.push(format!("scale: [{:.2}, {:.2}, {:.2}]", s[0], s[1], s[2]));
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name,
                        kind: EntityChangeKind::Modified,
                        field_diffs: diffs,
                    });
                }

                BusOp::SetSemanticMeta { entity_id, meta } => {
                    let eid = EntityId(*entity_id);
                    if let Err(err) = fork_world.set_semantic_meta(eid, meta.clone()) {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            err.to_string(),
                        )]);
                    }
                    if let Some(ref bp_id) = meta.blueprint_id {
                        let _ = fork_blueprints.attach(eid, bp_id);
                    }
                    if is_ai {
                        let _ = fork_world.set_flag(eid, FLAG_UNREVIEWED);
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name: meta.name.clone(),
                        kind: EntityChangeKind::Modified,
                        field_diffs: vec![format!(
                            "semantic_meta: name='{}' role='{}' slot='{}'",
                            meta.name, meta.role, meta.slot_id
                        )],
                    });
                }

                BusOp::SetHealth {
                    entity_id,
                    current,
                    max,
                } => {
                    let eid = EntityId(*entity_id);
                    let old_h = fork_world.get_health(eid).copied().unwrap_or_default();
                    let new_h = Health {
                        current: *current,
                        max: max.unwrap_or(old_h.max),
                    };
                    if let Err(err) = fork_world.set_health(eid, new_h) {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            err.to_string(),
                        )]);
                    }
                    if is_ai {
                        let _ = fork_world.set_flag(eid, FLAG_UNREVIEWED);
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name: entity_display_name(&fork_world, eid),
                        kind: EntityChangeKind::Modified,
                        field_diffs: vec![format!(
                            "health: {:.1}/{:.1} -> {:.1}/{:.1}",
                            old_h.current, old_h.max, new_h.current, new_h.max
                        )],
                    });
                }

                BusOp::AddTag { entity_id, tag } => {
                    let eid = EntityId(*entity_id);
                    if let Err(err) = fork_world.add_tag(eid, tag.clone()) {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            err.to_string(),
                        )]);
                    }
                    if is_ai {
                        let _ = fork_world.set_flag(eid, FLAG_UNREVIEWED);
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name: entity_display_name(&fork_world, eid),
                        kind: EntityChangeKind::Modified,
                        field_diffs: vec![format!("+tag '{tag}'")],
                    });
                }

                BusOp::SetParent {
                    child_id,
                    parent_id,
                } => {
                    let child = EntityId(*child_id);
                    let res = match parent_id {
                        Some(pid) => fork_world.set_parent(child, EntityId(*pid)),
                        None => fork_world.clear_parent(child),
                    };
                    if let Err(err) = res {
                        let code = match err {
                            WorldError::HierarchyCycle { .. } => "SAG_E031_HIERARCHY_CYCLE",
                            _ => "SAG_E010_ENTITY_NOT_FOUND",
                        };
                        return Err(vec![StructuredDiagnostic::error(
                            code,
                            DiagnosticTarget::Entity(*child_id),
                            err.to_string(),
                        )]);
                    }
                    if is_ai {
                        let _ = fork_world.set_flag(child, FLAG_UNREVIEWED);
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *child_id,
                        name: entity_display_name(&fork_world, child),
                        kind: EntityChangeKind::Modified,
                        field_diffs: vec![format!("parent -> {parent_id:?}")],
                    });
                }

                BusOp::SetConfig {
                    config,
                    field,
                    value,
                } => {
                    let res = if batch.actor.is_human() {
                        fork_configs.set_human(config, field, value.clone())
                    } else {
                        let allow = self.is_lock_override_authorized(&batch, None);
                        fork_configs.set_ai(config, field, value.clone(), allow)
                    };
                    if let Err(err) = res {
                        return Err(vec![config_err_to_diagnostic(config, field, &err, &fork_configs)]);
                    }
                    touched_config_fields.push((config.clone(), field.clone()));
                }

                BusOp::UpsertBlueprint { ron_source } => match validate_blueprint_ron(ron_source) {
                    Ok((doc, bp_warnings)) => {
                        for w in bp_warnings {
                            warnings.push(StructuredDiagnostic {
                                severity: DiagnosticSeverity::Warning,
                                code: w.code,
                                target: DiagnosticTarget::Blueprint(doc.id.clone()),
                                message: w.message,
                                expected_schema: None,
                                suggested_fix: w.suggested_fix,
                            });
                        }
                        touched_blueprints.push((doc.id.clone(), ron_source.clone()));
                        fork_blueprints.upsert_blueprint(doc);
                    }
                    Err(bp_diags) => {
                        let converted = bp_diags
                            .into_iter()
                            .map(|d| StructuredDiagnostic {
                                severity: DiagnosticSeverity::Error,
                                code: d.code,
                                target: DiagnosticTarget::Blueprint("blueprint".to_string()),
                                message: d.message,
                                expected_schema: Some(
                                    "Run `sag schema blueprint BlueprintDoc` for exact schema".to_string(),
                                ),
                                suggested_fix: d.suggested_fix,
                            })
                            .collect();
                        return Err(converted);
                    }
                },

                BusOp::SetHumanLock { entity_id, locked } => {
                    let eid = EntityId(*entity_id);
                    let res = if *locked {
                        fork_world.set_flag(eid, FLAG_HUMAN_LOCKED)
                    } else {
                        fork_world.clear_flag(eid, FLAG_HUMAN_LOCKED)
                    };
                    if let Err(err) = res {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            err.to_string(),
                        )]);
                    }
                    affected_entities.push(EntityChangeRecord {
                        entity_id: *entity_id,
                        name: entity_display_name(&fork_world, eid),
                        kind: EntityChangeKind::Modified,
                        field_diffs: vec![format!("human_locked -> {locked}")],
                    });
                }

                BusOp::AcknowledgeBatch { batch_id: target_id } => {
                    post_ack_batches.push(*target_id);
                }

                BusOp::RevertBatch { batch_id: target_id } => {
                    post_revert_batches.push(*target_id);
                }

                BusOp::UpsertVolume {
                    volume,
                    brief_markdown,
                } => {
                    fork_volumes.insert(volume.id.clone(), volume.clone());
                    touched_volumes.push((volume.id.clone(), brief_markdown.clone()));
                }

                BusOp::DeleteVolume { volume_id } => {
                    let key = if fork_volumes.contains_key(volume_id) {
                        volume_id.clone()
                    } else {
                        let prefixed = format!("vol/{}", volume_id.trim_start_matches("vol/"));
                        if fork_volumes.contains_key(&prefixed) {
                            prefixed
                        } else {
                            return Err(vec![StructuredDiagnostic::error(
                                "SAG_E025_VOLUME_NOT_FOUND",
                                DiagnosticTarget::Volume(volume_id.clone()),
                                format!("InformativeVolume '{volume_id}' not found"),
                            )
                            .with_suggested_fix(
                                closest_match(volume_id, fork_volumes.keys().map(String::as_str))
                                    .map(|s| format!("Did you mean '{s}'?"))
                                    .unwrap_or_else(|| "Run `sag discover` to list volumes.".to_string()),
                            )]);
                        }
                    };
                    fork_volumes.remove(&key);
                    touched_volumes.retain(|(id, _)| id != &key);
                    deleted_volumes.push(key);
                }

                BusOp::CreateReviser {
                    target,
                    message,
                    author,
                    allow_lock_override,
                    camera_pose,
                } => {
                    let id = format!("rev_{:04}", next_rev_seq);
                    next_rev_seq += 1;
                    let author_label = author.clone().unwrap_or_else(|| batch.actor.label());
                    let ticket = ReviserTicket {
                        id: id.clone(),
                        status: ReviserStatus::Open,
                        target: target.clone(),
                        camera_pose: camera_pose.unwrap_or_default(),
                        context_hash: hex_hash32(&fork_world.state_hash()),
                        thread: vec![ReviserMessage {
                            author: author_label,
                            timestamp_utc: now,
                            body: message.clone(),
                        }],
                        linked_batches: Vec::new(),
                        allow_lock_override: *allow_lock_override,
                        volume_id: match target {
                            ReviserTarget::Volume(v) => Some(v.clone()),
                            ReviserTarget::Entity(raw) => fork_world
                                .get_semantic_meta(EntityId(*raw))
                                .and_then(|m| m.volume_id.clone()),
                            _ => None,
                        },
                        target_deleted: false,
                    };
                    fork_revisers.insert(id.clone(), ticket);
                    touched_revisers.insert(id.clone());
                    created_revisers.push(id);
                }

                BusOp::UpdateReviserStatus {
                    reviser_id,
                    status,
                    reply,
                } => {
                    let Some(ticket) = fork_revisers.get_mut(reviser_id) else {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E018_REVISER_NOT_FOUND",
                            DiagnosticTarget::Reviser(reviser_id.clone()),
                            format!("Reviser '{reviser_id}' not found"),
                        )
                        .with_suggested_fix(
                            closest_match(reviser_id, fork_revisers.keys().map(String::as_str))
                                .map(|s| format!("Did you mean '{s}'?"))
                                .unwrap_or_else(|| "Run `sag reviser list` to inspect valid IDs.".to_string()),
                        )]);
                    };
                    ticket.status = *status;
                    if let Some(body) = reply {
                        ticket.thread.push(ReviserMessage {
                            author: batch.actor.label(),
                            timestamp_utc: now,
                            body: body.clone(),
                        });
                    }
                    touched_revisers.insert(reviser_id.clone());
                }

                BusOp::DeleteReviser { reviser_id } => {
                    if fork_revisers.remove(reviser_id).is_none() {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E018_REVISER_NOT_FOUND",
                            DiagnosticTarget::Reviser(reviser_id.clone()),
                            format!("Reviser '{reviser_id}' not found"),
                        )
                        .with_suggested_fix(
                            closest_match(reviser_id, fork_revisers.keys().map(String::as_str))
                                .map(|s| format!("Did you mean '{s}'?"))
                                .unwrap_or_else(|| "Run `sag reviser list` to inspect valid IDs.".to_string()),
                        )]);
                    }
                    touched_revisers.remove(reviser_id);
                    deleted_revisers.push(reviser_id.clone());
                }
            }
        }

        fork_world.sync_hierarchy();

        // -----------------------------------------------------------------
        // 3. Headless CoW verification (auto-rolls back on any failure!)
        // -----------------------------------------------------------------
        if batch.verify.ticks > 0 || batch.verify.check_clipping {
            let mut verify_world = fork_world.fork_snapshot();
            let mut verify_physics = PhysicsWorld::with_gravity(self.physics.gravity);
            let mut verify_blueprints = fork_blueprints.clone();
            verify_physics.rebuild_from_world(&verify_world);

            if batch.verify.check_clipping {
                let clips = verify_physics.check_clipping(&verify_world);
                if !clips.is_empty() {
                    let details: Vec<String> = clips
                        .iter()
                        .take(5)
                        .map(|p| {
                            format!(
                                "{} <-> {} (pen={:.3}m at [{:.2},{:.2},{:.2}])",
                                p.entity_a.raw(),
                                p.entity_b.raw(),
                                p.penetration,
                                p.contact_point.x,
                                p.contact_point.y,
                                p.contact_point.z
                            )
                        })
                        .collect();
                    return Err(vec![StructuredDiagnostic::error(
                        "SAG_E021_CLIPPING_DETECTED",
                        DiagnosticTarget::Batch(batch_id),
                        format!(
                            "Verification detected {} clipping collider pair(s): {}",
                            clips.len(),
                            details.join("; ")
                        ),
                    )
                    .with_suggested_fix(
                        "Adjust entity positions or collider extents so static/dynamic colliders do not interpenetrate.",
                    )]);
                }
            }

            let dt = self.clock.fixed_dt;
            for step_idx in 0..batch.verify.ticks {
                let tick_start = Instant::now();
                verify_world.advance_tick();

                let bp_events = verify_blueprints.tick_all(
                    &mut verify_world,
                    &verify_physics,
                    &fork_configs,
                    dt,
                );
                for ev in &bp_events {
                    if ev.kind == "BlueprintFault" {
                        return Err(vec![StructuredDiagnostic::error(
                            "SAG_E022_BLUEPRINT_FAULT",
                            DiagnosticTarget::Entity(ev.source.raw()),
                            format!(
                                "Blueprint trapped during verification tick {}: {}",
                                step_idx + 1,
                                ev.detail
                            ),
                        )
                        .with_suggested_fix(
                            "Fix runaway transitions or excessive action counts in the offending blueprint.",
                        )]);
                    }
                }

                verify_physics.step(&mut verify_world, dt);
                verify_world.sync_hierarchy();

                // Check numerical stability (no NaN/Inf transforms).
                for eid in verify_world.entities() {
                    if let Some(tf) = verify_world.get_local_transform(eid) {
                        if !tf.position.is_finite()
                            || !tf.rotation.is_finite()
                            || !tf.scale.is_finite()
                        {
                            return Err(vec![StructuredDiagnostic::error(
                                "SAG_E023_SIM_INSTABILITY",
                                DiagnosticTarget::Entity(eid.raw()),
                                format!(
                                    "Entity {} developed non-finite transform on verification tick {}",
                                    eid.raw(),
                                    step_idx + 1
                                ),
                            )
                            .with_suggested_fix(
                                "Check collider overlaps, scale values, or velocity impulses causing NaN/Inf.",
                            )]);
                        }
                    }
                }

                if let Some(max_ms) = batch.verify.max_tick_ms {
                    let elapsed_ms = tick_start.elapsed().as_secs_f32() * 1000.0;
                    if elapsed_ms > max_ms {
                        return Err(vec![StructuredDiagnostic {
                            severity: DiagnosticSeverity::PerfBudget,
                            code: "SAG_E024_PERF_BUDGET_EXCEEDED".to_string(),
                            target: DiagnosticTarget::Batch(batch_id),
                            message: format!(
                                "Verification tick {} took {:.2} ms, exceeding max_tick_ms {:.2} ms",
                                step_idx + 1,
                                elapsed_ms,
                                max_ms
                            ),
                            expected_schema: None,
                            suggested_fix: Some(
                                "Reduce dynamic entity count or heavy blueprint loops in this batch.".to_string(),
                            ),
                        }]);
                    }
                }
            }

            if batch.verify.check_clipping && batch.verify.ticks > 0 {
                let clips = verify_physics.check_clipping(&verify_world);
                if !clips.is_empty() {
                    return Err(vec![StructuredDiagnostic::error(
                        "SAG_E021_CLIPPING_DETECTED",
                        DiagnosticTarget::Batch(batch_id),
                        format!(
                            "Post-simulation verification detected {} clipping collider pair(s) after {} ticks",
                            clips.len(),
                            batch.verify.ticks
                        ),
                    )]);
                }
            }
        }

        // -----------------------------------------------------------------
        // 4. Commit atomically & record ChangeLedgerEntry
        // -----------------------------------------------------------------
        self.batch_snapshots.insert(batch_id, pre_snapshot);
        self.batch_config_snapshots.insert(batch_id, pre_configs);

        // Apply committed world state and rebuild physics deterministically.
        self.world = fork_world;
        self.world.commit_snapshot();
        self.physics.rebuild_from_world(&self.world);

        // Apply committed config changes to live store (and persist to disk if configs dir exists).
        for (cfg_name, field_name) in &touched_config_fields {
            if let Some(field_def) = fork_configs
                .get_doc(cfg_name)
                .and_then(|d| d.fields.get(field_name))
            {
                if batch.actor.is_human() {
                    let _ = self
                        .configs
                        .set_human(cfg_name, field_name, field_def.value.clone());
                } else {
                    let _ =
                        self.configs
                            .set_ai(cfg_name, field_name, field_def.value.clone(), true);
                }
            }
        }

        self.blueprints = fork_blueprints;
        self.volumes = fork_volumes;
        self.revisers = fork_revisers;
        self.next_reviser_seq = next_rev_seq;

        // Link batch to reviser if referenced.
        if let Some(ref rev_id) = batch.reviser_id {
            if let Some(ticket) = self.revisers.get_mut(rev_id) {
                if !ticket.linked_batches.contains(&batch_id) {
                    ticket.linked_batches.push(batch_id);
                }
                if is_ai && ticket.status.is_open() && ticket.status != ReviserStatus::ReadyForReview
                {
                    ticket.status = ReviserStatus::ReadyForReview;
                }
                touched_revisers.insert(rev_id.clone());
            }
        }

        // Persist modified/deleted volumes, revisers, blueprints on disk when project_root exists.
        if self.project_root.is_dir() {
            for (vol_id, brief_md) in &touched_volumes {
                if let Some(vol) = self.volumes.get(vol_id) {
                    let _ = save_volume_to_project(&self.project_root, vol, brief_md.as_deref());
                }
            }
            for vol_id in &deleted_volumes {
                let _ = delete_volume_from_project(&self.project_root, vol_id);
            }
            for rev_id in &touched_revisers {
                if let Some(ticket) = self.revisers.get(rev_id) {
                    let _ = save_reviser_to_project(&self.project_root, ticket);
                }
            }
            for rev_id in &deleted_revisers {
                let _ = delete_reviser_from_project(&self.project_root, rev_id);
            }
            for (bp_id, ron_src) in &touched_blueprints {
                let bp_dir = self.project_root.join("blueprints");
                if bp_dir.is_dir() {
                    let slug = bp_id
                        .strip_prefix("bp/")
                        .unwrap_or(bp_id)
                        .replace(['/', '\\'], "_");
                    let _ = std::fs::write(bp_dir.join(format!("{slug}.bp.ron")), ron_src);
                }
            }
        }

        let entry = ChangeLedgerEntry {
            batch_id,
            timestamp_utc: now,
            actor_label: batch.actor.label(),
            reviser_id: batch.reviser_id.clone(),
            reason: batch.reason.clone(),
            affected_entities: affected_entities.clone(),
            review_state: if batch.actor.is_human() {
                ReviewState::Acknowledged
            } else {
                ReviewState::Unreviewed
            },
            pre_snapshot_tick,
        };
        if self.project_root.is_dir() {
            let _ = append_ledger_jsonl(&self.project_root, &entry);
        }
        self.ledger.push(entry);

        self.world_rev += 1;
        if batch_id >= self.next_batch_id {
            self.next_batch_id = batch_id + 1;
        }

        // Execute any meta-ops requested inside the batch (`AcknowledgeBatch` / `RevertBatch`).
        for ack_id in post_ack_batches {
            if let Err(diag) = self.acknowledge_batch(ack_id) {
                warnings.push(diag);
            }
        }
        for rev_id in post_revert_batches {
            if let Err(diag) = self.revert_batch(rev_id) {
                warnings.push(diag);
            }
        }

        Ok(BatchExecutionReport {
            batch_id,
            committed: true,
            world_rev: self.world_rev,
            pre_snapshot_tick,
            verified_ticks: batch.verify.ticks,
            spawned_entities,
            affected_entities,
            created_revisers,
            warnings,
        })
    }

    /// Compact `< 1 KB` capability discovery manifest for turn-1 AI agent onboarding.
    pub fn discover_json(&self) -> serde_json::Value {
        let volumes: Vec<&str> = self.volumes.keys().map(String::as_str).take(16).collect();
        let configs: Vec<&str> = self.configs.all_docs().map(|(k, _)| k.as_str()).take(16).collect();
        let blueprints: Vec<&str> = self
            .blueprints
            .blueprints()
            .keys()
            .map(String::as_str)
            .take(16)
            .collect();
        let open_revisers = self.revisers.values().filter(|r| r.status.is_open()).count();
        let unreviewed_batches = self
            .ledger
            .iter()
            .filter(|e| e.review_state == ReviewState::Unreviewed)
            .count();

        serde_json::json!({
            "project": self.project_name,
            "ver": "0.1.0",
            "rev": self.world_rev,
            "tick": self.world.tick(),
            "entities": self.world.entity_count(),
            "volumes": volumes,
            "configs": configs,
            "blueprints": blueprints,
            "plugins": self.enabled_plugins,
            "open_revisers": open_revisers,
            "unreviewed": unreviewed_batches,
            "verbs": [
                "discover",
                "schema",
                "world.query",
                "world.tx",
                "probe",
                "blueprint.check",
                "reviser.list",
                "reviser.add",
                "reviser.resolve",
                "status"
            ]
        })
    }

    /// Progressive on-demand schema lookup (`component`, `config`, `blueprint`, `volume`, `op`, `slot`)
    /// with Levenshtein closest-match suggestions on typos.
    pub fn schema_json(
        &self,
        kind: &str,
        name: &str,
    ) -> Result<serde_json::Value, StructuredDiagnostic> {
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

            "config" | "cfg" => {
                if let Some(schema) = self.configs.schema_json(name) {
                    Ok(schema)
                } else {
                    let candidates: Vec<&str> =
                        self.configs.all_docs().map(|(k, _)| k.as_str()).collect();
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
                    return Ok(blueprint_action_schema_json(name));
                }
                if let Some(doc) = self.blueprints.blueprint(name) {
                    return Ok(serde_json::json!({
                        "kind": "blueprint",
                        "id": doc.id,
                        "schema_version": doc.schema_version,
                        "target_archetype": doc.target_archetype,
                        "initial_state": doc.state_machine.initial,
                        "states": doc.state_machine.states.keys().collect::<Vec<_>>(),
                    }));
                }

                let mut candidates: Vec<&str> = vec!["BlueprintDoc"];
                candidates.extend_from_slice(KNOWN_ACTION_NAMES);
                candidates.extend(self.blueprints.blueprints().keys().map(String::as_str));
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
                if let Some(slot) = self.assets.get_slot(name) {
                    Ok(serde_json::json!({
                        "kind": "slot",
                        "slot_id": name,
                        "slot": slot,
                    }))
                } else {
                    let candidates: Vec<&str> = self.assets.slot_ids().collect();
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
                            .unwrap_or_else(|| "Check assets/slots.ron.".to_string()),
                    ))
                }
            }

            other => {
                let valid_kinds = ["component", "config", "blueprint", "volume", "op", "slot"];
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
                        .unwrap_or_else(|| "Use one of: component, config, blueprint, volume, op, slot.".to_string()),
                ))
            }
        }
    }

    /// Token-budgeted semantic world summary (`chars / 3.8`), sorted deterministically by
    /// Reviser priority -> Volume center proximity -> `EntityId`, cleanly truncating at
    /// `budget_tokens` with `remaining_count`.
    pub fn query_world(
        &self,
        volume_id: Option<&str>,
        budget_tokens: usize,
        include_components: bool,
    ) -> serde_json::Value {
        let resolved_vol = volume_id.and_then(|vid| self.resolve_volume(vid));
        let vol_center = resolved_vol.map(|v| v.shape.center());

        // Collect entities targeted by open Revisers for priority ordering.
        let mut reviser_entities: BTreeSet<EntityId> = BTreeSet::new();
        for rev in self.revisers.values() {
            if rev.status.is_open() {
                if let ReviserTarget::Entity(raw) = rev.target {
                    reviser_entities.insert(EntityId::upgrade_legacy_v1_raw(raw).canonical());
                }
            }
        }

        // Filter entities matching optional volume filter.
        let mut matched: Vec<EntityId> = Vec::new();
        for eid in self.world.entities() {
            if let Some(vid) = volume_id {
                let meta_matches = self
                    .world
                    .get_semantic_meta(eid)
                    .and_then(|m| m.volume_id.as_deref())
                    .is_some_and(|ev| {
                        ev == vid || resolved_vol.is_some_and(|rv| ev == rv.id)
                    });
                let spatial_matches = resolved_vol.is_some_and(|rv| {
                    self.world
                        .get_local_transform(eid)
                        .is_some_and(|tf| rv.shape.contains_point(tf.position))
                });
                if !meta_matches && !spatial_matches {
                    continue;
                }
            }
            matched.push(eid);
        }

        // Deterministic relevance sort: Reviser target first -> distance to volume center -> EntityId.
        matched.sort_by_key(|&eid| {
            let rev_rank: u8 = if reviser_entities.contains(&eid.canonical()) {
                0
            } else {
                1
            };
            let dist_mm: u64 = match (vol_center, self.world.get_local_transform(eid)) {
                (Some(c), Some(tf)) => ((tf.position - c).length_squared() * 1000.0) as u64,
                (Some(_), None) => u64::MAX / 2,
                (None, _) => 0,
            };
            (rev_rank, dist_mm, eid)
        });

        let total_matched = matched.len();
        let budget = budget_tokens.max(64);
        let max_chars = ((budget as f64) * 3.8).floor() as usize;

        // Reserve envelope overhead (~180 chars) so total serialized payload fits budget cleanly.
        let mut used_chars = 180usize;
        let mut serialized_entities = Vec::new();

        for eid in &matched {
            let entry = self.serialize_entity_summary(*eid, include_components);
            let entry_len = serde_json::to_string(&entry).map(|s| s.len() + 1).unwrap_or(64);
            if used_chars + entry_len > max_chars && !serialized_entities.is_empty() {
                break;
            }
            if used_chars + entry_len > max_chars && serialized_entities.is_empty() {
                // Even the first entity exceeds a tiny budget: truncate cleanly at 0 returned.
                break;
            }
            used_chars += entry_len;
            serialized_entities.push(entry);
        }

        let returned_count = serialized_entities.len();
        let remaining_count = total_matched.saturating_sub(returned_count);
        let estimated_tokens = ((used_chars as f64) / 3.8).ceil() as usize;

        let mut payload = serde_json::json!({
            "world_rev": self.world_rev,
            "tick": self.world.tick(),
            "volume": resolved_vol.map(|v| v.id.as_str()).or(volume_id),
            "budget_tokens": budget,
            "estimated_tokens": estimated_tokens,
            "total_matched": total_matched,
            "returned_count": returned_count,
            "remaining_count": remaining_count,
            "next_cursor": if remaining_count > 0 { Some(returned_count) } else { None },
            "entities": serialized_entities,
        });

        if let Some(vol) = resolved_vol {
            if let Some(brief) = load_volume_brief(&self.project_root, vol) {
                let brief_preview: String = brief.chars().take(240).collect();
                payload["volume_brief_preview"] = serde_json::Value::String(brief_preview);
            }
        }

        payload
    }

    /// Runs a deterministic symbolic spatial probe (`reachability`, `sightline`, `clearance`,
    /// `clipping`, `slice`) against the active Rapier3D physics & world state.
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

    /// Returns a compact runtime status digest (`sag status`).
    pub fn status_json(&self) -> serde_json::Value {
        let open_revisers = self.revisers.values().filter(|r| r.status.is_open()).count();
        let unreviewed_batches = self
            .ledger
            .iter()
            .filter(|e| e.review_state == ReviewState::Unreviewed)
            .count();
        let human_locked_entities = self
            .world
            .entities()
            .into_iter()
            .filter(|&e| self.world.is_human_locked(e))
            .count();

        serde_json::json!({
            "project": self.project_name,
            "project_root": self.project_root.display().to_string(),
            "world_rev": self.world_rev,
            "tick": self.world.tick(),
            "entity_count": self.world.entity_count(),
            "physics_bodies": self.physics.body_count(),
            "human_locked_entities": human_locked_entities,
            "volumes": self.volumes.len(),
            "configs": self.configs.all_docs().count(),
            "blueprints": self.blueprints.blueprints().len(),
            "open_revisers": open_revisers,
            "total_revisers": self.revisers.len(),
            "unreviewed_batches": unreviewed_batches,
            "ledger_entries": self.ledger.len(),
            "perf": self.last_perf,
        })
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn is_lock_override_authorized(
        &self,
        batch: &CommandBatch,
        target_entity: Option<EntityId>,
    ) -> bool {
        if batch.actor.is_human() {
            return true;
        }
        if !batch.override_locks {
            return false;
        }
        let Some(ref rev_id) = batch.reviser_id else {
            return false;
        };
        let Some(ticket) = self.revisers.get(rev_id) else {
            return false;
        };
        if !ticket.status.is_open() || !ticket.allow_lock_override {
            return false;
        }

        match (target_entity, &ticket.target) {
            (Some(eid), ReviserTarget::Entity(raw)) => {
                EntityId::upgrade_legacy_v1_raw(*raw).canonical() == eid.canonical()
            }
            (Some(eid), ReviserTarget::Volume(vol_id)) => {
                // Allow if entity belongs to that volume (by metadata or spatial containment).
                let meta_match = self
                    .world
                    .get_semantic_meta(eid)
                    .and_then(|m| m.volume_id.as_deref())
                    .is_some_and(|v| v == vol_id);
                let spatial_match = self
                    .resolve_volume(vol_id)
                    .zip(self.world.get_local_transform(eid))
                    .is_some_and(|(v, tf)| v.shape.contains_point(tf.position));
                meta_match || spatial_match
            }
            _ => true,
        }
    }

    fn validate_batch_locks_and_inputs(
        &self,
        batch: &CommandBatch,
        errors: &mut Vec<StructuredDiagnostic>,
    ) {
        let is_human = batch.actor.is_human();

        for op in &batch.ops {
            match op {
                BusOp::DespawnEntity { entity_id }
                | BusOp::SetTransform { entity_id, .. }
                | BusOp::SetSemanticMeta { entity_id, .. }
                | BusOp::SetHealth { entity_id, .. }
                | BusOp::AddTag { entity_id, .. } => {
                    let eid = EntityId(*entity_id);
                    if !self.world.is_alive(eid) {
                        errors.push(StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            format!("Entity {entity_id} does not exist or was despawned"),
                        ));
                    } else if !is_human
                        && self.world.is_human_locked(eid)
                        && !self.is_lock_override_authorized(batch, Some(eid))
                    {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E014_LOCKED_ENTITY",
                                DiagnosticTarget::Entity(*entity_id),
                                format!(
                                    "Entity '{}' ({entity_id}) is HumanLocked; AI mutation rejected by LockGuard",
                                    entity_display_name(&self.world, eid)
                                ),
                            )
                            .with_suggested_fix(
                                "Leave this HumanLocked entity untouched, or cite an open Reviser with allow_lock_override: true targeting it.",
                            ),
                        );
                    }
                }

                BusOp::SetParent {
                    child_id,
                    parent_id,
                } => {
                    let child = EntityId(*child_id);
                    if !self.world.is_alive(child) {
                        errors.push(StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*child_id),
                            format!("Child entity {child_id} does not exist"),
                        ));
                    } else if !is_human
                        && self.world.is_human_locked(child)
                        && !self.is_lock_override_authorized(batch, Some(child))
                    {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E014_LOCKED_ENTITY",
                                DiagnosticTarget::Entity(*child_id),
                                format!(
                                    "Cannot reparent HumanLocked entity {child_id} without authorized Reviser override"
                                ),
                            )
                            .with_suggested_fix(
                                "Cite an open Reviser with allow_lock_override: true targeting this entity.",
                            ),
                        );
                    }
                    if let Some(pid) = parent_id {
                        if !self.world.is_alive(EntityId(*pid)) {
                            errors.push(StructuredDiagnostic::error(
                                "SAG_E010_ENTITY_NOT_FOUND",
                                DiagnosticTarget::Entity(*pid),
                                format!("Parent entity {pid} does not exist"),
                            ));
                        }
                    }
                }

                BusOp::SetHumanLock { entity_id, locked } => {
                    let eid = EntityId(*entity_id);
                    if !self.world.is_alive(eid) {
                        errors.push(StructuredDiagnostic::error(
                            "SAG_E010_ENTITY_NOT_FOUND",
                            DiagnosticTarget::Entity(*entity_id),
                            format!("Entity {entity_id} does not exist"),
                        ));
                    } else if !is_human && !*locked && self.world.is_human_locked(eid) {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E014_LOCKED_ENTITY",
                                DiagnosticTarget::Entity(*entity_id),
                                "AI operators cannot clear FLAG_HUMAN_LOCKED; only a Human director may unlock entities",
                            )
                            .with_suggested_fix(
                                "Ask the human director to unlock the entity or approve a Reviser lock override.",
                            ),
                        );
                    }
                }

                BusOp::SetConfig {
                    config,
                    field,
                    value,
                } => {
                    let Some(doc) = self.configs.get_doc(config) else {
                        let candidates: Vec<&str> =
                            self.configs.all_docs().map(|(k, _)| k.as_str()).collect();
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E005_UNKNOWN_CONFIG",
                                DiagnosticTarget::Config(config.clone()),
                                format!("Config '{config}' not found"),
                            )
                            .with_suggested_fix(
                                closest_match(config, candidates.iter().copied())
                                    .map(|s| format!("Did you mean '{s}'?"))
                                    .unwrap_or_else(|| "Run `sag discover` to list configs.".to_string()),
                            ),
                        );
                        continue;
                    };
                    let Some(field_def) = doc.fields.get(field) else {
                        let candidates: Vec<&str> = doc.fields.keys().map(String::as_str).collect();
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E006_UNKNOWN_CONFIG_FIELD",
                                DiagnosticTarget::Config(format!("{config}.{field}")),
                                format!("Field '{field}' not found in config '{config}'"),
                            )
                            .with_suggested_fix(
                                closest_match(field, candidates.iter().copied())
                                    .map(|s| format!("Did you mean '{s}'?"))
                                    .unwrap_or_else(|| format!("Run `sag schema config {config}`.")),
                            ),
                        );
                        continue;
                    };
                    if !is_human
                        && field_def.human_tuned
                        && !self.is_lock_override_authorized(batch, None)
                    {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E015_HUMAN_TUNED_CONFIG",
                                DiagnosticTarget::Config(format!("{config}.{field}")),
                                format!(
                                    "Config field '{config}.{field}' is human_tuned locked; AI write rejected by LockGuard"
                                ),
                            )
                            .with_suggested_fix(
                                "Respect human_tuned configs or request an open Reviser with allow_lock_override: true.",
                            ),
                        );
                    } else if let Err(err) = field_def.validate(config, field, value) {
                        errors.push(config_err_to_diagnostic(config, field, &err, &self.configs));
                    }
                }

                BusOp::UpsertVolume { volume, .. } => {
                    if !is_human {
                        if let Some(existing) = self.volumes.get(&volume.id) {
                            if existing.locked && !self.is_lock_override_authorized(batch, None) {
                                errors.push(
                                    StructuredDiagnostic::error(
                                        "SAG_E017_LOCKED_VOLUME",
                                        DiagnosticTarget::Volume(volume.id.clone()),
                                        format!(
                                            "InformativeVolume '{}' is locked; AI modification rejected",
                                            volume.id
                                        ),
                                    )
                                    .with_suggested_fix(
                                        "Cite an open Reviser with allow_lock_override: true.",
                                    ),
                                );
                            }
                        }
                    }
                }

                BusOp::DeleteVolume { volume_id } => {
                    if let Some(existing) = self.resolve_volume(volume_id) {
                        if !is_human
                            && existing.locked
                            && !self.is_lock_override_authorized(batch, None)
                        {
                            errors.push(
                                StructuredDiagnostic::error(
                                    "SAG_E017_LOCKED_VOLUME",
                                    DiagnosticTarget::Volume(existing.id.clone()),
                                    format!(
                                        "InformativeVolume '{}' is locked; AI deletion rejected",
                                        existing.id
                                    ),
                                )
                                .with_suggested_fix(
                                    "Cite an open Reviser with allow_lock_override: true.",
                                ),
                            );
                        }
                    } else {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E025_VOLUME_NOT_FOUND",
                                DiagnosticTarget::Volume(volume_id.clone()),
                                format!("InformativeVolume '{volume_id}' not found"),
                            )
                            .with_suggested_fix(
                                closest_match(volume_id, self.volumes.keys().map(String::as_str))
                                    .map(|s| format!("Did you mean '{s}'?"))
                                    .unwrap_or_else(|| "Run `sag discover` to list volumes.".to_string()),
                            ),
                        );
                    }
                }

                BusOp::DeleteReviser { reviser_id } => {
                    if !self.revisers.contains_key(reviser_id) {
                        errors.push(
                            StructuredDiagnostic::error(
                                "SAG_E018_REVISER_NOT_FOUND",
                                DiagnosticTarget::Reviser(reviser_id.clone()),
                                format!("Reviser '{reviser_id}' not found"),
                            )
                            .with_suggested_fix(
                                closest_match(reviser_id, self.revisers.keys().map(String::as_str))
                                    .map(|s| format!("Did you mean '{s}'?"))
                                    .unwrap_or_else(|| "Run `sag reviser list` to inspect valid IDs.".to_string()),
                            ),
                        );
                    }
                }

                BusOp::UpsertBlueprint { ron_source } => {
                    if let Err(bp_diags) = validate_blueprint_ron(ron_source) {
                        for d in bp_diags {
                            errors.push(StructuredDiagnostic {
                                severity: DiagnosticSeverity::Error,
                                code: d.code,
                                target: DiagnosticTarget::Blueprint("blueprint".to_string()),
                                message: d.message,
                                expected_schema: Some(
                                    "Run `sag schema blueprint BlueprintDoc` for exact schema".to_string(),
                                ),
                                suggested_fix: d.suggested_fix,
                            });
                        }
                    }
                }

                BusOp::SpawnEntity { .. }
                | BusOp::AcknowledgeBatch { .. }
                | BusOp::RevertBatch { .. }
                | BusOp::CreateReviser { .. }
                | BusOp::UpdateReviserStatus { .. } => {}
            }
        }
    }

    fn serialize_entity_summary(
        &self,
        eid: EntityId,
        include_components: bool,
    ) -> serde_json::Value {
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
            if !m.config_refs.is_empty() {
                obj.insert("config_refs".to_string(), serde_json::json!(m.config_refs));
            }
        }
        obj.insert("pos".to_string(), serde_json::json!(pos));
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
                    let (y, x, z) = tf.rotation.to_euler(EulerRot::YXZ);
                    comps.insert(
                        "rot_deg".to_string(),
                        serde_json::json!([
                            round2(x.to_degrees()),
                            round2(y.to_degrees()),
                            round2(z.to_degrees())
                        ]),
                    );
                }
            }
            if let Some(v) = self.world.get_velocity(eid) {
                if v.linear != Vec3::ZERO || v.angular != Vec3::ZERO {
                    comps.insert("velocity".to_string(), serde_json::to_value(v).unwrap_or_default());
                }
            }
            if let Some(h) = self.world.get_health(eid) {
                comps.insert("health".to_string(), serde_json::json!([h.current, h.max]));
            }
            if let Some(pb) = self.world.get_physics_body(eid) {
                comps.insert("physics".to_string(), serde_json::to_value(pb).unwrap_or_default());
            }
            if let Some(pc) = self.world.get_player_controlled(eid) {
                comps.insert("player".to_string(), serde_json::to_value(pc).unwrap_or_default());
            }
            if let Some(parent) = self.world.parent_of(eid) {
                comps.insert("parent".to_string(), serde_json::json!(parent.raw()));
            }
            let tags = self.world.sparse().tags_of(eid);
            if !tags.is_empty() {
                comps.insert("tags".to_string(), serde_json::json!(tags));
            }
            if let Some(bp_id) = meta.and_then(|m| m.blueprint_id.as_deref()) {
                comps.insert("blueprint".to_string(), serde_json::json!(bp_id));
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
            )
            .with_expected_schema(format!("'{key}': [x, y, z] | \"x,y,z\" | \"<entity_or_portal_name>\"")));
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
            // 1. Comma-separated "x,y,z"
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
            // 2. Named entity lookup
            for eid in self.world.entities() {
                if let Some(meta) = self.world.get_semantic_meta(eid) {
                    if meta.name.eq_ignore_ascii_case(trimmed) {
                        if let Some(tf) = self.world.get_local_transform(eid) {
                            return Ok(tf.position);
                        }
                    }
                }
            }
            // 3. Volume portal lookup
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
        )
        .with_expected_schema("Expected [x, y, z], \"x,y,z\", or a known entity/portal name"))
    }
}

fn clone_configs_in_memory(store: &ConfigStore) -> ConfigStore {
    // Non-existent empty root path prevents disk writes during speculative fork validation.
    let mut mem = ConfigStore::new(PathBuf::new());
    for (_, doc) in store.all_docs() {
        mem.register_default(doc.clone());
    }
    mem
}

fn config_err_to_diagnostic(
    config: &str,
    field: &str,
    err: &ConfigError,
    store: &ConfigStore,
) -> StructuredDiagnostic {
    match err {
        ConfigError::HumanTunedLocked { .. } => StructuredDiagnostic::error(
            "SAG_E015_HUMAN_TUNED_CONFIG",
            DiagnosticTarget::Config(format!("{config}.{field}")),
            err.to_string(),
        )
        .with_suggested_fix(
            "Respect human_tuned configs or cite an open Reviser with allow_lock_override: true.",
        ),
        ConfigError::NotFound(_) => {
            let candidates: Vec<&str> = store.all_docs().map(|(k, _)| k.as_str()).collect();
            let mut diag = StructuredDiagnostic::error(
                "SAG_E005_UNKNOWN_CONFIG",
                DiagnosticTarget::Config(config.to_string()),
                err.to_string(),
            );
            if let Some(s) = closest_match(config, candidates.iter().copied()) {
                diag = diag.with_suggested_fix(format!("Did you mean '{s}'?"));
            }
            diag
        }
        ConfigError::FieldNotFound { .. } => {
            let mut diag = StructuredDiagnostic::error(
                "SAG_E006_UNKNOWN_CONFIG_FIELD",
                DiagnosticTarget::Config(format!("{config}.{field}")),
                err.to_string(),
            );
            if let Some(doc) = store.get_doc(config) {
                if let Some(s) = closest_match(field, doc.fields.keys().map(String::as_str)) {
                    diag = diag.with_suggested_fix(format!("Did you mean '{s}'?"));
                }
            }
            diag
        }
        _ => StructuredDiagnostic::error(
            "SAG_E016_CONFIG_VALIDATION",
            DiagnosticTarget::Config(format!("{config}.{field}")),
            err.to_string(),
        )
        .with_suggested_fix(format!("Inspect valid type and bounds via `sag schema config {config}`.")),
    }
}

fn find_first_level_manifest(root: &Path) -> Option<PathBuf> {
    let dir = root.join("world").join("levels");
    if !dir.is_dir() {
        return None;
    }
    let mut paths = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("ron") {
                paths.push(p);
            }
        }
    }
    paths.sort();
    paths.into_iter().next()
}

fn find_containing_volume(
    volumes: &BTreeMap<String, InformativeVolume>,
    pos: Vec3,
) -> Option<String> {
    for (id, vol) in volumes {
        if vol.shape.contains_point(pos) {
            return Some(id.clone());
        }
    }
    None
}

fn entity_display_name(world: &World, eid: EntityId) -> String {
    world
        .get_semantic_meta(eid)
        .filter(|m| !m.name.is_empty())
        .map(|m| m.name.clone())
        .unwrap_or_else(|| format!("entity_{}", eid.raw()))
}

fn euler_deg_to_quat(deg: [f32; 3]) -> Quat {
    if deg == [0.0, 0.0, 0.0] {
        Quat::IDENTITY
    } else {
        Quat::from_euler(
            EulerRot::YXZ,
            deg[1].to_radians(),
            deg[0].to_radians(),
            deg[2].to_radians(),
        )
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

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hex_hash32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn compute_next_reviser_seq(revisers: &BTreeMap<String, ReviserTicket>) -> u64 {
    let mut max_seq = revisers.len() as u64;
    for id in revisers.keys() {
        if let Some(num) = id.strip_prefix("rev_").and_then(|n| n.parse::<u64>().ok()) {
            max_seq = max_seq.max(num);
        }
    }
    max_seq + 1
}

/// Finds the closest candidate string by case-insensitive Levenshtein edit distance.
pub fn closest_match<'a>(
    query: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    let q_lower = query.to_ascii_lowercase();
    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        let d = levenshtein(&q_lower, &cand.to_ascii_lowercase());
        match best {
            None => best = Some((cand, d)),
            Some((_, best_d)) if d < best_d => best = Some((cand, d)),
            _ => {}
        }
    }
    best.and_then(|(cand, d)| {
        let threshold = (query.len() / 2).max(3);
        if d <= threshold {
            Some(cand)
        } else {
            None
        }
    })
}

fn blueprint_action_schema_json(action: &str) -> serde_json::Value {
    let (syntax, desc) = match action {
        "SenseRadius" => (
            r#"SenseRadius(tag: "Player", radius: "@cfg.detect_range", out: "target")"#,
            "Find nearest entity with tag within radius and write EntityId into blackboard key `out`.",
        ),
        "IfHas" => (
            r#"IfHas(var: "target", then: [Transition("Tracking")])"#,
            "Execute nested actions when blackboard key `var` is populated.",
        ),
        "IfLineOfSight" => (
            r#"IfLineOfSight(target: "target", then: [...])"#,
            "Execute nested actions when Rapier3D raycast to `target` is unobstructed.",
        ),
        "IfLostTarget" => (
            r#"IfLostTarget(target: "target", timeout: 2.0, then: [Transition("Idle")])"#,
            "Execute nested actions after line-of-sight is lost for `timeout` seconds.",
        ),
        "CooldownGate" => (
            r#"CooldownGate(key: "fire", seconds: "@cfg.fire_cooldown", actions: [...])"#,
            "Gate nested actions behind a named per-entity cooldown timer.",
        ),
        "RotateToward" => (
            r#"RotateToward(target: "target", speed_deg: "@cfg.turn_speed")"#,
            "Rotate entity toward blackboard target at up to `speed_deg` deg/sec.",
        ),
        "MoveToward" => (
            r#"MoveToward(target: "target", speed: 4.5)"#,
            "Move entity toward blackboard target at `speed` m/sec.",
        ),
        "SpawnProjectile" => (
            r#"SpawnProjectile(slot: "slot://vfx/plasma_bolt", speed: "@cfg.bolt_speed")"#,
            "Spawn projectile entity at current transform and emit SpawnProjectile event.",
        ),
        "ApplyDamage" => (
            r#"ApplyDamage(target: "target", amount: 15.0)"#,
            "Subtract `amount` from target entity's Health component.",
        ),
        "PlayAudio" => (
            r#"PlayAudio(slot: "slot://sfx/turret_fire")"#,
            "Emit PlayAudio event referencing a semantic audio slot.",
        ),
        "EmitEvent" => (
            r#"EmitEvent(name: "Alert", payload: "intruder")"#,
            "Emit a custom named blueprint event.",
        ),
        "Transition" => (
            r#"Transition("Tracking")"#,
            "Run current state's on_exit, switch state, and run target state's on_enter (max 4/tick).",
        ),
        _ => ("", ""),
    };
    serde_json::json!({
        "kind": "blueprint_action",
        "name": action,
        "description": desc,
        "example": syntax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ActorKind;
    use crate::revisers::reviser_file_path;
    use crate::volumes::{volume_dir_path, VolumeConstraints, VolumeShape};
    use sag_world::{load_level_ron, PhysicsBody};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "sag_bus_state_test_{label}_{}_{}",
                std::process::id(),
                n
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn acknowledge_batch_auto_resolves_linked_reviser_and_persists() {
        let tmp = TestDir::new("ack_auto_resolve");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        // 1. Create a reviser
        let create_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Request cover".into(),
                ops: vec![BusOp::CreateReviser {
                    target: ReviserTarget::WorldPoint([0.0, 0.0, -5.0]),
                    message: "Add a cover block".into(),
                    author: Some("Human".into()),
                    allow_lock_override: false,
                    camera_pose: None,
                }],
                ..CommandBatch::default()
            })
            .expect("create reviser");
        let rev_id = create_rep.created_revisers[0].clone();
        assert_eq!(rt.revisers[&rev_id].status, ReviserStatus::Open);

        // 2. AI commits a batch linked to that reviser
        let ai_rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::ExternalAgent("architect".into()),
                reviser_id: Some(rev_id.clone()),
                reason: "Spawned cover block".into(),
                ops: vec![BusOp::SpawnEntity {
                    name: "CoverBlock".into(),
                    role: "cover".into(),
                    slot_id: "slot://env/low_cover".into(),
                    position: [0.0, 0.5, -5.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                    volume_id: None,
                    blueprint_id: None,
                    physics: None,
                    health: None,
                    tags: vec!["cover".into()],
                    persistent: true,
                }],
                ..CommandBatch::default()
            })
            .expect("ai batch");
        assert_eq!(rt.revisers[&rev_id].status, ReviserStatus::ReadyForReview);

        // 3. Human acknowledges the AI batch -> linked reviser auto-resolves & persists to disk
        rt.acknowledge_batch(ai_rep.batch_id).expect("ack batch");
        let ticket = &rt.revisers[&rev_id];
        assert_eq!(ticket.status, ReviserStatus::Resolved);
        assert!(ticket
            .thread
            .last()
            .is_some_and(|m| m.body.contains(&format!("Batch #{}", ai_rep.batch_id))));

        // Reload from disk to verify persistence
        let loaded = load_revisers_from_project(&tmp.path).expect("reload revisers");
        assert_eq!(loaded[&rev_id].status, ReviserStatus::Resolved);
    }

    #[test]
    fn resolve_delete_and_clear_resolved_revisers_persist_to_disk() {
        let tmp = TestDir::new("reviser_lifecycle");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        let rep = rt
            .execute_batch(CommandBatch {
                actor: ActorKind::Human,
                reason: "Create 3 revisers".into(),
                ops: vec![
                    BusOp::CreateReviser {
                        target: ReviserTarget::WorldPoint([1.0, 0.0, 0.0]),
                        message: "First".into(),
                        author: None,
                        allow_lock_override: false,
                        camera_pose: None,
                    },
                    BusOp::CreateReviser {
                        target: ReviserTarget::WorldPoint([2.0, 0.0, 0.0]),
                        message: "Second".into(),
                        author: None,
                        allow_lock_override: false,
                        camera_pose: None,
                    },
                    BusOp::CreateReviser {
                        target: ReviserTarget::WorldPoint([3.0, 0.0, 0.0]),
                        message: "Third".into(),
                        author: None,
                        allow_lock_override: false,
                        camera_pose: None,
                    },
                ],
                ..CommandBatch::default()
            })
            .expect("create 3 revisers");

        let r1 = rep.created_revisers[0].clone();
        let r2 = rep.created_revisers[1].clone();
        let r3 = rep.created_revisers[2].clone();

        assert!(reviser_file_path(&tmp.path, &r1).is_file());
        assert!(reviser_file_path(&tmp.path, &r2).is_file());
        assert!(reviser_file_path(&tmp.path, &r3).is_file());

        // Resolve r1 and r2; leave r3 open
        rt.resolve_reviser(&r1).expect("resolve r1");
        rt.resolve_reviser(&r2).expect("resolve r2");
        assert_eq!(rt.revisers[&r1].status, ReviserStatus::Resolved);
        assert_eq!(rt.revisers[&r3].status, ReviserStatus::Open);

        // Delete r1 directly
        rt.delete_reviser(&r1).expect("delete r1");
        assert!(!rt.revisers.contains_key(&r1));
        assert!(!reviser_file_path(&tmp.path, &r1).exists());

        // Clear resolved revisers -> removes r2, keeps r3
        let cleared = rt.clear_resolved_revisers();
        assert_eq!(cleared, 1);
        assert!(!rt.revisers.contains_key(&r2));
        assert!(!reviser_file_path(&tmp.path, &r2).exists());
        assert!(rt.revisers.contains_key(&r3));
        assert!(reviser_file_path(&tmp.path, &r3).is_file());

        // Delete r3 via BusOp::DeleteReviser
        rt.execute_batch(CommandBatch {
            actor: ActorKind::Human,
            reason: "Delete r3 via BusOp".into(),
            ops: vec![BusOp::DeleteReviser {
                reviser_id: r3.clone(),
            }],
            ..CommandBatch::default()
        })
        .expect("bus op delete reviser");
        assert!(rt.revisers.is_empty());
        assert!(!reviser_file_path(&tmp.path, &r3).exists());
    }

    #[test]
    fn delete_volume_removes_from_memory_and_disk_direct_and_via_bus_op() {
        let tmp = TestDir::new("delete_volume");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        let vol1 = InformativeVolume {
            id: "vol/test_zone".into(),
            name: "Test Zone".into(),
            shape: VolumeShape::default(),
            brief_path: "brief.md".into(),
            ref_images: Vec::new(),
            constraints: VolumeConstraints::default(),
            locked: false,
        };
        let vol2 = InformativeVolume {
            id: "vol/bus_zone".into(),
            name: "Bus Zone".into(),
            shape: VolumeShape::default(),
            brief_path: "brief.md".into(),
            ref_images: Vec::new(),
            constraints: VolumeConstraints::default(),
            locked: false,
        };

        rt.execute_batch(CommandBatch {
            actor: ActorKind::Human,
            reason: "Add volumes".into(),
            ops: vec![
                BusOp::UpsertVolume {
                    volume: vol1.clone(),
                    brief_markdown: Some("# Test Zone".into()),
                },
                BusOp::UpsertVolume {
                    volume: vol2.clone(),
                    brief_markdown: Some("# Bus Zone".into()),
                },
            ],
            ..CommandBatch::default()
        })
        .expect("upsert volumes");

        assert!(volume_dir_path(&tmp.path, &vol1.id).is_dir());
        assert!(volume_dir_path(&tmp.path, &vol2.id).is_dir());

        // Direct API delete (also supports short slug)
        rt.delete_volume("test_zone").expect("delete vol1");
        assert!(!rt.volumes.contains_key(&vol1.id));
        assert!(!volume_dir_path(&tmp.path, &vol1.id).exists());

        // BusOp::DeleteVolume
        rt.execute_batch(CommandBatch {
            actor: ActorKind::Human,
            reason: "Remove bus_zone".into(),
            ops: vec![BusOp::DeleteVolume {
                volume_id: vol2.id.clone(),
            }],
            ..CommandBatch::default()
        })
        .expect("bus op delete volume");
        assert!(!rt.volumes.contains_key(&vol2.id));
        assert!(!volume_dir_path(&tmp.path, &vol2.id).exists());

        assert!(KNOWN_BUS_OP_NAMES.contains(&"DeleteVolume"));
        assert!(KNOWN_BUS_OP_NAMES.contains(&"DeleteReviser"));
        assert!(bus_op_schema_json("DeleteVolume").is_some());
        assert!(bus_op_schema_json("DeleteReviser").is_some());
    }

    #[test]
    fn set_entity_transform_human_updates_world_physics_lock_and_manifest() {
        let tmp = TestDir::new("human_transform");
        let mut rt = ProjectRuntime::new_empty(&tmp.path);

        let eid = rt.world.spawn();
        rt.world
            .set_local_transform(eid, LocalTransform::from_position(Vec3::new(0.0, 1.0, 0.0)))
            .unwrap();
        rt.world
            .set_physics_body(eid, PhysicsBody::static_box(Vec3::splat(0.5)))
            .unwrap();
        rt.physics.rebuild_from_world(&rt.world);

        let prev_rev = rt.world_rev;
        rt.set_entity_transform_human(
            eid,
            Vec3::new(4.5, 2.0, -7.0),
            [0.0, 90.0, 0.0],
            Vec3::new(2.0, 1.5, 2.0),
            true,
        )
        .expect("set_entity_transform_human");

        assert_eq!(rt.world_rev, prev_rev + 1);
        assert!(rt.world.is_human_locked(eid));
        let tf = rt.world.get_local_transform(eid).unwrap();
        assert_eq!(tf.position, Vec3::new(4.5, 2.0, -7.0));
        assert_eq!(tf.scale, Vec3::new(2.0, 1.5, 2.0));
        let gtf = rt.world.get_global_transform(eid).unwrap();
        assert!((gtf.translation() - Vec3::new(4.5, 2.0, -7.0)).length() < 1e-4);

        // Verify level manifest was persisted on disk with updated transform
        let level_path = tmp.path.join(&rt.start_level);
        assert!(level_path.is_file());
        let reloaded = load_level_ron(&level_path).expect("reload manifest");
        let reloaded_tf = reloaded.get_local_transform(eid).unwrap();
        assert_eq!(reloaded_tf.position, Vec3::new(4.5, 2.0, -7.0));
        assert_eq!(reloaded_tf.scale, Vec3::new(2.0, 1.5, 2.0));
    }
}
