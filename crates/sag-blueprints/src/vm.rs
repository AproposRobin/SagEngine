//! Deterministic flat-bytecode Tier-1 [`BlueprintVm`] with ECS CoW rollback-safe
//! [`BpEntityRuntime`] synchronization, `O(1)` inverted-tag `SenseRadius`, and `libm` math (`TDD-004` §4).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use sag_config::ConfigStore;
use sag_kernel::math;
use sag_world::{
    ArchetypeInstance, BlueprintRuntimeBlob, EntityId, PhysicsWorld, SemanticMeta, SocketHash,
    Velocity, World,
};

use crate::bytecode::{BpInstruction, CompiledBlueprint};
use crate::schema::{validate_blueprint_ron, BlueprintDiagnostic, BlueprintDoc};

/// Hard per-entity action instruction budget per fixed simulation tick.
pub const MAX_OPS_PER_TICK: u32 = 256;

/// Hard per-entity state transition depth per fixed simulation tick.
pub const MAX_TRANSITIONS_PER_TICK: u32 = 4;

/// Errors returned by [`BlueprintVm`] loading and attachment operations.
#[derive(Debug, Error)]
pub enum BlueprintError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("blueprint '{0}' is not registered in BlueprintVm")]
    UnknownBlueprint(String),

    #[error("blueprint validation failed for '{path}': {} diagnostic(s)", diagnostics.len())]
    Validation {
        path: String,
        diagnostics: Vec<BlueprintDiagnostic>,
    },
}

/// Per-entity runtime state maintained by [`BlueprintVm`] and mirrored into `World`'s
/// Copy-on-Write [`sag_world::PagedSparseSet<BlueprintRuntimeBlob>`] for instant rollback!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpEntityRuntime {
    pub blueprint_id: String,
    pub current_state: String,
    pub lost_target_timer: f32,
    pub cooldowns: BTreeMap<String, f32>,
    #[serde(default)]
    pub blackboard: BTreeMap<String, f32>,
    pub blackboard_entities: BTreeMap<String, EntityId>,
    #[serde(default)]
    pub entered_initial: bool,
    pub faulted: bool,
}

impl BpEntityRuntime {
    pub(crate) fn to_blob(
        &self,
        compiled: &BTreeMap<String, Arc<CompiledBlueprint>>,
    ) -> BlueprintRuntimeBlob {
        let state_idx = compiled
            .get(&self.blueprint_id)
            .and_then(|c| c.state_by_name.get(&self.current_state).copied())
            .unwrap_or(0);
        BlueprintRuntimeBlob {
            blueprint_id: self.blueprint_id.clone(),
            current_state: self.current_state.clone(),
            state_idx,
            state_elapsed_sec: 0.0,
            lost_target_timer: self.lost_target_timer,
            cooldowns: self.cooldowns.clone(),
            blackboard: self.blackboard.clone(),
            blackboard_entities: self.blackboard_entities.clone(),
            entered_initial: self.entered_initial,
            faulted: self.faulted,
        }
    }

    pub(crate) fn sync_into_blob(
        &self,
        blob: &mut BlueprintRuntimeBlob,
        compiled: &BTreeMap<String, Arc<CompiledBlueprint>>,
    ) {
        let state_idx = compiled
            .get(&self.blueprint_id)
            .and_then(|c| c.state_by_name.get(&self.current_state).copied())
            .unwrap_or(0);
        if blob.blueprint_id != self.blueprint_id {
            blob.blueprint_id.clone_from(&self.blueprint_id);
        }
        if blob.current_state != self.current_state {
            blob.current_state.clone_from(&self.current_state);
        }
        blob.state_idx = state_idx;
        blob.state_elapsed_sec = 0.0;
        blob.lost_target_timer = self.lost_target_timer;
        blob.entered_initial = self.entered_initial;
        blob.faulted = self.faulted;

        sync_btree_map(&mut blob.cooldowns, &self.cooldowns);
        sync_btree_map(&mut blob.blackboard, &self.blackboard);
        sync_btree_map(&mut blob.blackboard_entities, &self.blackboard_entities);
    }

    pub(crate) fn from_blob(blob: &BlueprintRuntimeBlob) -> Self {
        Self {
            blueprint_id: blob.blueprint_id.clone(),
            current_state: blob.current_state.clone(),
            lost_target_timer: blob.lost_target_timer,
            cooldowns: blob.cooldowns.clone(),
            blackboard: blob.blackboard.clone(),
            blackboard_entities: blob.blackboard_entities.clone(),
            entered_initial: blob.entered_initial,
            faulted: blob.faulted,
        }
    }
}

/// Gameplay or fault event emitted by [`BlueprintVm::tick_all`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BpEvent {
    pub source: EntityId,
    pub kind: String,
    pub detail: String,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ExecFlow {
    Continue,
    Transitioned,
    Faulted,
}

struct ExecCtx {
    entity: EntityId,
    ops: u32,
    transitions: u32,
    dt: f32,
}

#[inline]
fn sync_btree_map<V: Copy + PartialEq>(
    dst: &mut BTreeMap<String, V>,
    src: &BTreeMap<String, V>,
) {
    if dst.is_empty() && src.is_empty() {
        return;
    }
    if src.is_empty() {
        dst.clear();
        return;
    }
    dst.retain(|k, _| src.contains_key(k));
    for (k, &v) in src {
        if let Some(slot) = dst.get_mut(k) {
            *slot = v;
        } else {
            dst.insert(k.clone(), v);
        }
    }
}

/// Deterministic Tier-1 Blueprint Virtual Machine executed in `FixedSimBlueprints`.
#[derive(Clone, Debug, Default)]
pub struct BlueprintVm {
    blueprints: BTreeMap<String, BlueprintDoc>,
    compiled: BTreeMap<String, Arc<CompiledBlueprint>>,
    runtimes: BTreeMap<EntityId, BpEntityRuntime>,
    pending_attach: BTreeSet<EntityId>,
    pending_detach: BTreeSet<EntityId>,
    synced_timeline_epoch: u64,
    synced_world_id: u64,
}

impl BlueprintVm {
    /// Creates an empty [`BlueprintVm`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads and validates all `*.ron` (including `*.bp.ron`) blueprint documents in `dir`
    /// in deterministic path order.
    pub fn load_dir(&mut self, dir: impl AsRef<Path>) -> Result<usize, BlueprintError> {
        let dir = dir.as_ref();
        if !dir.exists() {
            return Ok(0);
        }

        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("ron") {
                paths.push(path);
            }
        }
        paths.sort();

        let mut loaded = 0usize;
        for path in paths {
            let raw = std::fs::read_to_string(&path)?;
            match validate_blueprint_ron(&raw) {
                Ok((doc, warnings)) => {
                    for w in warnings {
                        tracing::warn!(
                            code = %w.code,
                            path = %path.display(),
                            "Blueprint warning: {}",
                            w.message
                        );
                    }
                    self.upsert_blueprint(doc);
                    loaded += 1;
                }
                Err(diagnostics) => {
                    return Err(BlueprintError::Validation {
                        path: path.display().to_string(),
                        diagnostics,
                    });
                }
            }
        }

        Ok(loaded)
    }

    /// Compiles and inserts (or hot-swaps) a [`BlueprintDoc`] by `doc.id`.
    pub fn upsert_blueprint(&mut self, doc: BlueprintDoc) {
        let bc = Arc::new(CompiledBlueprint::compile(&doc));
        self.compiled.insert(doc.id.clone(), bc);
        self.blueprints.insert(doc.id.clone(), doc);
    }

    /// Removes a [`BlueprintDoc`] and any attached entity runtimes referencing `id`.
    pub fn remove_blueprint(&mut self, id: &str) -> bool {
        self.compiled.remove(id);
        let removed = self.blueprints.remove(id).is_some();
        if removed {
            self.runtimes.retain(|_, rt| rt.blueprint_id != id);
        }
        removed
    }

    /// Returns the pre-compiled flat bytecode for `id`, if registered.
    #[inline]
    pub fn compiled(&self, id: &str) -> Option<&Arc<CompiledBlueprint>> {
        self.compiled.get(id)
    }

    /// Attaches a registered blueprint to `entity`, initializing its runtime in `initial` state.
    pub fn attach(&mut self, entity: EntityId, bp_id: &str) -> Result<(), BlueprintError> {
        let doc = self
            .blueprints
            .get(bp_id)
            .ok_or_else(|| BlueprintError::UnknownBlueprint(bp_id.to_string()))?;

        let runtime = BpEntityRuntime {
            blueprint_id: doc.id.clone(),
            current_state: doc.state_machine.initial.clone(),
            lost_target_timer: 0.0,
            cooldowns: BTreeMap::new(),
            blackboard: BTreeMap::new(),
            blackboard_entities: BTreeMap::new(),
            entered_initial: false,
            faulted: false,
        };
        let canon = entity.canonical();
        self.pending_detach.remove(&canon);
        self.pending_attach.insert(canon);
        self.runtimes.insert(entity, runtime);
        Ok(())
    }

    /// Detaches and returns the runtime state for `entity`, if attached.
    pub fn detach(&mut self, entity: EntityId) -> Option<BpEntityRuntime> {
        let canon = entity.canonical();
        self.pending_attach.remove(&canon);
        self.pending_detach.insert(canon);
        self.runtimes
            .remove(&entity)
            .or_else(|| self.runtimes.remove(&canon))
    }

    /// Synchronizes `self.runtimes` directly from `world.blueprint_runtimes()` (used automatically
    /// on `tick_all` and available immediately after `world.restore_snapshot(tick)`).
    pub fn sync_from_world(&mut self, world: &World) {
        self.pending_attach.clear();
        self.pending_detach.clear();
        self.runtimes.clear();
        for (&eid, blob) in world
            .blueprint_runtimes()
            .entities()
            .iter()
            .zip(world.blueprint_runtimes().values().iter())
        {
            if world.is_alive(eid) {
                self.runtimes.insert(eid, BpEntityRuntime::from_blob(blob));
            }
        }
        self.synced_timeline_epoch = world.timeline_epoch();
        self.synced_world_id = world.runtime_sync_id();
    }

    /// Returns the `World::timeline_epoch()` most recently synchronized with this VM (`0` if never synced).
    #[inline]
    pub fn synced_timeline_epoch(&self) -> u64 {
        self.synced_timeline_epoch
    }

    /// Returns an immutable reference to `entity`'s blueprint runtime, if attached.
    pub fn runtime(&self, entity: EntityId) -> Option<&BpEntityRuntime> {
        self.runtimes
            .get(&entity)
            .or_else(|| self.runtimes.get(&entity.canonical()))
    }

    /// Returns a mutable reference to `entity`'s blueprint runtime, if attached.
    pub fn runtime_mut(&mut self, entity: EntityId) -> Option<&mut BpEntityRuntime> {
        let canon = entity.canonical();
        self.pending_attach.insert(canon);
        if self.runtimes.contains_key(&entity) {
            self.runtimes.get_mut(&entity)
        } else {
            self.runtimes.get_mut(&canon)
        }
    }

    /// Looks up a registered [`BlueprintDoc`] by ID.
    pub fn blueprint(&self, id: &str) -> Option<&BlueprintDoc> {
        self.blueprints.get(id)
    }

    /// Returns all registered blueprints in deterministic ID order.
    pub fn blueprints(&self) -> &BTreeMap<String, BlueprintDoc> {
        &self.blueprints
    }

    /// Returns all attached entity runtimes in deterministic [`EntityId`] order.
    pub fn runtimes(&self) -> &BTreeMap<EntityId, BpEntityRuntime> {
        &self.runtimes
    }

    fn flush_world_sync(&mut self, world: &mut World) {
        // If `world` rewound via `restore_snapshot` or switched to a forked/different `World`
        // (`timeline_epoch` changed since last sync), `world.blueprint_runtimes()` is 100%
        // authoritative — discard stale pre-restore `pending_attach` / `pending_detach` queues!
        if self.synced_timeline_epoch != 0 && self.synced_timeline_epoch != world.timeline_epoch() {
            self.sync_from_world(world);
            return;
        }

        if self.pending_detach.is_empty()
            && self.pending_attach.is_empty()
            && self.synced_timeline_epoch == world.timeline_epoch()
            && self.synced_world_id == world.runtime_sync_id()
        {
            return;
        }

        for canon in std::mem::take(&mut self.pending_detach) {
            world.blueprint_runtimes_mut().remove(canon);
        }
        for canon in std::mem::take(&mut self.pending_attach) {
            if !world.is_alive(canon) {
                continue;
            }
            let rt_opt = self
                .runtimes
                .get(&canon)
                .or_else(|| {
                    self.runtimes
                        .iter()
                        .find(|(k, _)| k.canonical() == canon)
                        .map(|(_, v)| v)
                })
                .cloned();
            if let Some(rt) = rt_opt {
                world
                    .blueprint_runtimes_mut()
                    .insert(canon, rt.to_blob(&self.compiled));
            }
        }

        // Rebuild `self.runtimes` from `world.blueprint_runtimes()` so `world.restore_snapshot(tick)`
        // or `world.despawn(e)` is 100% authoritative!
        let mut reconciled = BTreeMap::new();
        for (&eid, blob) in world
            .blueprint_runtimes()
            .entities()
            .iter()
            .zip(world.blueprint_runtimes().values().iter())
        {
            if world.is_alive(eid) {
                reconciled.insert(eid, BpEntityRuntime::from_blob(blob));
            }
        }
        self.runtimes = reconciled;
        self.synced_timeline_epoch = world.timeline_epoch();
        self.synced_world_id = world.runtime_sync_id();
    }

    /// Executes one deterministic fixed simulation tick for all attached, non-faulted entities
    /// using pre-compiled `Arc<CompiledBlueprint>` bytecode (`0` AST clones and `0` steady-state map churn!).
    pub fn tick_all(
        &mut self,
        world: &mut World,
        physics: &PhysicsWorld,
        configs: &ConfigStore,
        dt: f32,
    ) -> Vec<BpEvent> {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.flush_world_sync(world);

        let mut events = Vec::new();
        let compiled_map = &self.compiled;

        for (&entity, rt) in &mut self.runtimes {
            if rt.faulted {
                continue;
            }

            let Some(bc) = compiled_map.get(&rt.blueprint_id) else {
                rt.faulted = true;
                let detail = format!("Missing blueprint '{}'", rt.blueprint_id);
                tracing::warn!(?entity, "{detail}");
                events.push(BpEvent {
                    source: entity,
                    kind: "BlueprintFault".to_string(),
                    detail,
                });
                sync_runtime_to_world(world, entity, rt, compiled_map);
                continue;
            };

            // Advance cooldown timers deterministically and prune expired entries.
            if !rt.cooldowns.is_empty() {
                rt.cooldowns.retain(|_, remaining| {
                    *remaining = (*remaining - dt).max(0.0);
                    *remaining > 0.0
                });
            }

            let Some(&state_idx) = bc.state_by_name.get(&rt.current_state) else {
                rt.faulted = true;
                let detail = format!(
                    "Entity in unknown state '{}' of blueprint '{}'",
                    rt.current_state, bc.id
                );
                tracing::warn!(?entity, "{detail}");
                events.push(BpEvent {
                    source: entity,
                    kind: "BlueprintFault".to_string(),
                    detail,
                });
                sync_runtime_to_world(world, entity, rt, compiled_map);
                continue;
            };

            let mut ctx = ExecCtx {
                entity,
                ops: 0,
                transitions: 0,
                dt,
            };

            let mut skip_tick = false;
            if !rt.entered_initial {
                rt.entered_initial = true;
                let init_enter = bc.states[state_idx as usize].on_enter;
                if init_enter.1 > 0 {
                    let enter_flow = exec_bytecode(
                        bc.slice(init_enter),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        &mut ctx,
                        &mut events,
                    );
                    if enter_flow != ExecFlow::Continue {
                        skip_tick = true;
                    }
                }
            }

            if !skip_tick && !rt.faulted {
                if let Some(&cur_idx) = bc.state_by_name.get(&rt.current_state) {
                    let on_tick_range = bc.states[cur_idx as usize].on_tick;
                    let _ = exec_bytecode(
                        bc.slice(on_tick_range),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        &mut ctx,
                        &mut events,
                    );
                }
            }

            sync_runtime_to_world(world, entity, rt, compiled_map);
        }

        self.synced_timeline_epoch = world.timeline_epoch();
        self.synced_world_id = world.runtime_sync_id();
        events
    }
}

#[inline]
fn sync_runtime_to_world(
    world: &mut World,
    entity: EntityId,
    rt: &BpEntityRuntime,
    compiled: &BTreeMap<String, Arc<CompiledBlueprint>>,
) {
    let runtimes = world.blueprint_runtimes_mut();
    if let Some(blob) = runtimes.get_mut(entity) {
        rt.sync_into_blob(blob, compiled);
    } else {
        runtimes.insert(entity, rt.to_blob(compiled));
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_bytecode(
    code: &[BpInstruction],
    bc: &CompiledBlueprint,
    rt: &mut BpEntityRuntime,
    world: &mut World,
    physics: &PhysicsWorld,
    configs: &ConfigStore,
    ctx: &mut ExecCtx,
    events: &mut Vec<BpEvent>,
) -> ExecFlow {
    for instr in code {
        ctx.ops += 1;
        if ctx.ops > MAX_OPS_PER_TICK {
            rt.faulted = true;
            let detail = format!(
                "Exceeded MAX_OPS_PER_TICK ({MAX_OPS_PER_TICK}) in blueprint '{}' state '{}'",
                bc.id, rt.current_state
            );
            tracing::warn!(entity = ?ctx.entity, "{detail}");
            events.push(BpEvent {
                source: ctx.entity,
                kind: "BlueprintFault".to_string(),
                detail,
            });
            return ExecFlow::Faulted;
        }

        match instr {
            BpInstruction::SenseRadius { tag, radius, out } => {
                let radius_m = radius.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                let found = sense_nearest_in_radius(world, ctx.entity, tag, radius_m);
                if let Some(target_id) = found {
                    if let Some(slot) = rt.blackboard_entities.get_mut(out) {
                        *slot = target_id;
                    } else {
                        rt.blackboard_entities.insert(out.clone(), target_id);
                    }
                } else {
                    rt.blackboard_entities.remove(out);
                }
            }
            BpInstruction::SetBlackboardFloat { key, value } => {
                if let Some(val) = value.resolve_f32(configs) {
                    let canon_val = math::canonicalize_f32(val);
                    if let Some(slot) = rt.blackboard.get_mut(key) {
                        *slot = canon_val;
                    } else {
                        rt.blackboard.insert(key.clone(), canon_val);
                    }
                }
            }
            BpInstruction::IfHas {
                var,
                body_start,
                body_len,
            } => {
                if rt.blackboard_entities.contains_key(var) {
                    let flow = exec_bytecode(
                        bc.slice((*body_start, *body_len)),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        ctx,
                        events,
                    );
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpInstruction::IfLineOfSight {
                target,
                body_start,
                body_len,
            } => {
                if has_line_of_sight(world, physics, rt, ctx.entity, target) {
                    let flow = exec_bytecode(
                        bc.slice((*body_start, *body_len)),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        ctx,
                        events,
                    );
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpInstruction::IfLostTarget {
                target,
                timeout,
                body_start,
                body_len,
            } => {
                let timeout_sec = timeout.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if has_line_of_sight(world, physics, rt, ctx.entity, target) {
                    rt.lost_target_timer = 0.0;
                } else {
                    rt.lost_target_timer += ctx.dt;
                    if rt.lost_target_timer >= timeout_sec {
                        rt.blackboard_entities.remove(target);
                        rt.lost_target_timer = 0.0;
                        let flow = exec_bytecode(
                            bc.slice((*body_start, *body_len)),
                            bc,
                            rt,
                            world,
                            physics,
                            configs,
                            ctx,
                            events,
                        );
                        if flow != ExecFlow::Continue {
                            return flow;
                        }
                    }
                }
            }
            BpInstruction::CooldownGate {
                key,
                seconds,
                body_start,
                body_len,
            } => {
                let remaining = rt.cooldowns.get(key).copied().unwrap_or(0.0);
                if remaining <= 0.0 {
                    let cd = seconds.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                    if cd > 0.0 {
                        if let Some(slot) = rt.cooldowns.get_mut(key) {
                            *slot = cd;
                        } else {
                            rt.cooldowns.insert(key.clone(), cd);
                        }
                    }
                    let flow = exec_bytecode(
                        bc.slice((*body_start, *body_len)),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        ctx,
                        events,
                    );
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpInstruction::RotateToward { target, speed_deg } => {
                let deg_per_sec = speed_deg.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let (Some(mut self_tf), Some(self_wpos), Some(target_wpos)) = (
                        world.get_local_transform(ctx.entity).copied(),
                        entity_world_pos(world, ctx.entity),
                        entity_world_pos(world, target_id),
                    ) {
                        let mut to_target = target_wpos - self_wpos;
                        if world.hierarchy().has_parent(ctx.entity) {
                            if let Some(parent_id) = world.parent_of(ctx.entity) {
                                let psock = world
                                    .hierarchy()
                                    .socket_of(ctx.entity)
                                    .unwrap_or(SocketHash::NONE);
                                if let Some(ptf) = world.socket_world_transform(parent_id, psock) {
                                    to_target = ptf.rotation.inverse() * to_target;
                                }
                            }
                        }
                        if to_target.length_squared() > 1e-6 {
                            let Some(desired_dir) =
                                math::vec3_normalize_det(to_target.to_array())
                            else {
                                continue;
                            };
                            let desired_rot_arr =
                                math::quat_from_rotation_arc_det([0.0, 0.0, -1.0], desired_dir);
                            let cur_arr = self_tf.rotation.to_array();
                            let max_rad = deg_per_sec.to_radians() * ctx.dt;
                            let angle = math::quat_angle_between_det(cur_arr, desired_rot_arr);
                            let next_arr = if angle <= max_rad || angle <= 1e-6 {
                                desired_rot_arr
                            } else {
                                math::quat_slerp_det(cur_arr, desired_rot_arr, max_rad / angle)
                            };
                            self_tf.rotation = Quat::from_array(next_arr);
                            if let Some(slot) = world.get_local_transform_mut(ctx.entity) {
                                *slot = self_tf;
                            }
                        }
                    }
                }
            }
            BpInstruction::MoveToward { target, speed } => {
                let move_speed = speed.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let (Some(mut self_tf), Some(self_wpos), Some(target_wpos)) = (
                        world.get_local_transform(ctx.entity).copied(),
                        entity_world_pos(world, ctx.entity),
                        entity_world_pos(world, target_id),
                    ) {
                        let mut delta = target_wpos - self_wpos;
                        if world.hierarchy().has_parent(ctx.entity) {
                            if let Some(parent_id) = world.parent_of(ctx.entity) {
                                let psock = world
                                    .hierarchy()
                                    .socket_of(ctx.entity)
                                    .unwrap_or(SocketHash::NONE);
                                if let Some(ptf) = world.socket_world_transform(parent_id, psock) {
                                    delta = ptf.rotation.inverse() * delta;
                                }
                            }
                        }
                        let dist = math::sqrt_f32(delta.length_squared());
                        if dist > 1e-6 {
                            let step = (move_speed * ctx.dt).min(dist);
                            self_tf.position += (delta / dist) * step;
                            if let Some(slot) = world.get_local_transform_mut(ctx.entity) {
                                *slot = self_tf;
                            }
                        }
                    }
                }
            }
            BpInstruction::SpawnProjectile { slot, speed } => {
                let proj_speed = speed.resolve_f32(configs).unwrap_or(0.0);
                let proj_id = world.spawn();
                let spawn_tf = world
                    .socket_world_transform(ctx.entity, SocketHash::NONE)
                    .or_else(|| world.get_local_transform(ctx.entity).copied());
                if let Some(tf) = spawn_tf {
                    let forward = tf.rotation * Vec3::NEG_Z;
                    let _ = world.set_local_transform(proj_id, tf);
                    let _ = world.set_velocity(proj_id, Velocity::linear(forward * proj_speed));
                }
                let _ = world.set_semantic_meta(
                    proj_id,
                    SemanticMeta {
                        name: format!("Projectile_{slot}"),
                        role: "projectile".to_string(),
                        slot_id: slot.clone(),
                        volume_id: None,
                        blueprint_id: None,
                        config_refs: Vec::new(),
                    },
                );
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "SpawnProjectile".to_string(),
                    detail: format!("{slot}@{proj_speed:.2}"),
                });
            }
            BpInstruction::SpawnArchetype {
                slug,
                socket,
                impulse_speed,
            } => {
                let spd = impulse_speed
                    .as_ref()
                    .and_then(|v| v.resolve_f32(configs))
                    .unwrap_or(0.0);
                let spawned = world.spawn();
                let sock_hash = socket
                    .as_deref()
                    .map(SocketHash::from_name)
                    .unwrap_or(SocketHash::NONE);
                let spawn_tf = world
                    .socket_world_transform(ctx.entity, sock_hash)
                    .or_else(|| world.socket_world_transform(ctx.entity, SocketHash::NONE))
                    .or_else(|| world.get_local_transform(ctx.entity).copied());
                if let Some(tf) = spawn_tf {
                    let forward = tf.rotation * Vec3::NEG_Z;
                    let _ = world.set_local_transform(spawned, tf);
                    if spd.abs() > 1e-6 {
                        let _ = world.set_velocity(spawned, Velocity::linear(forward * spd));
                    }
                }
                if let Some(arch_manifest) = world.object_archetypes().get_by_slug(slug).cloned() {
                    let _ = world.set_archetype_instance(
                        spawned,
                        ArchetypeInstance {
                            archetype_id: arch_manifest.id,
                            override_mask: 0,
                        },
                    );
                    if let Some(pb) = arch_manifest.default_collider {
                        let _ = world.set_physics_body(spawned, pb);
                    }
                    if let Some(hp) = arch_manifest.default_health {
                        let _ = world.set_health(spawned, hp);
                    }
                    let _ = world.set_semantic_meta(
                        spawned,
                        SemanticMeta {
                            name: arch_manifest.slug.clone(),
                            role: "spawned_archetype".to_string(),
                            slot_id: arch_manifest.slug,
                            volume_id: None,
                            blueprint_id: None,
                            config_refs: arch_manifest.config_refs,
                        },
                    );
                } else {
                    let _ = world.set_semantic_meta(
                        spawned,
                        SemanticMeta {
                            name: slug.clone(),
                            role: "spawned_archetype".to_string(),
                            slot_id: slug.clone(),
                            volume_id: None,
                            blueprint_id: None,
                            config_refs: Vec::new(),
                        },
                    );
                }
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "SpawnArchetype".to_string(),
                    detail: format!("{slug}@{spd:.2}"),
                });
            }
            BpInstruction::ApplyDamage { target, amount } => {
                let dmg = amount.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let Some(mut h) = world.get_health(target_id).copied() {
                        h.current = (h.current - dmg).max(0.0);
                        let _ = world.set_health(target_id, h);
                    }
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "ApplyDamage".to_string(),
                        detail: format!("{target}:{dmg:.2}"),
                    });
                }
            }
            BpInstruction::PlayAudio { slot } => {
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "PlayAudio".to_string(),
                    detail: slot.clone(),
                });
            }
            BpInstruction::PlayOwnedAudio { slot } => {
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "PlayOwnedAudio".to_string(),
                    detail: slot.clone(),
                });
            }
            BpInstruction::SpawnVfx { slot, socket } => {
                let detail = match socket {
                    Some(s) => format!("{slot}@{s}"),
                    None => slot.clone(),
                };
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "SpawnVfx".to_string(),
                    detail,
                });
            }
            BpInstruction::EmitEvent { name, payload } => {
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: name.clone(),
                    detail: payload.clone(),
                });
            }
            BpInstruction::Transition {
                target_state_idx,
                target_name,
            } => {
                ctx.transitions += 1;
                if ctx.transitions > MAX_TRANSITIONS_PER_TICK {
                    rt.faulted = true;
                    let detail = format!(
                        "Exceeded MAX_TRANSITIONS_PER_TICK ({MAX_TRANSITIONS_PER_TICK}) transitioning to '{target_name}' in blueprint '{}'",
                        bc.id
                    );
                    tracing::warn!(entity = ?ctx.entity, "{detail}");
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "BlueprintFault".to_string(),
                        detail,
                    });
                    return ExecFlow::Faulted;
                }

                let Some(next_idx) = *target_state_idx else {
                    rt.faulted = true;
                    let detail = format!(
                        "Transition to unknown state '{target_name}' in blueprint '{}'",
                        bc.id
                    );
                    tracing::warn!(entity = ?ctx.entity, "{detail}");
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "BlueprintFault".to_string(),
                        detail,
                    });
                    return ExecFlow::Faulted;
                };

                if let Some(&prev_idx) = bc.state_by_name.get(&rt.current_state) {
                    let exit_range = bc.states[prev_idx as usize].on_exit;
                    let exit_flow = exec_bytecode(
                        bc.slice(exit_range),
                        bc,
                        rt,
                        world,
                        physics,
                        configs,
                        ctx,
                        events,
                    );
                    if exit_flow == ExecFlow::Faulted {
                        return ExecFlow::Faulted;
                    }
                }

                rt.current_state = target_name.clone();

                let enter_range = bc.states[next_idx as usize].on_enter;
                let enter_flow = exec_bytecode(
                    bc.slice(enter_range),
                    bc,
                    rt,
                    world,
                    physics,
                    configs,
                    ctx,
                    events,
                );
                if enter_flow == ExecFlow::Faulted {
                    return ExecFlow::Faulted;
                }

                return ExecFlow::Transitioned;
            }
        }
    }

    ExecFlow::Continue
}

#[inline]
fn entity_world_pos(world: &World, entity: EntityId) -> Option<Vec3> {
    if !world.hierarchy().is_empty() && world.hierarchy().has_parent(entity) {
        world
            .socket_world_transform(entity, SocketHash::NONE)
            .map(|t| t.position)
    } else {
        world.get_local_transform(entity).map(|t| t.position)
    }
}

/// Uses `SparseTable::entities_with_tag_set(tag)` (`O(1)` inverted index lookup) instead of
/// `O(N log N)` full-world `world.entities()` scans!
fn sense_nearest_in_radius(
    world: &World,
    self_entity: EntityId,
    tag: &str,
    radius_m: f32,
) -> Option<EntityId> {
    let self_pos = entity_world_pos(world, self_entity)?;
    let radius_sq = radius_m * radius_m;
    let self_canon = self_entity.canonical();

    let tagged_set = world.sparse().entities_with_tag_set(tag)?;

    let mut best: Option<(EntityId, f32)> = None;
    for &candidate_canon in tagged_set {
        if candidate_canon == self_canon || !world.is_alive(candidate_canon) {
            continue;
        }
        let Some(cand_pos) = entity_world_pos(world, candidate_canon) else {
            continue;
        };
        let dist_sq = self_pos.distance_squared(cand_pos);
        if dist_sq <= radius_sq {
            let stamped = world
                .entity_meta(candidate_canon)
                .map(|m| candidate_canon.with_flags_replaced(m.flags))
                .unwrap_or(candidate_canon);
            match best {
                None => best = Some((stamped, dist_sq)),
                Some((_, best_dist_sq)) if dist_sq < best_dist_sq => {
                    best = Some((stamped, dist_sq));
                }
                _ => {}
            }
        }
    }

    best.map(|(id, _)| id)
}

fn has_line_of_sight(
    world: &World,
    physics: &PhysicsWorld,
    rt: &BpEntityRuntime,
    self_entity: EntityId,
    target_key: &str,
) -> bool {
    let Some(&target_id) = rt.blackboard_entities.get(target_key) else {
        return false;
    };
    let (Some(self_pos), Some(target_pos)) = (
        entity_world_pos(world, self_entity),
        entity_world_pos(world, target_id),
    ) else {
        return false;
    };
    physics.check_sightline(self_pos, target_pos).clear
}
