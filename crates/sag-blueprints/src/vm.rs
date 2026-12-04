use std::collections::BTreeMap;
use std::path::Path;

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use sag_config::ConfigStore;
use sag_world::{EntityId, PhysicsWorld, World};

use crate::schema::{validate_blueprint_ron, BlueprintDiagnostic, BlueprintDoc, BpAction};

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

/// Per-entity runtime state maintained by [`BlueprintVm`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpEntityRuntime {
    pub blueprint_id: String,
    pub current_state: String,
    pub lost_target_timer: f32,
    pub cooldowns: BTreeMap<String, f32>,
    pub blackboard_entities: BTreeMap<String, EntityId>,
    pub faulted: bool,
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

/// Deterministic Tier-1 Blueprint Virtual Machine executed in `FixedSimBlueprints`.
#[derive(Clone, Debug, Default)]
pub struct BlueprintVm {
    blueprints: BTreeMap<String, BlueprintDoc>,
    runtimes: BTreeMap<EntityId, BpEntityRuntime>,
}

impl BlueprintVm {
    /// Creates an empty [`BlueprintVm`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads and validates all `*.ron` blueprint documents in `dir` in deterministic path order.
    ///
    /// Returns `Ok(0)` if `dir` does not exist yet.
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

    /// Inserts or hot-swaps a validated [`BlueprintDoc`] by `doc.id`.
    pub fn upsert_blueprint(&mut self, doc: BlueprintDoc) {
        self.blueprints.insert(doc.id.clone(), doc);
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
            blackboard_entities: BTreeMap::new(),
            faulted: false,
        };
        self.runtimes.insert(entity, runtime);
        Ok(())
    }

    /// Detaches and returns the runtime state for `entity`, if attached.
    pub fn detach(&mut self, entity: EntityId) -> Option<BpEntityRuntime> {
        self.runtimes.remove(&entity)
    }

    /// Returns an immutable reference to `entity`'s blueprint runtime, if attached.
    pub fn runtime(&self, entity: EntityId) -> Option<&BpEntityRuntime> {
        self.runtimes.get(&entity)
    }

    /// Returns a mutable reference to `entity`'s blueprint runtime, if attached.
    pub fn runtime_mut(&mut self, entity: EntityId) -> Option<&mut BpEntityRuntime> {
        self.runtimes.get_mut(&entity)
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

    /// Executes one deterministic fixed simulation tick for all attached, non-faulted entities.
    pub fn tick_all(
        &mut self,
        world: &mut World,
        physics: &PhysicsWorld,
        configs: &ConfigStore,
        dt: f32,
    ) -> Vec<BpEvent> {
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let entity_ids: Vec<EntityId> = self.runtimes.keys().copied().collect();
        let mut events = Vec::new();

        for entity in entity_ids {
            let Some(rt) = self.runtimes.get_mut(&entity) else {
                continue;
            };
            if rt.faulted {
                continue;
            }

            let Some(doc) = self.blueprints.get(&rt.blueprint_id).cloned() else {
                rt.faulted = true;
                let detail = format!("Missing blueprint '{}'", rt.blueprint_id);
                tracing::warn!(?entity, "{detail}");
                events.push(BpEvent {
                    source: entity,
                    kind: "BlueprintFault".to_string(),
                    detail,
                });
                continue;
            };

            // Advance cooldown timers deterministically and prune expired entries.
            rt.cooldowns.retain(|_, remaining| {
                *remaining = (*remaining - dt).max(0.0);
                *remaining > 0.0
            });

            let Some(state_def) = doc.state_machine.states.get(&rt.current_state) else {
                rt.faulted = true;
                let detail = format!(
                    "Entity in unknown state '{}' of blueprint '{}'",
                    rt.current_state, doc.id
                );
                tracing::warn!(?entity, "{detail}");
                events.push(BpEvent {
                    source: entity,
                    kind: "BlueprintFault".to_string(),
                    detail,
                });
                continue;
            };

            let mut ctx = ExecCtx {
                entity,
                ops: 0,
                transitions: 0,
                dt,
            };

            let _ = exec_actions(
                &state_def.on_tick,
                &doc,
                rt,
                world,
                physics,
                configs,
                &mut ctx,
                &mut events,
            );
        }

        events
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_actions(
    actions: &[BpAction],
    doc: &BlueprintDoc,
    rt: &mut BpEntityRuntime,
    world: &mut World,
    physics: &PhysicsWorld,
    configs: &ConfigStore,
    ctx: &mut ExecCtx,
    events: &mut Vec<BpEvent>,
) -> ExecFlow {
    for action in actions {
        ctx.ops += 1;
        if ctx.ops > MAX_OPS_PER_TICK {
            rt.faulted = true;
            let detail = format!(
                "Exceeded MAX_OPS_PER_TICK ({MAX_OPS_PER_TICK}) in blueprint '{}' state '{}'",
                doc.id, rt.current_state
            );
            tracing::warn!(entity = ?ctx.entity, "{detail}");
            events.push(BpEvent {
                source: ctx.entity,
                kind: "BlueprintFault".to_string(),
                detail,
            });
            return ExecFlow::Faulted;
        }

        match action {
            BpAction::SenseRadius { tag, radius, out } => {
                let radius_m = radius.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                let found = sense_nearest_in_radius(world, ctx.entity, tag, radius_m);
                if let Some(target_id) = found {
                    rt.blackboard_entities.insert(out.clone(), target_id);
                } else {
                    rt.blackboard_entities.remove(out);
                }
            }
            BpAction::IfHas { var, then } => {
                if rt.blackboard_entities.contains_key(var) {
                    let flow =
                        exec_actions(then, doc, rt, world, physics, configs, ctx, events);
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpAction::IfLineOfSight { target, then } => {
                if has_line_of_sight(world, physics, rt, ctx.entity, target) {
                    let flow =
                        exec_actions(then, doc, rt, world, physics, configs, ctx, events);
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpAction::IfLostTarget {
                target,
                timeout,
                then,
            } => {
                let timeout_sec = timeout.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if has_line_of_sight(world, physics, rt, ctx.entity, target) {
                    rt.lost_target_timer = 0.0;
                } else {
                    rt.lost_target_timer += ctx.dt;
                    if rt.lost_target_timer >= timeout_sec {
                        rt.blackboard_entities.remove(target);
                        rt.lost_target_timer = 0.0;
                        let flow = exec_actions(
                            then, doc, rt, world, physics, configs, ctx, events,
                        );
                        if flow != ExecFlow::Continue {
                            return flow;
                        }
                    }
                }
            }
            BpAction::CooldownGate {
                key,
                seconds,
                actions,
            } => {
                let remaining = rt.cooldowns.get(key).copied().unwrap_or(0.0);
                if remaining <= 0.0 {
                    let cd = seconds.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                    if cd > 0.0 {
                        rt.cooldowns.insert(key.clone(), cd);
                    }
                    let flow =
                        exec_actions(actions, doc, rt, world, physics, configs, ctx, events);
                    if flow != ExecFlow::Continue {
                        return flow;
                    }
                }
            }
            BpAction::RotateToward { target, speed_deg } => {
                let deg_per_sec = speed_deg.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let (Some(mut self_tf), Some(target_tf)) = (
                        world.get_local_transform(ctx.entity).copied(),
                        world.get_local_transform(target_id).copied(),
                    ) {
                        let to_target = target_tf.position - self_tf.position;
                        if to_target.length_squared() > 1e-6 {
                            let desired_dir = to_target.normalize();
                            let desired_rot = Quat::from_rotation_arc(Vec3::NEG_Z, desired_dir);
                            let max_rad = deg_per_sec.to_radians() * ctx.dt;
                            let angle = self_tf.rotation.angle_between(desired_rot);
                            self_tf.rotation = if angle <= max_rad || angle <= 1e-6 {
                                desired_rot
                            } else {
                                self_tf.rotation.slerp(desired_rot, max_rad / angle)
                            };
                            world.set_local_transform(ctx.entity, self_tf);
                        }
                    }
                }
            }
            BpAction::MoveToward { target, speed } => {
                let move_speed = speed.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let (Some(mut self_tf), Some(target_tf)) = (
                        world.get_local_transform(ctx.entity).copied(),
                        world.get_local_transform(target_id).copied(),
                    ) {
                        let delta = target_tf.position - self_tf.position;
                        let dist = delta.length();
                        if dist > 1e-6 {
                            let step = (move_speed * ctx.dt).min(dist);
                            self_tf.position += (delta / dist) * step;
                            world.set_local_transform(ctx.entity, self_tf);
                        }
                    }
                }
            }
            BpAction::SpawnProjectile { slot, speed } => {
                let proj_speed = speed.resolve_f32(configs).unwrap_or(0.0);
                let proj_id = world.spawn();
                if let Some(self_tf) = world.get_local_transform(ctx.entity).copied() {
                    world.set_local_transform(proj_id, self_tf);
                }
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "SpawnProjectile".to_string(),
                    detail: format!("{slot}@{proj_speed:.2}"),
                });
            }
            BpAction::ApplyDamage { target, amount } => {
                let dmg = amount.resolve_f32(configs).unwrap_or(0.0).max(0.0);
                if let Some(&target_id) = rt.blackboard_entities.get(target) {
                    if let Some(mut h) = world.get_health(target_id).copied() {
                        h.current = (h.current - dmg).max(0.0);
                        world.set_health(target_id, h);
                    }
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "ApplyDamage".to_string(),
                        detail: format!("{target}:{dmg:.2}"),
                    });
                }
            }
            BpAction::PlayAudio { slot } => {
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: "PlayAudio".to_string(),
                    detail: slot.clone(),
                });
            }
            BpAction::EmitEvent { name, payload } => {
                events.push(BpEvent {
                    source: ctx.entity,
                    kind: name.clone(),
                    detail: payload.clone(),
                });
            }
            BpAction::Transition(target_state) => {
                ctx.transitions += 1;
                if ctx.transitions > MAX_TRANSITIONS_PER_TICK {
                    rt.faulted = true;
                    let detail = format!(
                        "Exceeded MAX_TRANSITIONS_PER_TICK ({MAX_TRANSITIONS_PER_TICK}) transitioning to '{target_state}' in blueprint '{}'",
                        doc.id
                    );
                    tracing::warn!(entity = ?ctx.entity, "{detail}");
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "BlueprintFault".to_string(),
                        detail,
                    });
                    return ExecFlow::Faulted;
                }

                let Some(next_state_def) = doc.state_machine.states.get(target_state) else {
                    rt.faulted = true;
                    let detail = format!(
                        "Transition to unknown state '{target_state}' in blueprint '{}'",
                        doc.id
                    );
                    tracing::warn!(entity = ?ctx.entity, "{detail}");
                    events.push(BpEvent {
                        source: ctx.entity,
                        kind: "BlueprintFault".to_string(),
                        detail,
                    });
                    return ExecFlow::Faulted;
                };

                if let Some(prev_state_def) = doc.state_machine.states.get(&rt.current_state) {
                    let exit_flow = exec_actions(
                        &prev_state_def.on_exit,
                        doc,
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

                rt.current_state = target_state.clone();

                let enter_flow = exec_actions(
                    &next_state_def.on_enter,
                    doc,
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

fn sense_nearest_in_radius(
    world: &World,
    self_entity: EntityId,
    tag: &str,
    radius_m: f32,
) -> Option<EntityId> {
    let self_pos = world.get_local_transform(self_entity)?.position;
    let radius_sq = radius_m * radius_m;

    let mut candidates: Vec<EntityId> = world.entities().into_iter().collect();
    candidates.sort();

    let mut best: Option<(EntityId, f32)> = None;
    for candidate in candidates {
        if candidate == self_entity || !world.has_tag(candidate, tag) {
            continue;
        }
        let Some(tf) = world.get_local_transform(candidate) else {
            continue;
        };
        let dist_sq = self_pos.distance_squared(tf.position);
        if dist_sq <= radius_sq {
            match best {
                None => best = Some((candidate, dist_sq)),
                Some((_, best_dist_sq)) if dist_sq < best_dist_sq => {
                    best = Some((candidate, dist_sq));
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
    let (Some(self_tf), Some(target_tf)) = (
        world.get_local_transform(self_entity),
        world.get_local_transform(target_id),
    ) else {
        return false;
    };
    physics.check_sightline(self_tf.position, target_tf.position).clear
}
