//! Stage 1 Scoped `PredictionIsland` Rollback (`< 0.15 ms` on `200,000`-Entity Worlds),
//! Exponential `VisualSmoothingTable` (`(-dt / 0.030).exp()`), and Cubic Hermite
//! `InterpolationBuffer` (`teleport_count` Snap, `TDD-006` §2, §3, §5, §7 Risk #6).

use std::collections::{BTreeMap, VecDeque};

use glam::{Mat4, Quat, Vec3};
use sag_sdk::{InputFrame, ACTION_DASH, ACTION_JUMP};
use sag_world::{
    DashState, EntityId, GlobalTransform, Pawn, PhysicsWorld, SocketHash, World,
};
use smallvec::SmallVec;

use crate::codec::{NetEntityId, QuantizedEntityRecord};

/// Distance threshold (`4.0 m`) above which `VisualSmoothingTable` snaps immediately rather than decaying.
pub const VISUAL_TELEPORT_SNAP_M: f32 = 4.0;

/// Maximum dead-reckoning extrapolation window (`0.100 s` = `100 ms`) during packet drought.
pub const MAX_EXTRAPOLATION_SEC: f32 = 0.100;

/// Per-tick predicted state for one child socket entity (e.g. `TurretPawn` on `"turret_top"`).
#[derive(Copy, Clone, Debug, Default)]
pub struct PredictedChildSocket {
    pub entity: EntityId,
    pub socket: SocketHash,
    pub local_offset: Vec3,
    pub local_rot: Quat,
}

#[derive(Clone, Debug, Default)]
struct PredictionTickSlot {
    valid: bool,
    tick: u32,
    input: InputFrame,
    prev_action_bits: u32,
    root_pos: Vec3,
    root_rot: Quat,
    root_vel: Vec3,
    grounded: u8,
    dash: DashState,
    teleport_count: u8,
    children: SmallVec<[PredictedChildSocket; 4]>,
}

/// Outcome returned by [`PredictionIsland::reconcile_and_replay`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ReconcileReport {
    pub mispredicted: bool,
    pub replayed_ticks: u32,
    pub position_error_m: f32,
}

/// Scoped client-side prediction & rollback island (`TDD-006` §2, §5, §7 Risk #6).
///
/// Rewinds and replays **only** the local player's `possessed_pawn` + attached child socket
/// turrets (`O(1)` direct entity row lookups), completing a 6-tick misprediction replay in
/// **`< 0.15 ms`** even when `World` contains **`200,000+`** entities!
#[derive(Clone, Debug)]
pub struct PredictionIsland {
    possessed_pawn: Option<EntityId>,
    is_child_turret_only: bool,
    parent_vehicle: Option<(EntityId, SocketHash, Vec3)>,
    possession_seq: u32,
    child_sockets: SmallVec<[(EntityId, SocketHash, Vec3); 4]>,
    ring: Vec<PredictionTickSlot>,
    last_action_bits: u32,
}

impl Default for PredictionIsland {
    fn default() -> Self {
        Self::new()
    }
}

impl PredictionIsland {
    pub const HISTORY_CAP: usize = 128;

    pub fn new() -> Self {
        Self {
            possessed_pawn: None,
            is_child_turret_only: false,
            parent_vehicle: None,
            possession_seq: 0,
            child_sockets: SmallVec::new(),
            ring: vec![PredictionTickSlot::default(); Self::HISTORY_CAP],
            last_action_bits: 0,
        }
    }

    #[inline]
    pub const fn possessed_pawn(&self) -> Option<EntityId> {
        self.possessed_pawn
    }

    #[inline]
    pub const fn possession_seq(&self) -> u32 {
        self.possession_seq
    }

    /// Binds a root possessed `Pawn` (and optional child socket turrets) to this `PredictionIsland`.
    pub fn bind_root_pawn(
        &mut self,
        pawn: Option<EntityId>,
        possession_seq: u32,
        children: &[(EntityId, SocketHash, Vec3)],
    ) {
        self.possessed_pawn = pawn;
        self.is_child_turret_only = false;
        self.parent_vehicle = None;
        self.possession_seq = possession_seq;
        self.child_sockets.clear();
        for &c in children.iter().take(4) {
            self.child_sockets.push(c);
        }
        for slot in &mut self.ring {
            slot.valid = false;
        }
    }

    /// Binds a multi-crew gunner child socket `TurretPawn` (`ParentSocket("turret_top")`, `TDD-006` §3).
    pub fn bind_child_turret_pawn(
        &mut self,
        turret_pawn: EntityId,
        parent_vehicle: EntityId,
        socket: SocketHash,
        socket_offset: Vec3,
        possession_seq: u32,
    ) {
        self.possessed_pawn = Some(turret_pawn);
        self.is_child_turret_only = true;
        self.parent_vehicle = Some((parent_vehicle, socket, socket_offset));
        self.possession_seq = possession_seq;
        self.child_sockets.clear();
        for slot in &mut self.ring {
            slot.valid = false;
        }
    }

    /// Steps local prediction for `tick` on the island and records the post-step state in `O(1)`.
    pub fn predict_local_tick(
        &mut self,
        tick: u32,
        input: InputFrame,
        world: &mut World,
        physics: Option<&PhysicsWorld>,
        fixed_dt: f32,
        gravity_mag: f32,
    ) {
        let Some(pawn_id) = self.possessed_pawn else {
            return;
        };
        if input.possession_seq != self.possession_seq || !world.is_alive(pawn_id) {
            return;
        }
        let prev_bits = self.last_action_bits;
        self.last_action_bits = input.action_bits;

        self.step_island_single_tick(
            pawn_id,
            &input,
            prev_bits,
            world,
            physics,
            fixed_dt,
            gravity_mag,
        );

        let lt = world
            .get_local_transform(pawn_id)
            .copied()
            .unwrap_or_default();
        let vel = world.get_velocity(pawn_id).map_or(Vec3::ZERO, |v| v.linear);
        let grounded = world.get_pawn(pawn_id).map_or(1, |p| p.grounded);
        let dash = world.get_dash_state(pawn_id).copied().unwrap_or_default();

        let mut children = SmallVec::new();
        for &(cid, sock, off) in &self.child_sockets {
            let c_rot = world
                .get_local_transform(cid)
                .map_or(Quat::IDENTITY, |t| t.rotation);
            children.push(PredictedChildSocket {
                entity: cid,
                socket: sock,
                local_offset: off,
                local_rot: c_rot,
            });
        }

        let idx = (tick as usize) % Self::HISTORY_CAP;
        self.ring[idx] = PredictionTickSlot {
            valid: true,
            tick,
            input,
            prev_action_bits: prev_bits,
            root_pos: lt.position,
            root_rot: lt.rotation,
            root_vel: vel,
            grounded,
            dash,
            teleport_count: 0,
            children,
        };
    }

    /// Reconciles authoritative `auth` state at `ack_tick` and—if mispredicted—rewinds & replays
    /// **only** the `PredictionIsland` across `(ack_tick + 1) ..= current_client_tick` in **`< 0.15 ms`**!
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_and_replay(
        &mut self,
        ack_tick: u32,
        current_client_tick: u32,
        auth: &QuantizedEntityRecord,
        world: &mut World,
        physics: Option<&PhysicsWorld>,
        smoothing: &mut VisualSmoothingTable,
        fixed_dt: f32,
        gravity_mag: f32,
    ) -> ReconcileReport {
        let Some(pawn_id) = self.possessed_pawn else {
            return ReconcileReport {
                mispredicted: false,
                replayed_ticks: 0,
                position_error_m: 0.0,
            };
        };
        if !world.is_alive(pawn_id) {
            return ReconcileReport {
                mispredicted: false,
                replayed_ticks: 0,
                position_error_m: 0.0,
            };
        }

        let auth_pos = auth.transform.to_flat_vec3();
        let auth_rot = auth.transform.rotation;
        let auth_vel = auth.transform.linear_vel;
        let auth_dash = DashState {
            remaining_cd: (auth.dash_cd_ms as f32) * 0.001,
            active_timer: (auth.dash_active_ms as f32) * 0.001,
        };

        let slot_idx = (ack_tick as usize) % Self::HISTORY_CAP;
        let pos_err = if self.ring[slot_idx].valid && self.ring[slot_idx].tick == ack_tick {
            let s = &self.ring[slot_idx];
            let p_err = (s.root_pos - auth_pos).length();
            let r_dot = s.root_rot.dot(auth_rot).abs();
            let d_err = (s.dash.remaining_cd - auth_dash.remaining_cd).abs();
            if p_err <= 0.015
                && r_dot >= 0.9995
                && d_err <= 0.025
                && s.teleport_count == auth.transform.teleport_count
            {
                return ReconcileReport {
                    mispredicted: false,
                    replayed_ticks: 0,
                    position_error_m: p_err,
                };
            }
            p_err
        } else {
            world
                .get_local_transform(pawn_id)
                .map_or(1.0, |lt| (lt.position - auth_pos).length())
        };

        // Record pre-reconciliation visual pose for smooth exponential error decay (`VisualSmoothingTable`)
        let old_lt = world
            .get_local_transform(pawn_id)
            .copied()
            .unwrap_or_default();
        let prev_visual_pos = smoothing.visual_position(pawn_id, old_lt.position);
        let prev_visual_rot = smoothing.visual_rotation(pawn_id, old_lt.rotation);
        let teleport_changed = self.ring[slot_idx].valid
            && self.ring[slot_idx].tick == ack_tick
            && self.ring[slot_idx].teleport_count != auth.transform.teleport_count;

        // 1. Rewind ONLY the island root entity to authoritative `ack_tick` state (`O(1)`!)
        if let Some(lt_mut) = world.get_local_transform_mut(pawn_id) {
            lt_mut.position = auth_pos;
            lt_mut.rotation = auth_rot;
        }
        if let Some(vel_mut) = world.get_velocity_mut(pawn_id) {
            vel_mut.linear = auth_vel;
        }
        if let Some(dash_mut) = world.get_dash_state_mut(pawn_id) {
            *dash_mut = auth_dash;
        }
        if let Some(pawn_mut) = world.get_pawn_mut(pawn_id) {
            pawn_mut.grounded = u8::from(auth_pos.y <= 1.05 && auth_vel.y.abs() < 0.25);
        }

        // Update history slot at `ack_tick`
        if self.ring[slot_idx].tick == ack_tick {
            for ch in &self.ring[slot_idx].children {
                if let Some(clt) = world.get_local_transform_mut(ch.entity) {
                    clt.rotation = ch.local_rot;
                }
            }
            self.ring[slot_idx].root_pos = auth_pos;
            self.ring[slot_idx].root_rot = auth_rot;
            self.ring[slot_idx].root_vel = auth_vel;
            self.ring[slot_idx].grounded = u8::from(auth_pos.y <= 1.05 && auth_vel.y.abs() < 0.25);
            self.ring[slot_idx].dash = auth_dash;
            self.ring[slot_idx].teleport_count = auth.transform.teleport_count;
        }
        let _ = self.ring[slot_idx].grounded;

        // 2. Fast-replay `(ack_tick + 1) ..= current_client_tick` ONLY on the `PredictionIsland`!
        let mut replayed = 0u32;
        if current_client_tick > ack_tick {
            let max_span = (current_client_tick - ack_tick).min(32);
            let start_t = current_client_tick - max_span + 1;
            for t in start_t..=current_client_tick {
                let r_idx = (t as usize) % Self::HISTORY_CAP;
                let (inp, prev_bits) = if self.ring[r_idx].valid && self.ring[r_idx].tick == t {
                    (self.ring[r_idx].input, self.ring[r_idx].prev_action_bits)
                } else {
                    (
                        InputFrame {
                            tick: t,
                            possession_seq: self.possession_seq,
                            ..InputFrame::default()
                        },
                        0,
                    )
                };

                self.step_island_single_tick(
                    pawn_id,
                    &inp,
                    prev_bits,
                    world,
                    physics,
                    fixed_dt,
                    gravity_mag,
                );

                if self.ring[r_idx].tick == t {
                    if let Some(lt) = world.get_local_transform(pawn_id) {
                        self.ring[r_idx].root_pos = lt.position;
                        self.ring[r_idx].root_rot = lt.rotation;
                    }
                    if let Some(v) = world.get_velocity(pawn_id) {
                        self.ring[r_idx].root_vel = v.linear;
                    }
                    if let Some(d) = world.get_dash_state(pawn_id) {
                        self.ring[r_idx].dash = *d;
                    }
                    self.ring[r_idx].teleport_count = auth.transform.teleport_count;
                }
                replayed += 1;
            }
        }

        // 3. Record smooth visual offset (never mutating deterministic ECS `LocalTransform`!)
        let new_lt = world
            .get_local_transform(pawn_id)
            .copied()
            .unwrap_or_default();
        smoothing.record_reconciliation(
            pawn_id,
            prev_visual_pos,
            prev_visual_rot,
            new_lt.position,
            new_lt.rotation,
            teleport_changed,
        );

        ReconcileReport {
            mispredicted: true,
            replayed_ticks: replayed,
            position_error_m: pos_err,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_island_single_tick(
        &self,
        pawn_id: EntityId,
        input: &InputFrame,
        prev_action_bits: u32,
        world: &mut World,
        physics: Option<&PhysicsWorld>,
        dt: f32,
        gravity_mag: f32,
    ) {
        let decoded = input.to_pawn_input_state(prev_action_bits);
        let _ = world.set_pawn_input(pawn_id, decoded);

        // Multi-crew child socket turret fast path: Gunner predicts local rotation + composes parent chassis transform!
        if self.is_child_turret_only {
            let local_rot = Quat::from_euler(
                glam::EulerRot::YXZ,
                decoded.aim_yaw_rad,
                decoded.aim_pitch_rad,
                0.0,
            );
            if let Some(lt_mut) = world.get_local_transform_mut(pawn_id) {
                lt_mut.rotation = local_rot;
            }
            if let Some((veh_id, _sock, sock_off)) = self.parent_vehicle {
                if let Some(veh_lt) = world.get_local_transform(veh_id).copied() {
                    let world_pos = veh_lt.position + veh_lt.rotation * sock_off;
                    let world_rot = veh_lt.rotation * local_rot;
                    let _ = world.set_global_transform(
                        pawn_id,
                        GlobalTransform::from_matrix(Mat4::from_rotation_translation(
                            world_rot, world_pos,
                        )),
                    );
                }
            }
            return;
        }

        let pawn_cfg = world.get_pawn(pawn_id).copied().unwrap_or(Pawn::default());
        let wish_dir = if decoded.move_axis[0].abs() > 1e-4 || decoded.move_axis[2].abs() > 1e-4 {
            decoded.wish_dir_3d()
        } else {
            Vec3::ZERO
        };

        // Step DashState (`OwnerPredicted` ability)
        let mut dash_boost = 1.0f32;
        if let Some(mut dash) = world.get_dash_state(pawn_id).copied() {
            dash.remaining_cd = (dash.remaining_cd - dt).max(0.0);
            dash.active_timer = (dash.active_timer - dt).max(0.0);
            if decoded.is_pressed(ACTION_DASH) && dash.remaining_cd <= 0.0 {
                dash.remaining_cd = 1.1;
                dash.active_timer = 0.18;
            }
            if dash.active_timer > 0.0 {
                dash_boost = 2.6;
            }
            let _ = world.set_dash_state(pawn_id, dash);
        }

        let cur_lt = world
            .get_local_transform(pawn_id)
            .copied()
            .unwrap_or_default();
        let mut vel = world.get_velocity(pawn_id).map_or(Vec3::ZERO, |v| v.linear);

        vel.x = wish_dir.x * pawn_cfg.move_speed * dash_boost;
        vel.z = wish_dir.z * pawn_cfg.move_speed * dash_boost;
        if decoded.just_pressed(ACTION_JUMP) && pawn_cfg.grounded != 0 {
            vel.y = pawn_cfg.jump_speed;
        } else {
            vel.y -= gravity_mag.abs() * dt;
        }

        let desired_delta = vel * dt;
        let (next_pos, grounded) = if let Some(phys) = physics {
            let kcc = phys.move_capsule_swept(
                cur_lt.position,
                pawn_cfg.capsule_radius,
                pawn_cfg.capsule_half_height,
                pawn_cfg.step_offset,
                desired_delta,
                dt,
                Some(pawn_id),
            );
            let mut p = cur_lt.position + kcc.corrected_movement;
            let mut g = kcc.grounded;
            if !g
                && p.y < 0.90
                && phys.body_count() == 0
                && phys.shared_static().static_aabbs.is_empty()
            {
                p.y = 0.90;
                vel.y = 0.0;
                g = true;
            } else if g && vel.y < 0.0 {
                vel.y = 0.0;
            }
            (p, g)
        } else if !world.physics().shared_static().static_aabbs.is_empty() {
            let kcc = world.physics().move_capsule_swept(
                cur_lt.position,
                pawn_cfg.capsule_radius,
                pawn_cfg.capsule_half_height,
                pawn_cfg.step_offset,
                desired_delta,
                dt,
                Some(pawn_id),
            );
            let p = cur_lt.position + kcc.corrected_movement;
            let g = kcc.grounded;
            if g && vel.y < 0.0 {
                vel.y = 0.0;
            }
            (p, g)
        } else {
            let mut p = cur_lt.position + desired_delta;
            let mut g = false;
            if p.y <= 0.90 {
                p.y = 0.90;
                if vel.y < 0.0 {
                    vel.y = 0.0;
                }
                g = true;
            }
            (p, g)
        };

        let next_rot = Quat::from_rotation_y(decoded.aim_yaw_rad);
        if let Some(lt_mut) = world.get_local_transform_mut(pawn_id) {
            lt_mut.position = next_pos;
            lt_mut.rotation = next_rot;
        }
        if let Some(v_mut) = world.get_velocity_mut(pawn_id) {
            v_mut.linear = vel;
        }
        if let Some(p_mut) = world.get_pawn_mut(pawn_id) {
            p_mut.grounded = u8::from(grounded);
        }
        let _ = world.set_global_transform(
            pawn_id,
            GlobalTransform::from_matrix(Mat4::from_scale_rotation_translation(
                cur_lt.scale,
                next_rot,
                next_pos,
            )),
        );

        // Compose any child socket turrets attached to this predicted root vehicle/pawn in O(children)!
        for &(child_id, _sock, local_off) in &self.child_sockets {
            if let Some(child_lt) = world.get_local_transform(child_id).copied() {
                let c_world_pos = next_pos + next_rot * (local_off + child_lt.position);
                let c_world_rot = next_rot * child_lt.rotation;
                let _ = world.set_global_transform(
                    child_id,
                    GlobalTransform::from_matrix(Mat4::from_scale_rotation_translation(
                        child_lt.scale,
                        c_world_rot,
                        c_world_pos,
                    )),
                );
            }
        }
    }
}

/// Visual render-proxy error offset entry decayed exponentially in `Stage 8` (`TDD-006` §2, §7 Risk #6).
#[derive(Copy, Clone, Debug)]
pub struct VisualErrorOffset {
    pub pos_offset: Vec3,
    pub rot_offset: Quat,
}

/// Exponential render-proxy smoothing table (`decay = (-dt / 0.030).exp()`, `TDD-006` §1, §7 Risk #6).
#[derive(Clone, Debug, Default)]
pub struct VisualSmoothingTable {
    offsets: BTreeMap<EntityId, VisualErrorOffset>,
}

impl VisualSmoothingTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    pub fn record_reconciliation(
        &mut self,
        entity: EntityId,
        old_visual_pos: Vec3,
        old_visual_rot: Quat,
        new_sim_pos: Vec3,
        new_sim_rot: Quat,
        teleported: bool,
    ) {
        let diff = old_visual_pos - new_sim_pos;
        if teleported || diff.length() > VISUAL_TELEPORT_SNAP_M {
            self.offsets.remove(&entity);
            return;
        }
        let rot_err = old_visual_rot * new_sim_rot.inverse();
        if diff.length() < 0.001 && rot_err.w.abs() > 0.999_99 {
            self.offsets.remove(&entity);
            return;
        }
        self.offsets.insert(
            entity,
            VisualErrorOffset {
                pos_offset: diff,
                rot_offset: rot_err.normalize(),
            },
        );
    }

    /// Decays all active visual error offsets by `(-real_dt / 0.030).exp()` (`~93%` resolved in `80 ms`).
    pub fn decay_frame(&mut self, real_dt: f32) {
        if !real_dt.is_finite() || real_dt <= 0.0 || self.offsets.is_empty() {
            return;
        }
        let decay = sag_kernel::math::exp_f32(-real_dt / 0.030).clamp(0.0, 1.0);
        self.offsets.retain(|_, off| {
            off.pos_offset *= decay;
            off.rot_offset = Quat::IDENTITY.slerp(off.rot_offset, decay).normalize();
            off.pos_offset.length_squared() >= 1e-6 || off.rot_offset.w.abs() < 0.999_99
        });
    }

    #[inline]
    pub fn visual_position(&self, entity: EntityId, sim_pos: Vec3) -> Vec3 {
        self.offsets
            .get(&entity)
            .map_or(sim_pos, |o| sim_pos + o.pos_offset)
    }

    #[inline]
    pub fn visual_rotation(&self, entity: EntityId, sim_rot: Quat) -> Quat {
        self.offsets
            .get(&entity)
            .map_or(sim_rot, |o| (o.rot_offset * sim_rot).normalize())
    }
}

/// Snapshot sample stored inside [`InterpolationBuffer`] for a remote entity.
#[derive(Copy, Clone, Debug)]
pub struct RemoteInterpSample {
    pub tick: u32,
    pub time_sec: f64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub rotation: Quat,
    pub teleport_count: u8,
}

/// Cubic Hermite remote entity snapshot interpolation buffer with `teleport_count` snap
/// and `<= 100 ms` packet-drought dead-reckoning clamp (`TDD-006` §1, §2, §3).
#[derive(Clone, Debug, Default)]
pub struct InterpolationBuffer {
    timelines: BTreeMap<NetEntityId, VecDeque<RemoteInterpSample>>,
    pub interp_delay_sec: f64,
}

impl InterpolationBuffer {
    pub const MAX_SAMPLES_PER_ENTITY: usize = 32;

    pub fn new() -> Self {
        Self {
            timelines: BTreeMap::new(),
            interp_delay_sec: 0.066, // 4 ticks @ 60 Hz nominal
        }
    }

    /// Adapts interpolation delay from measured snapshot interval + arrival jitter EWMA (`50..120 ms`).
    pub fn update_adaptive_delay(&mut self, snapshot_interval_sec: f32, jitter_ms: f32) {
        let target_ms = (snapshot_interval_sec * 2000.0 + 2.5 * jitter_ms).clamp(50.0, 120.0);
        self.interp_delay_sec = (target_ms as f64) * 0.001;
    }

    pub fn push_sample(&mut self, net_id: NetEntityId, sample: RemoteInterpSample) {
        let q = self.timelines.entry(net_id).or_default();
        if q.back().is_some_and(|last| sample.tick <= last.tick) {
            return;
        }
        if q.len() >= Self::MAX_SAMPLES_PER_ENTITY {
            q.pop_front();
        }
        q.push_back(sample);
    }

    pub fn remove_entity(&mut self, net_id: NetEntityId) {
        self.timelines.remove(&net_id);
    }

    /// Evaluates Cubic Hermite interpolated `(position, rotation)` at `estimated_server_time_sec - interp_delay_sec`.
    pub fn sample_entity(
        &self,
        net_id: NetEntityId,
        estimated_server_time_sec: f64,
    ) -> Option<(Vec3, Quat)> {
        let q = self.timelines.get(&net_id)?;
        if q.is_empty() {
            return None;
        }
        let render_t = estimated_server_time_sec - self.interp_delay_sec;

        if render_t <= q[0].time_sec || q.len() == 1 {
            let s0 = &q[0];
            if render_t > s0.time_sec {
                let dt_ex = ((render_t - s0.time_sec) as f32).clamp(0.0, MAX_EXTRAPOLATION_SEC);
                return Some((s0.position + s0.velocity * dt_ex, s0.rotation));
            }
            return Some((s0.position, s0.rotation));
        }

        let latest = q.back().unwrap();
        if render_t >= latest.time_sec {
            let dt_ex = ((render_t - latest.time_sec) as f32).clamp(0.0, MAX_EXTRAPOLATION_SEC);
            return Some((latest.position + latest.velocity * dt_ex, latest.rotation));
        }

        // Locate bracketing snapshot pair `(s0, s1)` where `s0.time_sec <= render_t <= s1.time_sec`
        for pair_idx in 0..(q.len() - 1) {
            let s0 = &q[pair_idx];
            let s1 = &q[pair_idx + 1];
            if render_t >= s0.time_sec && render_t <= s1.time_sec {
                // Teleport / Respawn snap rule (`TDD-006` §3): bypass spline when `teleport_count` wraps/changes!
                if (s0.teleport_count & 0x03) != (s1.teleport_count & 0x03) {
                    return Some((s1.position, s1.rotation));
                }
                let span = (s1.time_sec - s0.time_sec).max(1e-6) as f32;
                let t = ((render_t - s0.time_sec) / (s1.time_sec - s0.time_sec).max(1e-6))
                    .clamp(0.0, 1.0) as f32;
                let pos = cubic_hermite_vec3(
                    s0.position,
                    s0.velocity,
                    s1.position,
                    s1.velocity,
                    span,
                    t,
                );
                let rot = shortest_arc_slerp(s0.rotation, s1.rotation, t);
                return Some((pos, rot));
            }
        }

        Some((latest.position, latest.rotation))
    }
}

/// Evaluates a 3D Cubic Hermite spline segment `H(t)` (`t in [0, 1]`) with tangents scaled by `span_dt`.
#[inline]
pub fn cubic_hermite_vec3(
    p0: Vec3,
    v0: Vec3,
    p1: Vec3,
    v1: Vec3,
    span_dt: f32,
    t: f32,
) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    let m0 = v0 * span_dt;
    let m1 = v1 * span_dt;
    p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11
}

#[inline]
fn shortest_arc_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let b_aligned = if a.dot(b) < 0.0 { -b } else { b };
    a.slerp(b_aligned, t).normalize()
}
