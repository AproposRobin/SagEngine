//! `NetIdMap` (`EntityId <-> NetEntityId(u64)`), `256m` `CellRelativeTransform` (`18-bit` `0.976 mm`
//! local pos + `35-bit` `< 1.024 m` fast delta + `10-bit` smallest-three `Quat`), `#[quantize]`
//! bit-level baseline delta codecs, and `QuantizedBaselineRing` (`64` ticks, `TDD-006` §2–§3).

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use sag_sdk::{sag_component, BitReader, BitWriter, QuantizeCodec};
use sag_world::{DashState, EntityId, Health, LocalTransform, Velocity, WorldPos};
use serde::{Deserialize, Serialize};

use crate::packet::NetError;

/// Authoritative network entity identifier (`[32b net_slot | 24b NonZero net_gen | 8b archetype_hint]`, `TDD-006` §1–§3).
///
/// Remains **100% invariant** across `sag-net-mesh` server boundary crossings (`0` `NetEntityId` churn!).
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable, Serialize,
    Deserialize,
)]
pub struct NetEntityId(pub u64);

impl NetEntityId {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn new(slot: u32, generation: u32, archetype_hint: u8) -> Self {
        let gen_nz = if (generation & 0x00FF_FFFF) == 0 {
            1
        } else {
            generation & 0x00FF_FFFF
        };
        Self((slot as u64) | ((gen_nz as u64) << 32) | ((archetype_hint as u64) << 56))
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0 && self.0 != u64::MAX
    }

    #[inline]
    pub const fn slot(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        ((self.0 >> 32) & 0x00FF_FFFF) as u32
    }

    #[inline]
    pub const fn archetype_hint(self) -> u8 {
        ((self.0 >> 56) & 0xFF) as u8
    }
}

/// Pending entity-reference fixup queued when a replicated component references a `NetEntityId`
/// whose spawn arrives later in the same batch or upon AOI entry (`audit-net-build` Q3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RefFieldKind {
    PossessedPawn,
    PawnController,
    HierarchyParent,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PendingRefFixup {
    pub owner_local: EntityId,
    pub field: RefFieldKind,
    pub target_net: NetEntityId,
}

/// `O(1)` dense `Vec`-backed bidirectional swizzler between local `EntityId`s and wire `NetEntityId`s (`TDD-006` §2–§3).
#[derive(Clone, Debug, Default)]
pub struct NetIdMap {
    net_to_local: Vec<Option<(u32, EntityId)>>,
    local_to_net: Vec<Option<(u32, NetEntityId)>>,
    free_net_slots: Vec<(u32, u32)>,
    next_net_slot: u32,
    pending_fixups: Vec<PendingRefFixup>,
}

impl NetIdMap {
    pub fn new() -> Self {
        Self {
            net_to_local: Vec::new(),
            local_to_net: Vec::new(),
            free_net_slots: Vec::new(),
            next_net_slot: 1,
            pending_fixups: Vec::new(),
        }
    }

    /// Allocates a fresh server-authoritative [`NetEntityId`] and binds it to `local` in `O(1)`.
    pub fn allocate_server_id(&mut self, local: EntityId, archetype_hint: u8) -> NetEntityId {
        if let Some(existing) = self.to_net(local) {
            return existing;
        }
        let (slot, gen) = if let Some((s, prev_gen)) = self.free_net_slots.pop() {
            let next_g = (prev_gen.wrapping_add(1)) & 0x00FF_FFFF;
            (s, if next_g == 0 { 1 } else { next_g })
        } else {
            let s = self.next_net_slot.max(1);
            self.next_net_slot = s.saturating_add(1);
            (s, 1)
        };
        let net_id = NetEntityId::new(slot, gen, archetype_hint);
        self.bind(local, net_id);
        net_id
    }

    /// Binds an explicit `(local, net_id)` pair in `O(1)` (used by clients and mesh handoffs).
    pub fn bind(&mut self, local: EntityId, net_id: NetEntityId) {
        if local.is_invalid() || !net_id.is_valid() {
            return;
        }
        let n_idx = net_id.slot() as usize;
        if n_idx >= self.net_to_local.len() {
            self.net_to_local.resize(n_idx + 1, None);
        }
        self.net_to_local[n_idx] = Some((net_id.generation(), local));

        let l_idx = local.index() as usize;
        if l_idx >= self.local_to_net.len() {
            self.local_to_net.resize(l_idx + 1, None);
        }
        self.local_to_net[l_idx] = Some((local.generation(), net_id));
    }

    /// Removes a mapping on despawn and returns resolved slot to server free list.
    pub fn unbind_net(&mut self, net_id: NetEntityId) -> Option<EntityId> {
        let n_idx = net_id.slot() as usize;
        let (gen, local) = self.net_to_local.get_mut(n_idx)?.take()?;
        if gen != net_id.generation() {
            self.net_to_local[n_idx] = Some((gen, local));
            return None;
        }
        let l_idx = local.index() as usize;
        if let Some(slot_ref) = self.local_to_net.get_mut(l_idx) {
            if slot_ref.is_some_and(|(_, nid)| nid == net_id) {
                *slot_ref = None;
            }
        }
        self.free_net_slots.push((net_id.slot(), gen));
        Some(local)
    }

    #[inline]
    pub fn to_local(&self, net_id: NetEntityId) -> Option<EntityId> {
        if !net_id.is_valid() {
            return None;
        }
        let (gen, local) = (*self.net_to_local.get(net_id.slot() as usize)?)?;
        (gen == net_id.generation()).then_some(local)
    }

    #[inline]
    pub fn to_net(&self, local: EntityId) -> Option<NetEntityId> {
        if local.is_invalid() {
            return None;
        }
        let (gen, net_id) = (*self.local_to_net.get(local.index() as usize)?)?;
        (gen == local.generation()).then_some(net_id)
    }

    pub fn queue_fixup(&mut self, fixup: PendingRefFixup) {
        self.pending_fixups.push(fixup);
    }

    /// Drains any pending entity-reference fixups whose target `NetEntityId` is now spawned!
    pub fn drain_resolvable_fixups(&mut self) -> Vec<(EntityId, RefFieldKind, EntityId)> {
        let mut resolved = Vec::new();
        let mut remaining = Vec::new();
        let drained = std::mem::take(&mut self.pending_fixups);
        for f in drained {
            if let Some(target_local) = self.to_local(f.target_net) {
                resolved.push((f.owner_local, f.field, target_local));
            } else {
                remaining.push(f);
            }
        }
        self.pending_fixups = remaining;
        resolved
    }
}

/// Canonical `256m` Cell-Relative Network Transform (`TDD-006` §3).
///
/// - `local_pos`: `18-bit` per axis in `[-128.0, 128.0)` = **`0.976 mm`** precision across `16,000+ km` worlds!
/// - Fast delta path: **`35 bits`** total (`1b changed + 1b fast + 3 * 11b signed mm`) whenever per-axis delta `< 1.023 m`!
/// - `rotation`: `10-bit` smallest-three `Quat` (`32 bits`) or `13-bit` yaw-only character fast path.
/// - `linear_vel`: `12-bit` per axis in `[-200.0, 200.0]`.
/// - `teleport_count`: `2-bit` wrapping counter snapping Cubic Hermite interpolation on teleports.
#[sag_component(version = 1, replicate = OwnerPredicted)]
#[repr(C)]
#[derive(Copy, PartialEq)]
pub struct CellRelativeTransform {
    pub cell: [i32; 3],
    #[quantize(bits = 18, range = -128.0..128.0)]
    pub local_pos: Vec3,
    #[quantize(smallest_three = 10)]
    pub rotation: Quat,
    #[quantize(bits = 12, range = -200.0..200.0)]
    pub linear_vel: Vec3,
    pub teleport_count: u8,
}

impl Default for CellRelativeTransform {
    fn default() -> Self {
        Self {
            cell: [0, 0, 0],
            local_pos: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_vel: Vec3::ZERO,
            teleport_count: 0,
        }
    }
}

impl CellRelativeTransform {
    pub fn from_world_transform(
        pos: Vec3,
        rotation: Quat,
        vel: Vec3,
        teleport_count: u8,
    ) -> Self {
        let wp = WorldPos::from_vec3(pos);
        Self {
            cell: wp.cell,
            local_pos: Vec3::from_array(wp.local),
            rotation: rotation.normalize(),
            linear_vel: vel,
            teleport_count: teleport_count & 0x03,
        }
    }

    pub fn from_world_pos(
        wp: WorldPos,
        rotation: Quat,
        vel: Vec3,
        teleport_count: u8,
    ) -> Self {
        let norm = wp.normalize();
        Self {
            cell: norm.cell,
            local_pos: Vec3::from_array(norm.local),
            rotation: rotation.normalize(),
            linear_vel: vel,
            teleport_count: teleport_count & 0x03,
        }
    }

    #[inline]
    pub fn to_world_pos(&self) -> WorldPos {
        WorldPos {
            cell: self.cell,
            local: self.local_pos.to_array(),
        }
        .normalize()
    }

    #[inline]
    pub fn to_flat_vec3(&self) -> Vec3 {
        self.to_world_pos().to_vec3()
    }

    #[inline]
    pub fn to_local_transform(&self, scale: Vec3) -> LocalTransform {
        LocalTransform {
            position: self.to_flat_vec3(),
            rotation: self.rotation,
            scale,
        }
    }

    /// Computes exact world-space displacement `self - prev` in meters without losing `f32` precision at far cells.
    #[inline]
    pub fn world_delta_from(&self, prev: &Self) -> Vec3 {
        let dx = ((self.cell[0] - prev.cell[0]) as f32) * 256.0 + (self.local_pos.x - prev.local_pos.x);
        let dy = ((self.cell[1] - prev.cell[1]) as f32) * 256.0 + (self.local_pos.y - prev.local_pos.y);
        let dz = ((self.cell[2] - prev.cell[2]) as f32) * 256.0 + (self.local_pos.z - prev.local_pos.z);
        Vec3::new(dx, dy, dz)
    }

    /// Packs `self` into `writer` against an optional acked `baseline`:
    /// - Unchanged position: `1` bit!
    /// - `< 1.023 m` fast delta: **exact `35` bits** (`1` changed + `1` fast + `3 * 11` signed mm)!
    /// - Full intra-cell `0.976 mm`: `1` changed + `1` full + `1` same_cell + (`0` or `48` cell bits) + `54` (`3 * 18`) local bits!
    pub fn pack_delta(&self, writer: &mut BitWriter, baseline: Option<&Self>) {
        // 1. Position (0.976mm 18-bit intra-cell or 35-bit <1.024m fast delta)
        let pos_changed = match baseline {
            Some(base) => {
                let d = self.world_delta_from(base);
                d.x.abs() >= 0.0005 || d.y.abs() >= 0.0005 || d.z.abs() >= 0.0005
            }
            None => true,
        };

        if !pos_changed {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1); // pos_changed = 1
            let fast_mm = baseline.and_then(|base| {
                if (self.teleport_count & 0x03) != (base.teleport_count & 0x03) {
                    return None;
                }
                let d = self.world_delta_from(base);
                let mx = libm::roundf(d.x * 1000.0) as i32;
                let my = libm::roundf(d.y * 1000.0) as i32;
                let mz = libm::roundf(d.z * 1000.0) as i32;
                if (-1023..=1023).contains(&mx)
                    && (-1023..=1023).contains(&my)
                    && (-1023..=1023).contains(&mz)
                {
                    Some((mx, my, mz))
                } else {
                    None
                }
            });

            if let Some((mx, my, mz)) = fast_mm {
                // Exact 35-bit fast delta path: 1 (pos_changed) + 1 (fast=1) + 3 * 11 = 35 bits!
                writer.write_bits(1, 1);
                writer.write_bits((mx + 1024) as u32, 11);
                writer.write_bits((my + 1024) as u32, 11);
                writer.write_bits((mz + 1024) as u32, 11);
            } else {
                writer.write_bits(0, 1); // full cell-relative path
                let same_cell = baseline.is_some_and(|b| b.cell == self.cell);
                if same_cell {
                    writer.write_bits(1, 1);
                } else {
                    writer.write_bits(0, 1);
                    for &c in &self.cell {
                        let clamped_i16 = c.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16;
                        writer.write_bits(clamped_i16 as u32, 16);
                    }
                }
                writer.pack_f32_range(self.local_pos.x, -128.0, 128.0, 18);
                writer.pack_f32_range(self.local_pos.y, -128.0, 128.0, 18);
                writer.pack_f32_range(self.local_pos.z, -128.0, 128.0, 18);
            }
        }

        // 2. Rotation (10-bit smallest-three or 13-bit upright yaw-only fast path)
        let rot_changed = match baseline {
            Some(base) => self.rotation.dot(base.rotation).abs() < 0.999_98,
            None => true,
        };
        if !rot_changed {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1);
            let is_upright_yaw =
                libm::fabsf(self.rotation.x) < 1e-4 && libm::fabsf(self.rotation.z) < 1e-4;
            if is_upright_yaw {
                writer.write_bits(1, 1); // 13-bit yaw-only fast path (1 + 12 bits)
                let [yaw_deg, _, _] =
                    sag_kernel::math::quat_to_euler_yxz_deg(self.rotation.to_array());
                let norm_yaw = yaw_deg.rem_euclid(360.0);
                writer.pack_f32_range(norm_yaw, 0.0, 360.0, 12);
            } else {
                writer.write_bits(0, 1);
                writer.pack_quat_smallest_three(self.rotation, 10);
            }
        }

        // 3. Linear Velocity (12-bit per axis + stationary 1-bit fast path)
        let vel_changed = match baseline {
            Some(base) => (self.linear_vel - base.linear_vel).length_squared() >= 1e-4,
            None => self.linear_vel.length_squared() >= 1e-4,
        };
        if !vel_changed {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1);
            if self.linear_vel.length_squared() < 1e-4 {
                writer.write_bits(1, 1); // zero velocity
            } else {
                writer.write_bits(0, 1);
                writer.pack_f32_range(self.linear_vel.x, -200.0, 200.0, 12);
                writer.pack_f32_range(self.linear_vel.y, -200.0, 200.0, 12);
                writer.pack_f32_range(self.linear_vel.z, -200.0, 200.0, 12);
            }
        }

        // 4. Teleport wrapping counter (2 bits when changed)
        let tp = self.teleport_count & 0x03;
        let tp_changed = match baseline {
            Some(base) => tp != (base.teleport_count & 0x03),
            None => tp != 0,
        };
        if !tp_changed {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1);
            writer.write_bits(tp as u32, 2);
        }
    }

    /// Unpacks `CellRelativeTransform` from `reader` against optional acked `baseline`.
    pub fn unpack_delta(reader: &mut BitReader<'_>, baseline: Option<&Self>) -> Option<Self> {
        let base = baseline.copied().unwrap_or_default();
        let mut out = base;

        // 1. Position
        if reader.read_bits(1)? == 1 {
            let is_fast = reader.read_bits(1)? == 1;
            if is_fast {
                let mx = (reader.read_bits(11)? as i32) - 1024;
                let my = (reader.read_bits(11)? as i32) - 1024;
                let mz = (reader.read_bits(11)? as i32) - 1024;
                let delta = Vec3::new(mx as f32 * 0.001, my as f32 * 0.001, mz as f32 * 0.001);
                let wp = base.to_world_pos().translate(delta);
                out.cell = wp.cell;
                out.local_pos = Vec3::from_array(wp.local);
            } else {
                let same_cell = reader.read_bits(1)? == 1;
                if !same_cell {
                    let cx = reader.read_bits(16)? as u16 as i16 as i32;
                    let cy = reader.read_bits(16)? as u16 as i16 as i32;
                    let cz = reader.read_bits(16)? as u16 as i16 as i32;
                    out.cell = [cx, cy, cz];
                }
                let lx = reader.unpack_f32_range(-128.0, 128.0, 18)?;
                let ly = reader.unpack_f32_range(-128.0, 128.0, 18)?;
                let lz = reader.unpack_f32_range(-128.0, 128.0, 18)?;
                out.local_pos = Vec3::new(lx, ly, lz);
            }
        }

        // 2. Rotation
        if reader.read_bits(1)? == 1 {
            let yaw_only = reader.read_bits(1)? == 1;
            if yaw_only {
                let yaw_deg = reader.unpack_f32_range(0.0, 360.0, 12)?;
                let q_arr = sag_kernel::math::quat_from_euler_yxz_deg([yaw_deg, 0.0, 0.0]);
                out.rotation = Quat::from_array(q_arr);
            } else {
                out.rotation = reader.unpack_quat_smallest_three(10)?;
            }
        }

        // 3. Velocity
        if reader.read_bits(1)? == 1 {
            let is_zero = reader.read_bits(1)? == 1;
            if is_zero {
                out.linear_vel = Vec3::ZERO;
            } else {
                let vx = reader.unpack_f32_range(-200.0, 200.0, 12)?;
                let vy = reader.unpack_f32_range(-200.0, 200.0, 12)?;
                let vz = reader.unpack_f32_range(-200.0, 200.0, 12)?;
                out.linear_vel = Vec3::new(vx, vy, vz);
            }
        } else if baseline.is_none() {
            out.linear_vel = Vec3::ZERO;
        }

        // 4. Teleport counter
        if reader.read_bits(1)? == 1 {
            out.teleport_count = (reader.read_bits(2)? as u8) & 0x03;
        } else if baseline.is_none() {
            out.teleport_count = 0;
        }

        Some(out)
    }
}

/// Packs any custom `#[quantize]` component implementing [`QuantizeCodec`] with a 1-bit baseline equality skip!
pub fn pack_quantized_component_delta<C: QuantizeCodec + PartialEq>(
    value: &C,
    baseline: Option<&C>,
    writer: &mut BitWriter,
) {
    if baseline.is_some_and(|b| b == value) {
        writer.write_bits(0, 1);
    } else {
        writer.write_bits(1, 1);
        value.pack_quantized(writer);
    }
}

/// Unpacks any custom `#[quantize]` component encoded by [`pack_quantized_component_delta`].
pub fn unpack_quantized_component_delta<C: QuantizeCodec + Clone + Default>(
    reader: &mut BitReader<'_>,
    baseline: Option<&C>,
) -> Option<C> {
    if reader.read_bits(1)? == 0 {
        Some(baseline.cloned().unwrap_or_default())
    } else {
        C::unpack_quantized(reader)
    }
}

/// Compact quantized per-entity replication record stored inside [`QuantizedBaselineRing`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantizedEntityRecord {
    pub net_id: NetEntityId,
    pub transform: CellRelativeTransform,
    pub health_q8: u8,
    pub dash_cd_ms: u16,
    pub dash_active_ms: u16,
    pub changed_tick: u32,
}

impl QuantizedEntityRecord {
    pub fn from_ecs(
        net_id: NetEntityId,
        lt: &LocalTransform,
        vel: Option<&Velocity>,
        health: Option<&Health>,
        dash: Option<&DashState>,
        teleport_count: u8,
        tick: u32,
    ) -> Self {
        let v = vel.map_or(Vec3::ZERO, |v| v.linear);
        let h_q8 = health
            .map(|h| {
                let ratio = if h.max > 1e-4 {
                    (h.current / h.max).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                libm::roundf(ratio * 255.0) as u8
            })
            .unwrap_or(255);
        let (cd_ms, act_ms) = dash
            .map(|d| {
                (
                    (d.remaining_cd.clamp(0.0, 60.0) * 1000.0) as u16,
                    (d.active_timer.clamp(0.0, 10.0) * 1000.0) as u16,
                )
            })
            .unwrap_or((0, 0));

        Self {
            net_id,
            transform: CellRelativeTransform::from_world_transform(
                lt.position,
                lt.rotation,
                v,
                teleport_count,
            ),
            health_q8: h_q8,
            dash_cd_ms: cd_ms,
            dash_active_ms: act_ms,
            changed_tick: tick,
        }
    }

    pub fn meaningfully_differs(&self, prev: &Self) -> bool {
        let dp = self.transform.world_delta_from(&prev.transform);
        dp.x.abs() >= 0.0005
            || dp.y.abs() >= 0.0005
            || dp.z.abs() >= 0.0005
            || self.transform.rotation.dot(prev.transform.rotation).abs() < 0.999_98
            || (self.transform.linear_vel - prev.transform.linear_vel).length_squared() >= 1e-4
            || self.transform.teleport_count != prev.transform.teleport_count
            || self.health_q8 != prev.health_q8
            || self.dash_cd_ms != prev.dash_cd_ms
            || self.dash_active_ms != prev.dash_active_ms
    }

    pub fn pack_delta(&self, writer: &mut BitWriter, baseline: Option<&Self>) {
        writer.write_bits(self.net_id.slot(), 24);
        writer.write_bits(self.net_id.generation(), 16);
        self.transform
            .pack_delta(writer, baseline.map(|b| &b.transform));

        // Health (1 bit unchanged, else 8 bits)
        if baseline.is_some_and(|b| b.health_q8 == self.health_q8) {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1);
            writer.write_bits(self.health_q8 as u32, 8);
        }

        // Dash cooldowns (1 bit unchanged, else 12 + 10 bits)
        if baseline
            .is_some_and(|b| b.dash_cd_ms == self.dash_cd_ms && b.dash_active_ms == self.dash_active_ms)
        {
            writer.write_bits(0, 1);
        } else {
            writer.write_bits(1, 1);
            writer.write_bits((self.dash_cd_ms.min(4095)) as u32, 12);
            writer.write_bits((self.dash_active_ms.min(1023)) as u32, 10);
        }
    }

    pub fn unpack_delta<F>(reader: &mut BitReader<'_>, mut lookup_base: F) -> Option<Self>
    where
        F: FnMut(NetEntityId) -> Option<QuantizedEntityRecord>,
    {
        let slot = reader.read_bits(24)?;
        let gen = reader.read_bits(16)?;
        let net_id = NetEntityId::new(slot, gen, 0);
        let base = lookup_base(net_id);
        let transform =
            CellRelativeTransform::unpack_delta(reader, base.as_ref().map(|b| &b.transform))?;

        let health_q8 = if reader.read_bits(1)? == 1 {
            reader.read_bits(8)? as u8
        } else {
            base.as_ref().map_or(255, |b| b.health_q8)
        };

        let (dash_cd_ms, dash_active_ms) = if reader.read_bits(1)? == 1 {
            (reader.read_bits(12)? as u16, reader.read_bits(10)? as u16)
        } else {
            base.as_ref()
                .map_or((0, 0), |b| (b.dash_cd_ms, b.dash_active_ms))
        };

        Some(Self {
            net_id,
            transform,
            health_q8,
            dash_cd_ms,
            dash_active_ms,
            changed_tick: 0,
        })
    }
}

/// Number of ticks retained in [`QuantizedBaselineRing`] (`64` ticks = `1.06 s` @ 60 Hz, `TDD-006` §3).
pub const BASELINE_RING_TICKS: usize = 64;

#[derive(Clone, Debug, Default)]
pub struct BaselineTickFrame {
    pub tick: u32,
    pub by_slot: BTreeMap<u32, QuantizedEntityRecord>,
}

/// Shared read-only `64`-tick baseline ring enabling lock-free parallel Stage 7 delta encoding across `JobPool` (`TDD-006` §2–§3).
#[derive(Clone, Debug)]
pub struct QuantizedBaselineRing {
    frames: Vec<BaselineTickFrame>,
    latest_tick: u32,
}

impl Default for QuantizedBaselineRing {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedBaselineRing {
    pub fn new() -> Self {
        Self {
            frames: vec![BaselineTickFrame::default(); BASELINE_RING_TICKS],
            latest_tick: 0,
        }
    }

    #[inline]
    pub const fn latest_tick(&self) -> u32 {
        self.latest_tick
    }

    /// Commits `records` at `tick`, automatically stamping `changed_tick` by comparing against `tick - 1`.
    pub fn commit_tick(&mut self, tick: u32, records: impl IntoIterator<Item = QuantizedEntityRecord>) {
        let prev_idx = (tick.wrapping_sub(1) as usize) % BASELINE_RING_TICKS;
        let has_prev = tick > 0 && self.frames[prev_idx].tick == tick.wrapping_sub(1);

        let mut next_map = BTreeMap::new();
        for mut rec in records {
            if has_prev {
                if let Some(prev_rec) = self.frames[prev_idx].by_slot.get(&rec.net_id.slot()) {
                    if prev_rec.net_id == rec.net_id && !rec.meaningfully_differs(prev_rec) {
                        rec.changed_tick = prev_rec.changed_tick;
                    } else {
                        rec.changed_tick = tick;
                    }
                } else {
                    rec.changed_tick = tick;
                }
            } else {
                rec.changed_tick = tick;
            }
            next_map.insert(rec.net_id.slot(), rec);
        }

        let dst_idx = (tick as usize) % BASELINE_RING_TICKS;
        self.frames[dst_idx] = BaselineTickFrame {
            tick,
            by_slot: next_map,
        };
        self.latest_tick = tick;
    }

    #[inline]
    pub fn get_frame(&self, tick: u32) -> Option<&BaselineTickFrame> {
        if tick == 0 {
            return None;
        }
        let f = &self.frames[(tick as usize) % BASELINE_RING_TICKS];
        (f.tick == tick).then_some(f)
    }

    #[inline]
    pub fn lookup(&self, tick: u32, net_id: NetEntityId) -> Option<&QuantizedEntityRecord> {
        let f = self.get_frame(tick)?;
        let rec = f.by_slot.get(&net_id.slot())?;
        (rec.net_id == net_id).then_some(rec)
    }
}

/// Wire payload for Channel 0 `DeltaSnapshot` (`Server -> Client`).
#[derive(Clone, Debug, Default)]
pub struct DeltaSnapshotPacket {
    pub server_tick: u32,
    pub baseline_tick: u32,
    pub ack_client_input_tick: u32,
    pub ppm_adjust: i32,
    pub records: Vec<QuantizedEntityRecord>,
}

impl DeltaSnapshotPacket {
    pub fn encode_against_ring(&self, ring: &QuantizedBaselineRing) -> Vec<u8> {
        let mut writer = BitWriter::new();
        writer.write_bits(self.server_tick, 32);
        writer.write_bits(self.baseline_tick, 32);
        writer.write_bits(self.ack_client_input_tick, 32);
        writer.write_bits((self.ppm_adjust + 32_768) as u32, 16);
        let count = self.records.len().min(511) as u32;
        writer.write_bits(count, 10);
        for rec in self.records.iter().take(count as usize) {
            let base = if self.baseline_tick > 0 {
                ring.lookup(self.baseline_tick, rec.net_id)
            } else {
                None
            };
            rec.pack_delta(&mut writer, base);
        }
        writer.into_bytes()
    }

    pub fn decode_against_client_cache<F>(bytes: &[u8], mut lookup_base: F) -> Result<Self, NetError>
    where
        F: FnMut(u32, NetEntityId) -> Option<QuantizedEntityRecord>,
    {
        let mut reader = BitReader::new(bytes);
        let server_tick = reader
            .read_bits(32)
            .ok_or_else(|| NetError::Codec("truncated snapshot server_tick".into()))?;
        let baseline_tick = reader
            .read_bits(32)
            .ok_or_else(|| NetError::Codec("truncated snapshot baseline_tick".into()))?;
        let ack_client_input_tick = reader
            .read_bits(32)
            .ok_or_else(|| NetError::Codec("truncated snapshot ack_tick".into()))?;
        let ppm_raw = reader
            .read_bits(16)
            .ok_or_else(|| NetError::Codec("truncated snapshot ppm".into()))?;
        let ppm_adjust = (ppm_raw as i32) - 32_768;
        let count = reader
            .read_bits(10)
            .ok_or_else(|| NetError::Codec("truncated snapshot count".into()))?
            as usize;

        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let rec = QuantizedEntityRecord::unpack_delta(&mut reader, |nid| {
                if baseline_tick > 0 {
                    lookup_base(baseline_tick, nid)
                } else {
                    None
                }
            })
            .ok_or_else(|| NetError::Codec("truncated QuantizedEntityRecord".into()))?;
            records.push(rec);
        }

        Ok(Self {
            server_tick,
            baseline_tick,
            ack_client_input_tick,
            ppm_adjust,
            records,
        })
    }
}
