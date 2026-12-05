//! Sub-Tick `HitboxHistoryRing` (`250 ms` Retention / `<= 200 ms` Rewind Clamp),
//! Static BVH Sightline Occlusion Check, and Dash/Teleport Break Rule (`TDD-006` §1, §2, §4, §7).

use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use sag_world::PhysicsWorld;
use serde::{Deserialize, Serialize};

use crate::codec::NetEntityId;

/// Ring buffer retention window in milliseconds (`250.0 ms` = `15` ticks @ 60 Hz + margin, `TDD-006` §2, §3).
pub const HITBOX_RETENTION_MS: f32 = 250.0;

/// Strict authoritative lag-compensation rewind clamp (`<= 200.0 ms`, `TDD-006` §1, §4).
pub const MAX_REWIND_CLAMP_MS: f32 = 200.0;

/// Fixed ring slot count (`24` ticks = `400 ms` physical storage @ 60 Hz, pruned by `250 ms` retention).
pub const HITBOX_RING_SLOTS: usize = 24;

/// Compact historical hitbox pose recorded per damageable entity after Stage 6 (`HierarchySync`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoricalHitbox {
    pub net_id: NetEntityId,
    pub tick: u32,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub capsule_radius: f32,
    pub rotation: Quat,
    pub teleport_count: u8,
    pub dash_invulnerable: bool,
}

impl HistoricalHitbox {
    #[allow(clippy::too_many_arguments)]
    pub fn capsule(
        net_id: NetEntityId,
        tick: u32,
        center: Vec3,
        radius: f32,
        half_height: f32,
        rotation: Quat,
        teleport_count: u8,
        dash_invulnerable: bool,
    ) -> Self {
        Self {
            net_id,
            tick,
            center,
            half_extents: Vec3::new(radius, half_height + radius, radius),
            capsule_radius: radius,
            rotation,
            teleport_count: teleport_count & 0x03,
            dash_invulnerable,
        }
    }
}

/// Reason a lag-compensated hitscan was rejected by authoritative server validation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HitRejectReason {
    Miss,
    DashOrTeleportBreak,
    WorldOccluded,
    NoHistoryAvailable,
}

/// Authoritative sub-tick lag-compensated hit validation result.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HitValidationResult {
    Confirmed {
        target: NetEntityId,
        hit_point: Vec3,
        distance_m: f32,
        rewound_ms: f32,
    },
    Rejected {
        reason: HitRejectReason,
        rewound_ms: f32,
    },
}

#[derive(Clone, Debug, Default)]
struct HitboxTickSlice {
    valid: bool,
    tick: u32,
    time_ms: f64,
    entities: BTreeMap<NetEntityId, HistoricalHitbox>,
}

/// Server-side (and `sag-net-mesh` Ghost Halo) sub-tick lag-compensation history buffer (`TDD-006` §2, §4).
#[derive(Clone, Debug)]
pub struct HitboxHistoryRing {
    tick_dt_ms: f32,
    slices: Vec<HitboxTickSlice>,
    latest_tick: u32,
}

impl Default for HitboxHistoryRing {
    fn default() -> Self {
        Self::new(60.0)
    }
}

impl HitboxHistoryRing {
    pub fn new(tick_hz: f32) -> Self {
        let dt_ms = 1000.0 / tick_hz.max(1.0);
        Self {
            tick_dt_ms: dt_ms,
            slices: vec![HitboxTickSlice::default(); HITBOX_RING_SLOTS],
            latest_tick: 0,
        }
    }

    #[inline]
    pub const fn latest_tick(&self) -> u32 {
        self.latest_tick
    }

    /// Records authoritative post-`HierarchySync` hitboxes at `tick`, pruning any slices older than `250 ms`.
    pub fn record_tick(&mut self, tick: u32, hitboxes: impl IntoIterator<Item = HistoricalHitbox>) {
        let now_ms = (tick as f64) * (self.tick_dt_ms as f64);
        let mut map = BTreeMap::new();
        for mut hb in hitboxes {
            hb.tick = tick;
            map.insert(hb.net_id, hb);
        }
        let slot = (tick as usize) % HITBOX_RING_SLOTS;
        self.slices[slot] = HitboxTickSlice {
            valid: true,
            tick,
            time_ms: now_ms,
            entities: map,
        };
        if tick > self.latest_tick {
            self.latest_tick = tick;
        }

        // Enforce strict 250 ms retention window
        let latest_ms = (self.latest_tick as f64) * (self.tick_dt_ms as f64);
        for s in &mut self.slices {
            if s.valid && (latest_ms - s.time_ms) > (HITBOX_RETENTION_MS as f64 + 1e-3) {
                s.valid = false;
                s.entities.clear();
            }
        }
    }

    /// Merges remote `256m` Ghost Halo hitbox slices from adjacent `sag-net-mesh` workers (`TDD-006` §1, §7 Risk #4).
    pub fn merge_halo_slices(&mut self, halo_hitboxes: &[HistoricalHitbox]) {
        let latest_ms = (self.latest_tick as f64) * (self.tick_dt_ms as f64);
        for &hb in halo_hitboxes {
            let hb_ms = (hb.tick as f64) * (self.tick_dt_ms as f64);
            if (latest_ms - hb_ms) > (HITBOX_RETENTION_MS as f64 + 1e-3) {
                continue;
            }
            let slot = (hb.tick as usize) % HITBOX_RING_SLOTS;
            if !self.slices[slot].valid || self.slices[slot].tick != hb.tick {
                self.slices[slot] = HitboxTickSlice {
                    valid: true,
                    tick: hb.tick,
                    time_ms: hb_ms,
                    entities: BTreeMap::new(),
                };
            }
            self.slices[slot].entities.insert(hb.net_id, hb);
        }
    }

    /// Exports the latest tick's hitboxes for `256m` Ghost Halo cross-border replication.
    pub fn export_latest_slice(&self) -> Vec<HistoricalHitbox> {
        let slot = (self.latest_tick as usize) % HITBOX_RING_SLOTS;
        if self.slices[slot].valid && self.slices[slot].tick == self.latest_tick {
            self.slices[slot].entities.values().copied().collect()
        } else {
            Vec::new()
        }
    }

    /// Validates a shooter's raycast at `(client_interp_tick, subtick_alpha_01)` with:
    /// 1. Strict **`<= 200.0 ms`** rewind clamp out of the **`250.0 ms`** retention ring,
    /// 2. Sub-tick pose interpolation between `tick_lo` and `tick_hi`,
    /// 3. **Dash / Teleport Break** defender-favoring rule (`teleport_count` change or invulnerable dash after `target_tick`),
    /// 4. **Static BVH Sightline Occlusion** check against `PhysicsWorld`!
    #[allow(clippy::too_many_arguments)]
    pub fn validate_subtick_raycast(
        &self,
        shooter: NetEntityId,
        ray_origin: Vec3,
        ray_dir: Vec3,
        max_range_m: f32,
        server_tick: u32,
        client_interp_tick: u32,
        subtick_alpha_01: f32,
        physics: Option<&PhysicsWorld>,
    ) -> HitValidationResult {
        let dir = ray_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 || max_range_m <= 0.0 {
            return HitValidationResult::Rejected {
                reason: HitRejectReason::Miss,
                rewound_ms: 0.0,
            };
        }

        let server_ms = (server_tick as f64) * (self.tick_dt_ms as f64);
        let alpha_clamped = subtick_alpha_01.clamp(0.0, 1.0) as f64;
        let requested_ms = ((client_interp_tick as f64) + alpha_clamped) * (self.tick_dt_ms as f64);

        // Clamp rewind strictly to `[0.0, 200.0]` ms (`TDD-006` §4)!
        let rewound_ms = (server_ms - requested_ms).clamp(0.0, MAX_REWIND_CLAMP_MS as f64) as f32;
        let effective_ms = server_ms - (rewound_ms as f64);

        let exact_tick_f = effective_ms / (self.tick_dt_ms as f64);
        let tick_lo = exact_tick_f.floor().max(0.0) as u32;
        let tick_hi = (tick_lo + 1).min(server_tick);
        let frac = (exact_tick_f - (tick_lo as f64)).clamp(0.0, 1.0) as f32;

        let slice_lo = self.get_valid_slice(tick_lo).or_else(|| self.get_valid_slice(tick_hi));
        let slice_hi = self.get_valid_slice(tick_hi).or(slice_lo);

        let (Some(s_lo), Some(s_hi)) = (slice_lo, slice_hi) else {
            return HitValidationResult::Rejected {
                reason: HitRejectReason::NoHistoryAvailable,
                rewound_ms,
            };
        };

        let mut best_hit: Option<(NetEntityId, f32, Vec3)> = None;
        let mut broke_by_dash_or_tp = false;

        for (&cand_id, hb0) in &s_lo.entities {
            if cand_id == shooter {
                continue;
            }
            let hb1 = s_hi.entities.get(&cand_id).unwrap_or(hb0);

            // Sub-tick interpolate hitbox pose unless `teleport_count` changed across `(tick_lo, tick_hi)`
            let (interp_center, interp_rot, half_ext) =
                if hb0.teleport_count != hb1.teleport_count {
                    (hb1.center, hb1.rotation, hb1.half_extents)
                } else {
                    (
                        hb0.center.lerp(hb1.center, frac),
                        hb0.rotation.slerp(hb1.rotation, frac).normalize(),
                        hb0.half_extents.lerp(hb1.half_extents, frac),
                    )
                };

            let Some(hit_t) = ray_intersect_obb(ray_origin, dir, interp_center, half_ext, interp_rot)
            else {
                continue;
            };
            if hit_t < 0.0 || hit_t > max_range_m {
                continue;
            }

            // Defender-favoring Dash / Teleport Break check across `(tick_lo ..= server_tick)` (`TDD-006` §4)!
            if self.did_dash_or_teleport_since(cand_id, hb0.teleport_count, tick_lo, server_tick) {
                broke_by_dash_or_tp = true;
                continue;
            }

            if best_hit.is_none_or(|(_, prev_t, _)| hit_t < prev_t) {
                best_hit = Some((cand_id, hit_t, ray_origin + dir * hit_t));
            }
        }

        let Some((target_id, hit_dist, hit_point)) = best_hit else {
            return HitValidationResult::Rejected {
                reason: if broke_by_dash_or_tp {
                    HitRejectReason::DashOrTeleportBreak
                } else {
                    HitRejectReason::Miss
                },
                rewound_ms,
            };
        };

        // Static BVH Sightline Occlusion Check (`TDD-006` §4): ensure static world geometry does not block `[ray_origin -> hit_point]`!
        if let Some(phys) = physics {
            if let Some(world_hit) = phys.raycast(ray_origin, dir, (hit_dist - 0.05).max(0.01)) {
                if world_hit.toi < hit_dist - 0.05 {
                    return HitValidationResult::Rejected {
                        reason: HitRejectReason::WorldOccluded,
                        rewound_ms,
                    };
                }
            }
        }

        HitValidationResult::Confirmed {
            target: target_id,
            hit_point,
            distance_m: hit_dist,
            rewound_ms,
        }
    }

    fn get_valid_slice(&self, tick: u32) -> Option<&HitboxTickSlice> {
        let s = &self.slices[(tick as usize) % HITBOX_RING_SLOTS];
        (s.valid && s.tick == tick).then_some(s)
    }

    fn did_dash_or_teleport_since(
        &self,
        net_id: NetEntityId,
        base_tp: u8,
        from_tick: u32,
        to_tick: u32,
    ) -> bool {
        for t in from_tick..=to_tick {
            if let Some(s) = self.get_valid_slice(t) {
                if let Some(hb) = s.entities.get(&net_id) {
                    if hb.teleport_count != base_tp || hb.dash_invulnerable {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Analytical ray vs. Oriented Bounding Box (`OBB`) slab intersection returning entry distance `t >= 0.0`.
pub fn ray_intersect_obb(
    ray_origin: Vec3,
    ray_dir_unit: Vec3,
    obb_center: Vec3,
    obb_half_extents: Vec3,
    obb_rot: Quat,
) -> Option<f32> {
    let inv_rot = obb_rot.inverse();
    let local_o = inv_rot * (ray_origin - obb_center);
    let local_d = inv_rot * ray_dir_unit;

    let mut t_min = 0.0f32;
    let mut t_max = f32::INFINITY;

    for axis in 0..3 {
        let o = local_o[axis];
        let d = local_d[axis];
        let e = obb_half_extents[axis].max(0.01);
        if d.abs() < 1e-6 {
            if o < -e || o > e {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (-e - o) * inv_d;
            let mut t2 = (e - o) * inv_d;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    (t_max >= 0.0).then_some(t_min.max(0.0))
}
