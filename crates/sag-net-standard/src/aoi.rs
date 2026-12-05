//! `NetDormancy`, 2-Level Spatial AOI Grid (`16m` Fine / `128m` Coarse), `InformativeVolume`
//! Portal Visibility Graph, and Starvation-Free 4-Ring AOI Priority Accumulator (`<= 48 KB/s`
//! Downstream Per Client, `TDD-006` §1, §2, §4).

use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use sag_net::QuantizedEntityRecord;
use smallvec::SmallVec;

/// Default target downstream bandwidth cap per client (`48.0 KB/s` = `800 bytes/tick` @ 60 Hz, `TDD-006` §4).
pub const DEFAULT_CLIENT_DOWNSTREAM_KBPS_CAP: f32 = 48.0;

/// Network dormancy state (`0` CPU and `0` bits/tick while `DormantAll`, `TDD-006` §1, §2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum NetDormancy {
    #[default]
    Awake,
    DormantInitial,
    DormantAll,
}

/// 4 concentric Area-of-Interest priority rings (`TDD-006` §1, §2, `audit-net-build` §4.2).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AoiRing {
    /// Ring 0 (`0 m`, `60 Hz`): Local `PlayerController`, possessed `Pawn`, and attached child sockets.
    Ring0Owner,
    /// Ring 1 (`0..40 m`, `30–60 Hz`): Near combat pawns, projectiles, active abilities.
    Ring1NearCombat,
    /// Ring 2 (`40..180 m`, `15–20 Hz`): Mid-range tactical entities.
    Ring2MidTactical,
    /// Ring 3 (`180..1,000 m`, `2–5 Hz`): Far vista vehicles, bosses, large dynamic movers.
    Ring3FarVista,
}

impl AoiRing {
    #[inline]
    pub fn classify(dist_sq: f32, is_owner: bool) -> Option<Self> {
        if is_owner {
            Some(Self::Ring0Owner)
        } else if dist_sq <= 40.0 * 40.0 {
            Some(Self::Ring1NearCombat)
        } else if dist_sq <= 180.0 * 180.0 {
            Some(Self::Ring2MidTactical)
        } else if dist_sq <= 1_000.0 * 1_000.0 {
            Some(Self::Ring3FarVista)
        } else {
            None
        }
    }

    #[inline]
    pub const fn base_weight(self) -> f32 {
        match self {
            Self::Ring0Owner => 250.0,
            Self::Ring1NearCombat => 8.0,
            Self::Ring2MidTactical => 2.5,
            Self::Ring3FarVista => 0.45,
        }
    }

    /// Minimum tick interval between snapshots for this ring so stationary/distant entities never waste bandwidth.
    #[inline]
    pub const fn min_tick_stride(self) -> u16 {
        match self {
            Self::Ring0Owner => 1,      // 60 Hz
            Self::Ring1NearCombat => 2, // 30 Hz
            Self::Ring2MidTactical => 4, // 15 Hz
            Self::Ring3FarVista => 15,  // 4 Hz
        }
    }
}

/// Room AABB + boundary portal positions extracted from `InformativeVolume`s for server-side PVS weighting.
#[derive(Clone, Debug)]
pub struct PortalRoomVolume {
    pub id: String,
    pub min: Vec3,
    pub max: Vec3,
    pub portals: Vec<Vec3>,
}

/// Precomputed room-to-room portal visibility graph (`TDD-006` §1, §2).
#[derive(Clone, Debug, Default)]
pub struct PortalVisibilityGraph {
    rooms: Vec<PortalRoomVolume>,
    visible_pairs: BTreeSet<(usize, usize)>,
}

impl PortalVisibilityGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_rooms(rooms: Vec<PortalRoomVolume>) -> Self {
        let mut visible_pairs = BTreeSet::new();
        for i in 0..rooms.len() {
            visible_pairs.insert((i, i));
            for j in (i + 1)..rooms.len() {
                // Two rooms share portal visibility if their AABBs overlap or two portals lie within `12.0 m`
                let a = &rooms[i];
                let b = &rooms[j];
                let aabb_touch = a.min.x <= b.max.x + 2.0
                    && a.max.x >= b.min.x - 2.0
                    && a.min.y <= b.max.y + 2.0
                    && a.max.y >= b.min.y - 2.0
                    && a.min.z <= b.max.z + 2.0
                    && a.max.z >= b.min.z - 2.0;
                let portal_link = a.portals.iter().any(|pa| {
                    b.portals
                        .iter()
                        .any(|pb| pa.distance_squared(*pb) <= 12.0 * 12.0)
                });
                if aabb_touch || portal_link {
                    visible_pairs.insert((i, j));
                    visible_pairs.insert((j, i));
                }
            }
        }
        Self {
            rooms,
            visible_pairs,
        }
    }

    pub fn room_of_point(&self, p: Vec3) -> Option<usize> {
        self.rooms.iter().position(|r| {
            p.x >= r.min.x
                && p.x <= r.max.x
                && p.y >= r.min.y
                && p.y <= r.max.y
                && p.z >= r.min.z
                && p.z <= r.max.z
        })
    }

    /// Returns `1.0` when rooms are mutually visible (or outdoor) and `0.10` when occluded across indoor walls.
    #[inline]
    pub fn visibility_weight(&self, viewer_room: Option<usize>, target_pos: Vec3) -> f32 {
        let Some(vr) = viewer_room else {
            return 1.0;
        };
        let Some(tr) = self.room_of_point(target_pos) else {
            return 0.65;
        };
        if self.visible_pairs.contains(&(vr, tr)) {
            1.0
        } else {
            0.10
        }
    }
}

/// Active non-dormant replication candidate indexed in [`TwoLevelSpatialAoiIndex`].
#[derive(Clone, Debug)]
pub struct ActiveRepCandidate {
    pub record: QuantizedEntityRecord,
    pub world_pos: Vec3,
    pub speed_mps: f32,
}

/// Deterministic 2-level spatial grid (`16.0 m` fine cells + `128.0 m` coarse cells, `TDD-006` §1, §2).
#[derive(Clone, Debug, Default)]
pub struct TwoLevelSpatialAoiIndex {
    candidates: Vec<ActiveRepCandidate>,
    fine_16m: BTreeMap<[i32; 2], SmallVec<[u32; 8]>>,
    coarse_128m: BTreeMap<[i32; 2], Vec<u32>>,
    by_net_slot: BTreeMap<u32, u32>,
}

impl TwoLevelSpatialAoiIndex {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    #[inline]
    pub fn candidates(&self) -> &[ActiveRepCandidate] {
        &self.candidates
    }

    pub fn rebuild(&mut self, records: impl IntoIterator<Item = QuantizedEntityRecord>) {
        self.candidates.clear();
        self.fine_16m.clear();
        self.coarse_128m.clear();
        self.by_net_slot.clear();

        for rec in records {
            let idx = self.candidates.len() as u32;
            let world_pos = rec.transform.to_flat_vec3();
            let speed_mps = rec.transform.linear_vel.length();
            let fx = sag_kernel::math::floor_f32(world_pos.x * (1.0 / 16.0)) as i32;
            let fz = sag_kernel::math::floor_f32(world_pos.z * (1.0 / 16.0)) as i32;
            let cx = sag_kernel::math::floor_f32(world_pos.x * (1.0 / 128.0)) as i32;
            let cz = sag_kernel::math::floor_f32(world_pos.z * (1.0 / 128.0)) as i32;

            self.fine_16m.entry([fx, fz]).or_default().push(idx);
            self.coarse_128m.entry([cx, cz]).or_default().push(idx);
            self.by_net_slot.insert(rec.net_id.slot(), idx);
            self.candidates.push(ActiveRepCandidate {
                record: rec,
                world_pos,
                speed_mps,
            });
        }
    }

    /// Queries candidate indices overlapping Ring 1 (`16m` fine cells within `40m`) + Ring 2/3 (`128m` coarse cells).
    pub fn query_aoi_candidates(&self, viewer_pos: Vec3, max_radius_m: f32) -> Vec<u32> {
        if self.candidates.is_empty() {
            return Vec::new();
        }
        if self.candidates.len() <= 96 {
            return (0..self.candidates.len() as u32).collect();
        }
        let mut out = Vec::new();
        // Level 0 Fine 16m neighborhood (`±3` fine cells = `±48m` for Ring 1 near combat)
        let vfx = sag_kernel::math::floor_f32(viewer_pos.x * (1.0 / 16.0)) as i32;
        let vfz = sag_kernel::math::floor_f32(viewer_pos.z * (1.0 / 16.0)) as i32;
        for dz in -3..=3 {
            for dx in -3..=3 {
                if let Some(bucket) = self.fine_16m.get(&[vfx + dx, vfz + dz]) {
                    out.extend_from_slice(bucket);
                }
            }
        }

        // Level 1 Coarse 128m neighborhood for Ring 2 & Ring 3
        let cell_span = (max_radius_m / 128.0).ceil() as i32;
        let vcx = sag_kernel::math::floor_f32(viewer_pos.x * (1.0 / 128.0)) as i32;
        let vcz = sag_kernel::math::floor_f32(viewer_pos.z * (1.0 / 128.0)) as i32;
        for dz in -cell_span..=cell_span {
            for dx in -cell_span..=cell_span {
                if let Some(bucket) = self.coarse_128m.get(&[vcx + dx, vcz + dz]) {
                    out.extend_from_slice(bucket);
                }
            }
        }

        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Per-client starvation-free 4-Ring AOI priority accumulator & downstream byte-rate limiter (`TDD-006` §1, §2, §4).
#[derive(Clone, Debug)]
pub struct ClientAoiAccumulator {
    ticks_since_sent: BTreeMap<u32, u16>,
    known_in_aoi: BTreeSet<u32>,
    pub max_bytes_per_tick: usize,
    credit_bytes: f32,
}

impl Default for ClientAoiAccumulator {
    fn default() -> Self {
        Self::with_kbps_cap(DEFAULT_CLIENT_DOWNSTREAM_KBPS_CAP, 60.0)
    }
}

impl ClientAoiAccumulator {
    pub fn with_kbps_cap(max_kbps: f32, tick_hz: f32) -> Self {
        // Reserve ~40 B/tick for wire headers & reliable control headroom so total wire KB/s stays strictly <= `max_kbps`!
        let raw_bytes_per_tick = ((max_kbps * 1024.0) / tick_hz.max(1.0)).floor() as usize;
        let payload_budget = raw_bytes_per_tick.saturating_sub(48).clamp(96, 1_100);
        Self {
            ticks_since_sent: BTreeMap::new(),
            known_in_aoi: BTreeSet::new(),
            max_bytes_per_tick: payload_budget,
            credit_bytes: payload_budget as f32,
        }
    }

    /// Selects the highest-priority dirty/due AOI entities for `viewer_pos` without exceeding `max_bytes_per_tick`.
    pub fn select_for_tick(
        &mut self,
        current_tick: u32,
        baseline_tick: u32,
        owner_net_slots: &[u32],
        viewer_pos: Vec3,
        spatial: &TwoLevelSpatialAoiIndex,
        portals: &PortalVisibilityGraph,
    ) -> Vec<QuantizedEntityRecord> {
        self.credit_bytes = (self.credit_bytes + self.max_bytes_per_tick as f32)
            .min((self.max_bytes_per_tick * 2) as f32);

        let viewer_room = portals.room_of_point(viewer_pos);
        let candidate_indices = spatial.query_aoi_candidates(viewer_pos, 1_000.0);

        let mut scored: Vec<(u32, u32, usize)> = Vec::with_capacity(candidate_indices.len());
        for cand_idx in candidate_indices {
            let cand = &spatial.candidates()[cand_idx as usize];
            let slot = cand.record.net_id.slot();
            let is_owner = owner_net_slots.contains(&slot);
            let dist_sq = viewer_pos.distance_squared(cand.world_pos);
            let Some(ring) = AoiRing::classify(dist_sq, is_owner) else {
                continue;
            };

            let age = self
                .ticks_since_sent
                .entry(slot)
                .and_modify(|t| *t = t.saturating_add(1))
                .or_insert(ring.min_tick_stride());

            let never_sent = !self.known_in_aoi.contains(&slot);
            let changed_since_baseline =
                baseline_tick == 0 || cand.record.changed_tick > baseline_tick || never_sent;
            if !changed_since_baseline {
                continue;
            }
            if !never_sent && *age < ring.min_tick_stride() && ring != AoiRing::Ring0Owner {
                continue;
            }

            let vis_w = if is_owner {
                1.0
            } else {
                portals.visibility_weight(viewer_room, cand.world_pos)
            };
            let priority = ring.base_weight()
                * (1.0 + cand.speed_mps * 0.08)
                * vis_w
                * ((*age).max(1) as f32);
            let priority_milli = (priority.clamp(0.0, 4_000_000.0) * 1000.0) as u32;
            let est_bytes = if baseline_tick > 0 && !never_sent { 28 } else { 46 };
            scored.push((priority_milli, cand_idx, est_bytes));
        }

        // Highest priority first; deterministic tie-break on `cand_idx`!
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let byte_cap = (self.credit_bytes as usize).min(self.max_bytes_per_tick);
        let mut used_bytes = 38usize; // PacketHeader (16B) + Snapshot header (22B)
        let mut selected = Vec::new();
        let _ = current_tick;

        for (_prio, cand_idx, est_bytes) in scored {
            if used_bytes + est_bytes > byte_cap {
                let slot = spatial.candidates()[cand_idx as usize].record.net_id.slot();
                if !selected.is_empty() || !owner_net_slots.contains(&slot) || byte_cap < 64 {
                    break;
                }
            }
            let rec = spatial.candidates()[cand_idx as usize].record.clone();
            let slot = rec.net_id.slot();
            self.ticks_since_sent.insert(slot, 0);
            self.known_in_aoi.insert(slot);
            used_bytes += est_bytes;
            selected.push(rec);
        }

        self.credit_bytes = (self.credit_bytes - (used_bytes as f32)).max(0.0);
        selected
    }
}
