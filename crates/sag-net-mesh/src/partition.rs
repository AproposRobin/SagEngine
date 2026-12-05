//! Dynamic `256m` `WorldCell` Clustering, `64m` Hot-Cell Octant Sub-Splitting,
//! `8.0 m` Spatial Hysteresis Band, Monotonic `AuthorityLeaseEpoch` Fencing, and
//! Nested Object-Container Authority (`TDD-006` §1, §2, §5, §7 Risk #1 & #2).

use std::collections::BTreeMap;

use glam::Vec3;
use sag_net::{MeshZoneRecord, NetEntityId};
use sag_world::{AuthorityLeaseEpoch, WORLD_CELL_HALF_M, WORLD_CELL_SIZE_M};
use serde::{Deserialize, Serialize};

/// Spatial hysteresis band width (`8.0 m`) preventing boundary ping-pong oscillation (`TDD-006` §7 Risk #1).
pub const CELL_HYSTERESIS_BAND_M: f32 = 8.0;

/// Sub-cell edge size (`64.0 m`) when a hot `256m` `WorldCell` splits into a `4x4x4` octant/sub-grid (`TDD-006` §1, §2).
pub const HOT_SUBCELL_SIZE_M: f32 = 64.0;

/// Default per-cell CPU budget (`6.0 ms`) above which `MeshPartitionOrchestrator` triggers `64m` hot-cell splitting.
pub const DEFAULT_HOT_SPLIT_CPU_THRESHOLD_MS: f32 = 6.0;

/// Default active entity count inside one `256m` cell that triggers `64m` hot-cell splitting.
pub const DEFAULT_HOT_SPLIT_ENTITY_THRESHOLD: u32 = 24;

/// Canonical spatial authority zone key: either a full `256m` `WorldCell` or a `64m` hot-split sub-cell `[sx, sy, sz]` (`0..4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MeshZoneKey {
    pub cell: [i32; 3],
    pub sub_octant_64m: Option<[u8; 3]>,
}

impl MeshZoneKey {
    #[inline]
    pub const fn cell_256m(cell: [i32; 3]) -> Self {
        Self {
            cell,
            sub_octant_64m: None,
        }
    }

    #[inline]
    pub const fn sub_cell_64m(cell: [i32; 3], sub: [u8; 3]) -> Self {
        Self {
            cell,
            sub_octant_64m: Some(sub),
        }
    }
}

/// Nested Object-Container interior authority record (e.g., `20` players inside a moving `Starship` or `SiegeTower`, `TDD-006` §1, §2).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectContainerLease {
    pub container_net_id: NetEntityId,
    pub owner_node: u16,
    pub lease_epoch: AuthorityLeaseEpoch,
}

#[derive(Clone, Debug)]
struct CellPartitionState {
    owner_node: u16,
    epoch: AuthorityLeaseEpoch,
    is_hot_split: bool,
    sub_owners: BTreeMap<[u8; 3], (u16, AuthorityLeaseEpoch)>,
    last_entity_count: u32,
    last_halo_count: u32,
    last_cpu_ms: f32,
    cool_ticks: u32,
}

/// Computes one axis of the `8.0 m` Schmitt-trigger spatial hysteresis band (`TDD-006` §7 Risk #1):
///
/// - Nominal border between cell `c` and `c + 1` lies at `B_c = (c + 1) * 256.0 - 128.0`
///   (so Cell `0` -> Cell `1` border is `+128.0 m`).
/// - Crossing forward `c -> c + 1` triggers at `coord >= B_c` (`+128.0 m`).
/// - Crossing backward `c + 1 -> c` triggers **only** when `coord < B_c - 8.0` (`+120.0 m`)!
/// - Any movement or oscillation inside `[+120.0 m, +128.0 m)` produces **zero** authority handoffs!
#[inline]
pub fn resolve_hysteresis_axis_256m(prev_cell: i32, flat_coord_m: f32) -> i32 {
    let upper_border = ((prev_cell + 1) as f32) * WORLD_CELL_SIZE_M - WORLD_CELL_HALF_M;
    let lower_retreat_border =
        (prev_cell as f32) * WORLD_CELL_SIZE_M - WORLD_CELL_HALF_M - CELL_HYSTERESIS_BAND_M;

    if flat_coord_m >= upper_border {
        let raw = sag_kernel::math::floor_f32((flat_coord_m + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M)
            as i32;
        raw.max(prev_cell + 1)
    } else if flat_coord_m < lower_retreat_border {
        let shifted = flat_coord_m + CELL_HYSTERESIS_BAND_M;
        let raw =
            sag_kernel::math::floor_f32((shifted + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
        raw.min(prev_cell - 1)
    } else {
        prev_cell
    }
}

/// Applies 3-axis `8.0 m` spatial hysteresis to `flat_world_pos` given `prev_cell`.
#[inline]
pub fn resolve_hysteresis_cell_256m(prev_cell: [i32; 3], flat_world_pos: Vec3) -> [i32; 3] {
    [
        resolve_hysteresis_axis_256m(prev_cell[0], flat_world_pos.x),
        resolve_hysteresis_axis_256m(prev_cell[1], flat_world_pos.y),
        resolve_hysteresis_axis_256m(prev_cell[2], flat_world_pos.z),
    ]
}

/// Computes the `64m` sub-cell index (`0..=3`) along one axis inside `[-128.0, +128.0)` with an `8.0 m` hysteresis band!
#[inline]
pub fn resolve_hysteresis_subcell_64m_axis(prev_sub: u8, local_coord_m: f32) -> u8 {
    let prev = prev_sub.min(3) as i32;
    let upper_border = -WORLD_CELL_HALF_M + ((prev + 1) as f32) * HOT_SUBCELL_SIZE_M;
    let lower_retreat_border =
        -WORLD_CELL_HALF_M + (prev as f32) * HOT_SUBCELL_SIZE_M - CELL_HYSTERESIS_BAND_M;

    if prev < 3 && local_coord_m >= upper_border {
        let raw = sag_kernel::math::floor_f32((local_coord_m + WORLD_CELL_HALF_M) / HOT_SUBCELL_SIZE_M)
            as i32;
        raw.clamp(prev + 1, 3) as u8
    } else if prev > 0 && local_coord_m < lower_retreat_border {
        let raw = sag_kernel::math::floor_f32(
            (local_coord_m + CELL_HYSTERESIS_BAND_M + WORLD_CELL_HALF_M) / HOT_SUBCELL_SIZE_M,
        ) as i32;
        raw.clamp(0, prev - 1) as u8
    } else {
        prev as u8
    }
}

/// Computes the initial (stateless) `64m` sub-cell `[sx, sy, sz]` (`0..=3`) for `local_pos` in `[-128.0, +128.0)`.
#[inline]
pub fn compute_subcell_64m(local_pos: Vec3) -> [u8; 3] {
    let map_axis = |v: f32| -> u8 {
        sag_kernel::math::floor_f32((v + WORLD_CELL_HALF_M) / HOT_SUBCELL_SIZE_M)
            .clamp(0.0, 3.0) as u8
    };
    [
        map_axis(local_pos.x),
        map_axis(local_pos.y),
        map_axis(local_pos.z),
    ]
}

/// Deterministic spatial hash assigning a nominal `256m` `WorldCell` to `0..total_nodes`.
#[inline]
pub fn default_owner_for_cell(cell: [i32; 3], total_nodes: u16) -> u16 {
    if total_nodes <= 1 {
        return 0;
    }
    // Contiguous/striped X-Z tiling so adjacent X cells (+X border at +128m) deterministically cross nodes!
    let hash = (cell[0] as i64)
        .wrapping_add((cell[2] as i64).wrapping_mul(3))
        .wrapping_add((cell[1] as i64).wrapping_mul(7))
        .rem_euclid(total_nodes as i64);
    hash as u16
}

/// Deterministic sub-owner assignment distributing `64m` hot-split octants across all `0..total_nodes`!
#[inline]
pub fn hot_split_owner_for_subcell(cell: [i32; 3], sub: [u8; 3], total_nodes: u16) -> u16 {
    if total_nodes <= 1 {
        return 0;
    }
    let base = default_owner_for_cell(cell, total_nodes) as u32;
    let quadrant_x = (sub[0] / 2) as u32; // 0 for [-128, 0), 1 for [0, +128)
    let quadrant_z = (sub[2] / 2) as u32; // 0 for [-128, 0), 1 for [0, +128)
    let idx = (base + quadrant_x + quadrant_z * 2) % (total_nodes as u32);
    idx as u16
}

/// Returns `true` if `cell_a` and `cell_b` lie within the `256m` 26-neighbor Boundary Ghost Halo (`|dc| <= 1`).
#[inline]
pub const fn cells_within_256m_halo(cell_a: [i32; 3], cell_b: [i32; 3]) -> bool {
    let dx = (cell_a[0] - cell_b[0]).abs();
    let dy = (cell_a[1] - cell_b[1]).abs();
    let dz = (cell_a[2] - cell_b[2]).abs();
    dx <= 1 && dy <= 1 && dz <= 1
}

/// Cluster-wide partition table & `AuthorityLeaseEpoch` fencing coordinator (`TDD-006` §2, §5, §7 Risk #1 & #2).
#[derive(Clone, Debug)]
pub struct MeshPartitionOrchestrator {
    total_nodes: u16,
    next_lease_epoch: AuthorityLeaseEpoch,
    cells: BTreeMap<[i32; 3], CellPartitionState>,
    entity_zones: BTreeMap<NetEntityId, (MeshZoneKey, AuthorityLeaseEpoch)>,
    containers: BTreeMap<NetEntityId, ObjectContainerLease>,
    entity_in_container: BTreeMap<NetEntityId, NetEntityId>,
    pub hot_split_cpu_threshold_ms: f32,
    pub hot_split_entity_threshold: u32,
    pub merge_cooldown_ticks: u32,
    total_hot_splits_triggered: u64,
    total_hot_merges_triggered: u64,
}

impl MeshPartitionOrchestrator {
    pub fn new(total_nodes: u16) -> Self {
        Self {
            total_nodes: total_nodes.max(1),
            next_lease_epoch: 1,
            cells: BTreeMap::new(),
            entity_zones: BTreeMap::new(),
            containers: BTreeMap::new(),
            entity_in_container: BTreeMap::new(),
            hot_split_cpu_threshold_ms: DEFAULT_HOT_SPLIT_CPU_THRESHOLD_MS,
            hot_split_entity_threshold: DEFAULT_HOT_SPLIT_ENTITY_THRESHOLD,
            merge_cooldown_ticks: 180,
            total_hot_splits_triggered: 0,
            total_hot_merges_triggered: 0,
        }
    }

    #[inline]
    pub const fn total_nodes(&self) -> u16 {
        self.total_nodes
    }

    #[inline]
    pub const fn total_hot_splits_triggered(&self) -> u64 {
        self.total_hot_splits_triggered
    }

    #[inline]
    pub const fn total_hot_merges_triggered(&self) -> u64 {
        self.total_hot_merges_triggered
    }

    #[inline]
    pub fn allocate_next_epoch(&mut self) -> AuthorityLeaseEpoch {
        self.next_lease_epoch += 1;
        self.next_lease_epoch
    }

    fn ensure_cell(&mut self, cell: [i32; 3]) -> &mut CellPartitionState {
        let total = self.total_nodes;
        self.cells.entry(cell).or_insert_with(|| CellPartitionState {
            owner_node: default_owner_for_cell(cell, total),
            epoch: 1,
            is_hot_split: false,
            sub_owners: BTreeMap::new(),
            last_entity_count: 0,
            last_halo_count: 0,
            last_cpu_ms: 0.0,
            cool_ticks: 0,
        })
    }

    /// Registers a Nested Object-Container (`Starship`, `TrainCar`, `DungeonInstance`) bound to `owner_node`.
    pub fn register_object_container(
        &mut self,
        container_net_id: NetEntityId,
        owner_node: u16,
    ) -> AuthorityLeaseEpoch {
        let epoch = self.allocate_next_epoch();
        self.containers.insert(
            container_net_id,
            ObjectContainerLease {
                container_net_id,
                owner_node: owner_node % self.total_nodes,
                lease_epoch: epoch,
            },
        );
        epoch
    }

    /// Binds or unbinds an entity inside a Nested Object-Container (`None` returns entity to world-space grid).
    pub fn set_entity_container(
        &mut self,
        entity_net_id: NetEntityId,
        container_opt: Option<NetEntityId>,
    ) {
        if let Some(cid) = container_opt {
            self.entity_in_container.insert(entity_net_id, cid);
        } else {
            self.entity_in_container.remove(&entity_net_id);
        }
    }

    /// Returns `(owner_node, AuthorityLeaseEpoch, MeshZoneKey)` for a world-space cell/local position,
    /// respecting `8.0 m` spatial hysteresis, `64m` hot-cell octant splits, and Nested Object-Containers!
    pub fn resolve_entity_authority(
        &mut self,
        entity: NetEntityId,
        flat_world_pos: Vec3,
    ) -> (u16, AuthorityLeaseEpoch, MeshZoneKey, bool) {
        // 1. Nested Object-Container override (interior ship/station simulation never oscillates on world borders!)
        if let Some(&cid) = self.entity_in_container.get(&entity) {
            if let Some(&lease) = self.containers.get(&cid) {
                let prev = self.entity_zones.get(&entity).copied();
                let key = prev.map_or(MeshZoneKey::cell_256m([0, 0, 0]), |(k, _)| k);
                let changed = prev.is_some_and(|(_, ep)| ep != lease.lease_epoch);
                self.entity_zones.insert(entity, (key, lease.lease_epoch));
                return (lease.owner_node, lease.lease_epoch, key, changed);
            }
        }

        // 2. Apply `8.0 m` Schmitt-trigger hysteresis relative to the entity's previously assigned `256m` cell!
        let prev_entry = self.entity_zones.get(&entity).copied();
        let next_cell = if let Some((prev_key, _)) = prev_entry {
            resolve_hysteresis_cell_256m(prev_key.cell, flat_world_pos)
        } else {
            let wp = sag_world::WorldPos::from_vec3(flat_world_pos);
            wp.cell
        };

        let cell_center_x = (next_cell[0] as f32) * WORLD_CELL_SIZE_M;
        let cell_center_y = (next_cell[1] as f32) * WORLD_CELL_SIZE_M;
        let cell_center_z = (next_cell[2] as f32) * WORLD_CELL_SIZE_M;
        let local_in_cell = Vec3::new(
            flat_world_pos.x - cell_center_x,
            flat_world_pos.y - cell_center_y,
            flat_world_pos.z - cell_center_z,
        );

        let _ = self.ensure_cell(next_cell);
        let is_split = self.cells.get(&next_cell).is_some_and(|c| c.is_hot_split);

        let next_key = if is_split {
            let sub = if let Some((prev_key, _)) = prev_entry {
                if prev_key.cell == next_cell {
                    if let Some(ps) = prev_key.sub_octant_64m {
                        [
                            resolve_hysteresis_subcell_64m_axis(ps[0], local_in_cell.x),
                            resolve_hysteresis_subcell_64m_axis(ps[1], local_in_cell.y),
                            resolve_hysteresis_subcell_64m_axis(ps[2], local_in_cell.z),
                        ]
                    } else {
                        compute_subcell_64m(local_in_cell)
                    }
                } else {
                    compute_subcell_64m(local_in_cell)
                }
            } else {
                compute_subcell_64m(local_in_cell)
            };
            MeshZoneKey::sub_cell_64m(next_cell, sub)
        } else {
            MeshZoneKey::cell_256m(next_cell)
        };

        let (zone_owner, zone_base_epoch) = self.owner_and_epoch_of_zone(next_key);

        if let Some((prev_key, prev_ep)) = prev_entry {
            if prev_key == next_key {
                let effective_ep = prev_ep.max(zone_base_epoch);
                self.entity_zones.insert(entity, (next_key, effective_ep));
                return (zone_owner, effective_ep, next_key, false);
            }
            // Zone changed -> check whether the authoritative node changed; bump monotonic fencing epoch!
            let (prev_owner, _) = self.owner_and_epoch_of_zone(prev_key);
            if prev_owner != zone_owner {
                let new_ep = self.allocate_next_epoch().max(zone_base_epoch);
                self.entity_zones.insert(entity, (next_key, new_ep));
                return (zone_owner, new_ep, next_key, true);
            }
            let keep_ep = prev_ep.max(zone_base_epoch);
            self.entity_zones.insert(entity, (next_key, keep_ep));
            return (zone_owner, keep_ep, next_key, false);
        }

        self.entity_zones
            .insert(entity, (next_key, zone_base_epoch));
        (zone_owner, zone_base_epoch, next_key, false)
    }

    pub fn owner_and_epoch_of_zone(&mut self, zone: MeshZoneKey) -> (u16, AuthorityLeaseEpoch) {
        let total = self.total_nodes;
        let state = self.ensure_cell(zone.cell);
        if let Some(sub) = zone.sub_octant_64m {
            if let Some(&pair) = state.sub_owners.get(&sub) {
                return pair;
            }
        }
        let _ = total;
        (state.owner_node, state.epoch)
    }

    #[inline]
    pub fn authority_epoch_for_cell(&self, cell: [i32; 3]) -> AuthorityLeaseEpoch {
        self.cells.get(&cell).map_or(1, |c| c.epoch)
    }

    #[inline]
    pub fn is_cell_hot_split(&self, cell: [i32; 3]) -> bool {
        self.cells.get(&cell).is_some_and(|c| c.is_hot_split)
    }

    /// Synchronizes an authoritative `HotSplitLeaseUpdate` broadcast from `MeshGatewayRouter` onto
    /// a standalone `sag-server --mesh-worker` node's local partition table.
    pub fn apply_remote_hot_split_lease(
        &mut self,
        cell: [i32; 3],
        is_hot_split: bool,
        lease_epoch: AuthorityLeaseEpoch,
    ) {
        let total_nodes = self.total_nodes;
        self.next_lease_epoch = self.next_lease_epoch.max(lease_epoch);
        let _ = self.ensure_cell(cell);
        let mut sub_map = BTreeMap::new();
        if is_hot_split {
            for sx in 0..4u8 {
                for sy in 0..4u8 {
                    for sz in 0..4u8 {
                        let sub = [sx, sy, sz];
                        let sub_owner = hot_split_owner_for_subcell(cell, sub, total_nodes);
                        sub_map.insert(sub, (sub_owner, lease_epoch));
                    }
                }
            }
        }
        if let Some(st) = self.cells.get_mut(&cell) {
            if lease_epoch >= st.epoch {
                st.is_hot_split = is_hot_split;
                st.epoch = lease_epoch;
                st.sub_owners = sub_map;
                st.cool_ticks = 0;
            }
        }
    }

    /// Evaluates per-cell entity density & simulated CPU telemetry; dynamically triggers `64m` hot-cell
    /// octant sub-splitting when load exceeds threshold, or coalesces idle split cells after cooldown!
    pub fn report_cell_telemetry_and_rebalance(
        &mut self,
        cell: [i32; 3],
        entity_count: u32,
        halo_proxy_count: u32,
        cell_cpu_ms: f32,
    ) -> bool {
        let total_nodes = self.total_nodes;
        let _ = self.ensure_cell(cell);
        let should_split = total_nodes > 1
            && (cell_cpu_ms >= self.hot_split_cpu_threshold_ms
                || entity_count >= self.hot_split_entity_threshold);

        let cur_is_split = self.cells.get(&cell).unwrap().is_hot_split;
        if let Some(st) = self.cells.get_mut(&cell) {
            st.last_entity_count = entity_count;
            st.last_halo_count = halo_proxy_count;
            st.last_cpu_ms = cell_cpu_ms;
        }

        if should_split && !cur_is_split {
            let new_epoch = self.allocate_next_epoch();
            let mut sub_map = BTreeMap::new();
            for sx in 0..4u8 {
                for sy in 0..4u8 {
                    for sz in 0..4u8 {
                        let sub = [sx, sy, sz];
                        let sub_owner = hot_split_owner_for_subcell(cell, sub, total_nodes);
                        sub_map.insert(sub, (sub_owner, new_epoch));
                    }
                }
            }
            if let Some(st) = self.cells.get_mut(&cell) {
                st.is_hot_split = true;
                st.epoch = new_epoch;
                st.sub_owners = sub_map;
                st.cool_ticks = 0;
            }
            self.total_hot_splits_triggered += 1;
            return true;
        }

        if cur_is_split {
            let merge_ent_thresh = (self.hot_split_entity_threshold / 3).max(4);
            let is_cool = cell_cpu_ms < self.hot_split_cpu_threshold_ms * 0.35
                && entity_count <= merge_ent_thresh;
            let ready_to_merge = if let Some(st) = self.cells.get_mut(&cell) {
                if is_cool {
                    st.cool_ticks += 1;
                } else {
                    st.cool_ticks = 0;
                }
                st.cool_ticks >= self.merge_cooldown_ticks
            } else {
                false
            };
            if ready_to_merge {
                let merge_epoch = self.allocate_next_epoch();
                if let Some(st) = self.cells.get_mut(&cell) {
                    st.is_hot_split = false;
                    st.epoch = merge_epoch;
                    st.sub_owners.clear();
                    st.cool_ticks = 0;
                }
                self.total_hot_merges_triggered += 1;
                return true;
            }
        }
        false
    }

    /// Exports live `MeshZoneRecord`s for `sag-director`'s `ServerMeshInspector` (`F4`, `TDD-006` §6).
    pub fn export_zone_records(&self) -> (usize, usize, Vec<MeshZoneRecord>) {
        let mut active_256m = 0usize;
        let mut active_64m = 0usize;
        let mut out = Vec::new();

        for (&cell, st) in &self.cells {
            active_256m += 1;
            if st.is_hot_split {
                // Export the 4 primary ground-plane `64m` quadrants (`sy = 2` around `y = 0`) for clean inspector visibility
                for sx in 0..4u8 {
                    for sz in 0..4u8 {
                        let sub = [sx, 2, sz];
                        if let Some(&(owner, ep)) = st.sub_owners.get(&sub) {
                            active_64m += 1;
                            out.push(MeshZoneRecord {
                                cell,
                                sub_octant_64m: Some(sub),
                                owner_node: owner,
                                epoch: ep,
                                entity_count: st.last_entity_count.div_ceil(16),
                                halo_proxy_count: st.last_halo_count,
                                cell_cpu_ms: st.last_cpu_ms * 0.25,
                            });
                        }
                    }
                }
            } else {
                out.push(MeshZoneRecord {
                    cell,
                    sub_octant_64m: None,
                    owner_node: st.owner_node,
                    epoch: st.epoch,
                    entity_count: st.last_entity_count,
                    halo_proxy_count: st.last_halo_count,
                    cell_cpu_ms: st.last_cpu_ms,
                });
            }
        }
        (active_256m, active_64m, out)
    }
}
