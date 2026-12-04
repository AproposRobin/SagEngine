//! `256m` Cell-Relative Coordinates ([`WorldPos`]), HLOD cluster metadata, and asynchronous
//! [`WorldCell`] streaming (`TDD-001` §3, `TDD-004` §3.2).

use std::collections::BTreeMap;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use sag_kernel::math;
use serde::{Deserialize, Serialize};

use crate::entity::{EntityId, FLAG_PERSISTENT};
use crate::error::{WorldError, WorldResult};
use crate::manifest::EntityRecord;
use crate::world::World;

/// Edge length of a single spatial `WorldCell` in meters (`256.0 m`).
pub const WORLD_CELL_SIZE_M: f32 = 256.0;

/// Half-extent of a `WorldCell` (`[-128.0, 128.0) m` local offset).
pub const WORLD_CELL_HALF_M: f32 = 128.0;

/// Planetary-scale `256m` cell-relative coordinate (`< 15 nm` worst-case `f32` precision).
///
/// Single-arena levels sit seamlessly inside `cell = [0, 0, 0]`, while multi-kilometer open worlds
/// keep `local` normalized inside `[-128.0, 128.0)` across every axis!
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct WorldPos {
    pub cell: [i32; 3],
    pub local: [f32; 3],
}

impl WorldPos {
    #[inline]
    pub const fn new(cell: [i32; 3], local: [f32; 3]) -> Self {
        Self { cell, local }.normalized_const_approx()
    }

    /// Converts a flat single-zone `Vec3` into a normalized `WorldPos`.
    #[inline]
    pub fn from_vec3(pos: Vec3) -> Self {
        Self::from_f64([pos.x as f64, pos.y as f64, pos.z as f64])
    }

    /// Converts double-precision world-space meters `[x, y, z]` into a normalized `WorldPos`.
    #[inline]
    pub fn from_f64(world_m: [f64; 3]) -> Self {
        let mut cell = [0i32; 3];
        let mut local = [0.0f32; 3];
        for i in 0..3 {
            let v = if world_m[i].is_finite() { world_m[i] } else { 0.0 };
            let c = ((v + 128.0) / 256.0).floor();
            let ci = c.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            let rem = (v - (ci as f64) * 256.0) as f32;
            cell[i] = ci;
            local[i] = rem.clamp(-WORLD_CELL_HALF_M, WORLD_CELL_HALF_M - f32::EPSILON);
        }
        Self { cell, local }
    }

    /// Reconstructs double-precision world-space meters `[x, y, z]`.
    #[inline]
    pub fn to_f64(self) -> [f64; 3] {
        [
            (self.cell[0] as f64) * 256.0 + (self.local[0] as f64),
            (self.cell[1] as f64) * 256.0 + (self.local[1] as f64),
            (self.cell[2] as f64) * 256.0 + (self.local[2] as f64),
        ]
    }

    /// Reconstructs flat `Vec3` around world `(0, 0, 0)` (exact within `±4 km`, use `relative_to_cell` for RTE).
    #[inline]
    pub fn to_vec3(self) -> Vec3 {
        Vec3::new(
            (self.cell[0] as f32) * WORLD_CELL_SIZE_M + self.local[0],
            (self.cell[1] as f32) * WORLD_CELL_SIZE_M + self.local[1],
            (self.cell[2] as f32) * WORLD_CELL_SIZE_M + self.local[2],
        )
    }

    /// Normalizes `self.local` strictly into `[-128.0, 128.0) m`, carrying integer cell crossings into `self.cell`.
    #[inline]
    pub fn normalize(mut self) -> Self {
        for i in 0..3 {
            let l = if self.local[i].is_finite() {
                self.local[i]
            } else {
                0.0
            };
            if !(-WORLD_CELL_HALF_M..WORLD_CELL_HALF_M).contains(&l) {
                let delta_cell = math::floor_f32((l + WORLD_CELL_HALF_M) / WORLD_CELL_SIZE_M) as i32;
                self.cell[i] = self.cell[i].saturating_add(delta_cell);
                self.local[i] = l - (delta_cell as f32) * WORLD_CELL_SIZE_M;
                if self.local[i] >= WORLD_CELL_HALF_M {
                    self.cell[i] = self.cell[i].saturating_add(1);
                    self.local[i] -= WORLD_CELL_SIZE_M;
                } else if self.local[i] < -WORLD_CELL_HALF_M {
                    self.cell[i] = self.cell[i].saturating_sub(1);
                    self.local[i] += WORLD_CELL_SIZE_M;
                }
            } else {
                self.local[i] = math::canonicalize_f32(l);
            }
        }
        self
    }

    /// Translates by `delta_m` meters and re-normalizes across `256m` cell boundaries seamlessly.
    #[inline]
    pub fn translate(mut self, delta_m: Vec3) -> Self {
        self.local[0] += delta_m.x;
        self.local[1] += delta_m.y;
        self.local[2] += delta_m.z;
        self.normalize()
    }

    /// Computes Camera-Relative (`RTE`) or Physics-Island-Relative `f32` offset from `(origin_cell, origin_local)`.
    #[inline]
    pub fn relative_to(self, origin: WorldPos) -> Vec3 {
        let dcx = (self.cell[0] as i64 - origin.cell[0] as i64) as f32 * WORLD_CELL_SIZE_M;
        let dcy = (self.cell[1] as i64 - origin.cell[1] as i64) as f32 * WORLD_CELL_SIZE_M;
        let dcz = (self.cell[2] as i64 - origin.cell[2] as i64) as f32 * WORLD_CELL_SIZE_M;
        Vec3::new(
            dcx + (self.local[0] - origin.local[0]),
            dcy + (self.local[1] - origin.local[1]),
            dcz + (self.local[2] - origin.local[2]),
        )
    }

    /// Computes offset in `f32` meters relative to the center of `origin_cell`.
    #[inline]
    pub fn relative_to_cell(self, origin_cell: [i32; 3]) -> Vec3 {
        self.relative_to(Self {
            cell: origin_cell,
            local: [0.0; 3],
        })
    }

    #[inline]
    pub fn distance_squared(self, other: Self) -> f32 {
        self.relative_to(other).length_squared()
    }

    const fn normalized_const_approx(mut self) -> Self {
        let mut i = 0;
        while i < 3 {
            let mut l = self.local[i];
            if !l.is_finite() {
                l = 0.0;
            }
            while l >= WORLD_CELL_HALF_M {
                l -= WORLD_CELL_SIZE_M;
                self.cell[i] = self.cell[i].saturating_add(1);
            }
            while l < -WORLD_CELL_HALF_M {
                l += WORLD_CELL_SIZE_M;
                self.cell[i] = self.cell[i].saturating_sub(1);
            }
            if l == 0.0 {
                l = 0.0;
            }
            self.local[i] = l;
            i += 1;
        }
        self
    }
}

/// 2D horizontal `(cx, cz)` cell coordinate for `world/levels/<id>/cells/cell_<x>_<z>.ron`.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default, Serialize, Deserialize)]
pub struct CellCoord2D {
    pub cx: i32,
    pub cz: i32,
}

impl CellCoord2D {
    #[inline]
    pub const fn new(cx: i32, cz: i32) -> Self {
        Self { cx, cz }
    }

    pub fn filename(self) -> String {
        format!("cell_{}_{}.ron", self.cx, self.cz)
    }
}

/// Baked distant Hierarchical LOD (`HLOD`) proxy cluster for unloaded far cells (`TDD-004` / `TDD-005`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HlodClusterProxy {
    pub cell: CellCoord2D,
    pub proxy_mesh_slot: String,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub draw_distance_m: f32,
}

/// On-disk spatial cell manifest (`world/levels/<id>/cells/cell_<x>_<z>.ron`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorldCellManifest {
    pub format_version: u32,
    pub cell: CellCoord2D,
    #[serde(default)]
    pub hlod_proxy: Option<HlodClusterProxy>,
    pub entities: Vec<EntityRecord>,
}

/// Off-thread parsed cell payload ready to attach at Stage 1 (`BusAndNetIngest`) in `<= 0.10 ms`.
#[derive(Clone, Debug)]
pub struct PreparedCellTicket {
    pub manifest: WorldCellManifest,
}

impl PreparedCellTicket {
    /// Parses a `cell_<x>_<z>.ron` file off-thread into a ready-to-link [`PreparedCellTicket`].
    pub fn load_ron_file(path: &Path) -> WorldResult<Self> {
        let raw = std::fs::read_to_string(path)?;
        let manifest: WorldCellManifest = ron::from_str(&raw)?;
        Ok(Self { manifest })
    }

    pub fn from_manifest(manifest: WorldCellManifest) -> Self {
        Self { manifest }
    }
}

/// Deterministic `256m x 256m` `WorldCell` streaming controller (`partition` slots `2..=254`).
#[derive(Clone, Debug, Default)]
pub struct WorldCellStreamer {
    loaded_cells: BTreeMap<CellCoord2D, (u8, Vec<EntityId>)>,
    free_partitions: Vec<u8>,
    next_partition: u8,
}

impl WorldCellStreamer {
    pub fn new() -> Self {
        Self {
            loaded_cells: BTreeMap::new(),
            free_partitions: Vec::new(),
            next_partition: 2, // 0 = Editor, 1 = Server dynamic, 2..=254 = streamed cells, 255 = client local
        }
    }

    #[inline]
    pub fn is_loaded(&self, cell: CellCoord2D) -> bool {
        self.loaded_cells.contains_key(&cell)
    }

    #[inline]
    pub fn loaded_cell_count(&self) -> usize {
        self.loaded_cells.len()
    }

    /// Attaches a pre-parsed [`PreparedCellTicket`] into `world` at `BusAndNetIngest` (`<= 0.10 ms`).
    pub fn attach_ready_cell(
        &mut self,
        world: &mut World,
        ticket: PreparedCellTicket,
    ) -> WorldResult<Vec<EntityId>> {
        let cell = ticket.manifest.cell;
        if let Some((_, existing)) = self.loaded_cells.get(&cell) {
            return Ok(existing.clone());
        }

        let partition = if let Some(p) = self.free_partitions.pop() {
            p
        } else {
            if self.next_partition == 255 {
                return Err(WorldError::InvalidOperation(
                    "all 253 WorldCell streaming partition slots (2..=254) are occupied".into(),
                ));
            }
            let p = self.next_partition;
            self.next_partition += 1;
            p
        };

        let mut spawned_ids = Vec::with_capacity(ticket.manifest.entities.len());
        let mut id_remap: BTreeMap<EntityId, EntityId> = BTreeMap::new();

        let is_legacy_v1 = ticket.manifest.format_version <= 1;
        let mut spawn_err: Option<WorldError> = None;

        for rec in &ticket.manifest.entities {
            if rec.id.is_invalid() {
                spawn_err = Some(WorldError::InvalidOperation(
                    "cannot attach EntityId::INVALID from WorldCellManifest".into(),
                ));
                break;
            }
            let legacy_flags = if is_legacy_v1 {
                ((rec.id.raw() >> 60) & 0x0F) as u16
            } else {
                0
            };
            let flags = rec.flags_u16.unwrap_or(0) | legacy_flags | u16::from(FLAG_PERSISTENT);
            let eid = world.spawn_v2(partition, flags);
            spawned_ids.push(eid);
            id_remap.insert(rec.id, eid);
            if is_legacy_v1 {
                id_remap.insert(EntityId(rec.id.raw() & !(0x0Fu64 << 60)), eid);
            }

            let step_res: WorldResult<()> = (|| {
                if let Some(lt) = rec.local_transform {
                    world.set_local_transform(eid, lt)?;
                    let wp = rec.world_pos.unwrap_or(WorldPos {
                        cell: [cell.cx, 0, cell.cz],
                        local: lt.position.to_array(),
                    });
                    world.set_world_pos(eid, wp.normalize())?;
                } else if let Some(wp) = rec.world_pos {
                    world.set_world_pos(eid, wp.normalize())?;
                }
                if let Some(gt) = rec.global_transform {
                    world.set_global_transform(eid, gt)?;
                }
                if let Some(v) = rec.velocity {
                    world.set_velocity(eid, v)?;
                }
                if let Some(h) = rec.health {
                    world.set_health(eid, h)?;
                }
                if let Some(d) = rec.dash_state {
                    world.set_dash_state(eid, d)?;
                }
                if let Some(pc) = rec.player_controlled {
                    world.set_player_controlled(eid, pc)?;
                }
                if let Some(pb) = rec.physics_body {
                    world.set_physics_body(eid, pb)?;
                }
                if let Some(ref sm) = rec.semantic_meta {
                    world.set_semantic_meta(eid, sm.clone())?;
                }
                for tag in &rec.tags {
                    world.add_tag(eid, tag.clone())?;
                }
                Ok(())
            })();

            if let Err(e) = step_res {
                spawn_err = Some(e);
                break;
            }
        }

        if spawn_err.is_none() {
            world.begin_hierarchy_batch();
            for (idx, rec) in ticket.manifest.entities.iter().enumerate() {
                let child_eid = spawned_ids[idx];
                if let Some(old_parent) = rec.parent {
                    let mapped_parent = id_remap.get(&old_parent).copied().or_else(|| {
                        is_legacy_v1
                            .then(|| {
                                id_remap
                                    .get(&EntityId(old_parent.raw() & !(0x0Fu64 << 60)))
                                    .copied()
                            })
                            .flatten()
                    });
                    if let Some(new_parent) = mapped_parent {
                        let sock = rec.parent_socket.unwrap_or(crate::entity::SocketHash::NONE);
                        if let Err(e) = world.set_parent_with_socket(child_eid, new_parent, sock) {
                            spawn_err = Some(e);
                            break;
                        }
                    }
                }
                for rel in &rec.relations {
                    let dst = id_remap
                        .get(&rel.target)
                        .copied()
                        .or_else(|| {
                            is_legacy_v1
                                .then(|| {
                                    id_remap
                                        .get(&EntityId(rel.target.raw() & !(0x0Fu64 << 60)))
                                        .copied()
                                })
                                .flatten()
                        })
                        .unwrap_or(rel.target);
                    if world.is_alive(dst) {
                        if let Err(e) = world.add_relation(child_eid, rel.kind.clone(), dst) {
                            spawn_err = Some(e);
                            break;
                        }
                    }
                }
                if spawn_err.is_some() {
                    break;
                }
            }
            world.end_hierarchy_batch();
        }

        if let Some(err) = spawn_err {
            for id in spawned_ids {
                world.despawn(id);
            }
            self.free_partitions.push(partition);
            return Err(err);
        }

        self.loaded_cells.insert(cell, (partition, spawned_ids.clone()));
        Ok(spawned_ids)
    }

    /// Unloads a streamed `WorldCell`, despawning its entities and recycling its partition slot.
    pub fn unload_cell(&mut self, world: &mut World, cell: CellCoord2D) -> usize {
        let Some((partition, ids)) = self.loaded_cells.remove(&cell) else {
            return 0;
        };
        let mut removed = 0usize;
        for id in ids {
            if world.despawn(id) {
                removed += 1;
            }
        }
        self.free_partitions.push(partition);
        removed
    }
}
