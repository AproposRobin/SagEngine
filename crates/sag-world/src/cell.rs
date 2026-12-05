//! `256m` Cell-Relative Coordinates ([`WorldPos`]), HLOD cluster metadata, and asynchronous
//! [`WorldCell`] streaming (`TDD-001` §3, `TDD-004` §3.2).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use bytemuck::{Pod, Zeroable};
use crossbeam_channel::{Receiver, Sender};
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

/// Voxel-Nanite distant canopy vista descriptor attached to an [`HlodClusterProxy`] (`TDD-005` / `TDD-007`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VoxelVistaSpec {
    #[serde(default)]
    pub tree_archetype_id: Option<String>,
    #[serde(default)]
    pub tree_count_estimate: u32,
    #[serde(default)]
    pub canopy_density: f32,
    #[serde(default)]
    pub canopy_height_range_m: [f32; 2],
    #[serde(default)]
    pub deterministic_seed: u64,
}

/// Baked distant Hierarchical LOD (`HLOD`) proxy cluster + Voxel-Nanite vista handoff for unloaded far cells (`TDD-004` / `TDD-005`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HlodClusterProxy {
    pub cell: CellCoord2D,
    pub proxy_mesh_slot: String,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub draw_distance_m: f32,
    #[serde(default)]
    pub voxel_vista: Option<VoxelVistaSpec>,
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

    /// Returns an iterator over all currently loaded `(CellCoord2D, partition)` pairs.
    pub fn loaded_cells(&self) -> impl Iterator<Item = (CellCoord2D, u8)> + '_ {
        self.loaded_cells.iter().map(|(&c, &(p, _))| (c, p))
    }

    /// Evaluates streaming residency around 1..N viewer [`WorldPos`] origins (Multi-PIE safe!),
    /// enforcing load/unload hysteresis (`unload_radius_cells > load_radius_cells`), attaching up to
    /// `policy.max_attaches_per_tick` ready tickets from `async_loader`, unloading out-of-range cells,
    /// and returning mutually-exclusive [`ActiveVistaCell`] HLOD + Voxel-Nanite vista records for
    /// unloaded distant cells (`0` double-draw between live ECS entities and HLOD proxies!).
    pub fn step_streaming(
        &mut self,
        world: &mut World,
        viewers: &[WorldPos],
        policy: WorldCellStreamingPolicy,
        cell_catalog: &BTreeMap<CellCoord2D, HlodClusterProxy>,
        cells_dir: Option<&Path>,
        mut async_loader: Option<&mut AsyncWorldCellLoader>,
    ) -> CellStreamingReport {
        let load_r = policy.load_radius_cells.max(0);
        let unload_r = policy.unload_radius_cells.max(load_r + 1);
        let vista_r = policy.hlod_vista_radius_cells.max(unload_r);
        let max_attach = policy.max_attaches_per_tick.max(1);

        let viewer_cells: Vec<CellCoord2D> = if viewers.is_empty() {
            vec![CellCoord2D::new(0, 0)]
        } else {
            viewers
                .iter()
                .map(|vp| {
                    let n = vp.normalize();
                    CellCoord2D::new(n.cell[0], n.cell[2])
                })
                .collect()
        };

        let min_chebyshev = |c: CellCoord2D| -> i32 {
            viewer_cells
                .iter()
                .map(|vc| (c.cx - vc.cx).abs().max((c.cz - vc.cz).abs()))
                .min()
                .unwrap_or(i32::MAX)
        };

        let min_dist_m = |c: CellCoord2D| -> f32 {
            let cell_center = WorldPos {
                cell: [c.cx, 0, c.cz],
                local: [0.0; 3],
            };
            if viewers.is_empty() {
                let d = Vec3::new(
                    (c.cx as f32) * WORLD_CELL_SIZE_M,
                    0.0,
                    (c.cz as f32) * WORLD_CELL_SIZE_M,
                );
                math::sqrt_f32(d.length_squared())
            } else {
                viewers
                    .iter()
                    .map(|vp| {
                        let rel = cell_center.relative_to(*vp);
                        math::sqrt_f32(rel.x * rel.x + rel.z * rel.z)
                    })
                    .fold(f32::INFINITY, f32::min)
            }
        };

        let mut report = CellStreamingReport::default();

        // 1. Drain ready async cell tickets (if within unload_r; discard stale tickets cleanly).
        if let Some(loader) = async_loader.as_deref_mut() {
            for res in loader.drain_ready_tickets(max_attach) {
                match res {
                    Ok(ticket) => {
                        let cell = ticket.manifest.cell;
                        if min_chebyshev(cell) <= unload_r
                            && self.attach_ready_cell(world, ticket).is_ok()
                        {
                            report.attached_cells.push(cell);
                        }
                    }
                    Err((cell, err)) => {
                        report.failed_cells.push((cell, err));
                    }
                }
            }
        }

        // 2. Unload loaded cells strictly beyond `unload_r` of ALL active viewers (hysteresis guard!).
        let candidates_unload: Vec<CellCoord2D> = self
            .loaded_cells
            .keys()
            .copied()
            .filter(|&c| min_chebyshev(c) > unload_r)
            .collect();
        for c in candidates_unload {
            self.unload_cell(world, c);
            report.unloaded_cells.push(c);
        }

        // 3. Enqueue missing cells within `load_r` that exist on disk or in `cell_catalog`.
        let mut desired: BTreeSet<CellCoord2D> = BTreeSet::new();
        for vc in &viewer_cells {
            for dz in -load_r..=load_r {
                for dx in -load_r..=load_r {
                    desired.insert(CellCoord2D::new(vc.cx.saturating_add(dx), vc.cz.saturating_add(dz)));
                }
            }
        }
        for cell in desired {
            if self.is_loaded(cell) {
                continue;
            }
            if let (Some(dir), Some(loader)) = (cells_dir, async_loader.as_deref_mut()) {
                if !loader.is_in_flight(cell) {
                    let path = dir.join(cell.filename());
                    if path.is_file() && loader.request_load(cell, path) {
                        report.requested_loads.push(cell);
                    }
                }
            }
        }

        // 4. Emit mutually-exclusive HLOD + Voxel-Nanite Vista handoff records for UNLOADED distant cells!
        let handoff_start_m = (load_r as f32 + 0.5) * WORLD_CELL_SIZE_M;
        let handoff_span_m = WORLD_CELL_SIZE_M * 0.5;
        for (&cell, hlod) in cell_catalog {
            if self.is_loaded(cell) {
                continue;
            }
            let cheb = min_chebyshev(cell);
            if cheb > vista_r {
                continue;
            }
            let dist_m = min_dist_m(cell);
            if dist_m > hlod.draw_distance_m.max(WORLD_CELL_SIZE_M) {
                continue;
            }
            let crossfade_alpha = ((dist_m - handoff_start_m) / handoff_span_m).clamp(0.15, 1.0);
            report.active_vista_cells.push(ActiveVistaCell {
                cell,
                hlod: hlod.clone(),
                distance_m: dist_m,
                crossfade_alpha,
            });
        }

        report
    }
}

/// Hysteresis-guarded `256m` `WorldCell` streaming radii (`TDD-004` / `TDD-005`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldCellStreamingPolicy {
    pub load_radius_cells: i32,
    pub unload_radius_cells: i32,
    pub hlod_vista_radius_cells: i32,
    pub max_attaches_per_tick: usize,
}

impl Default for WorldCellStreamingPolicy {
    fn default() -> Self {
        Self {
            load_radius_cells: 2,
            unload_radius_cells: 3,
            hlod_vista_radius_cells: 10,
            max_attaches_per_tick: 4,
        }
    }
}

/// Active distant HLOD + Voxel-Nanite vista cell handed off to `sag-render` (`0` overlap with loaded cells).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveVistaCell {
    pub cell: CellCoord2D,
    pub hlod: HlodClusterProxy,
    pub distance_m: f32,
    pub crossfade_alpha: f32,
}

/// Per-tick telemetry & vista handoff output from [`WorldCellStreamer::step_streaming`].
#[derive(Clone, Debug, Default)]
pub struct CellStreamingReport {
    pub requested_loads: Vec<CellCoord2D>,
    pub attached_cells: Vec<CellCoord2D>,
    pub unloaded_cells: Vec<CellCoord2D>,
    pub failed_cells: Vec<(CellCoord2D, String)>,
    pub active_vista_cells: Vec<ActiveVistaCell>,
}

/// Non-blocking off-thread `cell_<x>_<z>.ron` reader delivering [`PreparedCellTicket`]s to Stage 1 (`BusAndNetIngest`).
pub struct AsyncWorldCellLoader {
    req_tx: Sender<(CellCoord2D, PathBuf)>,
    res_rx: Receiver<Result<PreparedCellTicket, (CellCoord2D, String)>>,
    in_flight: BTreeSet<CellCoord2D>,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Default for AsyncWorldCellLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncWorldCellLoader {
    pub fn new() -> Self {
        let (req_tx, req_rx) = crossbeam_channel::bounded::<(CellCoord2D, PathBuf)>(256);
        let (res_tx, res_rx) =
            crossbeam_channel::bounded::<Result<PreparedCellTicket, (CellCoord2D, String)>>(256);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_w = Arc::clone(&shutdown);
        let worker = thread::Builder::new()
            .name("sag-cell-streamer".into())
            .spawn(move || {
                while !shutdown_w.load(Ordering::Relaxed) {
                    match req_rx.recv_timeout(std::time::Duration::from_millis(20)) {
                        Ok((cell, path)) => {
                            let res = PreparedCellTicket::load_ron_file(&path).map_err(|e| (cell, e.to_string()));
                            let _ = res_tx.send(res);
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .ok();
        Self {
            req_tx,
            res_rx,
            in_flight: BTreeSet::new(),
            shutdown,
            worker,
        }
    }

    #[inline]
    pub fn is_in_flight(&self, cell: CellCoord2D) -> bool {
        self.in_flight.contains(&cell)
    }

    pub fn request_load(&mut self, cell: CellCoord2D, path: PathBuf) -> bool {
        if self.in_flight.contains(&cell) {
            return false;
        }
        if self.req_tx.try_send((cell, path)).is_ok() {
            self.in_flight.insert(cell);
            true
        } else {
            false
        }
    }

    pub fn drain_ready_tickets(
        &mut self,
        max_count: usize,
    ) -> Vec<Result<PreparedCellTicket, (CellCoord2D, String)>> {
        let mut out = Vec::new();
        while out.len() < max_count {
            let Ok(item) = self.res_rx.try_recv() else {
                break;
            };
            match &item {
                Ok(t) => {
                    self.in_flight.remove(&t.manifest.cell);
                }
                Err((c, _)) => {
                    self.in_flight.remove(c);
                }
            }
            out.push(item);
        }
        out
    }
}

impl Drop for AsyncWorldCellLoader {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let (dummy_tx, _) = crossbeam_channel::bounded(1);
        self.req_tx = dummy_tx;
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
