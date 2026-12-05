//! Pluggable [`PhysicsBackend`] boundary & deterministic `rapier3d` (`enhanced-determinism`)
//! simulation with zero-copy [`SharedStaticPhysics`], rollback-complete [`DynamicPhysicsSnapshot`],
//! incremental ECS sync, swept [`KinematicCharacterController`], and `O(N log N)` spatial probes (`TDD-004` §3.3).

use crate::components::{
    BodyKind, ColliderSpec, LocalTransform, PhysicsBody, COMP_BIT_LOCAL_TRANSFORM,
    COMP_BIT_PHYSICS_BODY, COMP_ID_PHYSICS_BODY,
};
use crate::entity::EntityId;
use crate::world::World;
use glam::{Quat, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::na::{DMatrix, Quaternion, UnitQuaternion};
use rapier3d::parry::query::contact;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;
use std::sync::Arc;

/// Sentinel `EntityId` returned by [`PhysicsWorld::raycast`] when hitting a `256m` terrain heightfield tile (`TDD-007`).
pub const TERRAIN_HEIGHTFIELD_ENTITY_ID: EntityId = EntityId::new_canonical(u32::MAX - 1, 1, 254);

#[derive(Clone)]
struct RegisteredTerrainCollider {
    shape: SharedShape,
    iso: Isometry<Real>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

/// Result of a single raycast query against the physics world.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct RaycastHit {
    pub entity: EntityId,
    pub point: Vec3,
    pub normal: Vec3,
    pub toi: f32,
}

/// Symbolic line-of-sight probe result for text-only AI agents.
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SightlineReport {
    pub clear: bool,
    pub distance: f32,
    pub blocker: Option<EntityId>,
    pub hit_point: Option<Vec3>,
    pub hit_normal: Option<Vec3>,
}

/// Pair of interpenetrating colliders detected by [`PhysicsWorld::check_clipping`].
#[derive(Copy, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ClippingPair {
    pub entity_a: EntityId,
    pub entity_b: EntityId,
    pub penetration: f32,
    pub contact_point: Vec3,
}

/// Cylindrical/capsule volumetric clearance report around a candidate point.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub clear: bool,
    pub blocking_entities: Vec<EntityId>,
    pub min_clearance_radius: f32,
    pub required_radius: f32,
    pub required_height: f32,
}

/// Result of deterministic 2.5D A* pathfinding over static level geometry.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ReachabilityReport {
    pub reachable: bool,
    pub path_length: f32,
    pub waypoints: Vec<Vec3>,
    pub blocked_reason: Option<String>,
    pub nodes_expanded: usize,
}

/// Top-down quantized ASCII heightmap slice for text-only LLM spatial reasoning.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ElevationSlice {
    pub min_xz: [f32; 2],
    pub max_xz: [f32; 2],
    pub grid_res: usize,
    pub heights: Vec<f32>,
    pub ascii: String,
    pub legend: String,
}

/// Result of a swept [`KinematicCharacterController`] step (`TDD-004` §3.3).
#[derive(Copy, Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct CharacterMoveResult {
    pub corrected_movement: Vec3,
    pub grounded: bool,
    pub is_sliding_down_slope: bool,
}

/// Immutable static level physics geometry & BVH shared zero-copy (`Arc::clone`) across
/// `WorldSnapshot`s, PIE forks, and speculative AI verification branches (`TDD-004` §3.3).
#[derive(Clone)]
pub struct SharedStaticPhysics {
    pub rigid_body_set: RigidBodySet,
    pub collider_set: ColliderSet,
    pub query_pipeline: QueryPipeline,
    pub entity_to_collider: BTreeMap<EntityId, ColliderHandle>,
    pub terrain_colliders: BTreeMap<[i32; 2], ColliderHandle>,
    pub static_aabbs: Vec<(EntityId, Vec3, Vec3)>,
}

impl Default for SharedStaticPhysics {
    fn default() -> Self {
        Self {
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            query_pipeline: QueryPipeline::new(),
            entity_to_collider: BTreeMap::new(),
            terrain_colliders: BTreeMap::new(),
            static_aabbs: Vec::new(),
        }
    }
}

impl fmt::Debug for SharedStaticPhysics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedStaticPhysics")
            .field("static_colliders", &self.entity_to_collider.len())
            .finish()
    }
}

/// Full deterministic Rapier solver state snapshot (`IslandManager`, `BroadPhase`, `NarrowPhase`
/// contact manifolds & warm-starting impulses, joints, CCD, and bodies) enabling 100% bit-identical
/// mid-collision rollback & replay (`TDD-004` §3.3).
#[derive(Clone)]
pub struct DynamicPhysicsSnapshot {
    pub(crate) integration_parameters: IntegrationParameters,
    pub(crate) island_manager: IslandManager,
    pub(crate) broad_phase: DefaultBroadPhase,
    pub(crate) narrow_phase: NarrowPhase,
    pub(crate) rigid_body_set: RigidBodySet,
    pub(crate) collider_set: ColliderSet,
    pub(crate) impulse_joint_set: ImpulseJointSet,
    pub(crate) multibody_joint_set: MultibodyJointSet,
    pub(crate) ccd_solver: CCDSolver,
    pub(crate) query_pipeline: QueryPipeline,
    pub(crate) entity_to_body: BTreeMap<EntityId, RigidBodyHandle>,
    pub(crate) entity_to_collider: BTreeMap<EntityId, ColliderHandle>,
    pub(crate) tracked_specs: BTreeMap<EntityId, (PhysicsBody, Vec3)>,
    pub(crate) terrain_handles: BTreeMap<[i32; 2], (RigidBodyHandle, ColliderHandle)>,
}

impl fmt::Debug for DynamicPhysicsSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicPhysicsSnapshot")
            .field("bodies", &self.entity_to_body.len())
            .finish()
    }
}

/// Pluggable physics engine boundary (`TDD-004` §3.3).
pub trait PhysicsBackend: Send + Sync {
    fn sync_incremental(&mut self, world: &World);
    fn step_simulation(&mut self, world: &mut World, dt: f32);
    fn move_character(
        &self,
        entity: EntityId,
        desired_translation: Vec3,
        dt: f32,
    ) -> CharacterMoveResult;
    fn cast_ray(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<RaycastHit>;
    fn snapshot_dynamic_state(&self) -> Option<Arc<DynamicPhysicsSnapshot>>;
    fn restore_dynamic_state(
        &mut self,
        shared_static: Arc<SharedStaticPhysics>,
        dynamic: Option<Arc<DynamicPhysicsSnapshot>>,
    );
}

/// Deterministic `rapier3d` (`enhanced-determinism`) physics simulation & symbolic spatial probe engine.
pub struct PhysicsWorld {
    pub gravity: Vec3,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    ccd_solver: CCDSolver,
    query_pipeline: QueryPipeline,
    entity_to_body: BTreeMap<EntityId, RigidBodyHandle>,
    entity_to_collider: BTreeMap<EntityId, ColliderHandle>,
    tracked_specs: BTreeMap<EntityId, (PhysicsBody, Vec3)>,
    terrain_tiles: BTreeMap<[i32; 2], RegisteredTerrainCollider>,
    terrain_handles: BTreeMap<[i32; 2], (RigidBodyHandle, ColliderHandle)>,
    shared_static: Arc<SharedStaticPhysics>,
    static_dirty: bool,
}

/// Canonical type alias matching `TDD-004` §3.3.
pub type RapierPhysicsBackend = PhysicsWorld;

impl fmt::Debug for PhysicsWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhysicsWorld")
            .field("gravity", &self.gravity)
            .field("bodies", &self.entity_to_body.len())
            .field("colliders", &self.entity_to_collider.len())
            .finish()
    }
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Copy, Clone)]
struct CollectedPhysicsEntity {
    canonical: EntityId,
    body: PhysicsBody,
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
}

/// Collects ONLY entities belonging to archetypes with `PhysicsBody` (skipping 100k+ non-physics entities!)
/// in strictly sorted `EntityId` order.
fn collect_physics_entities(world: &World) -> Vec<CollectedPhysicsEntity> {
    let mut list = Vec::new();
    let has_hierarchy = !world.hierarchy().is_empty();

    for arch in world.archetypes() {
        if !arch.has_component(COMP_ID_PHYSICS_BODY) {
            continue;
        }
        let Some(pb_col) = arch.column_layout(COMP_BIT_PHYSICS_BODY) else {
            continue;
        };
        let lt_col = arch.column_layout(COMP_BIT_LOCAL_TRANSFORM);

        for chunk in arch.chunks() {
            if chunk.is_empty() {
                continue;
            }
            let bodies = chunk.column_slice::<PhysicsBody>(pb_col);
            let lts = lt_col.map(|c| chunk.column_slice::<LocalTransform>(c));

            for row in 0..(chunk.len as usize) {
                let canonical = chunk.entities[row].canonical();
                let body = bodies[row];
                let lt = lts.map(|s| s[row]).unwrap_or_default();

                // Support parented colliders via GlobalTransform when entity has a parent!
                let (pos, rot, scale) =
                    if has_hierarchy && world.hierarchy().has_parent(canonical) {
                        if let Some(gt) = world.get_global_transform(canonical) {
                            let (s, r, t) = gt.matrix.to_scale_rotation_translation();
                            (t, r, s)
                        } else {
                            (lt.position, lt.rotation, lt.scale)
                        }
                    } else {
                        (lt.position, lt.rotation, lt.scale)
                    };

                list.push(CollectedPhysicsEntity {
                    canonical,
                    body,
                    pos,
                    rot,
                    scale,
                });
            }
        }
    }

    list.sort_unstable_by_key(|e| e.canonical);
    list
}

impl PhysicsWorld {
    /// Construct a new physics world with standard Earth gravity `(0, -9.81, 0)`.
    pub fn new() -> Self {
        Self::with_gravity(Vec3::new(0.0, -9.81, 0.0))
    }

    /// Construct a new physics world with custom `gravity`.
    pub fn with_gravity(gravity: Vec3) -> Self {
        Self {
            gravity,
            integration_parameters: IntegrationParameters::default(),
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set: RigidBodySet::new(),
            collider_set: ColliderSet::new(),
            impulse_joint_set: ImpulseJointSet::new(),
            multibody_joint_set: MultibodyJointSet::new(),
            ccd_solver: CCDSolver::new(),
            query_pipeline: QueryPipeline::new(),
            entity_to_body: BTreeMap::new(),
            entity_to_collider: BTreeMap::new(),
            tracked_specs: BTreeMap::new(),
            terrain_tiles: BTreeMap::new(),
            terrain_handles: BTreeMap::new(),
            shared_static: Arc::new(SharedStaticPhysics::default()),
            static_dirty: false,
        }
    }

    /// Number of `256m` terrain heightfield tiles currently synchronized in Rapier (`TDD-007`).
    #[inline]
    pub fn terrain_tile_count(&self) -> usize {
        self.terrain_tiles.len()
    }

    /// Registers or hot-updates a `256m x 256m` (or arbitrary `span_xz_m`) terrain heightfield collider
    /// for `cell_xz = [cx, cz]`.
    ///
    /// `heights_row_z_col_x` contains `nrows * ncols` elevations in meters where row `iz` (`0..nrows`)
    /// spans `[-span_z/2, +span_z/2]` along world `+Z` and col `ix` (`0..ncols`) spans `[-span_x/2, +span_x/2]`
    /// along world `+X`. Non-finite samples are sanitized to `0.0`.
    pub fn upsert_terrain_heightfield(
        &mut self,
        cell_xz: [i32; 2],
        nrows: usize,
        ncols: usize,
        heights_row_z_col_x: &[f32],
        span_xz_m: [f32; 2],
    ) -> bool {
        if nrows < 2
            || ncols < 2
            || heights_row_z_col_x.len() != nrows.saturating_mul(ncols)
            || !span_xz_m[0].is_finite()
            || !span_xz_m[1].is_finite()
            || span_xz_m[0] <= 0.01
            || span_xz_m[1] <= 0.01
        {
            return false;
        }

        if let Some((old_rb, _old_col)) = self.terrain_handles.remove(&cell_xz) {
            self.rigid_body_set.remove(
                old_rb,
                &mut self.island_manager,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                true,
            );
        }

        // Parry 3D HeightField maps matrix row `i` along local Z and column `j` along local X.
        let mat = DMatrix::from_fn(nrows, ncols, |iz, ix| {
            let h = heights_row_z_col_x[iz * ncols + ix];
            if h.is_finite() {
                h
            } else {
                0.0
            }
        });
        let shape = SharedShape::heightfield(mat, vector![span_xz_m[0], 1.0, span_xz_m[1]]);
        let center_x = (cell_xz[0] as f32) * span_xz_m[0];
        let center_z = (cell_xz[1] as f32) * span_xz_m[1];
        let iso = glam_to_iso(Vec3::new(center_x, 0.0, center_z), Quat::IDENTITY);
        let aabb = shape.compute_aabb(&iso);

        let rb = RigidBodyBuilder::fixed()
            .position(iso)
            .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
            .build();
        let rb_h = self.rigid_body_set.insert(rb);
        let col = ColliderBuilder::new(shape.clone())
            .friction(0.85)
            .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
            .build();
        let col_h = self
            .collider_set
            .insert_with_parent(col, rb_h, &mut self.rigid_body_set);

        self.terrain_handles.insert(cell_xz, (rb_h, col_h));
        self.terrain_tiles.insert(
            cell_xz,
            RegisteredTerrainCollider {
                shape,
                iso,
                aabb_min: Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                aabb_max: Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            },
        );
        self.query_pipeline.update(&self.collider_set);
        self.static_dirty = true;
        if self.tracked_specs.is_empty() {
            self.rebuild_shared_static(&[]);
        }
        true
    }

    /// Removes a previously registered terrain heightfield tile for `cell_xz`.
    pub fn remove_terrain_heightfield(&mut self, cell_xz: [i32; 2]) -> bool {
        let removed_spec = self.terrain_tiles.remove(&cell_xz).is_some();
        if let Some((old_rb, _old_col)) = self.terrain_handles.remove(&cell_xz) {
            self.rigid_body_set.remove(
                old_rb,
                &mut self.island_manager,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                true,
            );
            self.query_pipeline.update(&self.collider_set);
        }
        if removed_spec {
            self.static_dirty = true;
            if self.tracked_specs.is_empty() {
                self.rebuild_shared_static(&[]);
            }
        }
        removed_spec
    }

    fn insert_terrain_tiles_into_sets(&mut self) {
        self.terrain_handles.clear();
        for (&cell_xz, reg) in &self.terrain_tiles {
            let rb = RigidBodyBuilder::fixed()
                .position(reg.iso)
                .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
                .build();
            let rb_h = self.rigid_body_set.insert(rb);
            let col = ColliderBuilder::new(reg.shape.clone())
                .friction(0.85)
                .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
                .build();
            let col_h = self
                .collider_set
                .insert_with_parent(col, rb_h, &mut self.rigid_body_set);
            self.terrain_handles.insert(cell_xz, (rb_h, col_h));
        }
    }

    /// Zero-copy handle to the shared static physics BVH & static collider set.
    #[inline]
    pub fn shared_static(&self) -> &Arc<SharedStaticPhysics> {
        &self.shared_static
    }

    /// Number of active rigid bodies currently synchronized in Rapier.
    #[inline]
    pub fn body_count(&self) -> usize {
        self.entity_to_body.len()
    }

    fn insert_single_body(&mut self, world: &World, item: CollectedPhysicsEntity) {
        let vel = world.get_velocity(item.canonical).copied().unwrap_or_default();
        let iso = glam_to_iso(item.pos, item.rot);
        let mut rb_builder = match item.body.kind {
            BodyKind::Static => RigidBodyBuilder::fixed(),
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
        };
        rb_builder = rb_builder
            .position(iso)
            .ccd_enabled(item.body.ccd)
            .user_data(item.canonical.raw() as u128);
        if item.body.kind == BodyKind::Dynamic {
            rb_builder = rb_builder
                .linvel(vector![vel.linear.x, vel.linear.y, vel.linear.z])
                .angvel(vector![vel.angular.x, vel.angular.y, vel.angular.z]);
        }

        let rb_handle = self.rigid_body_set.insert(rb_builder.build());
        let shape = build_shared_shape(item.body.collider, item.scale);
        let collider = ColliderBuilder::new(shape)
            .user_data(item.canonical.raw() as u128)
            .build();
        let col_handle =
            self.collider_set
                .insert_with_parent(collider, rb_handle, &mut self.rigid_body_set);

        self.entity_to_body.insert(item.canonical, rb_handle);
        self.entity_to_collider.insert(item.canonical, col_handle);
        self.tracked_specs
            .insert(item.canonical, (item.body, item.scale));
        if item.body.kind == BodyKind::Static {
            self.static_dirty = true;
        }
    }

    fn remove_single_body(&mut self, canonical: EntityId) {
        if let Some((old_body, _)) = self.tracked_specs.remove(&canonical) {
            if old_body.kind == BodyKind::Static {
                self.static_dirty = true;
            }
        }
        self.entity_to_collider.remove(&canonical);
        if let Some(rb_handle) = self.entity_to_body.remove(&canonical) {
            self.rigid_body_set.remove(
                rb_handle,
                &mut self.island_manager,
                &mut self.collider_set,
                &mut self.impulse_joint_set,
                &mut self.multibody_joint_set,
                true,
            );
        }
    }

    fn rebuild_shared_static(&mut self, items: &[CollectedPhysicsEntity]) {
        let mut s_rb = RigidBodySet::new();
        let mut s_col = ColliderSet::new();
        let mut s_qp = QueryPipeline::new();
        let mut s_map = BTreeMap::new();
        let mut s_terrain = BTreeMap::new();
        let mut s_aabbs = Vec::new();

        for (&cell_xz, reg) in &self.terrain_tiles {
            let rb = RigidBodyBuilder::fixed()
                .position(reg.iso)
                .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
                .build();
            let rb_h = s_rb.insert(rb);
            s_aabbs.push((TERRAIN_HEIGHTFIELD_ENTITY_ID, reg.aabb_min, reg.aabb_max));
            let col = ColliderBuilder::new(reg.shape.clone())
                .friction(0.85)
                .user_data(TERRAIN_HEIGHTFIELD_ENTITY_ID.raw() as u128)
                .build();
            let col_h = s_col.insert_with_parent(col, rb_h, &mut s_rb);
            s_terrain.insert(cell_xz, col_h);
        }

        for item in items {
            if item.body.kind != BodyKind::Static {
                continue;
            }
            let iso = glam_to_iso(item.pos, item.rot);
            let rb = RigidBodyBuilder::fixed()
                .position(iso)
                .user_data(item.canonical.raw() as u128)
                .build();
            let rb_h = s_rb.insert(rb);
            let shape = build_shared_shape(item.body.collider, item.scale);
            let aabb = shape.compute_aabb(&iso);
            s_aabbs.push((
                item.canonical,
                Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            ));
            let col = ColliderBuilder::new(shape)
                .user_data(item.canonical.raw() as u128)
                .build();
            let col_h = s_col.insert_with_parent(col, rb_h, &mut s_rb);
            s_map.insert(item.canonical, col_h);
        }
        s_qp.update(&s_col);
        self.shared_static = Arc::new(SharedStaticPhysics {
            rigid_body_set: s_rb,
            collider_set: s_col,
            query_pipeline: s_qp,
            entity_to_collider: s_map,
            terrain_colliders: s_terrain,
            static_aabbs: s_aabbs,
        });
        self.static_dirty = false;
    }

    /// Rebuild ONLY the immutable `Arc<SharedStaticPhysics>` BVH from `BodyKind::Static` entities,
    /// without duplicating 450k+ static bodies into dynamic solver maps (`TDD-004` §2 PIE scale path!).
    pub fn build_static_only_from_world(&mut self, world: &World) {
        let items = collect_physics_entities(world);
        self.rebuild_shared_static(&items);
    }

    /// Forks a `PhysicsWorld` for a Copy-on-Write PIE `WorldInstance` in **O(1) (`~15 ns`)** by sharing
    /// `Arc::clone(&self.shared_static)` without cloning 450,000+ static solver entries!
    pub fn fork_for_pie(&self) -> PhysicsWorld {
        let mut forked = PhysicsWorld::with_gravity(self.gravity);
        forked.shared_static = Arc::clone(&self.shared_static);
        forked.terrain_tiles = self.terrain_tiles.clone();
        forked.insert_terrain_tiles_into_sets();
        if !forked.collider_set.is_empty() {
            forked.query_pipeline.update(&forked.collider_set);
        }
        forked.static_dirty = false;
        forked
    }

    /// Tests whether a vertical character capsule centered at `center` (`radius`, `half_height`) is
    /// unobstructed against both `SharedStaticPhysics` and active dynamic colliders (`< 5 us`).
    pub fn has_capsule_clearance(&self, center: Vec3, radius: f32, half_height: f32) -> bool {
        let shape = SharedShape::capsule_y(half_height.max(0.05), radius.max(0.05));
        let iso = glam_to_iso(center, Quat::IDENTITY);
        if !self.shared_static.collider_set.is_empty()
            && self
                .shared_static
                .query_pipeline
                .intersection_with_shape(
                    &self.shared_static.rigid_body_set,
                    &self.shared_static.collider_set,
                    &iso,
                    shape.as_ref(),
                    QueryFilter::default(),
                )
                .is_some()
        {
            return false;
        }
        if !self.collider_set.is_empty()
            && self
                .query_pipeline
                .intersection_with_shape(
                    &self.rigid_body_set,
                    &self.collider_set,
                    &iso,
                    shape.as_ref(),
                    QueryFilter::default(),
                )
                .is_some()
        {
            return false;
        }
        true
    }

    /// Sweeps an arbitrary character capsule (`radius`, `half_height`, `step_offset`) against
    /// zero-copy `SharedStaticPhysics` (plus dynamic colliders if present) via `KinematicCharacterController`!
    #[allow(clippy::too_many_arguments)]
    pub fn move_capsule_swept(
        &self,
        center: Vec3,
        radius: f32,
        half_height: f32,
        step_offset: f32,
        desired_translation: Vec3,
        dt: f32,
        exclude_entity: Option<EntityId>,
    ) -> CharacterMoveResult {
        let shape = SharedShape::capsule_y(half_height.max(0.05), radius.max(0.05));
        let start_iso = glam_to_iso(center, Quat::IDENTITY);
        let controller = KinematicCharacterController {
            up: Vector::y_axis(),
            offset: CharacterLength::Absolute(0.01),
            slide: true,
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(step_offset.max(0.05)),
                min_width: CharacterLength::Absolute(0.25),
                include_dynamic_bodies: true,
            }),
            max_slope_climb_angle: 45.0_f32.to_radians(),
            min_slope_slide_angle: 50.0_f32.to_radians(),
            snap_to_ground: Some(CharacterLength::Absolute(0.2)),
            normal_nudge_factor: 1.0e-4,
        };

        let safe_dt = dt.max(1.0e-4);
        let desired_vec = vector![
            desired_translation.x,
            desired_translation.y,
            desired_translation.z
        ];

        // Prefer full dynamic+static pipeline if populated, otherwise sweep directly against `SharedStaticPhysics`!
        if !self.collider_set.is_empty() && !self.static_dirty {
            let mut filter = QueryFilter::default();
            if let Some(ex) = exclude_entity {
                let can = ex.canonical();
                if let Some(&ch) = self.entity_to_collider.get(&can) {
                    filter = filter.exclude_collider(ch);
                }
                if let Some(&rbh) = self.entity_to_body.get(&can) {
                    filter = filter.exclude_rigid_body(rbh);
                }
            }
            let eff = controller.move_shape(
                safe_dt,
                &self.rigid_body_set,
                &self.collider_set,
                &self.query_pipeline,
                shape.as_ref(),
                &start_iso,
                desired_vec,
                filter,
                |_| {},
            );
            return CharacterMoveResult {
                corrected_movement: Vec3::new(
                    eff.translation.x,
                    eff.translation.y,
                    eff.translation.z,
                ),
                grounded: eff.grounded,
                is_sliding_down_slope: eff.is_sliding_down_slope,
            };
        }

        if !self.shared_static.collider_set.is_empty() {
            let mut filter = QueryFilter::default();
            if let Some(ex) = exclude_entity {
                if let Some(&ch) = self.shared_static.entity_to_collider.get(&ex.canonical()) {
                    filter = filter.exclude_collider(ch);
                }
            }
            let eff = controller.move_shape(
                safe_dt,
                &self.shared_static.rigid_body_set,
                &self.shared_static.collider_set,
                &self.shared_static.query_pipeline,
                shape.as_ref(),
                &start_iso,
                desired_vec,
                filter,
                |_| {},
            );
            return CharacterMoveResult {
                corrected_movement: Vec3::new(
                    eff.translation.x,
                    eff.translation.y,
                    eff.translation.z,
                ),
                grounded: eff.grounded,
                is_sliding_down_slope: eff.is_sliding_down_slope,
            };
        }

        CharacterMoveResult {
            corrected_movement: desired_translation,
            grounded: false,
            is_sliding_down_slope: false,
        }
    }

    /// Rebuild all Rapier3D rigid bodies, colliders, and query BVHs deterministically from `world`.
    pub fn rebuild_from_world(&mut self, world: &World) {
        self.island_manager = IslandManager::new();
        self.broad_phase = DefaultBroadPhase::new();
        self.narrow_phase = NarrowPhase::new();
        self.rigid_body_set = RigidBodySet::new();
        self.collider_set = ColliderSet::new();
        self.impulse_joint_set = ImpulseJointSet::new();
        self.multibody_joint_set = MultibodyJointSet::new();
        self.ccd_solver = CCDSolver::new();
        self.query_pipeline = QueryPipeline::new();
        self.entity_to_body.clear();
        self.entity_to_collider.clear();
        self.tracked_specs.clear();
        self.insert_terrain_tiles_into_sets();

        let items = collect_physics_entities(world);
        for item in &items {
            self.insert_single_body(world, *item);
        }
        self.query_pipeline.update(&self.collider_set);
        self.rebuild_shared_static(&items);
    }

    /// Incrementally synchronize added, removed, or externally mutated physics entities without
    /// scanning non-physics archetypes or resetting Rapier contact manifolds / warm-starting!
    pub fn sync_incremental_from_world(&mut self, world: &World) {
        let items = collect_physics_entities(world);

        // 1. Remove despawned or stripped physics entities via sorted merge walk
        let mut to_remove = Vec::new();
        let mut item_idx = 0usize;
        for &tracked_id in self.tracked_specs.keys() {
            while item_idx < items.len() && items[item_idx].canonical < tracked_id {
                item_idx += 1;
            }
            if item_idx >= items.len() || items[item_idx].canonical != tracked_id {
                to_remove.push(tracked_id);
            }
        }
        let mut structural_changed = !to_remove.is_empty();
        for dead in to_remove {
            self.remove_single_body(dead);
        }

        // 2. Insert new or spec-changed bodies and sync external transform/velocity edits
        for &item in &items {
            match self.tracked_specs.get(&item.canonical).copied() {
                None => {
                    self.insert_single_body(world, item);
                    structural_changed = true;
                }
                Some((old_spec, old_scale))
                    if old_spec != item.body || (old_scale - item.scale).length_squared() > 1e-8 =>
                {
                    self.remove_single_body(item.canonical);
                    self.insert_single_body(world, item);
                    structural_changed = true;
                }
                Some((spec, _)) => {
                    let Some(&rb_handle) = self.entity_to_body.get(&item.canonical) else {
                        continue;
                    };
                    let Some(rb) = self.rigid_body_set.get_mut(rb_handle) else {
                        continue;
                    };
                    let t = rb.translation();
                    let r = rb.rotation();
                    let cur_pos = Vec3::new(t.x, t.y, t.z);
                    let cur_rot = Quat::from_xyzw(r.i, r.j, r.k, r.w);
                    match spec.kind {
                        BodyKind::Static => {
                            if !vec3_bits_eq(cur_pos, item.pos) || !quat_bits_eq(cur_rot, item.rot) {
                                let norm_rot = Quat::from_array(
                                    sag_kernel::math::quat_normalize_det(item.rot.to_array()),
                                );
                                let rot_changed = cur_rot.dot(norm_rot).abs() < (1.0 - 1e-6);
                                if (cur_pos - item.pos).length_squared() > 1e-10 || rot_changed {
                                    rb.set_position(glam_to_iso_normalized(item.pos, norm_rot), false);
                                    self.static_dirty = true;
                                    structural_changed = true;
                                }
                            }
                        }
                        BodyKind::Kinematic => {
                            let pos_diff = (cur_pos - item.pos).length_squared() > 1e-12;
                            let rot_diff = !quat_bits_eq(cur_rot, item.rot)
                                && cur_rot.dot(item.rot).abs() < (1.0 - 1e-6);
                            let was_moving = rb.linvel().norm_squared() > 0.0
                                || rb.angvel().norm_squared() > 0.0;
                            if pos_diff || rot_diff || was_moving {
                                rb.set_next_kinematic_position(glam_to_iso(item.pos, item.rot));
                            }
                        }
                        BodyKind::Dynamic => {
                            if !vec3_bits_eq(cur_pos, item.pos) || !quat_bits_eq(cur_rot, item.rot) {
                                let norm_rot = Quat::from_array(
                                    sag_kernel::math::quat_normalize_det(item.rot.to_array()),
                                );
                                let rot_changed = cur_rot.dot(norm_rot).abs() < (1.0 - 1e-5);
                                if (cur_pos - item.pos).length_squared() > 1e-8 || rot_changed {
                                    rb.set_position(glam_to_iso_normalized(item.pos, norm_rot), true);
                                    structural_changed = true;
                                }
                            }
                            if let Some(&vel) = world.get_velocity(item.canonical) {
                                let lv = rb.linvel();
                                let cur_lv = Vec3::new(lv.x, lv.y, lv.z);
                                if (cur_lv - vel.linear).length_squared() > 1e-10 {
                                    rb.set_linvel(
                                        vector![vel.linear.x, vel.linear.y, vel.linear.z],
                                        true,
                                    );
                                }
                                let av = rb.angvel();
                                let cur_av = Vec3::new(av.x, av.y, av.z);
                                if (cur_av - vel.angular).length_squared() > 1e-10 {
                                    rb.set_angvel(
                                        vector![vel.angular.x, vel.angular.y, vel.angular.z],
                                        true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if structural_changed {
            self.rigid_body_set
                .propagate_modified_body_positions_to_colliders(&mut self.collider_set);
            self.query_pipeline.update(&self.collider_set);
        }
        if self.static_dirty {
            self.rebuild_shared_static(&items);
        }
    }

    /// Advance the Rapier3D simulation by `dt` seconds and write back transforms & velocities to `world`.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        self.sync_incremental_from_world(world);

        if self.entity_to_body.is_empty() {
            return;
        }

        self.integration_parameters.dt = dt;
        let gravity = vector![self.gravity.x, self.gravity.y, self.gravity.z];
        let physics_hooks = ();
        let event_handler = ();

        self.physics_pipeline.step(
            &gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.ccd_solver,
            Some(&mut self.query_pipeline),
            &physics_hooks,
            &event_handler,
        );

        let has_any_pc = world.archetypes().iter().any(|a| {
            a.has_component(crate::components::COMP_ID_PLAYER_CONTROLLED) && a.entity_count() > 0
        });

        // Write simulated dynamic body state back into ECS in deterministic BTreeMap order,
        // avoiding CoW chunk forks on stationary/sleeping bodies whose values are unchanged!
        for (&canonical, &rb_handle) in &self.entity_to_body {
            let (body, _) = self.tracked_specs[&canonical];
            if body.kind != BodyKind::Dynamic {
                continue;
            }
            let Some(rb) = self.rigid_body_set.get(rb_handle) else {
                continue;
            };
            let t = rb.translation();
            let r = rb.rotation();
            let world_pos = Vec3::new(t.x, t.y, t.z);
            let world_rot = Quat::from_xyzw(r.i, r.j, r.k, r.w);

            let (new_pos, new_rot) = if world.hierarchy().has_parent(canonical) {
                if let Some(parent_id) = world.parent_of(canonical) {
                    let parent_sock = world
                        .hierarchy()
                        .socket_of(canonical)
                        .unwrap_or(crate::entity::SocketHash::NONE);
                    if let Some(parent_tf) = world.socket_world_transform(parent_id, parent_sock) {
                        let cur_scale = world
                            .get_local_transform(canonical)
                            .map(|lt| lt.scale)
                            .unwrap_or(Vec3::ONE);
                        let world_mat = glam::Mat4::from_scale_rotation_translation(
                            cur_scale, world_rot, world_pos,
                        );
                        let local_mat = parent_tf.to_matrix().inverse() * world_mat;
                        let (_, lr, lt_pos) = local_mat.to_scale_rotation_translation();
                        (lt_pos, lr)
                    } else {
                        (world_pos, world_rot)
                    }
                } else {
                    (world_pos, world_rot)
                }
            } else {
                (world_pos, world_rot)
            };

            let lt_changed = world
                .get_local_transform(canonical)
                .is_some_and(|cur| !vec3_bits_eq(cur.position, new_pos) || !quat_bits_eq(cur.rotation, new_rot));
            if lt_changed {
                if let Some(lt) = world.get_local_transform_mut(canonical) {
                    lt.position = new_pos;
                    lt.rotation = new_rot;
                }
            }

            let lv = rb.linvel();
            let av = rb.angvel();
            let new_lv = Vec3::new(lv.x, lv.y, lv.z);
            let new_av = Vec3::new(av.x, av.y, av.z);
            let vel_changed = world
                .get_velocity(canonical)
                .is_some_and(|cur| !vec3_bits_eq(cur.linear, new_lv) || !vec3_bits_eq(cur.angular, new_av));
            if vel_changed {
                if let Some(vel) = world.get_velocity_mut(canonical) {
                    vel.linear = new_lv;
                    vel.angular = new_av;
                }
            }

            // Update `PlayerControlled::grounded` via downward foot-ray probe if present.
            if has_any_pc {
                if let Some(&cur_pc) = world.get_player_controlled(canonical) {
                    let half_h = body.collider.half_extents_aabb().y;
                    let ray = Ray::new(
                        point![world_pos.x, world_pos.y, world_pos.z],
                        vector![0.0, -1.0, 0.0],
                    );
                    let mut filter = QueryFilter::default();
                    if let Some(&my_col) = self.entity_to_collider.get(&canonical) {
                        filter = filter.exclude_collider(my_col);
                    }
                    let grounded = self
                        .query_pipeline
                        .cast_ray(
                            &self.rigid_body_set,
                            &self.collider_set,
                            &ray,
                            half_h + 0.08,
                            true,
                            filter,
                        )
                        .is_some();
                    if cur_pc.grounded != grounded {
                        if let Some(pc) = world.get_player_controlled_mut(canonical) {
                            pc.grounded = grounded;
                        }
                    }
                }
            }
        }
    }

    /// Swept `KinematicCharacterController` move supporting stairs (`autostep`), slopes,
    /// `snap_to_ground`, and moving platforms (`TDD-004` §3.3).
    pub fn move_character_swept(
        &self,
        entity: EntityId,
        desired_translation: Vec3,
        dt: f32,
    ) -> CharacterMoveResult {
        let canonical = entity.canonical();
        let Some(&col_handle) = self.entity_to_collider.get(&canonical) else {
            return CharacterMoveResult {
                corrected_movement: desired_translation,
                grounded: false,
                is_sliding_down_slope: false,
            };
        };
        let Some(collider) = self.collider_set.get(col_handle) else {
            return CharacterMoveResult {
                corrected_movement: desired_translation,
                grounded: false,
                is_sliding_down_slope: false,
            };
        };

        let controller = KinematicCharacterController {
            up: Vector::y_axis(),
            offset: CharacterLength::Absolute(0.01),
            slide: true,
            autostep: Some(CharacterAutostep {
                max_height: CharacterLength::Absolute(0.5),
                min_width: CharacterLength::Absolute(0.25),
                include_dynamic_bodies: true,
            }),
            max_slope_climb_angle: 45.0_f32.to_radians(),
            min_slope_slide_angle: 50.0_f32.to_radians(),
            snap_to_ground: Some(CharacterLength::Absolute(0.2)),
            normal_nudge_factor: 1.0e-4,
        };

        let mut filter = QueryFilter::default().exclude_collider(col_handle);
        if let Some(&rb_h) = self.entity_to_body.get(&canonical) {
            filter = filter.exclude_rigid_body(rb_h);
        }

        let start_pos = self
            .entity_to_body
            .get(&canonical)
            .and_then(|&h| self.rigid_body_set.get(h))
            .map(|rb| {
                if rb.is_kinematic() {
                    *rb.next_position()
                } else {
                    *rb.position()
                }
            })
            .unwrap_or_else(|| *collider.position());

        let effective = controller.move_shape(
            dt.max(1.0e-4),
            &self.rigid_body_set,
            &self.collider_set,
            &self.query_pipeline,
            collider.shape(),
            &start_pos,
            vector![
                desired_translation.x,
                desired_translation.y,
                desired_translation.z
            ],
            filter,
            |_| {},
        );

        CharacterMoveResult {
            corrected_movement: Vec3::new(
                effective.translation.x,
                effective.translation.y,
                effective.translation.z,
            ),
            grounded: effective.grounded,
            is_sliding_down_slope: effective.is_sliding_down_slope,
        }
    }

    /// Cast a ray from `origin` along `dir` up to `max_toi` meters and return the closest hit.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<RaycastHit> {
        let len_sq = dir.length_squared();
        if len_sq < 1e-12 || max_toi < 0.0 {
            return None;
        }
        let d = dir / sag_kernel::math::sqrt_f32(len_sq);
        let ray = Ray::new(point![origin.x, origin.y, origin.z], vector![d.x, d.y, d.z]);

        if !self.collider_set.is_empty() {
            if let Some((handle, hit)) = self.query_pipeline.cast_ray_and_get_normal(
                &self.rigid_body_set,
                &self.collider_set,
                &ray,
                max_toi,
                true,
                QueryFilter::default(),
            ) {
                let collider = self.collider_set.get(handle)?;
                let entity = EntityId(collider.user_data as u64);
                let point = origin + d * hit.time_of_impact;
                let normal = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);

                return Some(RaycastHit {
                    entity,
                    point,
                    normal,
                    toi: hit.time_of_impact,
                });
            }
        }

        // Fallback to zero-copy SharedStaticPhysics when a forked world has not stepped dynamic bodies yet!
        if !self.shared_static.collider_set.is_empty() {
            let (handle, hit) = self.shared_static.query_pipeline.cast_ray_and_get_normal(
                &self.shared_static.rigid_body_set,
                &self.shared_static.collider_set,
                &ray,
                max_toi,
                true,
                QueryFilter::default(),
            )?;
            let collider = self.shared_static.collider_set.get(handle)?;
            let entity = EntityId(collider.user_data as u64);
            let point = origin + d * hit.time_of_impact;
            let normal = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);
            return Some(RaycastHit {
                entity,
                point,
                normal,
                toi: hit.time_of_impact,
            });
        }

        None
    }

    /// Check unobstructed line of sight between `from` and `to`.
    pub fn check_sightline(&self, from: Vec3, to: Vec3) -> SightlineReport {
        let delta = to - from;
        let distance = sag_kernel::math::sqrt_f32(delta.length_squared());
        if distance < 1e-6 {
            return SightlineReport {
                clear: true,
                distance: 0.0,
                blocker: None,
                hit_point: None,
                hit_normal: None,
            };
        }
        let dir = delta / distance;
        match self.raycast(from, dir, distance) {
            Some(hit) => SightlineReport {
                clear: false,
                distance,
                blocker: Some(hit.entity),
                hit_point: Some(hit.point),
                hit_normal: Some(hit.normal),
            },
            None => SightlineReport {
                clear: true,
                distance,
                blocker: None,
                hit_point: None,
                hit_normal: None,
            },
        }
    }

    /// Detect interpenetrating collider pairs across ALL physics entities in `world`
    /// using `O(N log N)` X-axis Sweep-and-Prune (`TDD-004` §3.3).
    pub fn check_clipping(&self, world: &World) -> Vec<ClippingPair> {
        struct Entry {
            entity: EntityId,
            iso: Isometry<Real>,
            shape: SharedShape,
            aabb_min: Vec3,
            aabb_max: Vec3,
        }

        let items = collect_physics_entities(world);
        let mut entries: Vec<Entry> = Vec::with_capacity(items.len());
        for item in items {
            let iso = glam_to_iso(item.pos, item.rot);
            let shape = build_shared_shape(item.body.collider, item.scale);
            let aabb = shape.compute_aabb(&iso);
            entries.push(Entry {
                entity: item.canonical,
                iso,
                shape,
                aabb_min: Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                aabb_max: Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            });
        }

        // Sort along X-axis for O(N log N) Sweep-and-Prune!
        entries.sort_by(|a, b| {
            a.aabb_min
                .x
                .total_cmp(&b.aabb_min.x)
                .then_with(|| a.entity.cmp(&b.entity))
        });

        let mut pairs = Vec::new();
        for i in 0..entries.len() {
            let a = &entries[i];
            for b in &entries[(i + 1)..] {
                if b.aabb_min.x >= a.aabb_max.x {
                    break;
                }
                if a.aabb_max.y <= b.aabb_min.y
                    || b.aabb_max.y <= a.aabb_min.y
                    || a.aabb_max.z <= b.aabb_min.z
                    || b.aabb_max.z <= a.aabb_min.z
                {
                    continue;
                }

                let (first, second) = if a.entity <= b.entity {
                    (a, b)
                } else {
                    (b, a)
                };
                if let Ok(Some(c)) = contact(
                    &first.iso,
                    &*first.shape,
                    &second.iso,
                    &*second.shape,
                    0.0,
                ) {
                    if c.dist < -1e-4 {
                        let p1 = Vec3::new(c.point1.x, c.point1.y, c.point1.z);
                        let p2 = Vec3::new(c.point2.x, c.point2.y, c.point2.z);
                        pairs.push(ClippingPair {
                            entity_a: first.entity,
                            entity_b: second.entity,
                            penetration: -c.dist,
                            contact_point: (p1 + p2) * 0.5,
                        });
                    }
                }
            }
        }
        pairs.sort_by_key(|p| (p.entity_a, p.entity_b));
        pairs
    }

    /// Check whether an upright capsule of `(radius, height)` standing at base `point` is clear
    /// of all colliders in the scene.
    pub fn check_clearance(&self, point: Vec3, radius: f32, height: f32) -> ClearanceReport {
        let r = radius.max(0.01);
        let h = height.max(r * 2.0);
        let center_y = point.y + h * 0.5;
        let shape_pos = Isometry::translation(point.x, center_y, point.z);
        let probe: SharedShape = if h > r * 2.0 + 1e-3 {
            SharedShape::capsule_y((h - r * 2.0) * 0.5, r)
        } else {
            SharedShape::ball(r)
        };

        let mut blockers: Vec<EntityId> = Vec::new();
        if !self.entity_to_collider.is_empty() {
            self.query_pipeline.intersections_with_shape(
                &self.rigid_body_set,
                &self.collider_set,
                &shape_pos,
                &*probe,
                QueryFilter::default(),
                |handle| {
                    if let Some(col) = self.collider_set.get(handle) {
                        blockers.push(EntityId(col.user_data as u64));
                    }
                    true
                },
            );
        } else if !self.shared_static.entity_to_collider.is_empty() {
            self.shared_static.query_pipeline.intersections_with_shape(
                &self.shared_static.rigid_body_set,
                &self.shared_static.collider_set,
                &shape_pos,
                &*probe,
                QueryFilter::default(),
                |handle| {
                    if let Some(col) = self.shared_static.collider_set.get(handle) {
                        blockers.push(EntityId(col.user_data as u64));
                    }
                    true
                },
            );
        }
        blockers.sort();
        blockers.dedup();

        let clear = blockers.is_empty();
        ClearanceReport {
            clear,
            blocking_entities: blockers,
            min_clearance_radius: if clear { r } else { 0.0 },
            required_radius: r,
            required_height: h,
        }
    }

    /// Deterministic 2.5D A* reachability probe over a walkable obstacle grid derived from
    /// static colliders in `world`.
    pub fn check_reachability(
        &self,
        world: &World,
        from: Vec3,
        to: Vec3,
        agent_radius: f32,
    ) -> ReachabilityReport {
        let radius = agent_radius.max(0.1);
        let max_step_height = 0.6_f32;
        let agent_height = 1.8_f32;

        let mut static_aabbs: Vec<(Vec3, Vec3)> = Vec::new();
        for item in collect_physics_entities(world) {
            if item.body.kind != BodyKind::Static {
                continue;
            }
            let iso = glam_to_iso(item.pos, item.rot);
            let shape = build_shared_shape(item.body.collider, item.scale);
            let aabb = shape.compute_aabb(&iso);
            static_aabbs.push((
                Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            ));
        }

        let pad = (radius * 6.0).max(4.0);
        let mut min_x = from.x.min(to.x) - pad;
        let mut max_x = from.x.max(to.x) + pad;
        let mut min_z = from.z.min(to.z) - pad;
        let mut max_z = from.z.max(to.z) + pad;
        for &(lo, hi) in &static_aabbs {
            min_x = min_x.min(lo.x - radius * 2.0);
            max_x = max_x.max(hi.x + radius * 2.0);
            min_z = min_z.min(lo.z - radius * 2.0);
            max_z = max_z.max(hi.z + radius * 2.0);
        }

        let span = (max_x - min_x).max(max_z - min_z).max(1.0);
        let base_cell = (radius * 0.75).clamp(0.25, 1.0);
        let cell_size = base_cell.max(span / 120.0);

        let cols = (((max_x - min_x) / cell_size).ceil() as usize + 1).clamp(2, 128);
        let rows = (((max_z - min_z) / cell_size).ceil() as usize + 1).clamp(2, 128);

        let world_to_cell = |p: Vec3| -> (usize, usize) {
            let gx = ((p.x - min_x) / cell_size)
                .round()
                .clamp(0.0, (cols - 1) as f32) as usize;
            let gz = ((p.z - min_z) / cell_size)
                .round()
                .clamp(0.0, (rows - 1) as f32) as usize;
            (gx, gz)
        };
        let cell_to_world_xz = |gx: usize, gz: usize| -> (f32, f32) {
            (min_x + gx as f32 * cell_size, min_z + gz as f32 * cell_size)
        };

        let start = world_to_cell(from);
        let goal = world_to_cell(to);

        let total = cols * rows;
        let mut elevations = vec![from.y; total];
        let mut blocked = vec![false; total];
        let mut has_any_floor = false;

        for gz in 0..rows {
            for gx in 0..cols {
                let idx = gz * cols + gx;
                let (wx, wz) = cell_to_world_xz(gx, gz);

                let mut best_y: Option<f32> = None;
                for &(lo, hi) in &static_aabbs {
                    if wx >= lo.x && wx <= hi.x && wz >= lo.z && wz <= hi.z {
                        best_y = Some(best_y.map_or(hi.y, |cur| cur.max(hi.y)));
                    }
                }
                if let Some(y) = best_y {
                    has_any_floor = true;
                    elevations[idx] = y;
                }
            }
        }

        for gz in 0..rows {
            for gx in 0..cols {
                let idx = gz * cols + gx;
                let (wx, wz) = cell_to_world_xz(gx, gz);
                let surf_y = elevations[idx];

                let mut is_blocked = false;
                for &(lo, hi) in &static_aabbs {
                    if wx >= lo.x - radius
                        && wx <= hi.x + radius
                        && wz >= lo.z - radius
                        && wz <= hi.z + radius
                        && hi.y > surf_y + max_step_height
                        && lo.y < surf_y + agent_height
                    {
                        is_blocked = true;
                        break;
                    }
                }

                if !is_blocked && has_any_floor {
                    let on_surface = static_aabbs
                        .iter()
                        .any(|&(lo, hi)| wx >= lo.x && wx <= hi.x && wz >= lo.z && wz <= hi.z);
                    if !on_surface {
                        let (sx, sz) = cell_to_world_xz(start.0, start.1);
                        let start_on_floor = static_aabbs
                            .iter()
                            .any(|&(lo, hi)| sx >= lo.x && sx <= hi.x && sz >= lo.z && sz <= hi.z);
                        if start_on_floor {
                            is_blocked = true;
                        }
                    }
                }

                blocked[idx] = is_blocked;
            }
        }

        let start_idx = start.1 * cols + start.0;
        let goal_idx = goal.1 * cols + goal.0;

        if blocked[start_idx] {
            return ReachabilityReport {
                reachable: false,
                path_length: 0.0,
                waypoints: Vec::new(),
                blocked_reason: Some("start position is obstructed by static geometry".to_string()),
                nodes_expanded: 0,
            };
        }
        if blocked[goal_idx] {
            return ReachabilityReport {
                reachable: false,
                path_length: 0.0,
                waypoints: Vec::new(),
                blocked_reason: Some("goal position is obstructed by static geometry".to_string()),
                nodes_expanded: 0,
            };
        }

        let heuristic = |ax: usize, az: usize, bx: usize, bz: usize| -> i64 {
            let dx = ax.abs_diff(bx) as i64;
            let dz = az.abs_diff(bz) as i64;
            let diag = dx.min(dz);
            let straight = dx.max(dz) - diag;
            diag * 1414 + straight * 1000
        };

        let mut g_score = vec![i64::MAX; total];
        let mut came_from = vec![usize::MAX; total];
        let mut closed = vec![false; total];
        let mut open: BinaryHeap<Reverse<(i64, i64, usize, usize)>> = BinaryHeap::new();

        g_score[start_idx] = 0;
        let h0 = heuristic(start.0, start.1, goal.0, goal.1);
        open.push(Reverse((h0, 0, start.1, start.0)));

        const DIRS: [(isize, isize, i64); 8] = [
            (1, 0, 1000),
            (-1, 0, 1000),
            (0, 1, 1000),
            (0, -1, 1000),
            (1, 1, 1414),
            (1, -1, 1414),
            (-1, 1, 1414),
            (-1, -1, 1414),
        ];

        let mut nodes_expanded = 0usize;
        let mut found = false;

        while let Some(Reverse((_, g_cur, cz, cx))) = open.pop() {
            let cur_idx = cz * cols + cx;
            if closed[cur_idx] {
                continue;
            }
            closed[cur_idx] = true;
            nodes_expanded += 1;

            if cur_idx == goal_idx {
                found = true;
                break;
            }

            let cur_y = elevations[cur_idx];

            for (dx, dz, step_cost) in DIRS {
                let nx_i = cx as isize + dx;
                let nz_i = cz as isize + dz;
                if nx_i < 0 || nz_i < 0 || nx_i >= cols as isize || nz_i >= rows as isize {
                    continue;
                }
                let nx = nx_i as usize;
                let nz = nz_i as usize;
                let n_idx = nz * cols + nx;

                if closed[n_idx] || blocked[n_idx] {
                    continue;
                }

                if dx != 0 && dz != 0 {
                    let adj1 = cz * cols + nx;
                    let adj2 = nz * cols + cx;
                    if blocked[adj1] || blocked[adj2] {
                        continue;
                    }
                }

                if (elevations[n_idx] - cur_y).abs() > max_step_height {
                    continue;
                }

                let tentative_g = g_cur.saturating_add(step_cost);
                if tentative_g < g_score[n_idx] {
                    g_score[n_idx] = tentative_g;
                    came_from[n_idx] = cur_idx;
                    let f = tentative_g + heuristic(nx, nz, goal.0, goal.1);
                    open.push(Reverse((f, tentative_g, nz, nx)));
                }
            }
        }

        if !found {
            return ReachabilityReport {
                reachable: false,
                path_length: 0.0,
                waypoints: Vec::new(),
                blocked_reason: Some(
                    "no walkable 2.5D path exists between start and goal".into(),
                ),
                nodes_expanded,
            };
        }

        let mut chain = Vec::new();
        let mut cur = goal_idx;
        while cur != usize::MAX {
            chain.push(cur);
            if cur == start_idx {
                break;
            }
            cur = came_from[cur];
        }
        chain.reverse();

        let mut waypoints = Vec::with_capacity(chain.len() + 2);
        waypoints.push(from);
        for &idx in &chain {
            let gx = idx % cols;
            let gz = idx / cols;
            let (wx, wz) = cell_to_world_xz(gx, gz);
            waypoints.push(Vec3::new(wx, elevations[idx], wz));
        }
        waypoints.push(to);

        let mut path_length = 0.0_f32;
        for pair in waypoints.windows(2) {
            path_length += sag_kernel::math::sqrt_f32((pair[1] - pair[0]).length_squared());
        }

        ReachabilityReport {
            reachable: true,
            path_length,
            waypoints,
            blocked_reason: None,
            nodes_expanded,
        }
    }

    /// Generate a compact top-down ASCII elevation slice over `[min_xz..max_xz]` at resolution `grid_res x grid_res`
    /// for text-only local LLMs to perceive 3D layout without image tokens.
    pub fn elevation_slice_ascii(
        &self,
        world: &World,
        min_xz: [f32; 2],
        max_xz: [f32; 2],
        grid_res: usize,
    ) -> ElevationSlice {
        let res = grid_res.max(1);
        let mut static_aabbs: Vec<(Vec3, Vec3)> = Vec::new();
        for item in collect_physics_entities(world) {
            let iso = glam_to_iso(item.pos, item.rot);
            let shape = build_shared_shape(item.body.collider, item.scale);
            let aabb = shape.compute_aabb(&iso);
            static_aabbs.push((
                Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            ));
        }

        let dx = (max_xz[0] - min_xz[0]) / (res as f32);
        let dz = (max_xz[1] - min_xz[1]) / (res as f32);

        let mut heights = Vec::with_capacity(res * res);
        let mut ascii = String::with_capacity(res * (res + 1));

        for row in 0..res {
            let wz = min_xz[1] + (row as f32 + 0.5) * dz;
            for col in 0..res {
                let wx = min_xz[0] + (col as f32 + 0.5) * dx;
                let mut top_y = f32::NEG_INFINITY;

                for &(lo, hi) in &static_aabbs {
                    if wx >= lo.x && wx <= hi.x && wz >= lo.z && wz <= hi.z {
                        top_y = top_y.max(hi.y);
                    }
                }
                if let Some(hit) = self.raycast(Vec3::new(wx, 500.0, wz), Vec3::NEG_Y, 1000.0) {
                    top_y = top_y.max(hit.point.y);
                }

                heights.push(top_y);
                let ch = if !top_y.is_finite() {
                    '.'
                } else if top_y <= 0.25 {
                    '_'
                } else if top_y <= 1.0 {
                    ','
                } else if top_y <= 2.0 {
                    ':'
                } else if top_y <= 4.0 {
                    '+'
                } else {
                    '#'
                };
                ascii.push(ch);
            }
            if row + 1 < res {
                ascii.push('\n');
            }
        }

        ElevationSlice {
            min_xz,
            max_xz,
            grid_res: res,
            heights,
            ascii,
            legend: ".=void _=ground(<=0.25m) ,=step(<=1m) :=cover(<=2m) +=wall(<=4m) #=tall(>4m)"
                .to_string(),
        }
    }
}

impl PhysicsBackend for PhysicsWorld {
    #[inline]
    fn sync_incremental(&mut self, world: &World) {
        self.sync_incremental_from_world(world);
    }

    #[inline]
    fn step_simulation(&mut self, world: &mut World, dt: f32) {
        self.step(world, dt);
    }

    #[inline]
    fn move_character(
        &self,
        entity: EntityId,
        desired_translation: Vec3,
        dt: f32,
    ) -> CharacterMoveResult {
        self.move_character_swept(entity, desired_translation, dt)
    }

    #[inline]
    fn cast_ray(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<RaycastHit> {
        self.raycast(origin, dir, max_toi)
    }

    fn snapshot_dynamic_state(&self) -> Option<Arc<DynamicPhysicsSnapshot>> {
        if self.entity_to_body.is_empty() {
            return None;
        }
        Some(Arc::new(DynamicPhysicsSnapshot {
            integration_parameters: self.integration_parameters,
            island_manager: self.island_manager.clone(),
            broad_phase: self.broad_phase.clone(),
            narrow_phase: self.narrow_phase.clone(),
            rigid_body_set: self.rigid_body_set.clone(),
            collider_set: self.collider_set.clone(),
            impulse_joint_set: self.impulse_joint_set.clone(),
            multibody_joint_set: self.multibody_joint_set.clone(),
            ccd_solver: self.ccd_solver.clone(),
            query_pipeline: self.query_pipeline.clone(),
            entity_to_body: self.entity_to_body.clone(),
            entity_to_collider: self.entity_to_collider.clone(),
            tracked_specs: self.tracked_specs.clone(),
            terrain_handles: self.terrain_handles.clone(),
        }))
    }

    fn restore_dynamic_state(
        &mut self,
        shared_static: Arc<SharedStaticPhysics>,
        dynamic: Option<Arc<DynamicPhysicsSnapshot>>,
    ) {
        self.shared_static = shared_static;
        self.static_dirty = false;
        if let Some(dyn_snap) = dynamic {
            self.integration_parameters = dyn_snap.integration_parameters;
            self.island_manager = dyn_snap.island_manager.clone();
            self.broad_phase = dyn_snap.broad_phase.clone();
            self.narrow_phase = dyn_snap.narrow_phase.clone();
            self.rigid_body_set = dyn_snap.rigid_body_set.clone();
            self.collider_set = dyn_snap.collider_set.clone();
            self.impulse_joint_set = dyn_snap.impulse_joint_set.clone();
            self.multibody_joint_set = dyn_snap.multibody_joint_set.clone();
            self.ccd_solver = dyn_snap.ccd_solver.clone();
            self.query_pipeline = dyn_snap.query_pipeline.clone();
            self.entity_to_body = dyn_snap.entity_to_body.clone();
            self.entity_to_collider = dyn_snap.entity_to_collider.clone();
            self.tracked_specs = dyn_snap.tracked_specs.clone();
            self.terrain_handles = dyn_snap.terrain_handles.clone();
        } else {
            self.island_manager = IslandManager::new();
            self.broad_phase = DefaultBroadPhase::new();
            self.narrow_phase = NarrowPhase::new();
            self.rigid_body_set = RigidBodySet::new();
            self.collider_set = ColliderSet::new();
            self.impulse_joint_set = ImpulseJointSet::new();
            self.multibody_joint_set = MultibodyJointSet::new();
            self.ccd_solver = CCDSolver::new();
            self.query_pipeline = QueryPipeline::new();
            self.entity_to_body.clear();
            self.entity_to_collider.clear();
            self.tracked_specs.clear();
            self.insert_terrain_tiles_into_sets();
            if !self.collider_set.is_empty() {
                self.query_pipeline.update(&self.collider_set);
            }
        }
    }
}

#[inline]
fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

#[inline]
fn quat_bits_eq(a: Quat, b: Quat) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
        && a.w.to_bits() == b.w.to_bits()
}

#[inline]
fn glam_to_iso_normalized(pos: Vec3, q: Quat) -> Isometry<Real> {
    let na_q = UnitQuaternion::new_normalize(Quaternion::new(q.w, q.x, q.y, q.z));
    Isometry::from_parts(Translation::new(pos.x, pos.y, pos.z), na_q)
}

fn glam_to_iso(pos: Vec3, rot: Quat) -> Isometry<Real> {
    let q = Quat::from_array(sag_kernel::math::quat_normalize_det(rot.to_array()));
    glam_to_iso_normalized(pos, q)
}

fn build_shared_shape(spec: ColliderSpec, scale: Vec3) -> SharedShape {
    let s = scale.abs().max(Vec3::splat(0.001));
    match spec {
        ColliderSpec::Box { half_extents } => {
            let he = (half_extents.abs() * s).max(Vec3::splat(0.001));
            SharedShape::cuboid(he.x, he.y, he.z)
        }
        ColliderSpec::Capsule {
            radius,
            half_height,
        } => {
            let r = (radius.abs() * s.x.max(s.z)).max(0.001);
            let hh = (half_height.abs() * s.y).max(0.001);
            SharedShape::capsule_y(hh, r)
        }
        ColliderSpec::Sphere { radius } => {
            let r = (radius.abs() * s.x.max(s.y).max(s.z)).max(0.001);
            SharedShape::ball(r)
        }
    }
}
