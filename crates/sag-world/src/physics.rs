use crate::components::{BodyKind, ColliderSpec, PhysicsBody};
use crate::entity::EntityId;
use crate::world::World;
use glam::{Quat, Vec3};
use rapier3d::na::{Quaternion, UnitQuaternion};
use rapier3d::parry::query::contact;
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;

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
    tracked_specs: BTreeMap<EntityId, PhysicsBody>,
}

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
        }
    }

    /// Number of active rigid bodies currently synchronized in Rapier.
    #[inline]
    pub fn body_count(&self) -> usize {
        self.entity_to_body.len()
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

        // Iterate entities in strictly sorted EntityId order for bit-exact Rapier insertion order.
        for entity in world.entities() {
            let Some(&body) = world.get_physics_body(entity) else {
                continue;
            };
            let lt = world
                .get_local_transform(entity)
                .copied()
                .unwrap_or_default();
            let vel = world.get_velocity(entity).copied().unwrap_or_default();
            let canonical = entity.canonical();

            let iso = glam_to_iso(lt.position, lt.rotation);
            let mut rb_builder = match body.kind {
                BodyKind::Static => RigidBodyBuilder::fixed(),
                BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
                BodyKind::Kinematic => RigidBodyBuilder::kinematic_position_based(),
            };
            rb_builder = rb_builder
                .position(iso)
                .ccd_enabled(body.ccd)
                .user_data(canonical.raw() as u128);
            if body.kind == BodyKind::Dynamic {
                rb_builder = rb_builder
                    .linvel(vector![vel.linear.x, vel.linear.y, vel.linear.z])
                    .angvel(vector![vel.angular.x, vel.angular.y, vel.angular.z]);
            }

            let rb_handle = self.rigid_body_set.insert(rb_builder.build());
            let shape = build_shared_shape(body.collider, lt.scale);
            let collider = ColliderBuilder::new(shape)
                .user_data(canonical.raw() as u128)
                .build();
            let col_handle =
                self.collider_set
                    .insert_with_parent(collider, rb_handle, &mut self.rigid_body_set);

            self.entity_to_body.insert(canonical, rb_handle);
            self.entity_to_collider.insert(canonical, col_handle);
            self.tracked_specs.insert(canonical, body);
        }

        self.query_pipeline.update(&self.collider_set);
    }

    /// Advance the Rapier3D simulation by `dt` seconds and write back transforms & velocities to `world`.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        // Detect structural changes (spawned, despawned, or modified PhysicsBody) deterministically.
        let mut current_specs: BTreeMap<EntityId, PhysicsBody> = BTreeMap::new();
        for entity in world.entities() {
            if let Some(&body) = world.get_physics_body(entity) {
                current_specs.insert(entity.canonical(), body);
            }
        }

        if current_specs != self.tracked_specs {
            self.rebuild_from_world(world);
        } else {
            // Sync any external ECS mutations (e.g., velocity impulses or kinematic moves) into Rapier.
            for (&canonical, &rb_handle) in &self.entity_to_body {
                let Some(rb) = self.rigid_body_set.get_mut(rb_handle) else {
                    continue;
                };
                let body = self.tracked_specs[&canonical];
                if let Some(&lt) = world.get_local_transform(canonical) {
                    let iso = glam_to_iso(lt.position, lt.rotation);
                    match body.kind {
                        BodyKind::Static => {
                            let t = rb.translation();
                            let cur_pos = Vec3::new(t.x, t.y, t.z);
                            if (cur_pos - lt.position).length_squared() > 1e-10 {
                                rb.set_position(iso, false);
                            }
                        }
                        BodyKind::Kinematic => {
                            rb.set_next_kinematic_position(iso);
                        }
                        BodyKind::Dynamic => {
                            let t = rb.translation();
                            let cur_pos = Vec3::new(t.x, t.y, t.z);
                            if (cur_pos - lt.position).length_squared() > 1e-8 {
                                rb.set_position(iso, true);
                            }
                            if let Some(&vel) = world.get_velocity(canonical) {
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

        // Write simulated dynamic body state back into ECS in deterministic BTreeMap order.
        for (&canonical, &rb_handle) in &self.entity_to_body {
            let body = self.tracked_specs[&canonical];
            if body.kind != BodyKind::Dynamic {
                continue;
            }
            let Some(rb) = self.rigid_body_set.get(rb_handle) else {
                continue;
            };
            let t = rb.translation();
            let r = rb.rotation();
            let new_pos = Vec3::new(t.x, t.y, t.z);
            let new_rot = Quat::from_xyzw(r.i, r.j, r.k, r.w);

            if let Some(lt) = world.get_local_transform_mut(canonical) {
                lt.position = new_pos;
                lt.rotation = new_rot;
            }

            let lv = rb.linvel();
            let av = rb.angvel();
            if let Some(vel) = world.get_velocity_mut(canonical) {
                vel.linear = Vec3::new(lv.x, lv.y, lv.z);
                vel.angular = Vec3::new(av.x, av.y, av.z);
            }

            // Update `PlayerControlled::grounded` via downward foot-ray probe if present.
            if world.get_player_controlled(canonical).is_some() {
                let half_h = body.collider.half_extents_aabb().y;
                let ray = Ray::new(point![new_pos.x, new_pos.y, new_pos.z], vector![0.0, -1.0, 0.0]);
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
                if let Some(pc) = world.get_player_controlled_mut(canonical) {
                    pc.grounded = grounded;
                }
            }
        }
    }

    /// Cast a ray from `origin` along `dir` up to `max_toi` meters and return the closest hit.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_toi: f32) -> Option<RaycastHit> {
        let len_sq = dir.length_squared();
        if len_sq < 1e-12 || max_toi < 0.0 {
            return None;
        }
        let d = dir / len_sq.sqrt();
        let ray = Ray::new(point![origin.x, origin.y, origin.z], vector![d.x, d.y, d.z]);

        let (handle, hit) = self.query_pipeline.cast_ray_and_get_normal(
            &self.rigid_body_set,
            &self.collider_set,
            &ray,
            max_toi,
            true,
            QueryFilter::default(),
        )?;

        let collider = self.collider_set.get(handle)?;
        let entity = EntityId(collider.user_data as u64);
        let point = origin + d * hit.time_of_impact;
        let normal = Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);

        Some(RaycastHit {
            entity,
            point,
            normal,
            toi: hit.time_of_impact,
        })
    }

    /// Check unobstructed line of sight between `from` and `to`.
    pub fn check_sightline(&self, from: Vec3, to: Vec3) -> SightlineReport {
        let delta = to - from;
        let distance = delta.length();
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
    /// (including Static-vs-Static level-layout overlaps ignored by dynamic solvers).
    pub fn check_clipping(&self, world: &World) -> Vec<ClippingPair> {
        struct Entry {
            entity: EntityId,
            iso: Isometry<Real>,
            shape: SharedShape,
            aabb_min: Vec3,
            aabb_max: Vec3,
        }

        let mut entries: Vec<Entry> = Vec::new();
        for entity in world.entities() {
            let Some(&body) = world.get_physics_body(entity) else {
                continue;
            };
            let lt = world
                .get_local_transform(entity)
                .copied()
                .unwrap_or_default();
            let iso = glam_to_iso(lt.position, lt.rotation);
            let shape = build_shared_shape(body.collider, lt.scale);
            let aabb = shape.compute_aabb(&iso);
            entries.push(Entry {
                entity: entity.canonical(),
                iso,
                shape,
                aabb_min: Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z),
                aabb_max: Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z),
            });
        }

        let mut pairs = Vec::new();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let a = &entries[i];
                let b = &entries[j];
                // Fast AABB broad-phase rejection
                if a.aabb_max.x <= b.aabb_min.x
                    || b.aabb_max.x <= a.aabb_min.x
                    || a.aabb_max.y <= b.aabb_min.y
                    || b.aabb_max.y <= a.aabb_min.y
                    || a.aabb_max.z <= b.aabb_min.z
                    || b.aabb_max.z <= a.aabb_min.z
                {
                    continue;
                }

                if let Ok(Some(c)) = contact(&a.iso, &*a.shape, &b.iso, &*b.shape, 0.0) {
                    if c.dist < -1e-4 {
                        let p1 = Vec3::new(c.point1.x, c.point1.y, c.point1.z);
                        let p2 = Vec3::new(c.point2.x, c.point2.y, c.point2.z);
                        pairs.push(ClippingPair {
                            entity_a: a.entity,
                            entity_b: b.entity,
                            penetration: -c.dist,
                            contact_point: (p1 + p2) * 0.5,
                        });
                    }
                }
            }
        }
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

        // Collect static collider world AABBs deterministically.
        let mut static_aabbs: Vec<(Vec3, Vec3)> = Vec::new();
        for entity in world.entities() {
            let Some(&body) = world.get_physics_body(entity) else {
                continue;
            };
            if body.kind != BodyKind::Static {
                continue;
            }
            let lt = world
                .get_local_transform(entity)
                .copied()
                .unwrap_or_default();
            let iso = glam_to_iso(lt.position, lt.rotation);
            let shape = build_shared_shape(body.collider, lt.scale);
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
            let gx = ((p.x - min_x) / cell_size).round().clamp(0.0, (cols - 1) as f32) as usize;
            let gz = ((p.z - min_z) / cell_size).round().clamp(0.0, (rows - 1) as f32) as usize;
            (gx, gz)
        };
        let cell_to_world_xz = |gx: usize, gz: usize| -> (f32, f32) {
            (min_x + gx as f32 * cell_size, min_z + gz as f32 * cell_size)
        };

        let start = world_to_cell(from);
        let goal = world_to_cell(to);

        // Precompute per-cell surface elevation and obstacle blockage.
        let total = cols * rows;
        let mut elevations = vec![from.y; total];
        let mut blocked = vec![false; total];
        let mut has_any_floor = false;

        for gz in 0..rows {
            for gx in 0..cols {
                let idx = gz * cols + gx;
                let (wx, wz) = cell_to_world_xz(gx, gz);

                // Find highest static surface at (wx, wz) suitable as a floor/step.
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

        // If the world has static floors, mark cells without any floor or with vertical walls blocking agent.
        for gz in 0..rows {
            for gx in 0..cols {
                let idx = gz * cols + gx;
                let (wx, wz) = cell_to_world_xz(gx, gz);
                let surf_y = elevations[idx];

                // Check if any static collider inflated horizontally by `radius` blocks the agent body.
                let mut is_blocked = false;
                for &(lo, hi) in &static_aabbs {
                    if wx >= lo.x - radius
                        && wx <= hi.x + radius
                        && wz >= lo.z - radius
                        && wz <= hi.z + radius
                    {
                        if hi.y > surf_y + max_step_height && lo.y < surf_y + agent_height {
                            is_blocked = true;
                            break;
                        }
                    }
                }

                // Also if there are explicit floor colliders, avoid walking over empty void.
                if !is_blocked && has_any_floor {
                    let on_surface = static_aabbs
                        .iter()
                        .any(|&(lo, hi)| wx >= lo.x && wx <= hi.x && wz >= lo.z && wz <= hi.z);
                    if !on_surface {
                        // Only block void if start itself IS on a floor collider.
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

        // Deterministic integer-cost 8-connected A* (`1000` per cardinal cell, `1414` diagonal).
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
        // Heap element: Reverse((f_cost, g_cost, gz, gx)) for 100% deterministic tie breaking.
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

                // Prevent diagonal corner cutting around obstacles.
                if dx != 0 && dz != 0 {
                    let adj1 = cz * cols + nx;
                    let adj2 = nz * cols + cx;
                    if blocked[adj1] || blocked[adj2] {
                        continue;
                    }
                }

                // 2.5D step height constraint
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
                blocked_reason: Some("no walkable 2.5D path exists between start and goal".into()),
                nodes_expanded,
            };
        }

        // Reconstruct waypoints from goal back to start.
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
            path_length += (pair[1] - pair[0]).length();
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
        for entity in world.entities() {
            let Some(&body) = world.get_physics_body(entity) else {
                continue;
            };
            let lt = world
                .get_local_transform(entity)
                .copied()
                .unwrap_or_default();
            let iso = glam_to_iso(lt.position, lt.rotation);
            let shape = build_shared_shape(body.collider, lt.scale);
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

                // Combine analytic AABB top surface with Rapier raycast if synchronized.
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

fn glam_to_iso(pos: Vec3, rot: Quat) -> Isometry<Real> {
    let q = if rot.length_squared() > 1e-8 {
        rot.normalize()
    } else {
        Quat::IDENTITY
    };
    let na_q = UnitQuaternion::new_normalize(Quaternion::new(q.w, q.x, q.y, q.z));
    Isometry::from_parts(Translation::new(pos.x, pos.y, pos.z), na_q)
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
