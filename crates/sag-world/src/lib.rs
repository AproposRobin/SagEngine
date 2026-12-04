//! `sag-world` — Custom AI-First Archetypal SoA ECS, Copy-on-Write Snapshot Ring,
//! Depth-Bucketed Hierarchy, Runtime Schema Registry, Deterministic RON Level Manifests,
//! and Rapier3D Physics + Symbolic Spatial Probes.

pub mod chunk;
pub mod components;
pub mod entity;
pub mod error;
pub mod hierarchy;
pub mod manifest;
pub mod physics;
pub mod schema;
pub mod snapshot;
pub mod sparse;
pub mod world;

pub use chunk::{ArchetypeStore, ColumnLayout, RawSoaChunk, CHUNK_BYTES};
pub use components::{
    BodyKind, ColliderSpec, ComponentMask, DashState, GlobalTransform, Health, LocalTransform,
    PhysicsBody, PlayerControlled, SemanticMeta, Velocity, COMP_DASH_STATE, COMP_GLOBAL_TRANSFORM,
    COMP_HEALTH, COMP_LOCAL_TRANSFORM, COMP_PHYSICS_BODY, COMP_PLAYER_CONTROLLED,
    COMP_SEMANTIC_META, COMP_VELOCITY,
};
pub use entity::{
    EntityId, EntityMeta, FLAG_HUMAN_LOCKED, FLAG_PERSISTENT, FLAG_REPLICATED, FLAG_UNREVIEWED,
};
pub use error::{WorldError, WorldResult};
pub use hierarchy::{HierarchyEntry, HierarchyGraph};
pub use manifest::{
    deserialize_level_ron, export_manifest, import_manifest, load_level_ron, save_level_ron,
    serialize_level_ron, EntityRecord, LevelManifest,
};
pub use physics::{
    ClearanceReport, ClippingPair, ElevationSlice, PhysicsWorld, RaycastHit, ReachabilityReport,
    SightlineReport,
};
pub use schema::{
    migrate_json_record, ComponentSchema, FieldDescriptor, FieldKind, MigrationReport,
    SchemaRegistry,
};
pub use snapshot::{SnapshotRing, WorldSnapshot};
pub use sparse::{Relation, SparseTable};
pub use world::World;

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};
    use std::time::Instant;

    /// 1. Generational EntityId recycling & flags
    #[test]
    fn test_generational_entity_recycling_and_flags() {
        let mut world = World::new();
        let e1 = world.spawn_in_partition(3, FLAG_PERSISTENT);
        let e2 = world.spawn();

        assert!(world.is_alive(e1));
        assert!(world.is_alive(e2));
        assert_eq!(e1.index(), 0);
        assert_eq!(e1.generation(), 1);
        assert_eq!(e1.partition(), 3);
        assert!(world.has_flag(e1, FLAG_PERSISTENT));
        assert!(!world.is_human_locked(e1));

        let locked = world.set_flag(e1, FLAG_HUMAN_LOCKED | FLAG_UNREVIEWED).unwrap();
        assert!(locked.is_human_locked());
        assert!(locked.is_unreviewed());
        assert!(world.is_human_locked(e1));
        assert!(world.is_unreviewed(e1));

        let reviewed = world.clear_flag(e1, FLAG_UNREVIEWED).unwrap();
        assert!(!reviewed.is_unreviewed());
        assert!(reviewed.is_human_locked());
        assert!(!world.is_unreviewed(e1));

        // Despawn e1 and verify stale handle rejection
        assert!(world.despawn(e1));
        assert!(!world.is_alive(e1));
        assert!(!world.is_alive(locked));
        assert!(!world.despawn(e1));
        assert!(world.set_health(e1, Health::new(50.0)).is_err());

        // Spawn e3 -> reuses index 0 with incremented generation (2)
        let e3 = world.spawn();
        assert_eq!(e3.index(), e1.index());
        assert_eq!(e3.generation(), e1.generation() + 1);
        assert!(world.is_alive(e3));
        assert!(!world.is_alive(e1));
        assert_eq!(world.entity_count(), 2);
    }

    /// 2. CoW Snapshot fork, mutation, rollback, and exact `state_hash()` identity
    #[test]
    fn test_cow_snapshot_fork_mutate_rollback_and_hash_identity() {
        let mut world = World::new();
        world.set_tick(10);

        let mut ids = Vec::new();
        for i in 0..300 {
            let e = world.spawn();
            world
                .set_local_transform(e, LocalTransform::from_position(Vec3::new(i as f32, 1.0, 0.0)))
                .unwrap();
            world
                .set_velocity(e, Velocity::linear(Vec3::new(1.0, 0.0, 0.0)))
                .unwrap();
            ids.push(e);
        }
        world.add_tag(ids[0], "hero").unwrap();
        world.set_flag(ids[0], FLAG_HUMAN_LOCKED).unwrap();

        let hash_before = world.state_hash();
        let snap = world.commit_snapshot();
        assert_eq!(snap.tick, 10);
        assert_eq!(snap.state_hash, hash_before);

        // Verify CoW sharing across multi-chunk archetype
        let mov_arch = world
            .archetypes()
            .iter()
            .find(|a| a.component_mask == (COMP_LOCAL_TRANSFORM | COMP_VELOCITY))
            .unwrap();
        assert!(mov_arch.chunk_count() >= 2);
        assert!(mov_arch.is_chunk_shared(0));
        assert!(mov_arch.is_chunk_shared(1));

        // Fork an independent world for speculative fast-forward
        let mut fork = world.fork_snapshot();
        assert_eq!(fork.state_hash(), hash_before);
        for _ in 0..30 {
            fork.advance_tick();
            fork.integrate_velocities(1.0 / 60.0);
        }
        assert_ne!(fork.state_hash(), hash_before);
        // Parent world must remain completely untouched
        assert_eq!(world.state_hash(), hash_before);

        // Mutate parent world, spawn/despawn, then roll back to tick 10
        world.advance_tick();
        world.integrate_velocities(0.5);
        world.despawn(ids[5]);
        let extra = world.spawn();
        world.set_health(extra, Health::new(42.0)).unwrap();
        assert_ne!(world.state_hash(), hash_before);

        world.restore_snapshot(10).unwrap();
        assert_eq!(world.tick(), 10);
        assert_eq!(world.entity_count(), 300);
        assert!(world.is_alive(ids[5]));
        assert!(!world.is_alive(extra));
        assert_eq!(world.state_hash(), hash_before);
        assert_eq!(
            world.get_local_transform(ids[0]).unwrap().position,
            Vec3::new(0.0, 1.0, 0.0)
        );
    }

    /// 3. Hierarchy depth propagation & cycle rejection
    #[test]
    fn test_hierarchy_depth_propagation_and_cycle_rejection() {
        let mut world = World::new();
        let root = world.spawn();
        let child = world.spawn();
        let grandchild = world.spawn();

        world
            .set_local_transform(
                root,
                LocalTransform {
                    position: Vec3::new(10.0, 0.0, 0.0),
                    rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        world
            .set_local_transform(child, LocalTransform::from_position(Vec3::new(2.0, 0.0, 0.0)))
            .unwrap();
        world
            .set_local_transform(
                grandchild,
                LocalTransform::from_position(Vec3::new(0.0, 3.0, 0.0)),
            )
            .unwrap();

        world.set_parent(child, root).unwrap();
        world.set_parent(grandchild, child).unwrap();

        // Direct and transitive cycles must fail with SAG_E031_HIERARCHY_CYCLE
        assert!(matches!(
            world.set_parent(root, root),
            Err(WorldError::HierarchyCycle { .. })
        ));
        assert!(matches!(
            world.set_parent(root, grandchild),
            Err(WorldError::HierarchyCycle { .. })
        ));

        assert_eq!(world.hierarchy().levels().len(), 3);
        world.sync_hierarchy();

        // Root rotated +90 deg around Y maps local +X (2,0,0) -> world (0,0,-2)
        let child_pos = world.get_global_transform(child).unwrap().translation();
        assert!((child_pos - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-4);

        let gc_pos = world.get_global_transform(grandchild).unwrap().translation();
        assert!((gc_pos - Vec3::new(10.0, 3.0, -2.0)).length() < 1e-4);
    }

    /// 4. Schema drift live migration
    #[test]
    fn test_schema_drift_live_migration() {
        let mut reg = SchemaRegistry::with_core_schemas();
        let v1_hash = reg.schema_hash("DashState").unwrap();

        let v2_schema = ComponentSchema::new(
            "DashState",
            2,
            vec![
                FieldDescriptor::new("cooldown_sec", FieldKind::F32, serde_json::json!(0.0))
                    .with_renamed_from("remaining_cd"),
                FieldDescriptor::new("max_charges", FieldKind::U32, serde_json::json!(3)),
            ],
        );

        let mut live_records = vec![
            serde_json::json!({ "remaining_cd": 0.75, "active_timer": 0.1 }),
            serde_json::json!({ "remaining_cd": 0.0, "active_timer": 0.0 }),
        ];

        let report = reg.migrate_batch(v2_schema, &mut live_records);
        assert_eq!(report.old_hash, v1_hash);
        assert_ne!(report.old_hash, report.new_hash);
        assert_eq!(report.entities_migrated, 2);
        assert_eq!(report.added_fields, vec!["max_charges"]);
        assert_eq!(report.removed_fields, vec!["active_timer"]);
        assert_eq!(
            report.renamed_fields,
            vec![("remaining_cd".to_string(), "cooldown_sec".to_string())]
        );
        assert_eq!(live_records[0]["cooldown_sec"], serde_json::json!(0.75));
        assert_eq!(live_records[0]["max_charges"], serde_json::json!(3));
        assert!(live_records[0].get("active_timer").is_none());
    }

    /// 5. Rapier3D deterministic simulation, sightline, clipping, clearance, reachability, and ASCII elevation slice
    #[test]
    fn test_rapier3d_determinism_and_symbolic_spatial_probes() {
        let build_arena = || -> (World, EntityId, EntityId) {
            let mut w = World::new();

            // Static floor spanning [-10..10] x [-10..10], top at y = 0.0
            let floor = w.spawn();
            w.set_local_transform(floor, LocalTransform::from_position(Vec3::new(0.0, -0.5, 0.0)))
                .unwrap();
            w.set_physics_body(floor, PhysicsBody::static_box(Vec3::new(10.0, 0.5, 10.0)))
                .unwrap();

            // Partial dividing wall at x = 0, z in [-3..3], y in [0..3] (can walk around z=4!)
            let wall = w.spawn();
            w.set_local_transform(wall, LocalTransform::from_position(Vec3::new(0.0, 1.5, 0.0)))
                .unwrap();
            w.set_physics_body(wall, PhysicsBody::static_box(Vec3::new(0.5, 1.5, 3.0)))
                .unwrap();

            // Dynamic ball dropped at (-5, 5, 0)
            let ball = w.spawn();
            w.set_local_transform(ball, LocalTransform::from_position(Vec3::new(-5.0, 5.0, 0.0)))
                .unwrap();
            w.set_velocity(ball, Velocity::default()).unwrap();
            w.set_physics_body(ball, PhysicsBody::dynamic_sphere(0.5, true))
                .unwrap();

            w.rebuild_physics();
            (w, wall, ball)
        };

        // Determinism check: two independent worlds stepped 60 ticks must produce identical state_hash!
        let (mut w1, wall1, ball1) = build_arena();
        let (mut w2, _, _) = build_arena();
        for _ in 0..60 {
            w1.advance_tick();
            w1.step_physics(1.0 / 60.0);
            w2.advance_tick();
            w2.step_physics(1.0 / 60.0);
        }
        assert_eq!(w1.state_hash(), w2.state_hash());
        // Ball should have fallen toward the floor
        assert!(w1.get_local_transform(ball1).unwrap().position.y < 3.5);

        // Sightline blocked by wall vs clear above/around wall
        let blocked_los = w1
            .physics()
            .check_sightline(Vec3::new(-3.0, 1.0, 0.0), Vec3::new(3.0, 1.0, 0.0));
        assert!(!blocked_los.clear);
        assert_eq!(blocked_los.blocker, Some(wall1.canonical()));

        let clear_los = w1
            .physics()
            .check_sightline(Vec3::new(-3.0, 1.0, 6.0), Vec3::new(3.0, 1.0, 6.0));
        assert!(clear_los.clear);
        assert_eq!(clear_los.blocker, None);

        // Clearance probe: clear in open space, blocked inside wall
        let open_clr = w1.physics().check_clearance(Vec3::new(4.0, 0.05, 4.0), 0.4, 1.8);
        assert!(open_clr.clear);
        let wall_clr = w1.physics().check_clearance(Vec3::new(0.0, 0.05, 0.0), 0.4, 1.8);
        assert!(!wall_clr.clear);
        assert!(wall_clr.blocking_entities.contains(&wall1.canonical()));

        // Reachability probe: routes around the partial wall from (-3, 0, 0) to (3, 0, 0)
        let reach_open = w1.physics().check_reachability(
            &w1,
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            0.4,
        );
        assert!(reach_open.reachable);
        assert!(reach_open.path_length > 6.0);
        assert!(reach_open.waypoints.len() >= 3);

        // Sealed barrier across entire arena must report unreachable
        let mut sealed = w1.fork_snapshot();
        let full_wall = sealed.spawn();
        sealed
            .set_local_transform(full_wall, LocalTransform::from_position(Vec3::new(0.0, 1.5, 0.0)))
            .unwrap();
        sealed
            .set_physics_body(full_wall, PhysicsBody::static_box(Vec3::new(0.5, 1.5, 11.0)))
            .unwrap();
        let reach_blocked = sealed.physics().check_reachability(
            &sealed,
            Vec3::new(-3.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            0.4,
        );
        assert!(!reach_blocked.reachable);
        assert!(reach_blocked.blocked_reason.is_some());

        // Clipping probe: no clipping initially, then spawn an overlapping static crate inside wall
        let clip_before = w1.physics().check_clipping(&w1);
        let crate_e = w1.spawn();
        w1.set_local_transform(crate_e, LocalTransform::from_position(Vec3::new(0.2, 1.5, 0.0)))
            .unwrap();
        w1.set_physics_body(crate_e, PhysicsBody::static_box(Vec3::splat(0.5)))
            .unwrap();
        let clip_after = w1.physics().check_clipping(&w1);
        assert!(clip_after.len() > clip_before.len());
        assert!(clip_after
            .iter()
            .any(|p| p.entity_a == wall1.canonical() && p.entity_b == crate_e.canonical()));

        // ASCII elevation slice
        let slice = w1
            .physics()
            .elevation_slice_ascii(&w1, [-6.0, -6.0], [6.0, 6.0], 12);
        assert_eq!(slice.grid_res, 12);
        assert_eq!(slice.heights.len(), 144);
        assert!(slice.ascii.contains('_')); // floor
        assert!(slice.ascii.contains('+')); // 3m wall
    }

    /// 6. RON manifest deterministic round-trip
    #[test]
    fn test_ron_manifest_deterministic_roundtrip() {
        let mut world = World::new();
        world.set_tick(42);

        let root = world.spawn_in_partition(1, FLAG_PERSISTENT | FLAG_HUMAN_LOCKED);
        world
            .set_local_transform(root, LocalTransform::from_position(Vec3::new(1.0, 2.0, 3.0)))
            .unwrap();
        world
            .set_semantic_meta(
                root,
                SemanticMeta {
                    name: "ArenaFloor".into(),
                    role: "ground".into(),
                    slot_id: "slot://arena/floor".into(),
                    volume_id: Some("vol_main".into()),
                    blueprint_id: None,
                    config_refs: vec!["movement".into(), "dash".into()],
                },
            )
            .unwrap();
        world
            .set_physics_body(root, PhysicsBody::static_box(Vec3::new(15.0, 0.5, 15.0)))
            .unwrap();
        world.add_tag(root, "walkable").unwrap();

        let player = world.spawn_in_partition(2, FLAG_REPLICATED | FLAG_PERSISTENT);
        world
            .set_local_transform(player, LocalTransform::from_position(Vec3::new(0.0, 1.0, 0.0)))
            .unwrap();
        world.set_velocity(player, Velocity::linear(Vec3::new(0.5, 0.0, 0.0))).unwrap();
        world.set_health(player, Health { current: 85.0, max: 100.0 }).unwrap();
        world
            .set_dash_state(
                player,
                DashState {
                    remaining_cd: 0.4,
                    active_timer: 0.1,
                },
            )
            .unwrap();
        world
            .set_player_controlled(player, PlayerControlled::default())
            .unwrap();
        world.set_parent(player, root).unwrap();
        world.add_relation(player, "InsideVolume", root).unwrap();
        world.sync_hierarchy();

        let ron1 = serialize_level_ron(&world).unwrap();
        let loaded = deserialize_level_ron(&ron1).unwrap();
        let ron2 = serialize_level_ron(&loaded).unwrap();

        // Identical text output and identical blake3 state hash!
        assert_eq!(ron1, ron2);
        assert_eq!(world.state_hash(), loaded.state_hash());
        assert!(loaded.is_human_locked(root));
        assert_eq!(loaded.parent_of(player), Some(root.canonical()));
        assert!(loaded.has_tag(root, "walkable"));

        // Also test disk save/load round-trip in temp directory
        let tmp_path = std::env::temp_dir().join("sag_world_manifest_roundtrip_test.ron");
        save_level_ron(&world, &tmp_path).unwrap();
        let from_disk = load_level_ron(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(world.state_hash(), from_disk.state_hash());
    }

    /// 7. Headless simulation throughput benchmark verifying `>= 1,000 ticks/sec` on 10,000 entities
    #[test]
    #[ignore]
    fn bench_headless_10k_throughput() {
        let mut world = World::new();
        for i in 0..10_000 {
            let e = world.spawn();
            world
                .set_local_transform(
                    e,
                    LocalTransform::from_position(Vec3::new((i % 100) as f32, 0.0, (i / 100) as f32)),
                )
                .unwrap();
            world
                .set_velocity(e, Velocity::linear(Vec3::new(1.0, 0.0, -0.5)))
                .unwrap();
        }
        assert_eq!(world.entity_count(), 10_000);

        let ticks: u32 = 2_000;
        let dt = 1.0 / 60.0;
        let start = Instant::now();
        for _ in 0..ticks {
            world.advance_tick();
            world.integrate_velocities(dt);
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ticks_per_sec = (ticks as f64) / elapsed;
        assert!(
            ticks_per_sec >= 1_000.0,
            "headless 10k throughput {:.1} ticks/s fell below 1,000 ticks/s ceiling",
            ticks_per_sec
        );
    }
}
