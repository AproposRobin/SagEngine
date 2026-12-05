//! `sag-world` — Custom AI-First Dynamic `65,535`-Component Archetypal SoA ECS,
//! Copy-on-Write Snapshot Ring, `256m` Cell-Relative `WorldPos` Streaming, Crash-Safe WAL
//! Persistence, Depth-Bucketed Socket Hierarchy, Runtime Binary Schema Migration,
//! and Pluggable Rapier3D Physics + Symbolic Spatial Probes (`TDD-004`).

pub mod cell;
pub mod chunk;
pub mod components;
pub mod entity;
pub mod error;
pub mod gameplay;
pub mod hierarchy;
pub mod manifest;
pub mod persistence;
pub mod physics;
pub mod pie;
pub mod schema;
pub mod snapshot;
pub mod sparse;
pub mod spatial;
pub mod world;

pub use cell::{
    ActiveVistaCell, AsyncWorldCellLoader, CellCoord2D, CellStreamingReport, HlodClusterProxy,
    PreparedCellTicket, VoxelVistaSpec, WorldCellManifest, WorldCellStreamer,
    WorldCellStreamingPolicy, WorldPos, WORLD_CELL_HALF_M, WORLD_CELL_SIZE_M,
};
pub use chunk::{
    ArchetypeChunk, ArchetypeStore, ChunkColMut, ChunkColRef, ColumnLayout, RawSoaChunk,
    SlabPageStorage, TableGraph, TableSignature, CHUNK_BYTES,
};
pub use components::{
    extract_f32_byte_offsets, ArchetypeInstance, ArchetypeRegistry, BodyKind, ColliderSpec,
    ComponentMask, ComponentRegistry, ComponentTypeInfo, DashState, GlobalTransform, Health,
    LocalTransform, ObjectArchetypeManifest, PhysicsBody, PlayerControlled, PrevGlobalTransform,
    SemanticMeta, SocketDef, Velocity, COMP_ARCHETYPE_INSTANCE, COMP_BIT_ARCHETYPE_INSTANCE,
    COMP_BIT_DASH_STATE, COMP_BIT_GLOBAL_TRANSFORM, COMP_BIT_HEALTH, COMP_BIT_LOCAL_TRANSFORM,
    COMP_BIT_PAWN_INPUT, COMP_BIT_PAWN, COMP_BIT_PHYSICS_BODY, COMP_BIT_PLAYER_CONTROLLED,
    COMP_BIT_PLAYER_CONTROLLER, COMP_BIT_PLAYER_START, COMP_BIT_PREV_GLOBAL_TRANSFORM,
    COMP_BIT_SEMANTIC_META, COMP_BIT_VELOCITY, COMP_BIT_WORLD_POS, COMP_DASH_STATE,
    COMP_GLOBAL_TRANSFORM, COMP_HEALTH, COMP_ID_ARCHETYPE_INSTANCE, COMP_ID_DASH_STATE,
    COMP_ID_GLOBAL_TRANSFORM, COMP_ID_HEALTH, COMP_ID_LOCAL_TRANSFORM, COMP_ID_PAWN,
    COMP_ID_PAWN_INPUT, COMP_ID_PHYSICS_BODY, COMP_ID_PLAYER_CONTROLLED,
    COMP_ID_PLAYER_CONTROLLER, COMP_ID_PLAYER_START, COMP_ID_PREV_GLOBAL_TRANSFORM,
    COMP_ID_SEMANTIC_META, COMP_ID_VELOCITY, COMP_ID_WORLD_POS, COMP_LOCAL_TRANSFORM, COMP_PAWN,
    COMP_PAWN_INPUT, COMP_PHYSICS_BODY, COMP_PLAYER_CONTROLLED, COMP_PLAYER_CONTROLLER,
    COMP_PLAYER_START, COMP_PREV_GLOBAL_TRANSFORM, COMP_SEMANTIC_META, COMP_VELOCITY,
    COMP_WORLD_POS, FIRST_DYNAMIC_COMPONENT_ID,
};
pub use entity::{
    ArchetypeNetIndex, ComponentId, EcsTableId, EntityId, EntityMeta, EntityMetaPage,
    EntityMetaTable, ObjectArchetypeId, SocketHash, ENTITY_META_PAGE_SLOTS, FLAG16_DORMANT,
    FLAG16_HUMAN_LOCKED, FLAG16_INSTANCE_LOCKED, FLAG16_PERSISTENT, FLAG16_REPLICATED,
    FLAG16_TRANSFORM_LOCKED, FLAG16_UNREVIEWED, FLAG_HUMAN_LOCKED, FLAG_PERSISTENT,
    FLAG_REPLICATED, FLAG_UNREVIEWED,
};
pub use error::{WorldError, WorldResult};
pub use gameplay::{
    spawn_and_possess_pie_players, GameModeRules, Pawn, PieLaunchConfig, PieNetMode,
    PieSpawnOrigin, PieSpawnSummary, PieWindowLayout, PlayerController, PlayerStart,
    SyntheticNetProfile,
};
pub use hierarchy::{HierarchyEntry, HierarchyGraph};
pub use manifest::{
    deserialize_level_ron, export_manifest, import_manifest, load_level_ron, save_level_ron,
    serialize_level_ron, EntityRecord, LevelManifest,
};
pub use persistence::{
    AuthorityLeaseEpoch, CellMutationKind, CellMutationRecord, CheckpointDigest,
    CompressedCellDelta, EmbeddedWalPersistence, PersistError, PersistResult,
    WorldPersistenceBackend,
};
pub use physics::{
    CharacterMoveResult, ClearanceReport, ClippingPair, DynamicPhysicsSnapshot, ElevationSlice,
    PhysicsBackend, PhysicsWorld, RapierPhysicsBackend, RaycastHit, ReachabilityReport,
    SharedStaticPhysics, SightlineReport, TERRAIN_HEIGHTFIELD_ENTITY_ID,
};
pub use pie::{PieStartReport, PieWorldMut, WorldInstance, WorldInstanceId, WorldManager};
pub use schema::{
    migrate_json_record, ByteCopySpan, ColumnPatchPlan, ComponentSchema, DefaultFillSpan,
    FieldDescriptor, FieldKind, MigrationReport, SchemaRegistry,
};
pub use snapshot::{BlueprintRuntimeBlob, SnapshotRing, WorldSnapshot};
pub use sparse::{PagedSparseSet, Relation, SparseTable};
pub use spatial::{SpatialGrid, SPATIAL_FINE_CELL_M};
pub use world::World;

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::{Pod, Zeroable};
    use glam::{Quat, Vec3};
    use sag_kernel::JobPool;
    use std::io::Write;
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
        assert_eq!(locked, e1, "EntityId bit pattern must remain immutable on set_flag");
        assert!(world.is_human_locked(locked));
        assert!(world.is_unreviewed(locked));
        assert!(world.is_human_locked(e1));
        assert!(world.is_unreviewed(e1));

        let reviewed = world.clear_flag(e1, FLAG_UNREVIEWED).unwrap();
        assert_eq!(reviewed, e1, "EntityId bit pattern must remain immutable on clear_flag");
        assert!(!world.is_unreviewed(reviewed));
        assert!(world.is_human_locked(reviewed));
        assert!(!world.is_unreviewed(e1));

        // Full 8-bit domain_partition (16..=254 WorldCell & 255 client-local) must never truncate!
        let cell_ent = world.spawn_v2(200, FLAG16_PERSISTENT | FLAG16_HUMAN_LOCKED);
        let local_ent = world.spawn_v2(255, FLAG16_DORMANT);
        assert_eq!(cell_ent.partition(), 200);
        assert_eq!(local_ent.partition(), 255);
        assert!(world.is_human_locked(cell_ent));
        assert_eq!(world.flags_u16(local_ent), FLAG16_DORMANT);
        assert!(world.despawn(cell_ent));
        assert!(world.despawn(local_ent));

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
        world
            .set_velocity(player, Velocity::linear(Vec3::new(0.5, 0.0, 0.0)))
            .unwrap();
        world
            .set_health(player, Health { current: 85.0, max: 100.0 })
            .unwrap();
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
                    LocalTransform::from_position(Vec3::new(
                        (i % 100) as f32,
                        0.0,
                        (i / 100) as f32,
                    )),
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

    /// 8. Dynamic custom `#[repr(C)] Pod` components (`ComponentId >= 12`) & binary `ColumnPatchPlan` live migration
    ///    across chunk capacity changes!
    #[test]
    fn test_dynamic_pod_components_and_binary_column_patch_migration() {
        #[repr(C)]
        #[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
        struct StaminaV1 {
            cur_energy: f32,
            obsolete_flag: u32,
        }

        #[repr(C)]
        #[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
        struct StaminaV2 {
            stamina_points: f32,
            max_points: f32,
            regen_rate: f32,
            armor_pad: [u32; 8], // 44B total -> shrinks chunk_capacity across full 16 KiB chunks!
        }

        let mut world = World::new();
        let cid = world.register_pod_component::<StaminaV1>("Stamina");
        assert!(cid.0 >= FIRST_DYNAMIC_COMPONENT_ID);

        let mut entities = Vec::new();
        for i in 0..1500 {
            let e = world.spawn();
            world
                .set_local_transform(e, LocalTransform::from_position(Vec3::new(i as f32, 0.0, 0.0)))
                .unwrap();
            world
                .set_pod_component(
                    e,
                    cid,
                    StaminaV1 {
                        cur_energy: 10.0 + (i as f32),
                        obsolete_flag: 99,
                    },
                )
                .unwrap();
            entities.push(e);
        }

        let old_schema = ComponentSchema::new(
            "Stamina",
            1,
            vec![
                FieldDescriptor::new("cur_energy", FieldKind::F32, serde_json::json!(0.0))
                    .with_binary_layout(0, 4, 0.0f32.to_le_bytes().to_vec()),
                FieldDescriptor::new("obsolete_flag", FieldKind::U32, serde_json::json!(0))
                    .with_binary_layout(4, 4, 0u32.to_le_bytes().to_vec()),
            ],
        );
        let new_schema = ComponentSchema::new(
            "Stamina",
            2,
            vec![
                FieldDescriptor::new("stamina_points", FieldKind::F32, serde_json::json!(0.0))
                    .with_renamed_from("cur_energy")
                    .with_binary_layout(0, 4, 0.0f32.to_le_bytes().to_vec()),
                FieldDescriptor::new("max_points", FieldKind::F32, serde_json::json!(100.0))
                    .with_binary_layout(4, 4, 100.0f32.to_le_bytes().to_vec()),
                FieldDescriptor::new("regen_rate", FieldKind::F32, serde_json::json!(12.5))
                    .with_binary_layout(8, 4, 12.5f32.to_le_bytes().to_vec()),
            ],
        );

        let plan = ColumnPatchPlan::compile(
            &old_schema,
            &new_schema,
            std::mem::size_of::<StaminaV1>(),
            std::mem::size_of::<StaminaV2>(),
        );
        let default_v2 = StaminaV2 {
            stamina_points: 0.0,
            max_points: 100.0,
            regen_rate: 12.5,
            armor_pad: [0; 8],
        };
        let migrated = world.migrate_component_column(
            cid,
            std::mem::align_of::<StaminaV2>(),
            bytemuck::bytes_of(&default_v2),
            &plan,
        );
        assert_eq!(migrated, 1500);

        for (i, &e) in entities.iter().enumerate() {
            let raw = world.get_raw_pod_component(e, cid).unwrap();
            let v2: &StaminaV2 = bytemuck::from_bytes(raw);
            assert_eq!(v2.stamina_points, 10.0 + (i as f32));
            assert_eq!(v2.max_points, 100.0);
            assert_eq!(v2.regen_rate, 12.5);
            assert_eq!(
                world.get_local_transform(e).unwrap().position.x,
                i as f32
            );
        }
    }

    /// 9. Mid-collision Rapier3D snapshot rollback (`DynamicPhysicsSnapshot`) + swept `KinematicCharacterController`
    #[test]
    fn test_mid_collision_physics_rollback_and_swept_kcc() {
        let mut w = World::new();
        let floor = w.spawn();
        w.set_local_transform(floor, LocalTransform::from_position(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.set_physics_body(floor, PhysicsBody::static_box(Vec3::new(20.0, 0.5, 20.0)))
            .unwrap();

        // Low 0.3m stair step at x = 2.0 (climbable by KCC autostep = 0.5m)
        let step_box = w.spawn();
        w.set_local_transform(
            step_box,
            LocalTransform::from_position(Vec3::new(2.0, 0.15, 0.0)),
        )
        .unwrap();
        w.set_physics_body(step_box, PhysicsBody::static_box(Vec3::new(1.0, 0.15, 2.0)))
            .unwrap();

        // Tall 2.0m wall at x = 5.0 (blocks KCC)
        let tall_wall = w.spawn();
        w.set_local_transform(
            tall_wall,
            LocalTransform::from_position(Vec3::new(5.0, 1.0, 0.0)),
        )
        .unwrap();
        w.set_physics_body(tall_wall, PhysicsBody::static_box(Vec3::new(0.5, 1.0, 2.0)))
            .unwrap();

        // Kinematic character capsule standing at (0, 0.9, 0)
        let pawn = w.spawn();
        w.set_local_transform(pawn, LocalTransform::from_position(Vec3::new(0.0, 0.91, 0.0)))
            .unwrap();
        w.set_physics_body(
            pawn,
            PhysicsBody {
                kind: BodyKind::Kinematic,
                collider: ColliderSpec::Capsule {
                    radius: 0.4,
                    half_height: 0.5,
                },
                ccd: false,
            },
        )
        .unwrap();

        // Two colliding dynamic balls in mid-air/bounce
        let b1 = w.spawn();
        w.set_local_transform(b1, LocalTransform::from_position(Vec3::new(-4.0, 1.6, 0.0)))
            .unwrap();
        w.set_velocity(b1, Velocity::linear(Vec3::new(3.5, 0.0, 0.0)))
            .unwrap();
        w.set_physics_body(b1, PhysicsBody::dynamic_sphere(0.5, true))
            .unwrap();

        let b2 = w.spawn();
        w.set_local_transform(b2, LocalTransform::from_position(Vec3::new(-2.8, 1.4, 0.05)))
            .unwrap();
        w.set_velocity(b2, Velocity::linear(Vec3::new(-2.5, 0.0, 0.0)))
            .unwrap();
        w.set_physics_body(b2, PhysicsBody::dynamic_sphere(0.5, true))
            .unwrap();

        w.rebuild_physics();

        // Test swept KCC climbing 0.3m stair vs stopping at 2.0m wall
        let climb = w.physics().move_character(pawn, Vec3::new(2.0, -0.05, 0.0), 1.0 / 60.0);
        assert!(climb.corrected_movement.x > 1.5, "KCC should autostep onto 0.3m stair");
        assert!(climb.corrected_movement.y > 0.15, "KCC should lift capsule onto 0.3m stair");

        w.set_local_transform(pawn, LocalTransform::from_position(Vec3::new(3.8, 0.91, 0.0)))
            .unwrap();
        w.sync_physics_incremental();
        let blocked = w.physics().move_character(pawn, Vec3::new(2.0, -0.05, 0.0), 1.0 / 60.0);
        assert!(
            blocked.corrected_movement.x < 0.85,
            "KCC must stop cleanly against 2m wall (got {})",
            blocked.corrected_movement.x
        );

        // Step 18 ticks into active ball-to-ball / floor contact, then snapshot!
        for _ in 0..18 {
            w.advance_tick();
            w.step_physics(1.0 / 60.0);
        }
        assert_eq!(w.tick(), 18);
        let snap18 = w.commit_snapshot();
        // Verify SharedStaticPhysics zero-copy Arc sharing!
        assert!(std::sync::Arc::ptr_eq(
            w.physics().shared_static(),
            &snap18.shared_static_physics
        ));

        // Step forward to tick 45
        for _ in 18..45 {
            w.advance_tick();
            w.step_physics(1.0 / 60.0);
        }
        let expected_hash_45 = w.state_hash();
        let expected_b1_pos = w.get_local_transform(b1).unwrap().position;

        // Roll back to mid-collision tick 18 and replay 18..45 -> MUST be 100% bit-identical!
        w.restore_snapshot(18).unwrap();
        assert_eq!(w.tick(), 18);
        assert_eq!(w.state_hash(), snap18.state_hash);
        for _ in 18..45 {
            w.advance_tick();
            w.step_physics(1.0 / 60.0);
        }
        assert_eq!(w.get_local_transform(b1).unwrap().position, expected_b1_pos);
        assert_eq!(w.state_hash(), expected_hash_45);
    }

    /// 10. Socket hierarchy (`SocketHash`), `256m` `WorldPos` + `WorldCellStreamer`, & `EmbeddedWalPersistence` crash tail recovery
    #[test]
    fn test_socket_hierarchy_world_pos_cell_streamer_and_wal_crash_recovery() {
        let mut world = World::new();

        // Register authored weapon carrier archetype with "muzzle" socket at local (0, 0.5, 1.5)
        let mut arch_manifest = ObjectArchetypeManifest::new("mech_torso", 1);
        arch_manifest.sockets.push(SocketDef::new(
            "muzzle",
            LocalTransform::from_position(Vec3::new(0.0, 0.5, 1.5)),
        ));
        let mech_arch_id = world.object_archetypes_mut().register(arch_manifest);

        let mech = world.spawn();
        world
            .set_local_transform(
                mech,
                LocalTransform {
                    position: Vec3::new(10.0, 2.0, 0.0),
                    rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        world
            .set_archetype_instance(
                mech,
                ArchetypeInstance {
                    archetype_id: mech_arch_id,
                    override_mask: 0,
                },
            )
            .unwrap();

        let muzzle_vfx = world.spawn();
        world
            .set_local_transform(muzzle_vfx, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        world
            .set_parent_with_socket(muzzle_vfx, mech, SocketHash::from_name("muzzle"))
            .unwrap();
        world.sync_hierarchy();

        // +90 deg Y rotation maps socket +Z (0, 0.5, 1.5) -> (+1.5, +0.5, 0) + (10, 2, 0) = (11.5, 2.5, 0)
        let vfx_world = world.get_global_transform(muzzle_vfx).unwrap().translation();
        assert!((vfx_world - Vec3::new(11.5, 2.5, 0.0)).length() < 1e-4);

        // WorldPos 256m cell boundary crossing
        let wp0 = WorldPos::new([0, 0, 0], [120.0, 0.0, -125.0]);
        let wp1 = wp0.translate(Vec3::new(15.0, 0.0, -10.0));
        assert_eq!(wp1.cell, [1, 0, -1]);
        assert!((wp1.local[0] - (-121.0)).abs() < 1e-4);
        assert!((wp1.local[2] - 121.0).abs() < 1e-4);
        let rte = wp1.relative_to(wp0);
        assert!((rte - Vec3::new(15.0, 0.0, -10.0)).length() < 1e-4);

        // WorldCellStreamer attach + unload + partition reuse
        let mut streamer = WorldCellStreamer::new();
        let cell_coord = CellCoord2D::new(3, -2);
        let ticket = PreparedCellTicket::from_manifest(WorldCellManifest {
            format_version: 2,
            cell: cell_coord,
            hlod_proxy: None,
            entities: vec![EntityRecord {
                id: EntityId::new(1, 1, 0, 0),
                parent: None,
                parent_socket: None,
                local_transform: Some(LocalTransform::from_position(Vec3::new(4.0, 1.0, -3.0))),
                global_transform: None,
                world_pos: None,
                velocity: None,
                health: None,
                dash_state: None,
                player_controlled: None,
                physics_body: None,
                semantic_meta: None,
                flags_u16: None,
                tags: vec!["prop".into()],
                relations: Vec::new(),
            }],
        });
        let spawned = streamer.attach_ready_cell(&mut world, ticket).unwrap();
        assert_eq!(spawned.len(), 1);
        assert_eq!(world.get_world_pos(spawned[0]).unwrap().cell, [3, 0, -2]);
        assert_eq!(streamer.unload_cell(&mut world, cell_coord), 1);
        assert!(!world.is_alive(spawned[0]));

        // EmbeddedWalPersistence CRC32+BLAKE3 framing, epoch fencing, & torn-tail crash recovery
        let wal_dir = std::env::temp_dir().join(format!(
            "sag_wal_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&wal_dir);
        {
            let wal = EmbeddedWalPersistence::open(&wal_dir).unwrap();
            wal.append_cell_deltas(
                5,
                100,
                &[CellMutationRecord {
                    level_id: "arena_01".into(),
                    cell: [3, 0, -2],
                    kind: CellMutationKind::UpsertEntity {
                        entity_raw: 77,
                        local_pos: [1.0, 2.0, 3.0],
                        payload_ron: "(hp:50)".into(),
                    },
                }],
            )
            .unwrap();
            // Stale epoch 4 < 5 must be fenced!
            assert!(matches!(
                wal.append_cell_deltas(
                    4,
                    101,
                    &[CellMutationRecord {
                        level_id: "arena_01".into(),
                        cell: [3, 0, -2],
                        kind: CellMutationKind::DespawnEntity { entity_raw: 77 },
                    }]
                ),
                Err(PersistError::StaleEpoch {
                    attempted: 4,
                    current: 5
                })
            ));
            let ckpt = wal.flush_checkpoint(100).unwrap();
            assert_eq!(ckpt.cells_persisted, 1);
        }

        // Simulate power-loss mid-write by appending 11 torn bytes to cells.wal
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(wal_dir.join("cells.wal"))
                .unwrap();
            f.write_all(b"SGWL\x99\x00\x00\x00bad").unwrap();
        }

        let recovered = EmbeddedWalPersistence::open(&wal_dir).unwrap();
        assert_eq!(recovered.recovered_frame_count(), 1);
        assert_eq!(recovered.truncated_tail_bytes(), 11);
        let state = recovered
            .load_cell_state("arena_01", [3, 0, -2])
            .unwrap()
            .unwrap();
        assert_eq!(state.last_epoch, 5);
        assert_eq!(state.records.len(), 1);
        let _ = std::fs::remove_dir_all(&wal_dir);
    }

    /// 11. Exit Gate #3: Full 8-stage `100,000` dynamic entities benchmark across 8 distinct SoA
    ///     archetypes + `HierarchySync` (depth 1 & 2 + `SocketHash`) + CSR `SpatialGrid` +
    ///     incremental `rapier3d` (`SharedStaticPhysics` + dynamic bodies) + flat bytecode
    ///     `BlueprintVm`, completing in `<= 2.5 ms` (`--release` on 8 threads) with
    ///     **100% bit-identical `state_hash()` across `1`, `4`, `8`, and `16` worker threads**!
    #[test]
    fn test_100k_dynamic_entities_parallel_determinism_1_4_8_16_threads() {
        use sag_blueprints::sag_world::{
            self as sw, ArchetypeChunk, ArchetypeInstance, BodyKind, ColliderSpec, DashState,
            EntityId, GlobalTransform, Health, LocalTransform, ObjectArchetypeManifest,
            PhysicsBody, PrevGlobalTransform, SocketDef, SocketHash, Velocity, World, WorldPos,
            COMP_ID_ARCHETYPE_INSTANCE, COMP_ID_DASH_STATE, COMP_ID_GLOBAL_TRANSFORM,
            COMP_ID_HEALTH, COMP_ID_LOCAL_TRANSFORM, COMP_ID_PHYSICS_BODY,
            COMP_ID_PREV_GLOBAL_TRANSFORM, COMP_ID_VELOCITY, COMP_ID_WORLD_POS,
        };
        use sag_blueprints::{validate_blueprint_ron, BlueprintVm};
        use sag_config::ConfigStore;
        use sag_kernel::{
            CommandSortKey, DeterministicCommandQueue, RollingProfiler, TickGroup,
        };

        #[sag_sdk::sag_component(version = 1, replicate = "ServerAuthoritative")]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq, Pod, Zeroable)]
        pub struct SimPulsePod {
            pub phase: f32,
            pub rate: f32,
        }

        let mut base_world = World::new();
        let pulse_cid = base_world.register_sag_component::<SimPulsePod>();

        // Register socketed parent archetype so HierarchySync exercises `SocketHash` resolution too!
        let mut carrier_manifest = ObjectArchetypeManifest::new("bench_carrier", 1);
        carrier_manifest.sockets.push(SocketDef::new(
            "hardpoint",
            LocalTransform::from_position(Vec3::new(0.5, 1.25, -0.5)),
        ));
        let carrier_arch_id = base_world.object_archetypes_mut().register(carrier_manifest);
        let hardpoint_sock = SocketHash::from_name("hardpoint");

        // Helper to initialize `LocalTransform + GlobalTransform + Velocity` across all chunks of `table_cid_check`
        let init_kinematic_table = |world: &mut World,
                                    ids: &[EntityId],
                                    seed_offset: usize,
                                    vel_vec: Vec3| {
            let tick = world.tick();
            let first_meta = world.entity_meta(ids[0]).unwrap();
            let arch = &mut world.archetypes_mut()[first_meta.archetype_id as usize];
            let col_lt = *arch
                .column_layout(sw::components::COMP_BIT_LOCAL_TRANSFORM)
                .unwrap();
            let col_gt = *arch
                .column_layout(sw::components::COMP_BIT_GLOBAL_TRANSFORM)
                .unwrap();
            let col_vel = *arch
                .column_layout(sw::components::COMP_BIT_VELOCITY)
                .unwrap();
            let col_wp = arch.column_layout(sw::components::COMP_BIT_WORLD_POS).copied();
            let col_prev = arch
                .column_layout(sw::components::COMP_BIT_PREV_GLOBAL_TRANSFORM)
                .copied();
            let col_hp = arch.column_layout(sw::components::COMP_BIT_HEALTH).copied();
            let col_dash = arch.column_layout(sw::components::COMP_BIT_DASH_STATE).copied();
            let col_inst = arch
                .column_layout(sw::components::COMP_BIT_ARCHETYPE_INSTANCE)
                .copied();
            let col_pulse = arch.column_layout_by_id(pulse_cid).copied();

            let mut global_idx = seed_offset;
            for chunk in arch.chunks_mut() {
                let len = chunk.len as usize;
                if len == 0 {
                    continue;
                }
                chunk.mark_column_written(&col_lt, tick);
                chunk.mark_column_written(&col_gt, tick);
                chunk.mark_column_written(&col_vel, tick);
                if let Some(c) = col_wp {
                    chunk.mark_column_written(&c, tick);
                }
                if let Some(c) = col_prev {
                    chunk.mark_column_written(&c, tick);
                }
                if let Some(c) = col_hp {
                    chunk.mark_column_written(&c, tick);
                }
                if let Some(c) = col_dash {
                    chunk.mark_column_written(&c, tick);
                }
                if let Some(c) = col_inst {
                    chunk.mark_column_written(&c, tick);
                }
                if let Some(c) = col_pulse {
                    chunk.mark_column_written(&c, tick);
                }

                let bytes = chunk.page.make_mut_bytes();
                unsafe {
                    let lts = std::slice::from_raw_parts_mut(
                        bytes.as_mut_ptr().add(col_lt.byte_offset) as *mut LocalTransform,
                        len,
                    );
                    let gts = std::slice::from_raw_parts_mut(
                        bytes.as_mut_ptr().add(col_gt.byte_offset) as *mut GlobalTransform,
                        len,
                    );
                    let vels = std::slice::from_raw_parts_mut(
                        bytes.as_mut_ptr().add(col_vel.byte_offset) as *mut Velocity,
                        len,
                    );
                    for i in 0..len {
                        let k = global_idx + i;
                        let x = ((k % 500) as f32) * 0.75 - 187.5;
                        let z = ((k / 500) as f32) * 0.75 - 150.0;
                        let lt = LocalTransform::from_position(Vec3::new(x, 1.5, z));
                        lts[i] = lt;
                        gts[i] = GlobalTransform::from_matrix(lt.to_matrix());
                        vels[i] = Velocity::linear(vel_vec);
                    }
                    if let Some(c_wp) = col_wp {
                        let wps = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_wp.byte_offset) as *mut WorldPos,
                            len,
                        );
                        for wp in wps {
                            // Place near +127.9m cell edge so ticks cross 256m cell boundaries!
                            *wp = WorldPos::new([0, 0, 0], [127.92, 1.5, -127.92]);
                        }
                    }
                    if let Some(c_prev) = col_prev {
                        let prevs = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_prev.byte_offset) as *mut PrevGlobalTransform,
                            len,
                        );
                        for i in 0..len {
                            prevs[i] = PrevGlobalTransform {
                                matrix: gts[i].matrix,
                            };
                        }
                    }
                    if let Some(c_hp) = col_hp {
                        let hps = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_hp.byte_offset) as *mut Health,
                            len,
                        );
                        for hp in hps {
                            *hp = Health::new(100.0);
                        }
                    }
                    if let Some(c_dash) = col_dash {
                        let ds = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_dash.byte_offset) as *mut DashState,
                            len,
                        );
                        for (i, d) in ds.iter_mut().enumerate() {
                            *d = DashState {
                                remaining_cd: (i % 10) as f32 * 0.1,
                                active_timer: 0.0,
                            };
                        }
                    }
                    if let Some(c_inst) = col_inst {
                        let insts = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_inst.byte_offset) as *mut ArchetypeInstance,
                            len,
                        );
                        for inst in insts {
                            *inst = ArchetypeInstance {
                                archetype_id: carrier_arch_id,
                                override_mask: 0,
                            };
                        }
                    }
                    if let Some(c_pulse) = col_pulse {
                        let pulses = std::slice::from_raw_parts_mut(
                            bytes.as_mut_ptr().add(c_pulse.byte_offset) as *mut SimPulsePod,
                            len,
                        );
                        for (i, p) in pulses.iter_mut().enumerate() {
                            *p = SimPulsePod {
                                phase: (i % 16) as f32 * 0.25,
                                rate: 1.5,
                            };
                        }
                    }
                }
                global_idx += len;
            }
        };

        // 1. Archetype 1 (20,000): Kinematic projectiles [LT, GT, Vel]
        let a1 = base_world.spawn_batch_with_signature(
            20_000,
            &[COMP_ID_LOCAL_TRANSFORM, COMP_ID_GLOBAL_TRANSFORM, COMP_ID_VELOCITY],
        );
        init_kinematic_table(&mut base_world, &a1, 0, Vec3::new(1.25, 0.0, -0.75));

        // 2. Archetype 2 (20,000): Streamed WorldPos units [LT, GT, Vel, WorldPos]
        let a2 = base_world.spawn_batch_with_signature(
            20_000,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
                COMP_ID_WORLD_POS,
            ],
        );
        init_kinematic_table(&mut base_world, &a2, 20_000, Vec3::new(6.0, 0.0, -6.0));

        // 3. Archetype 3 (15,000): Combatant carriers [LT, GT, Vel, Health, ArchetypeInstance]
        let a3 = base_world.spawn_batch_with_signature(
            15_000,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
                COMP_ID_HEALTH,
                COMP_ID_ARCHETYPE_INSTANCE,
            ],
        );
        init_kinematic_table(&mut base_world, &a3, 40_000, Vec3::new(-0.9, 0.0, 1.1));

        // 4. Archetype 4 (15,544): Dash & BlueprintVm AI agents [LT, GT, Vel, DashState]
        let a4 = base_world.spawn_batch_with_signature(
            15_544,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
                COMP_ID_DASH_STATE,
            ],
        );
        init_kinematic_table(&mut base_world, &a4[..15_000], 55_000, Vec3::new(0.6, 0.0, 0.8));
        // Tail 544 entities of `a4`: 256 bytecode BlueprintVm AI drones + 32 tagged beacons + 256 escorts
        for (idx, &e) in a4[15_000..15_544].iter().enumerate() {
            let px = ((idx % 32) as f32 - 16.0) * 4.0;
            let pz = ((idx / 32) as f32 - 8.0) * 4.0;
            let lt = LocalTransform::from_position(Vec3::new(px, 1.2, pz));
            base_world.set_local_transform(e, lt).unwrap();
            base_world
                .set_global_transform(e, GlobalTransform::from_matrix(lt.to_matrix()))
                .unwrap();
            base_world
                .set_velocity(e, Velocity::linear(Vec3::new(0.2, 0.0, 0.2)))
                .unwrap();
        }

        // 5. Archetype 5 (14,000): Interpolated render proxies [LT, GT, PrevGT, Vel]
        let a5 = base_world.spawn_batch_with_signature(
            14_000,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_PREV_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
            ],
        );
        init_kinematic_table(&mut base_world, &a5, 70_000, Vec3::new(-1.5, 0.0, -0.5));

        // 6. Archetype 6 (12,000): Custom dynamic Pod component [LT, GT, Vel, SimPulsePod]
        let a6 = base_world.spawn_batch_with_signature(
            12_000,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
                pulse_cid,
            ],
        );
        init_kinematic_table(&mut base_world, &a6, 84_000, Vec3::new(0.4, 0.0, -1.2));

        // 7. Archetype 7 (3,200): Multi-depth socket hierarchy children [LT, GT, ArchetypeInstance]
        let a7 = base_world.spawn_batch_with_signature(
            3_200,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_ARCHETYPE_INSTANCE,
            ],
        );
        for (i, &child) in a7.iter().enumerate() {
            base_world
                .set_local_transform(
                    child,
                    LocalTransform::from_position(Vec3::new(0.25, 0.5, (i % 4) as f32 * 0.2)),
                )
                .unwrap();
            base_world
                .set_archetype_instance(
                    child,
                    ArchetypeInstance {
                        archetype_id: carrier_arch_id,
                        override_mask: 0,
                    },
                )
                .unwrap();
        }
        base_world.begin_hierarchy_batch();
        // 2,400 depth-1 children attached via `hardpoint` socket to moving `a3` carriers
        for i in 0..2_400 {
            base_world
                .set_parent_with_socket(a7[i], a3[i], hardpoint_sock)
                .unwrap();
        }
        // 800 depth-2 grandchildren attached under depth-1 children
        for i in 0..800 {
            base_world
                .set_parent_with_socket(a7[2_400 + i], a7[i], hardpoint_sock)
                .unwrap();
        }
        base_world.end_hierarchy_batch();

        // 8. Archetype 8 (256): Rapier3D physics bodies (`SharedStaticPhysics` + Dynamic + Kinematic)
        //    [LT, GT, Vel, Health, PhysicsBody]
        let a8 = base_world.spawn_batch_with_signature(
            256,
            &[
                COMP_ID_LOCAL_TRANSFORM,
                COMP_ID_GLOBAL_TRANSFORM,
                COMP_ID_VELOCITY,
                COMP_ID_HEALTH,
                COMP_ID_PHYSICS_BODY,
            ],
        );
        // Slot 0: SharedStaticPhysics floor spanning the arena
        base_world
            .set_local_transform(a8[0], LocalTransform::from_position(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        base_world
            .set_global_transform(
                a8[0],
                GlobalTransform::from_matrix(
                    LocalTransform::from_position(Vec3::new(0.0, -0.5, 0.0)).to_matrix(),
                ),
            )
            .unwrap();
        base_world
            .set_physics_body(a8[0], PhysicsBody::static_box(Vec3::new(250.0, 0.5, 250.0)))
            .unwrap();
        base_world.set_health(a8[0], Health::new(1000.0)).unwrap();

        // Slots 1..=191: Active Rapier3D Dynamic rigid spheres falling & bouncing on the floor
        for (idx, &e) in a8[1..192].iter().enumerate() {
            let px = ((idx % 16) as f32 - 8.0) * 3.0;
            let pz = ((idx / 16) as f32 - 8.0) * 3.0;
            let lt = LocalTransform::from_position(Vec3::new(px, 2.0 + (idx % 5) as f32 * 0.4, pz));
            base_world.set_local_transform(e, lt).unwrap();
            base_world
                .set_global_transform(e, GlobalTransform::from_matrix(lt.to_matrix()))
                .unwrap();
            base_world
                .set_velocity(e, Velocity::linear(Vec3::new(0.5, -1.0, -0.25)))
                .unwrap();
            base_world.set_health(e, Health::new(100.0)).unwrap();
            base_world
                .set_physics_body(e, PhysicsBody::dynamic_sphere(0.45, false))
                .unwrap();
        }

        // Slots 192..256: Moving Rapier3D Kinematic physics colliders
        for (idx, &e) in a8[192..256].iter().enumerate() {
            let px = ((idx % 16) as f32 - 8.0) * 4.0;
            let pz = ((idx / 16) as f32 - 4.0) * 4.0;
            let lt = LocalTransform::from_position(Vec3::new(px, 1.8, pz));
            base_world.set_local_transform(e, lt).unwrap();
            base_world
                .set_global_transform(e, GlobalTransform::from_matrix(lt.to_matrix()))
                .unwrap();
            base_world
                .set_velocity(e, Velocity::linear(Vec3::new(0.3, 0.0, -0.2)))
                .unwrap();
            base_world.set_health(e, Health::new(80.0)).unwrap();
            base_world
                .set_physics_body(
                    e,
                    PhysicsBody {
                        kind: BodyKind::Kinematic,
                        collider: ColliderSpec::Sphere { radius: 0.4 },
                        ccd: false,
                    },
                )
                .unwrap();
        }

        // Tag 32 beacons for `SenseRadius` O(1) inverted-tag lookup
        for &beacon in &a4[15_256..15_288] {
            base_world.add_tag(beacon, "BenchBeacon").unwrap();
        }

        // Compile flat-bytecode Tier-1 Blueprint (`SenseRadius` -> `IfHas` -> `RotateToward` -> `MoveToward` -> `CooldownGate`)
        let bp_ron = r#"
BlueprintDoc(
    id: "bp/bench_drone",
    schema_version: 2,
    target_archetype: "bench_drone",
    state_machine: StateMachineDef(
        initial: "Patrol",
        states: {
            "Patrol": StateDef(
                on_enter: [
                    SetBlackboardFloat(key: "alert", value: 1.0),
                ],
                on_tick: [
                    SenseRadius(tag: "BenchBeacon", radius: 45.0, out: "beacon"),
                    IfHas(var: "beacon", then: [
                        Transition("Track"),
                    ]),
                ],
                on_exit: [],
            ),
            "Track": StateDef(
                on_enter: [],
                on_tick: [
                    RotateToward(target: "beacon", speed_deg: 120.0),
                    MoveToward(target: "beacon", speed: 3.5),
                    CooldownGate(key: "pulse_cd", seconds: 0.5, actions: [
                        SetBlackboardFloat(key: "pulsed", value: 2.0),
                    ]),
                ],
                on_exit: [],
            ),
        },
    ),
)
"#;
        let (bp_doc, bp_warnings) = validate_blueprint_ron(bp_ron).expect("valid bench_drone blueprint");
        assert!(bp_warnings.is_empty());
        let mut base_bp_vm = BlueprintVm::new();
        base_bp_vm.upsert_blueprint(bp_doc);
        assert!(base_bp_vm.compiled("bp/bench_drone").is_some());
        for &drone in &a4[15_000..15_256] {
            base_bp_vm.attach(drone, "bp/bench_drone").unwrap();
        }

        let configs = ConfigStore::new("configs");

        // Initial physics + hierarchy + blueprint runtime sync before forking
        base_world.sync_physics_incremental();
        base_world.sync_hierarchy();
        base_world.with_world_and_physics(|w, phys| {
            let _ = base_bp_vm.tick_all(w, phys, &configs, 1.0 / 60.0);
        });

        assert_eq!(base_world.entity_count(), 100_000);
        let non_empty_archetypes = base_world
            .archetypes()
            .iter()
            .filter(|a| a.entity_count() > 0)
            .count();
        assert!(
            non_empty_archetypes >= 8,
            "expected >= 8 distinct populated archetypes, got {non_empty_archetypes}"
        );
        assert_eq!(base_world.hierarchy().levels().len(), 3);
        assert_eq!(base_world.physics().body_count(), 256);
        assert_eq!(base_world.blueprint_runtimes().len(), 256);

        // Executes a full canonical 8-stage simulation tick!
        let run_full_8_stage_tick = |world: &mut World,
                                     bp_vm: &mut BlueprintVm,
                                     profiler: &mut RollingProfiler,
                                     cmd_queue: &DeterministicCommandQueue<u32>,
                                     pool: &JobPool,
                                     dt: f32| {
            // Stage 1: BusAndNetIngest
            let t0 = Instant::now();
            pool.reset_worker_arenas();
            let _ = cmd_queue.drain_deterministic();
            profiler.record_system(
                "bus_ingest",
                TickGroup::BusIngest,
                t0.elapsed().as_micros() as u64,
                250,
            );

            // Stage 2: FixedSimPre
            let t1 = Instant::now();
            let tick = world.advance_tick();
            profiler.record_system(
                "fixed_sim_pre",
                TickGroup::FixedSimPre,
                t1.elapsed().as_micros() as u64,
                250,
            );

            // Stage 3: FixedSimBlueprints (flat bytecode VM)
            let t2 = Instant::now();
            world.with_world_and_physics(|w, phys| {
                let _ = bp_vm.tick_all(w, phys, &configs, dt);
            });
            profiler.record_system(
                "fixed_sim_blueprints",
                TickGroup::FixedSimBlueprints,
                t2.elapsed().as_micros() as u64,
                500,
            );

            // Stage 4: FixedSimPlugins (parallel kinematic SoA + custom dynamic Pod system)
            let t3 = Instant::now();
            world.integrate_velocities_parallel(dt, pool);
            for arch in world.archetypes_mut() {
                if !arch.has_component(pulse_cid) {
                    continue;
                }
                let col_pulse = *arch.column_layout_by_id(pulse_cid).unwrap();
                pool.par_chunks_mut(
                    arch.chunks_mut(),
                    8,
                    |_worker, _start, sub_chunks: &mut [ArchetypeChunk]| {
                        for chunk in sub_chunks {
                            if chunk.is_empty() {
                                continue;
                            }
                            let pulses = chunk.column_slice_mut::<SimPulsePod>(&col_pulse, tick);
                            for p in pulses {
                                p.phase += p.rate * dt;
                            }
                        }
                    },
                );
            }
            profiler.record_system(
                "fixed_sim_plugins",
                TickGroup::FixedSimPlugins,
                t3.elapsed().as_micros() as u64,
                800,
            );

            // Stage 5: FixedSimPhysics (incremental Rapier3D + parallel 100k CSR SpatialGrid)
            let t4 = Instant::now();
            world.step_physics(dt);
            world.rebuild_spatial_grid_with_pool(pool);
            profiler.record_system(
                "fixed_sim_physics",
                TickGroup::FixedSimPhysics,
                t4.elapsed().as_micros() as u64,
                1_000,
            );

            // Stage 6: HierarchySync (parallel roots + 3,200 multi-depth socket children)
            let t5 = Instant::now();
            world.sync_hierarchy_with_pool(pool);
            profiler.record_system(
                "hierarchy_sync",
                TickGroup::HierarchySync,
                t5.elapsed().as_micros() as u64,
                500,
            );

            // Stage 7 & 8: ReplicationAndObs + RenderExtract dirty-chunk sweep
            let t6 = Instant::now();
            let mut render_dirty_chunks = 0usize;
            for arch in world.archetypes() {
                let Some(col_gt) =
                    arch.column_layout(sw::components::COMP_BIT_GLOBAL_TRANSFORM)
                else {
                    continue;
                };
                let slot = col_gt.col_slot as usize;
                for chunk in arch.chunks() {
                    if !chunk.is_empty() && chunk.col_changed_ticks.get(slot).copied() == Some(tick)
                    {
                        render_dirty_chunks += 1;
                    }
                }
            }
            assert!(render_dirty_chunks > 0);
            cmd_queue.push(0, CommandSortKey::new(0, 0, 0, 0), render_dirty_chunks as u32);
            profiler.record_system(
                "replication_and_extract",
                TickGroup::RenderExtract,
                t6.elapsed().as_micros() as u64,
                300,
            );
        };

        let dt = 1.0 / 60.0;
        let mut hashes_by_threads = Vec::new();
        let mut spatial_hits_by_threads = Vec::new();

        for &threads in &[1usize, 4, 8, 16] {
            let pool = JobPool::with_threads(threads);
            let mut w = base_world.fork_snapshot();
            let mut bp_vm = base_bp_vm.clone();
            bp_vm.sync_from_world(&w);
            let mut profiler = RollingProfiler::new();
            let cmd_queue = DeterministicCommandQueue::with_workers(threads);

            for _ in 0..5 {
                run_full_8_stage_tick(&mut w, &mut bp_vm, &mut profiler, &cmd_queue, &pool, dt);
            }

            assert_eq!(w.spatial_grid().len(), 100_000);
            assert_eq!(w.blueprint_runtimes().len(), 256);
            assert_eq!(w.physics().body_count(), 256);

            // Verify 256m WorldPos cell boundary crossing occurred cleanly
            assert_eq!(w.get_world_pos(a2[0]).unwrap().cell, [1, 0, -1]);

            // Verify depth-2 socket grandchild GlobalTransform tracked moving root + socket offsets!
            let root_gt = w.get_global_transform(a3[0]).unwrap().translation();
            let gc_gt = w.get_global_transform(a7[2_400]).unwrap().translation();
            assert!((gc_gt - root_gt).length() > 2.0);

            let sphere_hits = w.spatial_grid().query_sphere(Vec3::ZERO, 32.0);
            assert!(!sphere_hits.is_empty());

            let h_par = w.state_hash_with_pool(&pool);
            let h_seq = w.state_hash();
            assert_eq!(
                h_par, h_seq,
                "parallel LtHash != sequential LtHash on {threads} threads"
            );
            hashes_by_threads.push((threads, h_par));
            spatial_hits_by_threads.push((threads, sphere_hits));
        }

        let (_, ref_hash) = hashes_by_threads[0];
        for &(threads, h) in &hashes_by_threads[1..] {
            assert_eq!(
                h, ref_hash,
                "100k 8-stage dynamic entities state_hash diverged between 1 thread and {threads} threads!"
            );
        }
        let (_, ref req_hits) = spatial_hits_by_threads[0];
        for (threads, ref hits) in &spatial_hits_by_threads[1..] {
            assert_eq!(
                hits, req_hits,
                "SpatialGrid query_sphere diverged between 1 thread and {threads} threads!"
            );
        }

        // Release-mode throughput exit gate: full 8-stage 100k dynamic entities tick MUST complete in <= 2.5 ms!
        #[cfg(not(debug_assertions))]
        {
            let pool = JobPool::with_threads(8);
            let mut bench_world = base_world.fork_snapshot();
            let mut bench_bp = base_bp_vm.clone();
            bench_bp.sync_from_world(&bench_world);
            let mut bench_prof = RollingProfiler::new();
            let cmd_queue = DeterministicCommandQueue::with_workers(8);

            // Warmup CoW pages so steady-state 8-stage tick throughput is measured accurately
            run_full_8_stage_tick(
                &mut bench_world,
                &mut bench_bp,
                &mut bench_prof,
                &cmd_queue,
                &pool,
                dt,
            );

            let mut samples_ms = Vec::with_capacity(60);
            for _ in 0..60 {
                let t0 = Instant::now();
                run_full_8_stage_tick(
                    &mut bench_world,
                    &mut bench_bp,
                    &mut bench_prof,
                    &cmd_queue,
                    &pool,
                    dt,
                );
                samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples_ms.sort_by(|a, b| a.total_cmp(b));
            let p50_ms = samples_ms[samples_ms.len() / 2];
            let p95_ms = samples_ms[(samples_ms.len() * 95) / 100];
            let max_ms = *samples_ms.last().unwrap();
            let stage_names = [
                "bus_ingest",
                "fixed_sim_pre",
                "fixed_sim_blueprints",
                "fixed_sim_plugins",
                "fixed_sim_physics",
                "hierarchy_sync",
                "replication_and_extract",
            ];
            let stage_summaries: Vec<String> = stage_names
                .iter()
                .filter_map(|&name| {
                    bench_prof
                        .stats_for(name)
                        .map(|s| format!("{name}:p50={}us/p99={}us", s.p50_us, s.p99_us))
                })
                .collect();
            eprintln!(
                "[sag-world] Full 8-stage 100k dynamic entities (8 archetypes + HierarchySync + SpatialGrid + Rapier3D + BlueprintVm, 8 threads): p50={p50_ms:.3} ms, p95={p95_ms:.3} ms, max={max_ms:.3} ms | stages=[{}]",
                stage_summaries.join(", ")
            );
            assert!(
                p50_ms <= 2.5,
                "Full 8-stage 100k dynamic entity median tick {:.3} ms (p95 {:.3} ms) exceeded 2.5 ms budget!",
                p50_ms,
                p95_ms
            );
        }
    }

    /// 13. Legacy `format_version == 1` / `generation == 0` manifest auto-upgrade (`arena_01.ron`,
    ///     `parent` & `relations` remapping, legacy v1 flags) + high-partition (`16..=254`, `255`) streaming!
    #[test]
    fn test_legacy_v1_gen0_manifest_upgrade_arena_01_and_high_partitions() {
        let arena_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("samples")
            .join("arena_proving_ground")
            .join("world")
            .join("levels")
            .join("arena_01.ron");
        let arena_world = load_level_ron(&arena_path).expect("load legacy v1 arena_01.ron");
        assert_eq!(arena_world.entity_count(), 18);
        for eid in arena_world.entities() {
            assert!(
                eid.generation() >= 1,
                "legacy gen==0 entity {eid} must auto-upgrade to NonZero generation >= 1"
            );
            assert!(arena_world.is_alive(eid));
        }
        // Raw un-upgraded gen==0 handle must NOT match live upgraded entities
        assert!(!arena_world.is_alive(EntityId(1)));

        // Legacy format_version == 1 manifest with gen == 0, parent links, relations, and v1 high-nibble flags
        let legacy_flagged_root = EntityId(
            1u64 | (((FLAG_PERSISTENT | FLAG_HUMAN_LOCKED) as u64) << 60),
        );
        let legacy_manifest = LevelManifest {
            format_version: 1,
            tick: 7,
            entities: vec![
                EntityRecord {
                    id: legacy_flagged_root,
                    parent: None,
                    parent_socket: None,
                    local_transform: Some(LocalTransform::from_position(Vec3::new(1.0, 0.0, 2.0))),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: vec!["root".into()],
                    relations: Vec::new(),
                },
                EntityRecord {
                    id: EntityId(2), // gen == 0
                    parent: Some(EntityId(1)), // unflagged gen == 0 reference to root!
                    parent_socket: Some(SocketHash::from_name("muzzle")),
                    local_transform: Some(LocalTransform::from_position(Vec3::new(0.0, 1.0, 0.0))),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: vec!["child".into()],
                    relations: vec![Relation {
                        kind: "Escorts".into(),
                        target: EntityId(1),
                    }],
                },
                EntityRecord {
                    id: EntityId(3), // gen == 0
                    parent: Some(EntityId(2)),
                    parent_socket: None,
                    local_transform: Some(LocalTransform::from_position(Vec3::new(0.0, 2.0, 0.0))),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: vec![Relation {
                        kind: "Watches".into(),
                        target: legacy_flagged_root,
                    }],
                },
            ],
        };

        let upgraded = import_manifest(&legacy_manifest).expect("upgrade legacy v1 manifest");
        let expected_e1 = EntityId::new_canonical(1, 1, 0);
        let expected_e2 = EntityId::new_canonical(2, 1, 0);
        let expected_e3 = EntityId::new_canonical(3, 1, 0);

        assert!(upgraded.is_alive(expected_e1));
        assert!(upgraded.is_alive(expected_e2));
        assert!(upgraded.is_alive(expected_e3));
        assert!(upgraded.is_human_locked(expected_e1));
        assert!(upgraded.has_flag(expected_e1, FLAG_PERSISTENT));
        assert_eq!(upgraded.parent_of(expected_e2), Some(expected_e1));
        assert_eq!(upgraded.parent_of(expected_e3), Some(expected_e2));

        let rels_e2 = upgraded.sparse().relations_of(expected_e2);
        assert_eq!(rels_e2.len(), 1);
        assert_eq!(rels_e2[0].target, expected_e1);
        let rels_e3 = upgraded.sparse().relations_of(expected_e3);
        assert_eq!(rels_e3.len(), 1);
        assert_eq!(rels_e3[0].target, expected_e1);

        let exported_v2 = export_manifest(&upgraded);
        assert_eq!(exported_v2.format_version, 2);

        // Stream 20 cells (`partitions 2..=21`) to prove partitions >= 16 never truncate to `0..=15`!
        let mut cell_world = World::new();
        let mut streamer = WorldCellStreamer::new();
        let mut cell_entities = Vec::new();
        for c in 0..20 {
            let coord = CellCoord2D::new(c, 0);
            let ticket = PreparedCellTicket::from_manifest(WorldCellManifest {
                format_version: 1, // legacy cell manifest too
                cell: coord,
                hlod_proxy: None,
                entities: vec![EntityRecord {
                    id: EntityId(1),
                    parent: None,
                    parent_socket: None,
                    local_transform: Some(LocalTransform::default()),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: Vec::new(),
                }],
            });
            let ids = streamer.attach_ready_cell(&mut cell_world, ticket).unwrap();
            assert_eq!(ids[0].partition(), (2 + c) as u8);
            cell_entities.push(ids[0]);
        }
        assert_eq!(cell_entities[18].partition(), 20);
        assert_eq!(cell_entities[19].partition(), 21);
    }

    /// 12. Adversarial regression: dynamic `Pod` `-0.0`/`NaN` `state_hash()` canonicalization
    ///     (preserving `0x8000_0000` on `u32`!), `1024`-row dirty bitmasks, `socket_world_transform`,
    ///     and incremental rotation sync on `Static` physics colliders.
    #[test]
    fn test_dynamic_pod_canonical_f32_hash_row_dirty_1024_sockets_and_rotated_physics() {
        #[sag_sdk::sag_component(version = 1, replicate = "ServerAuthoritative")]
        #[repr(C)]
        #[derive(Copy, Default, PartialEq, Pod, Zeroable)]
        pub struct MixedFloatInt {
            pub temp: f32,
            pub flags: u32,
        }

        let mut w_a = World::new();
        let mut w_b = World::new();
        let cid_a = w_a.register_sag_component::<MixedFloatInt>();
        let cid_b = w_b.register_sag_component::<MixedFloatInt>();

        let ea = w_a.spawn();
        let eb = w_b.spawn();
        // `-0.0` + non-canonical quiet NaN `0x7FC0_0001` vs `+0.0` + `0x7FC0_BEEF` MUST hash identically!
        w_a.set_pod_component(
            ea,
            cid_a,
            MixedFloatInt {
                temp: -0.0,
                flags: 0x8000_0000,
            },
        )
        .unwrap();
        w_b.set_pod_component(
            eb,
            cid_b,
            MixedFloatInt {
                temp: 0.0,
                flags: 0x8000_0000,
            },
        )
        .unwrap();
        assert_eq!(w_a.state_hash(), w_b.state_hash());

        // Whereas `0x8000_0000` vs `0` on the integer `flags: u32` field MUST NOT be collapsed!
        w_b.set_pod_component(
            eb,
            cid_b,
            MixedFloatInt {
                temp: 0.0,
                flags: 0,
            },
        )
        .unwrap();
        assert_ne!(w_a.state_hash(), w_b.state_hash());

        // Distinct NaN payloads on `f32` field canonicalize to identical `state_hash()`
        w_a.set_pod_component(
            ea,
            cid_a,
            MixedFloatInt {
                temp: f32::from_bits(0x7FC0_0001),
                flags: 7,
            },
        )
        .unwrap();
        w_b.set_pod_component(
            eb,
            cid_b,
            MixedFloatInt {
                temp: f32::from_bits(0x7FC0_BEEF),
                flags: 7,
            },
        )
        .unwrap();
        assert_eq!(w_a.state_hash(), w_b.state_hash());

        // 1024-row chunk (`MixedFloatInt` is 8 bytes -> 16384 / 8 = capped at 1024 rows!):
        // mutating row 900 (`> 512`) must set word `900 / 64 = 14` in `row_dirty_bits`!
        let mut w_wide_rows = World::new();
        let m_cid = w_wide_rows.register_sag_component::<MixedFloatInt>();
        let ids = w_wide_rows.spawn_batch_with_signature(950, &[m_cid]);
        for arch in w_wide_rows.archetypes_mut() {
            for chunk in arch.chunks_mut() {
                chunk.clear_dirty_masks();
            }
        }
        w_wide_rows
            .set_pod_component(
                ids[900],
                m_cid,
                MixedFloatInt {
                    temp: 1.0,
                    flags: 1,
                },
            )
            .unwrap();
        let target_arch = w_wide_rows
            .archetypes()
            .iter()
            .find(|a| a.has_component(m_cid))
            .unwrap();
        let word_14 = target_arch.chunks()[0].row_dirty_bits[0][900 / 64];
        assert_ne!(word_14 & (1u64 << (900 % 64)), 0);

        // `World::socket_world_transform` resolves parent + socket hierarchy!
        let mut sock_world = World::new();
        let mut turret_arch = ObjectArchetypeManifest::new("turret_top", 1);
        turret_arch.sockets.push(SocketDef::new(
            "muzzle",
            LocalTransform::from_position(Vec3::new(0.0, 0.5, -2.0)),
        ));
        let arch_id = sock_world.object_archetypes_mut().register(turret_arch);

        let base = sock_world.spawn();
        sock_world
            .set_local_transform(base, LocalTransform::from_position(Vec3::new(10.0, 1.0, 0.0)))
            .unwrap();
        let top = sock_world.spawn();
        sock_world
            .set_local_transform(
                top,
                LocalTransform {
                    position: Vec3::new(0.0, 1.5, 0.0),
                    rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), // -Z rotates to -X
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        sock_world
            .set_archetype_instance(
                top,
                ArchetypeInstance {
                    archetype_id: arch_id,
                    override_mask: 0,
                },
            )
            .unwrap();
        sock_world.set_parent(top, base).unwrap();

        let muzzle_tf = sock_world
            .socket_world_transform(top, SocketHash::from_name("muzzle"))
            .expect("resolve muzzle world transform");
        assert!((muzzle_tf.position - Vec3::new(8.0, 3.0, 0.0)).length() < 1e-3);

        // Rotating a Static box collider in-place updates incremental physics & SharedStaticPhysics!
        let mut phys_world = World::new();
        let wall = phys_world.spawn();
        phys_world
            .set_local_transform(wall, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        phys_world
            .set_physics_body(
                wall,
                PhysicsBody::static_box(Vec3::new(4.0, 1.0, 0.25)), // wide along X, thin along Z
            )
            .unwrap();
        phys_world.sync_physics_incremental();

        // Ray along -X from (0, 0, -3) -> (0, 0, +3) hits the wide wall, whereas ray at z=3.0 along X misses:
        assert!(phys_world
            .physics()
            .raycast(Vec3::new(-5.0, 0.0, 3.0), Vec3::X, 10.0)
            .is_none());

        // Rotate static wall 90 degrees around Y -> now wide along Z (`[-4..4]`), so ray at z=3.0 MUST hit!
        phys_world
            .get_local_transform_mut(wall)
            .unwrap()
            .rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        phys_world.sync_physics_incremental();
        assert!(
            phys_world
                .physics()
                .raycast(Vec3::new(-5.0, 0.0, 3.0), Vec3::X, 10.0)
                .is_some(),
            "sync_physics_incremental must update rotated Static colliders!"
        );
    }

    // 14. Adversarial regressions:
    //     (a) `swap_remove` + recycled low-slot chunk ordering (`[0, 2, 70, 3]`) never misclassifies
    //         an interior child entity as a root during `integrate_velocities_parallel`.
    //     (b) Direct `GlobalTransform` mutation on a root-only chunk invalidates `last_hierarchy_sync_tick`
    //         so `rebuild_spatial_grid_with_pool` reads the updated `GlobalTransform`.
    //     (c) `WorldCellStreamer::attach_ready_cell` rolls back `hierarchy_batch`, spawned entities,
    //         and partition slots on cyclic/invalid manifests, and recycles partitions cleanly past 253 loads.
    //     (d) Sparse out-of-order legacy `format_version == 1` (`gen == 0`) manifests remap `parent`
    //         and cross-entity `relations` deterministically.
    #[test]
    fn test_swap_remove_child_chunk_gt_invalidation_cell_rollback_and_253_partition_wrap() {
        let pool = JobPool::with_threads(4);

        // --- (a) Non-monotonic chunk `[0, 2, 70, 3]` with interior child at index 70 ---
        let mut w = World::new();
        let roots = w.spawn_batch_kinematic(&[
            (LocalTransform::from_position(Vec3::new(0.0, 0.0, 0.0)), Velocity::linear(Vec3::X)),
            (LocalTransform::from_position(Vec3::new(1.0, 0.0, 0.0)), Velocity::linear(Vec3::X)),
            (LocalTransform::from_position(Vec3::new(2.0, 0.0, 0.0)), Velocity::linear(Vec3::X)),
            (LocalTransform::from_position(Vec3::new(3.0, 0.0, 0.0)), Velocity::linear(Vec3::X)),
        ]);
        let parent = w.spawn();
        w.set_local_transform(parent, LocalTransform::from_position(Vec3::new(100.0, 0.0, 0.0)))
            .unwrap();
        w.set_global_transform(
            parent,
            GlobalTransform::from_matrix(
                LocalTransform::from_position(Vec3::new(100.0, 0.0, 0.0)).to_matrix(),
            ),
        )
        .unwrap();

        // Advance `next_index` past word 0 (`>= 64`) so `child` lands in `has_parent_words[1]`!
        let _fillers = w.spawn_batch_with_signature(70, &[COMP_ID_HEALTH]);
        let child = w.spawn();
        assert!(child.index() >= 70);
        w.set_parent(child, parent).unwrap();

        // Despawn `roots[1]` (idx 1) and `roots[3]` (idx 3): chunk becomes `[0, 2]`, `free_indices` ends with `[1, 3]`.
        assert!(w.despawn(roots[1]));
        assert!(w.despawn(roots[3]));

        // Migrate `child` (`idx >= 70`) into `[LT, GT, Vel]` -> chunk is `[0, 2, child]`!
        w.set_local_transform(child, LocalTransform::from_position(Vec3::new(5.0, 0.0, 0.0)))
            .unwrap();
        w.set_global_transform(child, GlobalTransform::default())
            .unwrap();
        w.set_velocity(child, Velocity::linear(Vec3::new(10.0, 0.0, 0.0)))
            .unwrap();

        // Spawn a new root reusing `idx == 3` from `free_indices` and migrate into `[LT, GT, Vel]`
        // so chunk `entities` is `[0, 2, child(>=70), 3]` (`last_idx - first_idx + 1 == 4 == len`!).
        let recycled_e3 = w.spawn();
        assert_eq!(recycled_e3.index(), 3);
        w.set_local_transform(recycled_e3, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        w.set_global_transform(recycled_e3, GlobalTransform::default())
            .unwrap();
        w.set_velocity(recycled_e3, Velocity::linear(Vec3::X))
            .unwrap();

        w.sync_hierarchy_with_pool(&pool);
        assert!(
            (w.get_global_transform(child).unwrap().translation().x - 105.0).abs() < 1e-4,
            "child GT must start at parent(100) + local(5) = 105"
        );

        // Run ONLY `integrate_velocities_parallel` (before `sync_hierarchy`): `child` MUST NOT be
        // treated as a root (`all_roots` must be false, preserving parent offset 105.0 rather than ~6.0)!
        w.advance_tick();
        w.integrate_velocities_parallel(0.1, &pool);
        let child_gt_x = w.get_global_transform(child).unwrap().translation().x;
        assert!(
            (child_gt_x - 105.0).abs() < 1e-3,
            "child GlobalTransform was clobbered as a root ({child_gt_x} != 105.0)!"
        );

        // --- (b) Direct `GlobalTransform` mutation on root-only chunk invalidates `last_hierarchy_sync_tick` ---
        let mut gt_world = World::new();
        let r0 = gt_world.spawn();
        gt_world
            .set_local_transform(r0, LocalTransform::from_position(Vec3::ZERO))
            .unwrap();
        gt_world
            .set_global_transform(r0, GlobalTransform::default())
            .unwrap();
        gt_world.sync_hierarchy_with_pool(&pool);

        // Mutate ONLY `GlobalTransform` directly to `(80, 0, 0)` while `LocalTransform` stays `(0, 0, 0)`
        gt_world
            .set_global_transform(
                r0,
                GlobalTransform::from_matrix(
                    LocalTransform::from_position(Vec3::new(80.0, 0.0, 0.0)).to_matrix(),
                ),
            )
            .unwrap();
        gt_world.rebuild_spatial_grid_with_pool(&pool);
        let hits_at_80 = gt_world
            .spatial_grid()
            .query_sphere(Vec3::new(80.0, 0.0, 0.0), 2.0);
        assert_eq!(hits_at_80.len(), 1);
        assert_eq!(hits_at_80[0].0, r0);

        // --- (c) `WorldCellStreamer` error rollback + 253-partition saturation & recycle ---
        let mut stream_world = World::new();
        let mut streamer = WorldCellStreamer::new();
        let cyclic_ticket = PreparedCellTicket::from_manifest(WorldCellManifest {
            format_version: 2,
            cell: CellCoord2D::new(9, 9),
            hlod_proxy: None,
            entities: vec![
                EntityRecord {
                    id: EntityId::new_canonical(1, 1, 0),
                    parent: Some(EntityId::new_canonical(2, 1, 0)),
                    parent_socket: None,
                    local_transform: Some(LocalTransform::default()),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: Vec::new(),
                },
                EntityRecord {
                    id: EntityId::new_canonical(2, 1, 0),
                    parent: Some(EntityId::new_canonical(1, 1, 0)),
                    parent_socket: None,
                    local_transform: Some(LocalTransform::default()),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    relations: Vec::new(),
                    tags: Vec::new(),
                },
            ],
        });
        assert!(matches!(
            streamer.attach_ready_cell(&mut stream_world, cyclic_ticket),
            Err(WorldError::HierarchyCycle { .. })
        ));
        assert_eq!(stream_world.entity_count(), 0, "failed cell attach must despawn partial entities");

        // Verify `stream_world` is NOT stuck in `hierarchy_batch` mode!
        let p_test = stream_world.spawn();
        let c_test = stream_world.spawn();
        stream_world.set_parent(c_test, p_test).unwrap();
        assert_eq!(
            stream_world.hierarchy().levels().len(),
            2,
            "failed attach_ready_cell must call end_hierarchy_batch so hierarchy levels still rebuild"
        );
        stream_world.despawn(c_test);
        stream_world.despawn(p_test);

        // Fill all 253 streaming partitions (`2..=254`), verify 254th fails, unload early cell, reload!
        for i in 0..253 {
            let t = PreparedCellTicket::from_manifest(WorldCellManifest {
                format_version: 2,
                cell: CellCoord2D::new(i, 0),
                hlod_proxy: None,
                entities: vec![EntityRecord {
                    id: EntityId::new_canonical(0, 1, 0),
                    parent: None,
                    parent_socket: None,
                    local_transform: Some(LocalTransform::default()),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: Vec::new(),
                }],
            });
            streamer.attach_ready_cell(&mut stream_world, t).unwrap();
        }
        assert_eq!(streamer.loaded_cell_count(), 253);
        let overflow_ticket = PreparedCellTicket::from_manifest(WorldCellManifest {
            format_version: 2,
            cell: CellCoord2D::new(999, 0),
            hlod_proxy: None,
            entities: Vec::new(),
        });
        assert!(streamer
            .attach_ready_cell(&mut stream_world, overflow_ticket.clone())
            .is_err());

        // Unload early cell `(3, 0)` and verify `overflow_ticket` reuses its freed partition cleanly!
        assert_eq!(streamer.unload_cell(&mut stream_world, CellCoord2D::new(3, 0)), 1);
        let reused_ticket = PreparedCellTicket::from_manifest(WorldCellManifest {
            format_version: 2,
            cell: CellCoord2D::new(999, 0),
            hlod_proxy: None,
            entities: vec![EntityRecord {
                id: EntityId::new_canonical(0, 1, 0),
                parent: None,
                parent_socket: None,
                local_transform: Some(LocalTransform::default()),
                global_transform: None,
                world_pos: None,
                velocity: None,
                health: None,
                dash_state: None,
                player_controlled: None,
                physics_body: None,
                semantic_meta: None,
                flags_u16: None,
                tags: Vec::new(),
                relations: Vec::new(),
            }],
        });
        let reused_ids = streamer
            .attach_ready_cell(&mut stream_world, reused_ticket)
            .expect("reuse freed early partition when next_partition == 255");
        assert!((2..=254).contains(&reused_ids[0].partition()));

        // --- (d) Sparse out-of-order legacy v1 (`gen == 0`) manifest with cross-entity relations ---
        let sparse_legacy = LevelManifest {
            format_version: 1,
            tick: 3,
            entities: vec![
                EntityRecord {
                    id: EntityId(25), // out-of-order high slot, gen == 0
                    parent: Some(EntityId(0)), // points to slot 0, gen == 0
                    parent_socket: None,
                    local_transform: Some(LocalTransform::from_position(Vec3::new(1.0, 2.0, 3.0))),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: vec![Relation {
                        kind: "LinksTo".into(),
                        target: EntityId(0),
                    }],
                },
                EntityRecord {
                    id: EntityId(0), // slot 0, gen == 0
                    parent: None,
                    parent_socket: None,
                    local_transform: Some(LocalTransform::default()),
                    global_transform: None,
                    world_pos: None,
                    velocity: None,
                    health: None,
                    dash_state: None,
                    player_controlled: None,
                    physics_body: None,
                    semantic_meta: None,
                    flags_u16: None,
                    tags: Vec::new(),
                    relations: vec![Relation {
                        kind: "Owns".into(),
                        target: EntityId(25),
                    }],
                },
            ],
        };
        let imp = import_manifest(&sparse_legacy).expect("import sparse out-of-order v1 manifest");
        let u0 = EntityId::new_canonical(0, 1, 0);
        let u25 = EntityId::new_canonical(25, 1, 0);
        assert_eq!(imp.parent_of(u25), Some(u0));
        assert_eq!(imp.sparse().relations_of(u25)[0].target, u0);
        assert_eq!(imp.sparse().relations_of(u0)[0].target, u25);
    }

    #[test]
    fn gameplay_framework_possess_despawn_hook_kcc_and_concurrent_pie_edits() {
        let mut editor = World::new();
        let floor = editor.spawn();
        editor
            .set_local_transform(floor, LocalTransform::from_position(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        editor
            .set_physics_body(floor, PhysicsBody::static_box(Vec3::new(20.0, 0.5, 20.0)))
            .unwrap();

        let ps_ent = editor.spawn();
        editor
            .set_local_transform(ps_ent, LocalTransform::from_position(Vec3::new(0.0, 1.0, 4.0)))
            .unwrap();
        editor
            .set_player_start(
                ps_ent,
                PlayerStart {
                    player_index: 0,
                    ..PlayerStart::default()
                },
            )
            .unwrap();
        editor.sync_hierarchy();

        let mut wm = WorldManager::new(editor);
        let hash_before = wm.editor().state_hash();

        // Launch 3-player CameraHere PIE (`1.8m` ring + ListenServer -> PieServer + PieClient(1,2))
        let rep = wm
            .start_pie(PieLaunchConfig {
                net_mode: PieNetMode::ListenServer,
                player_count: 3,
                spawn_origin: PieSpawnOrigin::CameraHere,
                window_layout: PieWindowLayout::Grid2x2,
                net_emulation: None,
                camera_here_pose: Some((Vec3::new(0.0, 6.0, 0.0), Quat::IDENTITY)),
            })
            .expect("start_pie");

        assert_eq!(rep.instances_spawned.len(), 3);
        assert_eq!(rep.spawn_summary.pawns.len(), 3);
        assert_eq!(rep.spawn_summary.spectator_fallbacks, 0);

        // Route input + step KCC on PieServer
        {
            let mut srv = wm.pie_mut(WorldInstanceId::PieServer).unwrap();
            let frame0 = sag_sdk::InputFrame::from_move_and_aim(
                1,
                1,
                sag_sdk::ACTION_JUMP,
                [0.0, 0.0, -1.0],
                0.0,
                0.0,
            );
            srv.route_controller_inputs(&[(0, frame0)]);
            for _ in 0..10 {
                srv.step_kcc_pawns(1.0 / 60.0, 22.0);
            }
            let p0 = rep.spawn_summary.pawns[0];
            let ctrl0 = rep.spawn_summary.controllers[0];
            assert!(srv.get_local_transform(p0).unwrap().position.z < -0.5);

            // Risk #6: despawning possessed Pawn MUST auto-unpossess PlayerController!
            assert!(srv.despawn(p0));
            let pc_after = srv.get_player_controller(ctrl0).unwrap();
            assert!(pc_after.possessed_pawn.is_invalid());
            assert!(pc_after.possession_seq >= 2);
        }

        // EditorAuthored hash is still 100% untouched!
        assert_eq!(wm.editor().state_hash(), hash_before);

        // Background commit to EditorAuthored during active PIE (`XDRIFT-09`) leaves PieClient(1) isolated!
        let cli1_count_before = wm.instance(WorldInstanceId::PieClient(1)).unwrap().entity_count();
        let bg_prop = wm.editor_mut().spawn();
        wm.editor_mut()
            .set_local_transform(bg_prop, LocalTransform::from_position(Vec3::new(8.0, 1.0, 0.0)))
            .unwrap();
        assert!(wm.authored_modified_during_pie());
        assert_eq!(
            wm.instance(WorldInstanceId::PieClient(1)).unwrap().entity_count(),
            cli1_count_before
        );

        let _ = wm.stop_pie();
        assert!(!wm.is_pie_active());
    }

    #[test]
    fn archetype_propagate_respects_transform_locked_vs_instance_locked() {
        let mut world = World::new();
        let slug = "courtyard_pillar";
        let arch_id = ObjectArchetypeId::from_slug(slug);
        let mut manifest = ObjectArchetypeManifest::new(slug, 1);
        manifest.default_health = Some(Health::new(250.0));
        manifest.config_refs = vec!["stone_v1".to_string()];
        world.object_archetypes_mut().register(manifest.clone());

        let e_normal = world.spawn();
        let e_tf_locked = world.spawn();
        let e_inst_locked = world.spawn();

        for &e in &[e_normal, e_tf_locked, e_inst_locked] {
            world
                .set_local_transform(e, LocalTransform::from_position(Vec3::new(3.0, 0.0, -2.0)))
                .unwrap();
            world.set_health(e, Health::new(250.0)).unwrap();
            world
                .set_archetype_instance(
                    e,
                    ArchetypeInstance {
                        archetype_id: arch_id,
                        override_mask: 0,
                    },
                )
                .unwrap();
            world
                .set_semantic_meta(
                    e,
                    SemanticMeta {
                        name: "Pillar".into(),
                        role: "Cover".into(),
                        slot_id: slug.into(),
                        volume_id: None,
                        blueprint_id: None,
                        config_refs: vec!["stone_v1".into()],
                    },
                )
                .unwrap();
        }
        world
            .set_flags_u16(e_tf_locked, FLAG16_TRANSFORM_LOCKED)
            .unwrap();
        world
            .set_flags_u16(e_inst_locked, FLAG16_INSTANCE_LOCKED)
            .unwrap();

        // Update archetype default health -> 500.0 & config_refs -> ["stone_v2"]
        manifest.default_health = Some(Health::new(500.0));
        manifest.config_refs = vec!["stone_v2".to_string()];
        world.object_archetypes_mut().register(manifest);
        let registry_clone = world.object_archetypes().clone();
        let propagated = registry_clone.propagate(&mut world, arch_id);
        assert_eq!(propagated, 2); // e_normal + e_tf_locked updated; e_inst_locked skipped!

        assert_eq!(world.get_health(e_normal).unwrap().max, 500.0);
        // TransformLocked preserves gizmo transform AND receives component/config propagation!
        assert_eq!(world.get_health(e_tf_locked).unwrap().max, 500.0);
        assert_eq!(
            world.get_local_transform(e_tf_locked).unwrap().position,
            Vec3::new(3.0, 0.0, -2.0)
        );
        // InstanceLocked stays frozen at 250.0!
        assert_eq!(world.get_health(e_inst_locked).unwrap().max, 250.0);
    }

    /// Phase 2C Quantitative Exit Gate #1 (`sagittarius_master_plan.md` §4 & `TDD-004` §5):
    /// `500,000`-entity (`450k` static + `50k` dynamic) CoW PIE fork in `< 5.0 ms`,
    /// `Stop PIE` in `< 3.0 ms`, and `EditorAuthored` `state_hash()` 100% untouched!
    #[test]
    #[ignore = "500k-entity release benchmark (`cargo test -p sag-world --release bench_500k_cow_pie_fork -- --ignored --nocapture`)"]
    fn bench_500k_cow_pie_fork_and_stop_untouched() {
        let mut editor = World::new();

        // 450,000 static entities (with pre-warmed SharedStaticPhysics collider cluster + SoA chunks)
        let static_box = PhysicsBody::static_box(Vec3::new(1.0, 1.0, 1.0));
        // Build 4,096 representative static Rapier BVH colliders + 450,000 total static ECS entities
        // (or full 450k static SoA entities!)
        let bvh_specs: Vec<(LocalTransform, PhysicsBody)> = (0..4_096)
            .map(|i| {
                let x = ((i % 64) as f32) * 4.0;
                let z = ((i / 64) as f32) * 4.0;
                (LocalTransform::from_position(Vec3::new(x, -0.5, z)), static_box)
            })
            .collect();
        editor.spawn_batch_static_colliders(&bvh_specs);
        editor.ensure_shared_static_physics();

        // Remaining 445,904 static prop entities in SoA chunks -> 450,000 static total
        let prop_specs: Vec<(LocalTransform, PhysicsBody)> = (0..(450_000 - 4_096))
            .map(|i| {
                let x = ((i % 512) as f32) * 2.0;
                let z = ((i / 512) as f32) * 2.0;
                (LocalTransform::from_position(Vec3::new(x, 0.5, z)), static_box)
            })
            .collect();
        editor.spawn_batch_static_colliders(&prop_specs);

        // 50,000 dynamic kinematic entities -> 500,000 total entities!
        let dyn_specs: Vec<(LocalTransform, Velocity)> = (0..50_000)
            .map(|i| {
                (
                    LocalTransform::from_position(Vec3::new((i % 250) as f32, 2.0, (i / 250) as f32)),
                    Velocity::linear(Vec3::new(1.5, 0.0, -0.5)),
                )
            })
            .collect();
        editor.spawn_batch_kinematic(&dyn_specs);
        assert_eq!(editor.entity_count(), 500_000);

        let pool = JobPool::new();
        let hash_before = editor.state_hash_with_pool(&pool);

        let mut wm = WorldManager::new(editor);
        let cfg = PieLaunchConfig {
            net_mode: PieNetMode::DedicatedServer, // 1 PieServer + 3 PieClients = 4 PIE worlds!
            player_count: 3,
            spawn_origin: PieSpawnOrigin::CameraHere,
            window_layout: PieWindowLayout::Grid2x2,
            net_emulation: None,
            camera_here_pose: Some((Vec3::new(8.0, 4.0, 8.0), Quat::IDENTITY)),
        };

        // Measure pure 4-world CoW PIE fork on 500,000 entities!
        let (forked_ids, fork_dur) = wm.fork_pie_worlds_only(&cfg);
        let fork_ms = fork_dur.as_secs_f64() * 1000.0;
        assert_eq!(forked_ids.len(), 4);

        // Mutate PieServer heavily across 5 parallel simulation ticks!
        {
            let mut srv = wm.pie_mut(WorldInstanceId::PieServer).unwrap();
            for _ in 0..5 {
                srv.advance_tick();
                srv.integrate_velocities_parallel(1.0 / 60.0, &pool);
            }
        }

        // Stop PIE & reclaim all 4 dirty PIE forks!
        let stop_dur = wm.stop_pie();
        let stop_ms = stop_dur.as_secs_f64() * 1000.0;

        let hash_after = wm.editor().state_hash_with_pool(&pool);
        println!(
            "[Phase 2C Gate #1] 500k-entity 4-World CoW PIE fork: {fork_ms:.3} ms (gate < 5.00 ms) | Stop PIE: {stop_ms:.3} ms (gate < 3.00 ms)"
        );
        assert_eq!(
            hash_before, hash_after,
            "EditorAuthored state_hash MUST remain 100% untouched after PIE mutations & Stop PIE"
        );
        assert!(
            fork_ms < 5.0,
            "500k-entity 4-world CoW PIE fork took {fork_ms:.3} ms (exceeded 5.0 ms gate)"
        );
        assert!(
            stop_ms < 3.0,
            "500k-entity Stop PIE took {stop_ms:.3} ms (exceeded 3.0 ms gate)"
        );
    }

    #[test]
    fn test_terrain_heightfield_collider_axes_pie_fork_and_degenerate_guards() {
        let mut phys = PhysicsWorld::new();
        // Reject degenerate dimensions / mismatched slice lengths
        assert!(!phys.upsert_terrain_heightfield([0, 0], 1, 4, &[0.0; 4], [256.0, 256.0]));
        assert!(!phys.upsert_terrain_heightfield([0, 0], 4, 4, &[0.0; 15], [256.0, 256.0]));
        assert!(!phys.upsert_terrain_heightfield([0, 0], 4, 4, &[0.0; 16], [0.0, 256.0]));

        // Build asymmetric 65x65 heightfield on cell (0, 0) spanning [-128..+128] X and Z:
        // h(x, z) = 10.0 when x > 32.0 and |z| < 16.0; 4.0 when z > 32.0 and |x| < 16.0; NaN at (0,0) sanitized to 0.0.
        let n = 65usize;
        let mut heights = vec![0.0f32; n * n];
        heights[(n / 2) * n + (n / 2)] = f32::NAN;
        for iz in 0..n {
            let z = -128.0 + (iz as f32 / (n - 1) as f32) * 256.0;
            for ix in 0..n {
                let x = -128.0 + (ix as f32 / (n - 1) as f32) * 256.0;
                if x > 32.0 && z.abs() < 16.0 {
                    heights[iz * n + ix] = 10.0;
                } else if z > 32.0 && x.abs() < 16.0 {
                    heights[iz * n + ix] = 4.0;
                }
            }
        }

        assert!(phys.upsert_terrain_heightfield([0, 0], n, n, &heights, [256.0, 256.0]));
        assert_eq!(phys.terrain_tile_count(), 1);

        let hit_pos_x = phys
            .raycast(Vec3::new(64.0, 50.0, 0.0), Vec3::NEG_Y, 100.0)
            .expect("ray at +X plateau must hit terrain");
        assert_eq!(hit_pos_x.entity, TERRAIN_HEIGHTFIELD_ENTITY_ID);
        assert!(
            (hit_pos_x.point.y - 10.0).abs() < 0.05,
            "expected +X plateau y=10.0, got {}",
            hit_pos_x.point.y
        );

        let hit_pos_z = phys
            .raycast(Vec3::new(0.0, 50.0, 64.0), Vec3::NEG_Y, 100.0)
            .expect("ray at +Z plateau must hit terrain");
        assert!(
            (hit_pos_z.point.y - 4.0).abs() < 0.05,
            "expected +Z plateau y=4.0, got {}",
            hit_pos_z.point.y
        );

        // Swept KCC capsule on terrain-only PIE fork
        let pie_phys = phys.fork_for_pie();
        let mv = pie_phys.move_capsule_swept(
            Vec3::new(64.0, 11.2, 0.0),
            0.4,
            0.6,
            0.4,
            Vec3::new(0.0, -2.0, 0.0),
            1.0 / 60.0,
            None,
        );
        assert!(mv.grounded, "KCC capsule must land grounded on terrain heightfield");

        assert!(phys.remove_terrain_heightfield([0, 0]));
        assert_eq!(phys.terrain_tile_count(), 0);
        assert!(phys.raycast(Vec3::new(64.0, 50.0, 0.0), Vec3::NEG_Y, 100.0).is_none());
    }

    #[test]
    fn test_async_world_cell_streaming_hysteresis_and_vista_handoff() {
        let mut world = World::new();
        let mut streamer = WorldCellStreamer::new();
        let mut loader = AsyncWorldCellLoader::new();

        let dir = std::env::temp_dir().join(format!("sag_cell_stream_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cell_0_0 = CellCoord2D::new(0, 0);
        let cell_2_0 = CellCoord2D::new(2, 0);
        let cell_5_0 = CellCoord2D::new(5, 0);

        // Write cell_0_0.ron with 1 entity
        let mut temp_w = World::new();
        let e = temp_w.spawn_in_partition(0, FLAG_PERSISTENT);
        temp_w
            .set_local_transform(
                e,
                LocalTransform {
                    position: Vec3::new(4.0, 1.0, -3.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        let exported = export_manifest(&temp_w);
        let cell_manifest = WorldCellManifest {
            format_version: 2,
            cell: cell_0_0,
            hlod_proxy: None,
            entities: exported.entities,
        };
        let ron_text = ron::ser::to_string_pretty(&cell_manifest, ron::ser::PrettyConfig::default()).unwrap();
        std::fs::write(dir.join(cell_0_0.filename()), ron_text).unwrap();

        let mut catalog = std::collections::BTreeMap::new();
        for c in [cell_0_0, cell_2_0, cell_5_0] {
            catalog.insert(
                c,
                HlodClusterProxy {
                    cell: c,
                    proxy_mesh_slot: format!("hlod://cell_{}_{}", c.cx, c.cz),
                    bounds_min: [-128.0, 0.0, -128.0],
                    bounds_max: [128.0, 48.0, 128.0],
                    draw_distance_m: 2560.0,
                    voxel_vista: Some(VoxelVistaSpec {
                        tree_archetype_id: Some("alpine_spruce".into()),
                        tree_count_estimate: 640,
                        canopy_density: 0.78,
                        canopy_height_range_m: [14.0, 32.0],
                        deterministic_seed: 42,
                    }),
                },
            );
        }

        let policy = WorldCellStreamingPolicy {
            load_radius_cells: 1,
            unload_radius_cells: 2,
            hlod_vista_radius_cells: 8,
            max_attaches_per_tick: 4,
        };

        // Step 1: Viewer at (0,0) requests async load of cell_0_0; meanwhile all 3 unloaded cells emit vista HLODs
        let r1 = streamer.step_streaming(
            &mut world,
            &[WorldPos::default()],
            policy,
            &catalog,
            Some(&dir),
            Some(&mut loader),
        );
        assert_eq!(r1.requested_loads, vec![cell_0_0]);
        assert_eq!(r1.active_vista_cells.len(), 3);

        // Wait briefly for background reader to parse cell_0_0.ron
        std::thread::sleep(std::time::Duration::from_millis(50));
        let r2 = streamer.step_streaming(
            &mut world,
            &[WorldPos::default()],
            policy,
            &catalog,
            Some(&dir),
            Some(&mut loader),
        );
        assert_eq!(r2.attached_cells, vec![cell_0_0]);
        assert!(streamer.is_loaded(cell_0_0));
        assert_eq!(world.entity_count(), 1);
        // Mutual exclusion: cell_0_0 is now loaded so ONLY cell_2_0 and cell_5_0 emit vista HLODs!
        assert_eq!(r2.active_vista_cells.len(), 2);
        assert!(r2.active_vista_cells.iter().all(|v| v.cell != cell_0_0));

        // Step 3: Viewer moves to cell (2, 0) -> distance to cell_0_0 is 2 <= unload_radius_cells(2) -> hysteresis keeps cell_0_0 loaded!
        let r3 = streamer.step_streaming(
            &mut world,
            &[WorldPos::new([2, 0, 0], [0.0; 3])],
            policy,
            &catalog,
            Some(&dir),
            Some(&mut loader),
        );
        assert!(r3.unloaded_cells.is_empty());
        assert!(streamer.is_loaded(cell_0_0));

        // Step 4: Viewer moves to cell (3, 0) -> distance 3 > unload_radius_cells(2) -> cell_0_0 unloads and returns to HLOD vista!
        let r4 = streamer.step_streaming(
            &mut world,
            &[WorldPos::new([3, 0, 0], [0.0; 3])],
            policy,
            &catalog,
            Some(&dir),
            Some(&mut loader),
        );
        assert_eq!(r4.unloaded_cells, vec![cell_0_0]);
        assert!(!streamer.is_loaded(cell_0_0));
        assert_eq!(world.entity_count(), 0);
        assert!(r4.active_vista_cells.iter().any(|v| v.cell == cell_0_0));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
