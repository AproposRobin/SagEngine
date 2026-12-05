//! End-to-End Wave 3 Dogfooding Integration Tests across `samples/kovir_outpost_fps`
//! and `samples/whispering_woods` (Terrain + 20k+ Multi-Species Voxel-Nanite Trees + CC0 PBR
//! Assets + Tier-2 WASM Plugins + Blueprints + Phase 3 GPU Headless Capture).

use std::path::PathBuf;

use glam::{Quat, Vec3};
use sag_app::engine::{classify_entity_skin_slot, EngineRunner, InputFrame};
use sag_app::project_scaffold;
use sag_kernel::DEFAULT_FIXED_DT;
use sag_world::EntityId;

#[test]
fn launcher_discovers_all_three_flagship_samples() {
    let kovir = project_scaffold::locate_bundled_sample_by_slug("kovir_outpost_fps")
        .expect("locate kovir_outpost_fps");
    let woods = project_scaffold::locate_bundled_sample_by_slug("whispering_woods")
        .expect("locate whispering_woods");
    let arena = project_scaffold::locate_bundled_sample().expect("locate arena_proving_ground");
    assert!(kovir.join("project.sag.ron").is_file());
    assert!(woods.join("project.sag.ron").is_file());
    assert!(arena.join("project.sag.ron").is_file());

    #[cfg(feature = "director")]
    {
        let discovered = project_scaffold::discover_bundled_samples();
        assert_eq!(discovered.len(), 3);
        assert_eq!(discovered[0].slug, "kovir_outpost_fps");
        assert_eq!(discovered[1].slug, "whispering_woods");
        assert_eq!(discovered[2].slug, "arena_proving_ground");
    }
}

#[test]
fn kovir_outpost_fps_loads_terrain_plugin_steps_deterministically_and_captures_phase3() {
    let kovir_root = project_scaffold::locate_bundled_sample_by_slug("kovir_outpost_fps")
        .expect("locate kovir_outpost_fps");

    let mut run_a = EngineRunner::load(&kovir_root, false).expect("load kovir A");
    let mut run_b = EngineRunner::load(&kovir_root, false).expect("load kovir B");

    let (tile_count, vista_count, tree_count) = run_a.with_terrain_mut(|t| {
        let cells: Vec<[i32; 2]> = t.tiles().map(|(&c, _)| c).collect();
        let mut total = 0usize;
        for c in cells {
            total += t.scatter_foliage_for_cell(c).len();
        }
        (t.tile_count(), t.horizon_vista_cells.len(), total)
    });
    assert_eq!(tile_count, 12);
    assert!(vista_count >= 10);
    assert!(
        tree_count >= 3_500,
        "expected thousands of Voxel-Nanite Kovir spruces/pines/birches, got {tree_count}"
    );

    #[cfg(feature = "wasm-plugins")]
    assert!(
        run_a
            .active_plugin_names()
            .iter()
            .any(|p| p == "outpost_fps_combat"),
        "outpost_fps_combat WASM plugin must be active"
    );

    for tick in 0..120u32 {
        let inp = InputFrame {
            move_dir: Vec3::new(0.0, 0.0, -1.0),
            jump_pressed: tick == 20,
            dash_pressed: tick == 5,
            fire_pressed: tick == 15 || tick == 45,
        };
        run_a.step_fixed(&inp, DEFAULT_FIXED_DT, false);
        run_b.step_fixed(&inp, DEFAULT_FIXED_DT, false);
    }
    assert_eq!(
        run_a.state_hash(),
        run_b.state_hash(),
        "kovir_outpost_fps 120-tick simulation must be bit-identical"
    );

    // Regression check: aiming at a destructible RuneTarget & firing spawns a ballistic bolt,
    // decrements HUD ammo (`12 / 72` -> `11 / 72`), and shatters/despawns the RuneTarget on impact!
    let mut combat_run = EngineRunner::load(&kovir_root, false).expect("load kovir combat");
    let target_west = EntityId(4294967318);
    let ranger_id = EntityId(4294967298);
    {
        let rt_arc = combat_run.shared_runtime();
        let mut rt_guard = rt_arc.write();
        let rt = &mut *rt_guard;
        assert!(rt.world.is_alive(target_west), "RuneTargetWest starts alive");
        // Place Ranger 10m south of RuneTargetWest facing straight -Z at it
        let mut tf = *rt.world.get_local_transform(ranger_id).unwrap();
        tf.position = Vec3::new(-4.6, 6.0, -14.5);
        tf.rotation = Quat::IDENTITY;
        rt.world.set_local_transform(ranger_id, tf).unwrap();
        rt.physics.rebuild_from_world(&rt.world);
        rt.world.sync_hierarchy();
    }
    for tick in 0..35u32 {
        let inp = InputFrame {
            move_dir: Vec3::ZERO,
            jump_pressed: false,
            dash_pressed: false,
            fire_pressed: tick == 0,
        };
        combat_run.step_fixed(&inp, DEFAULT_FIXED_DT, false);
    }
    {
        let rt_arc = combat_run.shared_runtime();
        let rt = rt_arc.read();
        assert!(
            !rt.world.is_alive(target_west),
            "Ballistic crossbow bolt must destroy RuneTargetWest (50 HP) on hit!"
        );
    }
    assert_eq!(
        combat_run
            .hud_telemetry_state()
            .text_bindings
            .get("@pawn.ammo_text")
            .map(String::as_str),
        Some("11 / 72 BOLTS"),
        "Firing 1 crossbow bolt must decrement HUD ammo counter"
    );

    #[cfg(feature = "render")]
    {
        let cap_dir = std::env::temp_dir().join(format!("sag_kovir_cap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cap_dir);
        let req = sag_render::VisionCaptureRequest {
            width: 320,
            height: 180,
            passes: vec![
                sag_render::VisionPassKind::Rgb,
                sag_render::VisionPassKind::Depth,
                sag_render::VisionPassKind::SemanticId,
            ],
        };
        if let Ok(res) = run_a.capture_phase3_vision_passes(
            &req,
            Some("-5.0,11.0,18.0->2.0,9.0,-32.0"),
            None,
            true,
            &cap_dir,
        ) {
            let rgb_path = PathBuf::from(&res.files["rgb"]);
            let cooked = sag_assets::cook_texture_file(&rgb_path, true)
                .expect("decode captured Phase 3 rgb.png");
            assert_eq!((cooked.width, cooked.height), (320, 180));
            let non_black = cooked.mips[0]
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
                .count();
            assert!(non_black > (320 * 180) / 2);
        }
        let _ = std::fs::remove_dir_all(&cap_dir);
    }
}

#[test]
fn whispering_woods_scatters_over_20k_vnanite_trees_and_animates_living_ecology() {
    let woods_root = project_scaffold::locate_bundled_sample_by_slug("whispering_woods")
        .expect("locate whispering_woods");

    let mut run_a = EngineRunner::load(&woods_root, false).expect("load woods A");
    let mut run_b = EngineRunner::load(&woods_root, false).expect("load woods B");

    let (tile_count, rule_count, tree_count) = run_a.with_terrain_mut(|t| {
        let cells: Vec<[i32; 2]> = t.tiles().map(|(&c, _)| c).collect();
        let mut total = 0usize;
        for c in cells {
            total += t.scatter_foliage_for_cell(c).len();
        }
        (t.tile_count(), t.scatter_rules.len(), total)
    });
    assert_eq!(tile_count, 16);
    assert_eq!(rule_count, 4);
    assert!(
        tree_count >= 20_000,
        "Whispering Woods must scatter >= 20,000 multi-species Voxel-Nanite trees, got {tree_count}"
    );

    #[cfg(feature = "wasm-plugins")]
    assert!(
        run_a
            .active_plugin_names()
            .iter()
            .any(|p| p == "wildlife_ecology"),
        "wildlife_ecology WASM plugin must be active"
    );

    #[cfg(feature = "render")]
    {
        assert_eq!(classify_entity_skin_slot("slot://wildlife/red_stag"), 19);
        assert_eq!(classify_entity_skin_slot("slot://wildlife/forest_hawk"), 20);
        run_a.with_assets(|assets| {
            assert!(
                assets.resolve_primary_material_textures("red_fox").is_some(),
                "CC0 Fox.glb embedded texture must resolve via AssetRegistry"
            );
            assert!(
                assets
                    .resolve_primary_material_textures("waystone_shrine")
                    .is_some(),
                "shared CC0 Poly Haven rock_face_03 PBR textures must resolve"
            );
            assert!(
                assets.bundles().contains_key("mountain_pine"),
                "Hero MountainPine bundle must be registered"
            );
        });
    }

    let hash_initial = run_a.state_hash();
    for tick in 0..150u32 {
        let inp = InputFrame {
            move_dir: Vec3::new(0.0, 0.0, -1.0),
            jump_pressed: false,
            dash_pressed: tick == 10,
            fire_pressed: false,
        };
        run_a.step_fixed(&inp, DEFAULT_FIXED_DT, false);
        run_b.step_fixed(&inp, DEFAULT_FIXED_DT, false);
    }
    assert_ne!(
        run_a.state_hash(),
        hash_initial,
        "world state must advance as explorer and wildlife move"
    );
    assert_eq!(
        run_a.state_hash(),
        run_b.state_hash(),
        "whispering_woods 150-tick wildlife ecology simulation must be bit-identical"
    );

    #[cfg(feature = "render")]
    {
        // Regression check: slot 0 + 18 biped bones + slot 19 quadruped + slot 20 avian == 21 slots!
        assert_eq!(
            run_a.pawn_skin_palette().len(),
            21,
            "pawn_skin_palette must align quadruped/avian at slots 19 & 20 without colliding with 18-bone biped"
        );
    }

    // Regression check: moving terrestrial wildlife must conform to TerrainWorld heightfield (never underground!)
    {
        let rt_arc = run_a.shared_runtime();
        let rt = rt_arc.read();
        for eid in rt.world.entities() {
            let Some(meta) = rt.world.get_semantic_meta(eid) else {
                continue;
            };
            if !meta.role.eq_ignore_ascii_case("wildlife") {
                continue;
            }
            let pos = rt.world.get_local_transform(eid).unwrap().position;
            if meta.slot_id.contains("hawk") {
                assert!(pos.y > 20.0, "Soaring hawk must stay airborne, got y={}", pos.y);
            } else if let Some((ground_y, _)) =
                rt.terrain.sample_height_and_normal(pos.x, pos.z)
            {
                assert!(
                    (pos.y - ground_y).abs() < 0.25,
                    "Terrestrial wildlife {} at {:?} must snap to terrain y={ground_y}",
                    meta.name,
                    pos
                );
            }
        }
    }
}
