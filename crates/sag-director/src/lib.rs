//! `sag-director` v2.0 — Native `wgpu 23` + `winit 0.30` + `egui 0.30` + `egui_dock 0.15`
//! Dockable Studio Workspace, Mild Object Identity, 3D Gizmos, Dirty-Only Object Editor Preview,
//! Engine Message Board, `1,000,000`-Entity Virtualized Scene Filter, and CoW Multi-PIE UX (`TDD-003`).
//! Compiled out of shipping builds via feature gating in `sag-app`.

pub mod dock;
pub mod gizmo;
pub mod launcher;
pub mod overlay;
pub mod scene_index;
pub mod state;
pub mod ui;
pub mod undo;

pub use dock::{DockTab, StudioDockWorkspace};
pub use gizmo::{
    apply_accumulated_gizmo_drag, build_gizmo_draw_spec, compute_drop_to_floor_position,
    compute_gizmo_drag_rotation_deg, compute_gizmo_drag_scale, compute_gizmo_drag_translation,
    compute_gizmo_world_scale, extract_volume_yaws, ray_pick_gizmo, ray_pick_oriented_volume,
    GizmoSnapConfig, TransformMode, TransformSpace, ViewportRay,
};
pub use launcher::{
    draw_launcher_ui, BundledSampleEntry, LauncherAction, LauncherState, ProjectTemplate,
    RecentProject,
};
pub use overlay::{
    apply_director_theme, build_mesh_zone_overlays, build_volume_overlays,
    compute_entity_highlight, EguiOverlayRenderer,
};
pub use scene_index::{EditorSceneIndex, PaletteEntry, PaletteEntryKind, VisibleSceneRow};
pub use state::{
    volume_id_from_name, BridgeMode, DirectorAction, DirectorState, LayerVisibility, SelectMode,
};
pub use ui::{draw_director_ui, DirectorEntitySummary, DirectorViewSnapshot};
pub use undo::{ActiveDragSession, EditorDelta, TransformRecord, UndoStack, MAX_UNDO_STEPS};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use sag_assets::{AssetRegistry, AssetSlot, AssetSlotManifest, SemanticRole};
    use sag_bus::{
        AgentWorkState, BoardAuthor, BoardMessage, ChangeLedgerEntry, EntityChangeKind,
        EntityChangeRecord, FoldedBoardEntry, InformativeVolume, ProjectRuntime, ReviewState,
        ReviserMessage, ReviserStatus, ReviserTarget, ReviserTicket, VolumeConstraints,
        VolumeShape,
    };
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
    use sag_render::{
        CameraMode, CameraUniformData, GizmoAxisId, RenderStats, ViewportRect,
        HIGHLIGHT_HUMAN_LOCKED, HIGHLIGHT_NONE, HIGHLIGHT_SELECTED, HIGHLIGHT_UNREVIEWED_ADDED,
        HIGHLIGHT_UNREVIEWED_MODIFIED,
    };
    use sag_world::{
        BodyKind, ColliderSpec, EntityId, LocalTransform, PhysicsBody, SemanticMeta,
        FLAG_HUMAN_LOCKED, FLAG_UNREVIEWED,
    };
    use std::collections::BTreeMap;
    use winit::keyboard::KeyCode;

    fn sample_config_store() -> ConfigStore {
        let mut store = ConfigStore::new("configs");
        let mut fields = BTreeMap::new();
        fields.insert(
            "move_speed".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Float(6.5),
                default_value: ConfigValue::Float(6.0),
                min: Some(1.0),
                max: Some(20.0),
                unit: Some("m/s".to_string()),
                description: "Base ground locomotion speed".to_string(),
                human_tuned: true,
            },
        );
        fields.insert(
            "double_jump".to_string(),
            ConfigFieldDef {
                value: ConfigValue::Bool(true),
                default_value: ConfigValue::Bool(false),
                min: None,
                max: None,
                unit: None,
                description: "Enable mid-air jump".to_string(),
                human_tuned: false,
            },
        );
        store.register_default(ConfigDocument {
            name: "player_movement".to_string(),
            schema_version: 1,
            fields,
        });
        store
    }

    fn find_text_center_in_shape(shape: &egui::Shape, needle: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text_shape) => {
                if text_shape.galley.text() == needle {
                    let size = text_shape.galley.size();
                    return Some(egui::pos2(
                        text_shape.pos.x + size.x * 0.5,
                        text_shape.pos.y + size.y * 0.5,
                    ));
                }
                None
            }
            egui::Shape::Vec(children) => children
                .iter()
                .find_map(|child| find_text_center_in_shape(child, needle)),
            _ => None,
        }
    }

    fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
        shapes
            .iter()
            .find_map(|clipped| find_text_center_in_shape(&clipped.shape, needle))
    }

    fn headless_raw_input(events: Vec<egui::Event>) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            events,
            ..Default::default()
        }
    }

    fn run_headless_click(
        ctx: &egui::Context,
        state: &mut DirectorState,
        snap: &DirectorViewSnapshot<'_>,
        button_label: &str,
    ) -> Vec<DirectorAction> {
        let mut actions = Vec::new();
        for _ in 0..3 {
            let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
                actions = draw_director_ui(c, state, snap);
            });
        }
        let out1 = ctx.run(headless_raw_input(Vec::new()), |c| {
            actions = draw_director_ui(c, state, snap);
        });
        let out2 = ctx.run(headless_raw_input(Vec::new()), |c| {
            actions = draw_director_ui(c, state, snap);
        });
        let pos = find_text_center(&out2.shapes, button_label)
            .or_else(|| find_text_center(&out1.shapes, button_label))
            .unwrap_or_else(|| panic!("expected button '{button_label}' to be rendered in UI"));

        let _ = ctx.run(
            headless_raw_input(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ]),
            |c| {
                actions.extend(draw_director_ui(c, state, snap));
            },
        );

        let _ = ctx.run(
            headless_raw_input(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ]),
            |c| {
                actions.extend(draw_director_ui(c, state, snap));
            },
        );
        actions
    }

    #[test]
    fn select_mode_and_new_state_defaults() {
        let state = DirectorState::new();
        // v2.0 defaults to ViewportBrowse (BridgeMode::Designer) with Connect closed (`TDD-003` §1 & §3)
        assert_eq!(state.mode, BridgeMode::Designer);
        assert!(state.mode.is_viewport_browse());
        assert!(!state.connect_open);
        assert_eq!(state.select_mode, SelectMode::Smart);
        assert_eq!(state.transform_mode, TransformMode::Off);
        assert!(state.auto_lock_on_manual_edit);
        assert!(!state.show_revisers_panel);
    }

    #[test]
    fn snapshot_exposes_transform_and_config_owners() {
        let mut runtime = ProjectRuntime::new_empty("owners");
        let mut ids = Vec::new();
        for i in 0..2 {
            let eid = runtime.world.spawn();
            runtime
                .world
                .set_local_transform(
                    eid,
                    LocalTransform::from_position(Vec3::new(i as f32, 1.0, 0.0)),
                )
                .unwrap();
            runtime
                .world
                .set_semantic_meta(
                    eid,
                    SemanticMeta {
                        name: format!("Turret{i}"),
                        role: "TurretGuard".to_string(),
                        slot_id: String::new(),
                        volume_id: None,
                        blueprint_id: None,
                        config_refs: vec!["turret".to_string()],
                    },
                )
                .unwrap();
            ids.push(eid);
        }
        let player = runtime.world.spawn();
        runtime
            .world
            .set_semantic_meta(
                player,
                SemanticMeta {
                    name: "Hero".to_string(),
                    role: "PlayerAvatar".to_string(),
                    slot_id: String::new(),
                    volume_id: None,
                    blueprint_id: None,
                    config_refs: vec!["movement".to_string(), "dash".to_string()],
                },
            )
            .unwrap();

        let snap = DirectorViewSnapshot::from_runtime(
            &runtime,
            Some(ids[0].raw()),
            60.0,
            RenderStats::default(),
            false,
        )
        .with_player_dash_cd(Some((0.6, 1.5)));
        assert_eq!(
            snap.config_owner_counts.get("turret"),
            Some(&(2, "TurretGuard".to_string()))
        );
        assert_eq!(
            snap.config_owner_counts.get("dash"),
            Some(&(1, "PlayerAvatar".to_string()))
        );
        assert_eq!(snap.player_config_refs, vec!["movement", "dash"]);
        assert_eq!(snap.player_dash_cd, Some((0.6, 1.5)));
        let sel = snap.selected_entity.as_ref().unwrap();
        assert_eq!(sel.config_refs, vec!["turret"]);
        assert_eq!(sel.scale, [1.0, 1.0, 1.0]);
        assert_eq!(
            ui::config_owner_badge(&snap.config_owner_counts, "turret"),
            "Shared across 2 TurretGuard objects"
        );
        assert_eq!(
            ui::config_owner_badge(&snap.config_owner_counts, "dash"),
            "Attached to PlayerAvatar"
        );
    }

    #[test]
    fn headless_new_ux_actions_emit() {
        let mut runtime = ProjectRuntime::new_empty("ux");
        runtime.revisers.insert(
            "rev_0009".to_string(),
            ReviserTicket {
                id: "rev_0009".to_string(),
                status: ReviserStatus::Resolved,
                target: ReviserTarget::WorldPoint([0.0, 0.0, 0.0]),
                camera_pose: Default::default(),
                context_hash: String::new(),
                thread: Vec::new(),
                linked_batches: Vec::new(),
                allow_lock_override: false,
                volume_id: None,
                target_deleted: false,
            },
        );
        let ctx = egui::Context::default();
        apply_director_theme(&ctx);
        let snap = DirectorViewSnapshot::from_runtime(
            &runtime,
            None,
            60.0,
            RenderStats::default(),
            false,
        );
        let mut state = DirectorState::new();
        state.mode = BridgeMode::Designer;
        state.show_revisers_panel = true;
        let acts = run_headless_click(&ctx, &mut state, &snap, "Clear Resolved (1)");
        assert!(acts.contains(&DirectorAction::ClearResolvedRevisers));
        let acts = run_headless_click(&ctx, &mut state, &snap, "Remove");
        assert!(acts.contains(&DirectorAction::DeleteReviser("rev_0009".to_string())));

        state.show_revisers_panel = false;
        state.show_volume_panel = true;
        let acts = run_headless_click(&ctx, &mut state, &snap, "+ Place Volume Here");
        assert!(acts
            .iter()
            .any(|a| matches!(a, DirectorAction::PlaceVolumeHere { .. })));

        let acts = run_headless_click(&ctx, &mut state, &snap, "Objects");
        assert!(acts.is_empty() || state.select_mode == SelectMode::Objects);
        assert_eq!(state.select_mode, SelectMode::Objects);
    }

    #[test]
    fn director_state_mode_toggling_and_rmb_gated_gizmo_shortcuts() {
        let mut state = DirectorState::new();
        assert_eq!(state.mode, BridgeMode::Designer);

        // RMB held reserves W/E/R/Q exclusively for camera fly-mode (`TDD-003` Risk #5)!
        assert_eq!(
            state.handle_editor_shortcut(KeyCode::KeyW, false, false, true),
            (false, None)
        );
        assert_eq!(state.transform_mode, TransformMode::Off);
        assert!(!state.dock.has_tab(&DockTab::TransformPanel));

        // Unmodified W / E / R (without RMB) switches 3D Gizmo and mounts transient TransformPanel!
        assert_eq!(
            state.handle_editor_shortcut(KeyCode::KeyW, false, false, false),
            (true, None)
        );
        assert_eq!(state.transform_mode, TransformMode::Move);
        assert!(state.dock.has_tab(&DockTab::TransformPanel));

        assert_eq!(
            state.handle_editor_shortcut(KeyCode::KeyE, false, false, false),
            (true, None)
        );
        assert_eq!(state.transform_mode, TransformMode::Rotate);

        // First Esc exits TransformMode (unmounting TransformPanel) while keeping selection!
        state.select_entity(Some(42));
        state.set_transform_mode(TransformMode::Scale);
        assert!(state.dock.has_tab(&DockTab::TransformPanel));
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert_eq!(state.transform_mode, TransformMode::Off);
        assert!(!state.dock.has_tab(&DockTab::TransformPanel));
        assert_eq!(state.selected_entity, Some(42));

        // Second Esc clears selection!
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert_eq!(state.selected_entity, None);

        // Ctrl+K opens Trigram Palette; Esc closes it
        assert_eq!(
            state.handle_editor_shortcut(KeyCode::KeyK, true, false, false),
            (true, None)
        );
        assert!(state.show_palette);
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert!(!state.show_palette);

        // F5 launches CoW PIE -> Shift+F1 releases cursor -> Shift+Esc stops PIE!
        let (handled, act) = state.handle_editor_shortcut(KeyCode::F5, false, false, false);
        assert!(handled);
        assert!(matches!(act, Some(DirectorAction::LaunchPie(_))));
        assert_eq!(state.mode, BridgeMode::Playtest);

        let (_, cur_act) = state.handle_editor_shortcut(KeyCode::F1, false, true, false);
        assert_eq!(cur_act, Some(DirectorAction::ReleasePieCursor));

        let (_, stop_act) = state.handle_editor_shortcut(KeyCode::Escape, false, true, false);
        assert_eq!(stop_act, Some(DirectorAction::StopPie));
        assert_eq!(state.mode, BridgeMode::Designer);
    }

    #[test]
    fn dock_workspace_preserves_75_pct_main_viewport_and_mild_identity() {
        let mut runtime = ProjectRuntime::new_empty("dock_test");
        let eid = runtime.world.spawn();
        runtime
            .world
            .set_semantic_meta(
                eid,
                SemanticMeta {
                    name: "Courtyard Pillar".to_string(),
                    role: "Cover".to_string(),
                    slot_id: String::new(),
                    volume_id: None,
                    blueprint_id: None,
                    config_refs: Vec::new(),
                },
            )
            .unwrap();

        let ctx = egui::Context::default();
        apply_director_theme(&ctx);
        let snap = DirectorViewSnapshot::from_runtime(
            &runtime,
            Some(eid.raw()),
            60.0,
            RenderStats::default(),
            false,
        );
        let mut state = DirectorState::new();
        state.select_entity(Some(eid.raw()));

        // Default layout (no sidebars open): MainViewport clear area must be >= 75% of 1280x720!
        let out = ctx.run(headless_raw_input(Vec::new()), |c| {
            let _ = draw_director_ui(c, &mut state, &snap);
        });
        let vp = state.main_viewport_rect.expect("MainViewport rect recorded");
        let area_ratio = (vp.width as f32 * vp.height as f32) / (1280.0 * 720.0);
        assert!(
            area_ratio >= 0.75,
            "expected >= 75% clear MainViewport area, got {:.1}% ({vp:?})",
            area_ratio * 100.0
        );
        // Mild Object Identity in ViewportBrowse MUST NOT render transform sliders (`Uniform:`)
        assert!(find_text_center(&out.shapes, "Uniform:").is_none());

        // Entering Move (W) mounts TransformPanel cleanly while keeping right split at 0.78
        state.set_transform_mode(TransformMode::Move);
        let out_tf = ctx.run(headless_raw_input(Vec::new()), |c| {
            let _ = draw_director_ui(c, &mut state, &snap);
        });
        assert!(find_text_center(&out_tf.shapes, "Uniform:").is_some());
    }

    #[test]
    fn undo_stack_two_phase_drag_coalesces_and_caps_256_steps() {
        let mut undo = UndoStack::new();
        let t0 = TransformRecord {
            position: [0.0, 0.0, 0.0],
            rotation_ypr_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };

        // Simulate 120 frames of interactive gizmo drag: 0 undo entries while held!
        for frame in 1..=120 {
            let cur = TransformRecord {
                position: [frame as f32 * 0.1, 0.0, 0.0],
                ..t0
            };
            undo.begin_or_update_drag(vec![7], vec![t0], vec![cur]);
            assert_eq!(undo.undo_len(), 0);
        }
        let committed = undo.end_drag().expect("coalesced delta on release");
        assert_eq!(undo.undo_len(), 1);
        if let EditorDelta::TransformBatch { before, after, .. } = committed {
            assert_eq!(before[0].position, [0.0, 0.0, 0.0]);
            assert!((after[0].position[0] - 12.0).abs() < 1e-4);
        } else {
            panic!("expected TransformBatch");
        }

        // Ctrl+Z returns inverse (back to [0,0,0]), Ctrl+Y restores [12,0,0]
        let inv = undo.undo().unwrap();
        if let EditorDelta::TransformBatch { after, .. } = inv {
            assert_eq!(after[0].position, [0.0, 0.0, 0.0]);
        }
        let fwd = undo.redo().unwrap();
        if let EditorDelta::TransformBatch { after, .. } = fwd {
            assert!((after[0].position[0] - 12.0).abs() < 1e-4);
        }

        // Push 300 deltas -> bounded to 256 (`MAX_UNDO_STEPS`)
        for i in 0..300 {
            undo.push(EditorDelta::ConfigTune {
                config: "movement".to_string(),
                field: "speed".to_string(),
                before: ConfigValue::Float(i as f64),
                after: ConfigValue::Float((i + 1) as f64),
            });
        }
        assert_eq!(undo.undo_len(), MAX_UNDO_STEPS);
    }

    #[test]
    fn gizmo_ray_picker_oriented_volume_yaw_and_raycast_drop_to_floor() {
        // 1. Tier-1 analytical gizmo handle picking
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 2.0, 8.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            mode: CameraMode::default(),
        };
        let gizmo = build_gizmo_draw_spec(
            cam.position,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            TransformMode::Move,
            TransformSpace::World,
            GizmoAxisId::None,
        )
        .unwrap();
        let x_tip = gizmo.origin + Vec3::X * (gizmo.world_scale * 0.7);
        let ray_x = ViewportRay {
            origin: cam.position,
            dir: (x_tip - cam.position).normalize(),
        };
        assert_eq!(ray_pick_gizmo(ray_x, &gizmo), GizmoAxisId::X);

        // 2. Tier-2 rotated `45°` `OrientedBox` picking (`yaw_deg` preserved!)
        let mut vols = BTreeMap::new();
        vols.insert(
            "vol/angled".to_string(),
            InformativeVolume {
                id: "vol/angled".to_string(),
                name: "Angled".to_string(),
                shape: VolumeShape::OrientedBox {
                    center: [0.0, 1.0, 0.0],
                    half_extents: [4.0, 1.0, 0.5],
                    yaw_deg: 45.0,
                },
                brief_path: "brief.md".to_string(),
                ref_images: Vec::new(),
                constraints: VolumeConstraints::default(),
                locked: false,
            },
        );
        assert_eq!(extract_volume_yaws(&vols).get("vol/angled"), Some(&45.0));
        // Point (2.4, 1.0, -2.4) lies along the 45° rotated +X axis (outside unrotated Z=[-0.5..0.5]!)
        let angled_pt = Vec3::new(2.4, 1.0, -2.4);
        let ray_vol = ViewportRay {
            origin: Vec3::new(2.4, 10.0, -2.4),
            dir: Vec3::NEG_Y,
        };
        assert_eq!(
            ray_pick_oriented_volume(ray_vol, &vols).map(|(id, _)| id),
            Some("vol/angled".to_string()),
            "45° rotated volume must hit at {angled_pt:?}"
        );

        // 3. Viewport-relative ray unprojection (`(cursor - rect.min)`)
        let vp_rect = ViewportRect {
            x: 200,
            y: 40,
            width: 800,
            height: 600,
        };
        let center_ray = ViewportRay::from_viewport_pixel(&cam, vp_rect, 600.0, 340.0).unwrap();
        let forward = (cam.target - cam.position).normalize();
        assert!(center_ray.dir.dot(forward) > 0.999);

        // 4. Raycast + AABB-bottom Drop to Floor onto an elevated platform (`top y = 2.0`)
        let mut rt = ProjectRuntime::new_empty("drop_test");
        let platform = rt.world.spawn();
        rt.world
            .set_local_transform(platform, LocalTransform::from_position(Vec3::new(0.0, 1.5, 0.0)))
            .unwrap();
        rt.world
            .set_physics_body(
                platform,
                PhysicsBody {
                    kind: BodyKind::Static,
                    collider: ColliderSpec::Box {
                        half_extents: Vec3::new(5.0, 0.5, 5.0),
                    },
                    ccd: false,
                },
            )
            .unwrap();

        let crate_ent = rt.world.spawn();
        rt.world
            .set_local_transform(crate_ent, LocalTransform::from_position(Vec3::new(0.0, 8.0, 0.0)))
            .unwrap();
        rt.world
            .set_physics_body(
                crate_ent,
                PhysicsBody {
                    kind: BodyKind::Static,
                    collider: ColliderSpec::Box {
                        half_extents: Vec3::new(0.5, 0.6, 0.5),
                    },
                    ccd: false,
                },
            )
            .unwrap();
        rt.physics.rebuild_from_world(&rt.world);

        let dropped =
            compute_drop_to_floor_position(&rt.world, &rt.physics, &rt.assets, crate_ent).unwrap();
        // Platform top is 1.5 + 0.5 = 2.0; crate half-height is 0.6 -> center rests at y = 2.6!
        assert!(
            (dropped[1] - 2.6).abs() < 1e-3,
            "expected crate bottom on platform top (center y=2.6), got {dropped:?}"
        );
    }

    #[test]
    fn entity_highlight_priority_strictly_ordered() {
        let eid = EntityId::new(7, 1, 0, 0);
        let locked_eid = eid.with_flag(FLAG_HUMAN_LOCKED);
        let layers = LayerVisibility::default();

        let ledger = vec![
            ChangeLedgerEntry {
                batch_id: 1,
                timestamp_utc: 100,
                actor_label: "ai-architect".to_string(),
                reviser_id: None,
                reason: "Initial placement".to_string(),
                affected_entities: vec![EntityChangeRecord {
                    entity_id: eid.raw(),
                    name: "Flank Cover".to_string(),
                    kind: EntityChangeKind::Added,
                    field_diffs: vec!["spawned".to_string()],
                }],
                review_state: ReviewState::Unreviewed,
                pre_snapshot_tick: 0,
            },
            ChangeLedgerEntry {
                batch_id: 2,
                timestamp_utc: 105,
                actor_label: "ai-architect".to_string(),
                reviser_id: None,
                reason: "Nudged cover".to_string(),
                affected_entities: vec![EntityChangeRecord {
                    entity_id: locked_eid.raw(),
                    name: "Flank Cover".to_string(),
                    kind: EntityChangeKind::Modified,
                    field_diffs: vec!["position".to_string()],
                }],
                review_state: ReviewState::Unreviewed,
                pre_snapshot_tick: 1,
            },
        ];

        assert_eq!(
            compute_entity_highlight(
                locked_eid.raw(),
                FLAG_HUMAN_LOCKED | FLAG_UNREVIEWED,
                Some(eid.raw()),
                &ledger,
                &layers
            ),
            HIGHLIGHT_SELECTED
        );
        assert_eq!(
            compute_entity_highlight(
                locked_eid.raw(),
                FLAG_HUMAN_LOCKED | FLAG_UNREVIEWED,
                None,
                &ledger,
                &layers
            ),
            HIGHLIGHT_UNREVIEWED_ADDED
        );

        let mut ledger_mod_only = ledger.clone();
        ledger_mod_only[0].review_state = ReviewState::Acknowledged;
        assert_eq!(
            compute_entity_highlight(
                locked_eid.raw(),
                FLAG_HUMAN_LOCKED | FLAG_UNREVIEWED,
                None,
                &ledger_mod_only,
                &layers
            ),
            HIGHLIGHT_UNREVIEWED_MODIFIED
        );

        let no_glow = LayerVisibility {
            change_glow: false,
            ..layers
        };
        assert_eq!(
            compute_entity_highlight(
                locked_eid.raw(),
                FLAG_HUMAN_LOCKED | FLAG_UNREVIEWED,
                None,
                &ledger,
                &no_glow
            ),
            HIGHLIGHT_HUMAN_LOCKED
        );

        let mut ledger_ack = ledger;
        for entry in &mut ledger_ack {
            entry.review_state = ReviewState::Acknowledged;
        }
        assert_eq!(
            compute_entity_highlight(eid.raw(), 0, None, &ledger_ack, &layers),
            HIGHLIGHT_NONE
        );
    }

    #[test]
    fn volume_overlay_generation_deterministic_and_respects_visibility() {
        let mut volumes = BTreeMap::new();
        volumes.insert(
            "vol/courtyard".to_string(),
            InformativeVolume {
                id: "vol/courtyard".to_string(),
                name: "Courtyard".to_string(),
                shape: VolumeShape::OrientedBox {
                    center: [0.0, 4.0, -10.0],
                    half_extents: [12.0, 5.0, 10.0],
                    yaw_deg: 0.0,
                },
                brief_path: "brief.md".to_string(),
                ref_images: Vec::new(),
                constraints: VolumeConstraints::default(),
                locked: false,
            },
        );
        volumes.insert(
            "vol/spire".to_string(),
            InformativeVolume {
                id: "vol/spire".to_string(),
                name: "Spire".to_string(),
                shape: VolumeShape::Cylinder {
                    center: [10.0, 3.0, 5.0],
                    radius: 4.0,
                    half_height: 3.0,
                },
                brief_path: "brief.md".to_string(),
                ref_images: Vec::new(),
                constraints: VolumeConstraints::default(),
                locked: true,
            },
        );

        assert!(build_volume_overlays(&volumes, Some("vol/courtyard"), false).is_empty());

        let overlays = build_volume_overlays(&volumes, Some("vol/courtyard"), true);
        assert_eq!(overlays.len(), 2);
        assert_eq!(overlays[0].volume_id, "vol/courtyard");
        assert!(overlays[0].selected);
        assert_eq!(overlays[0].center, Vec3::new(0.0, 4.0, -10.0));
        assert_eq!(overlays[0].half_extents, Vec3::new(12.0, 5.0, 10.0));

        assert_eq!(overlays[1].volume_id, "vol/spire");
        assert!(!overlays[1].selected);
        assert_eq!(overlays[1].center, Vec3::new(10.0, 3.0, 5.0));
        assert_eq!(overlays[1].half_extents, Vec3::new(4.0, 3.0, 4.0));
    }

    #[test]
    fn headless_egui_smoke_emits_director_actions() {
        let mut runtime = ProjectRuntime::new_empty("test_project");
        runtime.configs = sample_config_store();

        let mut manifest = AssetSlotManifest::new();
        manifest.slots.insert(
            "slot://env/low_cover".to_string(),
            AssetSlot {
                kind: sag_assets::AssetKind::Mesh3D,
                semantic_role: SemanticRole::Cover,
                bounds_local: sag_assets::Aabb::new([-1.0, 0.0, -0.5], [1.0, 1.2, 0.5]),
                pivot: sag_assets::PivotKind::BottomCenter,
                collider: sag_assets::ColliderSpec::default(),
                proxy_recipe: sag_assets::ProxyRecipe::default(),
                sockets: Vec::new(),
                budgets: sag_assets::MeshBudget::default(),
                override_policy: sag_assets::OverridePolicy::AllowHumanAndAi,
            },
        );
        let mut assets = AssetRegistry::from_manifest("test_project", manifest);
        let _ = assets.resolve_slot("slot://env/low_cover");
        runtime.assets = assets;

        let eid = runtime.world.spawn();
        runtime
            .world
            .set_local_transform(eid, LocalTransform::from_position(Vec3::new(2.0, 0.0, -4.0)))
            .unwrap();
        runtime
            .world
            .set_semantic_meta(
                eid,
                SemanticMeta {
                    name: "Flank Cover".to_string(),
                    role: "Cover".to_string(),
                    slot_id: "slot://env/low_cover".to_string(),
                    volume_id: Some("vol/courtyard".to_string()),
                    blueprint_id: None,
                    config_refs: vec!["turret".to_string()],
                },
            )
            .unwrap();
        runtime.world.advance_tick();
        runtime.world.commit_snapshot();

        runtime.ledger.push(ChangeLedgerEntry {
            batch_id: 14,
            timestamp_utc: 1_700_000_000,
            actor_label: "ai-architect".to_string(),
            reviser_id: Some("rev_0001".to_string()),
            reason: "Added flank cover along sniper lane".to_string(),
            affected_entities: vec![EntityChangeRecord {
                entity_id: eid.raw(),
                name: "Flank Cover".to_string(),
                kind: EntityChangeKind::Added,
                field_diffs: vec!["spawned".to_string()],
            }],
            review_state: ReviewState::Unreviewed,
            pre_snapshot_tick: 0,
        });

        runtime.revisers.insert(
            "rev_0001".to_string(),
            ReviserTicket {
                id: "rev_0001".to_string(),
                status: ReviserStatus::ReadyForReview,
                target: ReviserTarget::Entity(eid.raw()),
                camera_pose: Default::default(),
                context_hash: String::new(),
                thread: vec![ReviserMessage {
                    author: "human".to_string(),
                    timestamp_utc: 1_700_000_000,
                    body: "Add waist-high cover here".to_string(),
                }],
                linked_batches: vec![14],
                allow_lock_override: false,
                volume_id: Some("vol/courtyard".to_string()),
                target_deleted: false,
            },
        );

        let board = vec![FoldedBoardEntry {
            seq: 1,
            timestamp_utc: 1_700_000_000,
            author: BoardAuthor::CliAgent("claude-code".to_string()),
            payload: BoardMessage::AgentStatus {
                agent_id: "claude-code".to_string(),
                state: AgentWorkState::Thinking,
                active_seq: None,
                summary: "Inspecting courtyard".to_string(),
            },
            acked_by: Vec::new(),
            ack_notes: Vec::new(),
        }];

        let ctx = egui::Context::default();
        apply_director_theme(&ctx);

        let mut state = DirectorState::new();
        state.observe_ledger_updates(&runtime.ledger);
        assert!(state.toast_message.is_some());

        let snap = DirectorViewSnapshot::from_runtime(
            &runtime,
            Some(eid.raw()),
            60.0,
            RenderStats {
                draw_calls: 12,
                triangle_count: 1480,
                instance_count: 18,
                gpu_mesh_count: 6,
            },
            false,
        )
        .with_board_entries(&board);

        // 1. Clicking "Connect: Closed" toggles Open Engine for Connect
        let conn_actions = run_headless_click(&ctx, &mut state, &snap, "Connect: Closed");
        assert!(conn_actions.contains(&DirectorAction::SetConnectOpen(true)));

        // 2. Clicking "Capture Vision" emits RequestVisionCapture
        let vision_actions = run_headless_click(&ctx, &mut state, &snap, "Capture Vision");
        assert!(vision_actions.contains(&DirectorAction::RequestVisionCapture));

        // 3. Mild Object Identity chip: "Save Reviser" & "Send to Agent Now"
        state.select_entity(Some(eid.raw()));
        state.note_draft = "Widen cover by 0.5m for dash clearance".to_string();
        let rev_actions = run_headless_click(&ctx, &mut state, &snap, "Save Reviser");
        assert!(rev_actions.iter().any(|a| matches!(
            a,
            DirectorAction::CreateReviser {
                target: ReviserTarget::Entity(id),
                dispatch_now: false,
                ..
            } if *id == eid.raw()
        )));

        state.note_draft = "Move cover 1m north".to_string();
        let send_actions = run_headless_click(&ctx, &mut state, &snap, "Send to Agent Now");
        assert!(send_actions.iter().any(|a| matches!(
            a,
            DirectorAction::CreateReviser {
                target: ReviserTarget::Entity(id),
                dispatch_now: true,
                ..
            } if *id == eid.raw()
        )));

        // 4. Volumes Dock: "Create / Save Volume" emits CreateVolume
        state.selected_entity = None;
        state.show_volume_panel = true;
        state.new_volume_name = "Sunken Courtyard".to_string();
        state.new_volume_brief = "# Courtyard\nTight brutalist sightlines.".to_string();
        let snap_no_ent = DirectorViewSnapshot::from_runtime(
            &runtime,
            None,
            60.0,
            RenderStats::default(),
            false,
        )
        .with_board_entries(&board);
        let vol_actions =
            run_headless_click(&ctx, &mut state, &snap_no_ent, "Create / Save Volume");
        assert!(vol_actions.iter().any(|a| matches!(
            a,
            DirectorAction::CreateVolume(vol, brief)
                if vol.id == "vol/sunken_courtyard" && brief.contains("Courtyard")
        )));

        // 5. Change-Ledger Dock: "Acknowledge" emits AcknowledgeBatch(14)
        state.show_volume_panel = false;
        state.selected_volume = None;
        state.show_change_panel = true;
        let ack_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Acknowledge");
        assert!(ack_actions.contains(&DirectorAction::AcknowledgeBatch(14)));

        // 6. Message Board Dock: "Post Prompt to Board" emits PostBoardPrompt
        state.show_change_panel = false;
        state.show_board_panel = true;
        state.board_prompt_draft = "Add sniper balcony overlooking north exit".to_string();
        let board_actions =
            run_headless_click(&ctx, &mut state, &snap_no_ent, "Post Prompt to Board");
        assert!(board_actions.iter().any(|a| matches!(
            a,
            DirectorAction::PostBoardPrompt { prompt_markdown, .. }
                if prompt_markdown.contains("sniper balcony")
        )));
        state.show_board_panel = false;

        // 7. Play (F5) launches PIE -> Stop PIE returns to Designer
        let pie_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Play (F5)");
        assert!(pie_actions
            .iter()
            .any(|a| matches!(a, DirectorAction::LaunchPie(_))));
        assert_eq!(state.mode, BridgeMode::Playtest);

        let stop_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Stop PIE");
        assert!(stop_actions.contains(&DirectorAction::StopPie));
        assert_eq!(state.mode, BridgeMode::Designer);

        // 8. Projects button emits ReturnToLauncher
        let proj_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Projects");
        assert!(proj_actions.contains(&DirectorAction::ReturnToLauncher));
    }

    fn run_headless_launcher_click(
        ctx: &egui::Context,
        state: &mut LauncherState,
        button_label: &str,
    ) -> Option<LauncherAction> {
        let mut action = None;
        let out1 = ctx.run(headless_raw_input(Vec::new()), |c| {
            action = draw_launcher_ui(c, state);
        });
        let out2 = ctx.run(headless_raw_input(Vec::new()), |c| {
            action = draw_launcher_ui(c, state);
        });
        let pos = find_text_center(&out2.shapes, button_label)
            .or_else(|| find_text_center(&out1.shapes, button_label))
            .unwrap_or_else(|| panic!("expected launcher button '{button_label}' to render"));

        let _ = ctx.run(
            headless_raw_input(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ]),
            |c| {
                if let Some(a) = draw_launcher_ui(c, state) {
                    action = Some(a);
                }
            },
        );
        let _ = ctx.run(
            headless_raw_input(vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ]),
            |c| {
                if let Some(a) = draw_launcher_ui(c, state) {
                    action = Some(a);
                }
            },
        );
        action
    }

    #[test]
    fn headless_launcher_ui_emits_all_actions() {
        let ctx = egui::Context::default();
        apply_director_theme(&ctx);

        let recent_path = std::path::PathBuf::from("C:/Projects/arena_alpha");
        let mut state = LauncherState::new(
            vec![RecentProject {
                name: "Arena Alpha".to_string(),
                path: recent_path.clone(),
                last_opened_utc: 1_700_000_000,
            }],
            true,
            "C:/Projects",
        );
        state.new_name = "neon_citadel".to_string();
        state.new_template = ProjectTemplate::OpenWorldTerrain3D;
        state.error_banner = Some("Sample warning".to_string());

        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Launch Arena Proving Ground"),
            Some(LauncherAction::OpenBuiltInSample)
        );
        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Open Project Folder..."),
            Some(LauncherAction::BrowseFolder)
        );
        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Open"),
            Some(LauncherAction::OpenProject(recent_path))
        );
        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Create & Open Project"),
            Some(LauncherAction::CreateProject {
                name: "neon_citadel".to_string(),
                parent_dir: std::path::PathBuf::from("C:/Projects"),
                template: ProjectTemplate::OpenWorldTerrain3D,
            })
        );
        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Dismiss"),
            None
        );
        assert!(state.error_banner.is_none());
    }

    #[test]
    fn arena_proving_ground_legacy_gen0_reviser_and_ledger_upgrade_matches_exit_gate() {
        let sample_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("samples")
            .join("arena_proving_ground");
        let mut rt = ProjectRuntime::load_project(&sample_root).expect("load arena_proving_ground");

        let exit_gate = EntityId::new_canonical(15, 1, 0);
        assert!(rt.world.is_alive(exit_gate));

        // Companion `rev_0001.ron` (`Entity(15)`) and `ledger.jsonl` (`entity_id: 15`) must upgrade to `gen == 1`!
        let rev = rt.revisers.get("rev_0001").expect("rev_0001 loaded");
        assert_eq!(rev.target, ReviserTarget::Entity(exit_gate.raw()));
        let batch_2 = rt
            .ledger
            .iter()
            .find(|e| e.batch_id == 2)
            .expect("batch 2 loaded");
        assert_eq!(batch_2.affected_entities[0].entity_id, exit_gate.raw());

        // Highlight glow must detect `UnreviewedModified` on `ExitGate`
        let hl = compute_entity_highlight(
            exit_gate.raw(),
            rt.world.flags(exit_gate),
            None,
            &rt.ledger,
            &LayerVisibility::default(),
        );
        assert_eq!(hl, HIGHLIGHT_UNREVIEWED_MODIFIED);

        // Selecting either legacy `15` or upgraded `exit_gate.raw()` resolves `ExitGate` in Director UI
        let snap_legacy_sel =
            DirectorViewSnapshot::from_runtime(&rt, Some(15), 60.0, RenderStats::default(), false);
        assert_eq!(
            snap_legacy_sel.selected_entity.as_ref().map(|e| e.entity_id),
            Some(exit_gate.raw())
        );

        // `query_world` prioritizes `ExitGate` as the first entity in `vol/north_exit` via `rev_0001`
        let q = rt.query_world(Some("vol/north_exit"), 512, false);
        let first_id = q["entities"][0]["id"].as_u64().unwrap();
        assert_eq!(first_id, exit_gate.raw());

        // `acknowledge_batch(2)` clears `FLAG_UNREVIEWED` on `ExitGate`
        rt.project_root = std::path::PathBuf::new();
        let _ = rt.world.set_flag(exit_gate, FLAG_UNREVIEWED).unwrap();
        assert!(rt.world.is_unreviewed(exit_gate));
        rt.acknowledge_batch(2).expect("acknowledge batch 2");
        assert!(!rt.world.is_unreviewed(exit_gate));
    }

    #[test]
    #[ignore = "Quantitative Phase 2C release benchmark: 1,000,000-entity sag-director UI <= 0.40 ms & Ctrl+K < 0.50 ms"]
    fn bench_1m_entities_director_ui_under_400us() {
        let mut rt = ProjectRuntime::new_empty("bench_1m_director");
        for i in 0..1_000_000_usize {
            let e = rt.world.spawn();
            let _ = rt.world.set_local_transform(
                e,
                LocalTransform::from_position(Vec3::new((i % 1000) as f32, 0.0, (i / 1000) as f32)),
            );
            if i < 64 {
                let _ = rt.world.set_semantic_meta(
                    e,
                    SemanticMeta {
                        name: format!("Landmark_{i}"),
                        role: "Structure".to_string(),
                        slot_id: "slot://env/courtyard_pillar".to_string(),
                        volume_id: None,
                        blueprint_id: None,
                        config_refs: Vec::new(),
                    },
                );
            }
        }
        assert_eq!(rt.world.entity_count(), 1_000_000);

        let mut scene_index = EditorSceneIndex::new();
        scene_index.sync_if_needed(&rt);

        // 1. Measure Ctrl+K trigram search latency (< 0.50 ms)
        let t_pal = std::time::Instant::now();
        for _ in 0..100 {
            let hits = scene_index.search_palette("landmark_42", 16);
            std::hint::black_box(hits);
        }
        let avg_palette_ms = t_pal.elapsed().as_secs_f64() * 1000.0 / 100.0;

        // 2. Measure full draw_director_ui (with SceneFilter Pro Dock open via virtualized show_rows!)
        let ctx = egui::Context::default();
        apply_director_theme(&ctx);
        let mut state = DirectorState::new();
        state.dock.open_or_focus_tab(DockTab::SceneFilter);

        // Warm up layout cache (2 frames)
        for _ in 0..2 {
            scene_index.sync_if_needed(&rt);
            let snap = DirectorViewSnapshot::from_runtime_indexed(
                &rt,
                &scene_index,
                &[],
                None,
                120.0,
                RenderStats::default(),
            );
            let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
                let _ = draw_director_ui(c, &mut state, &snap);
            });
        }

        let frames = 50_u32;
        let t_ui = std::time::Instant::now();
        for _ in 0..frames {
            scene_index.sync_if_needed(&rt);
            let snap = DirectorViewSnapshot::from_runtime_indexed(
                &rt,
                &scene_index,
                &[],
                None,
                120.0,
                RenderStats::default(),
            );
            let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
                let acts = draw_director_ui(c, &mut state, &snap);
                std::hint::black_box(acts);
            });
        }
        let avg_ui_ms = t_ui.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        println!(
            "[BENCH] 1,000,000-entity sag-director UI: avg_ui={avg_ui_ms:.4} ms (gate <= 0.40 ms), ctrl_k_trigram={avg_palette_ms:.4} ms (gate < 0.50 ms)"
        );

        assert!(
            avg_palette_ms < 0.50,
            "Ctrl+K trigram search exceeded 0.50 ms: {avg_palette_ms:.4} ms"
        );
        assert!(
            avg_ui_ms <= 0.40,
            "1M-entity sag-director UI frame exceeded 0.40 ms: {avg_ui_ms:.4} ms"
        );
    }

    #[test]
    fn clamp_floating_windows_recovers_offscreen_monitor_docks_and_rotate_scale_gizmos_work() {
        let mut ws = StudioDockWorkspace::new_default();
        let surf = ws.dock_state.add_window(vec![DockTab::RevisersPanel]);
        ws.dock_state
            .get_window_state_mut(surf)
            .unwrap()
            .set_position(egui::pos2(5000.0, 3000.0))
            .set_size(egui::vec2(400.0, 300.0));

        // Render one frame on a huge virtual desktop so `screen_rect` is recorded at (5000, 3000),
        // then simulate unplugging the secondary monitor (1920x1080 primary work area)!
        let ctx = egui::Context::default();
        let mut big_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(6000.0, 4000.0),
            )),
            ..Default::default()
        };
        let mut state = DirectorState::new();
        state.dock = ws;
        state.sync_flags_from_dock();
        let rt = ProjectRuntime::new_empty("test_proj");
        let mut idx = EditorSceneIndex::new();
        idx.sync_if_needed(&rt);
        let snap = DirectorViewSnapshot::from_runtime_indexed(
            &rt,
            &idx,
            &[],
            None,
            60.0,
            RenderStats::default(),
        );
        let _ = ctx.run(big_input.clone(), |c| {
            let _ = draw_director_ui(c, &mut state, &snap);
        });
        big_input.events.clear();

        let primary = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1920.0, 1080.0));
        state.dock.clamp_floating_windows(primary);
        let mut small_input = egui::RawInput {
            screen_rect: Some(primary),
            ..Default::default()
        };
        let _ = ctx.run(small_input.clone(), |c| {
            let _ = draw_director_ui(c, &mut state, &snap);
        });
        small_input.events.clear();

        let clamped_rect = state
            .dock
            .dock_state
            .get_window_state(surf)
            .unwrap()
            .rect();
        assert!(
            clamped_rect.max.x <= 1920.5 && clamped_rect.max.y <= 1080.5,
            "off-screen floating window must clamp inside primary work area, got {clamped_rect:?}"
        );

        // Verify 3D Rotate (E) and Scale (R) gizmo drag helpers update YPR degrees and scale cleanly!
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 4.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            mode: CameraMode::default(),
        };
        let vp = ViewportRect {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
        };
        let rot_spec = build_gizmo_draw_spec(
            cam.position,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            TransformMode::Rotate,
            TransformSpace::World,
            GizmoAxisId::Y,
        )
        .unwrap();
        let next_rot = compute_gizmo_drag_rotation_deg(
            &rot_spec,
            [0.0, 0.0, 0.0],
            glam::Vec2::new(40.0, 0.0),
            GizmoSnapConfig::default(),
        );
        assert!(
            next_rot[0].abs() > 5.0,
            "dragging Y rotate ring must yaw entity, got {next_rot:?}"
        );

        let scale_spec = build_gizmo_draw_spec(
            cam.position,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            TransformMode::Scale,
            TransformSpace::World,
            GizmoAxisId::X,
        )
        .unwrap();
        let next_scale = compute_gizmo_drag_scale(
            &cam,
            vp,
            &scale_spec,
            Vec3::ONE,
            glam::Vec2::new(60.0, 0.0),
            GizmoSnapConfig::default(),
        );
        assert!(
            next_scale.x > 1.05 && (next_scale.y - 1.0).abs() < 1e-4,
            "dragging X scale handle must scale X without distorting Y, got {next_scale:?}"
        );
    }

    #[test]
    fn accumulated_gizmo_drag_steps_smoothly_under_subpixel_snapping_and_tab_f1_launch_cow_pie() {
        let cam = CameraUniformData {
            position: Vec3::new(0.0, 4.0, 12.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            mode: CameraMode::default(),
        };
        let vp = ViewportRect {
            x: 0,
            y: 0,
            width: 1280,
            height: 720,
        };
        let snap = GizmoSnapConfig {
            enabled: true,
            translate_snap_m: 0.25,
            rotate_snap_deg: 15.0,
            scale_snap: 0.10,
        };

        let pivot_init = TransformRecord {
            position: [0.0, 1.0, 0.0],
            rotation_ypr_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };
        let peer_init = TransformRecord {
            position: [3.2, 1.0, -1.5],
            rotation_ypr_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };
        let batch = vec![(101_u64, pivot_init), (202_u64, peer_init)];

        // Simulate 40 high-frequency 1.5 px CursorMoved events under 0.25m grid snap:
        // must step smoothly across snap thresholds instead of rounding each 1.5 px delta to 0,
        // and must preserve the exact (3.2, 0.0, -1.5) multi-selection group offset!
        let mut accum_px = glam::Vec2::ZERO;
        let mut final_move = Vec::new();
        for _ in 0..40 {
            accum_px.x += 1.5;
            final_move = apply_accumulated_gizmo_drag(
                &cam,
                vp,
                pivot_init,
                &batch,
                TransformMode::Move,
                TransformSpace::World,
                GizmoAxisId::X,
                snap,
                accum_px,
            )
            .expect("accumulated move drag");
        }
        assert!(
            final_move[0].position[0] >= 0.75,
            "sub-pixel accumulated drag with 0.25m snap must advance smoothly, got {:?}",
            final_move[0].position
        );
        let offset_x = final_move[1].position[0] - final_move[0].position[0];
        let offset_z = final_move[1].position[2] - final_move[0].position[2];
        assert!(
            (offset_x - 3.2).abs() < 1e-4 && (offset_z - (-1.5)).abs() < 1e-4,
            "multi-selection gizmo drag must preserve relative group offsets, got dx={offset_x}, dz={offset_z}"
        );

        // Sub-pixel rotation accumulation across 15 deg snap threshold:
        let final_rot = apply_accumulated_gizmo_drag(
            &cam,
            vp,
            pivot_init,
            &batch,
            TransformMode::Rotate,
            TransformSpace::World,
            GizmoAxisId::Y,
            snap,
            glam::Vec2::new(40.0, 0.0), // 40 * 0.45 = 18 deg -> snaps cleanly to 15 deg!
        )
        .expect("accumulated rotate drag");
        assert!(
            (final_rot[0].rotation_ypr_deg[0].abs() - 15.0).abs() < 1e-3,
            "expected 15 deg snapped yaw, got {:?}",
            final_rot[0].rotation_ypr_deg
        );

        // Verify Tab and F1 shortcuts emit LaunchPie/StopPie and exit TransformMode (`TDD-003` §2)!
        let mut state = DirectorState::new();
        state.transform_mode = TransformMode::Move;
        state.active_gizmo_axis = GizmoAxisId::X;

        let (handled_tab, act_tab) =
            state.handle_editor_shortcut(winit::keyboard::KeyCode::Tab, false, false, false);
        assert!(handled_tab);
        assert_eq!(state.transform_mode, TransformMode::Off);
        assert_eq!(state.active_gizmo_axis, GizmoAxisId::None);
        assert!(
            matches!(act_tab, Some(DirectorAction::LaunchPie(_))),
            "Tab from Designer must launch isolated CoW PIE rather than ticking EditorAuthored directly, got {act_tab:?}"
        );

        let (handled_f1, act_f1) =
            state.handle_editor_shortcut(winit::keyboard::KeyCode::F1, false, false, false);
        assert!(handled_f1);
        assert_eq!(act_f1, Some(DirectorAction::StopPie));
    }
}
