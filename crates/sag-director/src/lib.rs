//! `sag-director` — Native `wgpu 23` + `winit 0.30` + `egui 0.30` Viewport Information Bridge.
//!
//! Bridges human creative direction (Playtest Tuning Drawer, Informative Volumes, Object Notes /
//! Revisers, Asset Slot Override Contract badges, Semantic Change-Ledger review/lock/revert, and
//! CoW Timeline Scrubbing) with `sag-bus`, `sag-world`, `sag-config`, `sag-assets`, and `sag-render`.
//! Compiled out of shipping builds via feature gating in `sag-app`.

pub mod connector_ui;
pub mod launcher;
pub mod overlay;
pub mod state;
pub mod ui;

pub use connector_ui::{connector_pill_label, draw_connector_modal, ConnectorUiEvent};
pub use launcher::{
    draw_launcher_ui, LauncherAction, LauncherState, ProjectTemplate, RecentProject,
};
pub use overlay::{
    apply_director_theme, build_volume_overlays, compute_entity_highlight, EguiOverlayRenderer,
};
pub use state::{
    volume_id_from_name, BridgeMode, DirectorAction, DirectorState, LayerVisibility, SelectMode,
};
pub use ui::{draw_director_ui, DirectorEntitySummary, DirectorViewSnapshot};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use sag_assets::{AssetRegistry, AssetSlot, AssetSlotManifest, SemanticRole};
    use sag_bus::{
        ChangeLedgerEntry, EntityChangeKind, EntityChangeRecord, InformativeVolume,
        ProjectRuntime, ReviewState, ReviserMessage, ReviserStatus, ReviserTarget, ReviserTicket,
        VolumeConstraints, VolumeShape,
    };
    use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
    use sag_render::{
        RenderStats, HIGHLIGHT_HUMAN_LOCKED, HIGHLIGHT_NONE, HIGHLIGHT_SELECTED,
        HIGHLIGHT_UNREVIEWED_ADDED, HIGHLIGHT_UNREVIEWED_MODIFIED,
    };
    use sag_world::{EntityId, LocalTransform, SemanticMeta, FLAG_HUMAN_LOCKED, FLAG_UNREVIEWED};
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
        // Frame 1: lay out panels & locate target button center.
        let mut actions = Vec::new();
        for _ in 0..3 {
            let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
                actions = draw_director_ui(c, state, snap);
            });
        }
        let out1 = ctx.run(headless_raw_input(Vec::new()), |c| {
            actions = draw_director_ui(c, state, snap);
        });
        // Frame 2: stabilized layout (Windows settle after initial sizing pass).
        let out2 = ctx.run(headless_raw_input(Vec::new()), |c| {
            actions = draw_director_ui(c, state, snap);
        });
        let pos = find_text_center(&out2.shapes, button_label)
            .or_else(|| find_text_center(&out1.shapes, button_label))
            .unwrap_or_else(|| panic!("expected button '{button_label}' to be rendered in UI"));

        // Frame 3: pointer move + primary press.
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

        // Frame 4: primary release triggers egui button click.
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
        assert_eq!(state.select_mode, SelectMode::Smart);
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
    fn director_state_mode_toggling_and_shortcuts() {
        let mut state = DirectorState::new();
        assert_eq!(state.mode, BridgeMode::Playtest);
        assert!(!state.show_config_drawer);
        assert!(!state.show_change_panel);
        assert!(!state.show_volume_panel);
        assert!(!state.show_controls_help);
        assert_eq!(state.connector.provider, sag_bus::AiProviderKind::Ollama);
        assert!(!state.show_chat_drawer);
        assert!(state.chat_messages.is_empty());
        assert!(!state.show_connector_modal);
        assert!(state.available_models.is_empty());
        assert!(!state.agent_busy);
        assert!(state.agent_status_text.is_none());

        // Slash toggles the chat drawer
        assert!(state.handle_key_shortcut(KeyCode::Slash));
        assert!(state.show_chat_drawer);
        assert!(state.handle_key_shortcut(KeyCode::Slash));
        assert!(!state.show_chat_drawer);

        // Escape closes connector modal when open
        state.show_connector_modal = true;
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert!(!state.show_connector_modal);

        // H toggles controls help in Playtest mode, Escape closes it
        assert!(state.handle_key_shortcut(KeyCode::KeyH));
        assert!(state.show_controls_help);
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert!(!state.show_controls_help);

        // Tab and F1 toggle Playtest <-> Designer
        assert!(state.handle_key_shortcut(KeyCode::Tab));
        assert_eq!(state.mode, BridgeMode::Designer);
        assert!(state.handle_key_shortcut(KeyCode::KeyH));
        assert!(state.show_controls_help);
        assert!(state.handle_key_shortcut(KeyCode::KeyH));
        assert!(!state.show_controls_help);
        assert!(state.handle_key_shortcut(KeyCode::F1));
        assert_eq!(state.mode, BridgeMode::Playtest);

        // F2 toggles config drawer in any mode
        assert!(state.handle_key_shortcut(KeyCode::F2));
        assert!(state.show_config_drawer);

        // C and V are ignored in Playtest mode so game controls aren't hijacked
        assert!(!state.handle_key_shortcut(KeyCode::KeyC));
        assert!(!state.handle_key_shortcut(KeyCode::KeyV));

        // In Designer mode, C and V toggle panels and Escape clears selection
        state.toggle_mode();
        assert!(state.handle_key_shortcut(KeyCode::KeyC));
        assert!(state.show_change_panel);
        assert!(state.handle_key_shortcut(KeyCode::KeyV));
        assert!(state.show_volume_panel);

        state.select_entity(Some(42));
        assert_eq!(state.selected_entity, Some(42));
        assert!(state.handle_key_shortcut(KeyCode::Escape));
        assert_eq!(state.selected_entity, None);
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

        // 1. Selected beats everything (even across flag-bit differences via canonical matching)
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

        // 2. UnreviewedAdded beats UnreviewedModified and HumanLocked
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

        // 3. Once batch 1 is acknowledged, UnreviewedModified beats HumanLocked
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

        // 4. Disabling change_glow layer falls through to HumanLocked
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

        // 5. All batches acknowledged and unlocked -> HIGHLIGHT_NONE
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

        // Hidden layer produces zero overlays
        assert!(build_volume_overlays(&volumes, Some("vol/courtyard"), false).is_empty());

        // Visible layer produces deterministic sorted overlays matching BTreeMap order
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

        // Populate an asset slot & entity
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

        let ctx = egui::Context::default();
        apply_director_theme(&ctx);

        // 1. Smoke test Playtest mode + Config Drawer + Ledger toast observation
        let mut state = DirectorState::new();
        state.show_config_drawer = true;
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
            true,
        );
        let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
            let _ = draw_director_ui(c, &mut state, &snap);
        });

        // 2. Designer mode: clicking "Capture Vision" emits RequestVisionCapture
        state.mode = BridgeMode::Designer;
        state.show_config_drawer = false;
        let vision_actions = run_headless_click(&ctx, &mut state, &snap, "Capture Vision");
        assert!(
            vision_actions.contains(&DirectorAction::RequestVisionCapture),
            "expected RequestVisionCapture action, got: {vision_actions:?}"
        );

        // 3. Designer mode: clicking "Save Reviser" on selected entity emits CreateReviser
        state.select_entity(Some(eid.raw()));
        state.note_draft = "Widen cover by 0.5m for dash clearance".to_string();
        let rev_actions = run_headless_click(&ctx, &mut state, &snap, "Save Reviser");
        assert!(
            rev_actions.iter().any(|a| matches!(
                a,
                DirectorAction::CreateReviser {
                    target: ReviserTarget::Entity(id),
                    dispatch_now: false,
                    ..
                } if *id == eid.raw()
            )),
            "expected CreateReviser action, got: {rev_actions:?}"
        );
        assert!(state.note_draft.is_empty());

        // 4. Designer mode: clicking "Create / Save Volume" emits CreateVolume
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
        );
        let vol_actions =
            run_headless_click(&ctx, &mut state, &snap_no_ent, "Create / Save Volume");
        assert!(
            vol_actions.iter().any(|a| matches!(
                a,
                DirectorAction::CreateVolume(vol, brief)
                    if vol.id == "vol/sunken_courtyard" && brief.contains("Courtyard")
            )),
            "expected CreateVolume action, got: {vol_actions:?}"
        );

        // 5. Designer mode: clicking "Acknowledge" in Change-Ledger emits AcknowledgeBatch(14)
        state.show_volume_panel = false;
        state.selected_volume = None;
        state.show_change_panel = true;
        state.show_timeline = true;
        let ack_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Acknowledge");
        assert!(
            ack_actions.contains(&DirectorAction::AcknowledgeBatch(14)),
            "expected AcknowledgeBatch(14), got: {ack_actions:?}"
        );

        // 6. Revisers Panel: Run Agent on Open Reviser emits DispatchReviser wired to active connector
        state.show_change_panel = false;
        state.show_timeline = false;
        state.show_revisers_panel = true;
        state.available_models = vec![
            "llama3.1:8b".to_string(),
            "qwen2.5-coder:14b".to_string(),
        ];
        state.connector.endpoint = "http://localhost:11434".to_string();
        state.connector.model = "qwen2.5-coder:14b".to_string();
        state.show_chat_drawer = false;

        let dispatch_actions = run_headless_click(
            &ctx,
            &mut state,
            &snap_no_ent,
            "Run Agent on Open Reviser",
        );
        assert!(
            dispatch_actions.contains(&DirectorAction::DispatchReviser {
                reviser_id: "rev_0001".to_string(),
                endpoint: "http://localhost:11434".to_string(),
                model: "qwen2.5-coder:14b".to_string(),
            }),
            "expected DispatchReviser action, got: {dispatch_actions:?}"
        );
        state.show_revisers_panel = false;

        // 7. Send to Agent Now on Object Direction Card emits CreateReviser with dispatch_now: true
        state.select_entity(Some(eid.raw()));
        state.note_draft = "Move cover 1m north".to_string();
        let send_actions = run_headless_click(&ctx, &mut state, &snap, "Send to Agent Now");
        assert!(
            send_actions.iter().any(|a| matches!(
                a,
                DirectorAction::CreateReviser {
                    target: ReviserTarget::Entity(id),
                    dispatch_now: true,
                    ..
                } if *id == eid.raw()
            )),
            "expected CreateReviser(dispatch_now: true), got: {send_actions:?}"
        );

        // 8. Controls Help overlay & busy spinner render cleanly (2 frames so anchored Window settles)
        state.agent_busy = true;
        state.agent_status_text = Some("Running local LLM...".to_string());
        state.show_controls_help = true;
        let _ = ctx.run(headless_raw_input(Vec::new()), |c| {
            let _ = draw_director_ui(c, &mut state, &snap_no_ent);
        });
        let out_help = ctx.run(headless_raw_input(Vec::new()), |c| {
            let _ = draw_director_ui(c, &mut state, &snap_no_ent);
        });
        assert!(
            find_text_center(&out_help.shapes, "Viewport Controls (H)").is_some(),
            "expected Controls Help window title to render"
        );
        assert!(
            find_text_center(&out_help.shapes, "Agent working... (Running local LLM...)").is_some(),
            "expected spinning Agent working badge to render"
        );

        // 9. Clicking "Controls (H)" in Playtest corner badge toggles Controls Help
        state.mode = BridgeMode::Playtest;
        state.show_controls_help = false;
        let _ = run_headless_click(&ctx, &mut state, &snap_no_ent, "Controls (H)");
        assert!(
            state.show_controls_help,
            "expected Playtest Controls (H) button to open Controls Help overlay"
        );

        // 10. Clicking "Projects" in Designer top bar emits ReturnToLauncher
        state.mode = BridgeMode::Designer;
        state.show_controls_help = false;
        let proj_actions = run_headless_click(&ctx, &mut state, &snap_no_ent, "Projects");
        assert!(
            proj_actions.contains(&DirectorAction::ReturnToLauncher),
            "expected ReturnToLauncher action, got: {proj_actions:?}"
        );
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
        state.new_template = ProjectTemplate::EmptySandbox3D;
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
                template: ProjectTemplate::EmptySandbox3D,
            })
        );
        assert_eq!(
            run_headless_launcher_click(&ctx, &mut state, "Dismiss"),
            None
        );
        assert!(state.error_banner.is_none());

        // Clicking the header AI Connector pill opens the shared connector modal
        let pill = connector_pill_label(&state.connector);
        let _ = run_headless_launcher_click(&ctx, &mut state, &pill);
        assert!(state.show_connector_modal);

        // Clicking Test Connection / Refresh Models / Save inside the launcher modal emits LauncherActions
        assert!(matches!(
            run_headless_launcher_click(&ctx, &mut state, "Refresh Models"),
            Some(LauncherAction::DiscoverConnectorModels(_))
        ));
        assert!(matches!(
            run_headless_launcher_click(&ctx, &mut state, "Test Connection"),
            Some(LauncherAction::TestConnector(_))
        ));
        assert!(matches!(
            run_headless_launcher_click(&ctx, &mut state, "Save"),
            Some(LauncherAction::SaveConnectorConfig(_))
        ));
        assert!(!state.show_connector_modal);
    }

    #[test]
    fn headless_byoai_connector_modal_and_chat_drawer() {
        let mut runtime = ProjectRuntime::new_empty("chat_test");
        let eid = runtime.world.spawn();
        runtime
            .world
            .set_semantic_meta(
                eid,
                SemanticMeta {
                    name: "Bunker Wall".to_string(),
                    role: "Cover".to_string(),
                    slot_id: String::new(),
                    volume_id: None,
                    blueprint_id: None,
                    config_refs: Vec::new(),
                },
            )
            .unwrap();

        let snap = DirectorViewSnapshot::from_runtime(
            &runtime,
            Some(eid.raw()),
            60.0,
            RenderStats::default(),
            false,
        );
        let ctx = egui::Context::default();
        apply_director_theme(&ctx);

        let mut state = DirectorState::new();
        state.mode = BridgeMode::Designer;
        state.camera_look_target = Some([3.0, 0.0, -5.0]);
        state.daemon_addr_display = Some("127.0.0.1:41234".to_string());

        let summary = ui::chat_context_summary(&state, &snap);
        assert!(summary.contains("Bunker Wall [Cover]"));
        assert!(summary.contains("(3.0, 0.0, -5.0)"));

        // 1. Clicking "AI Chat (/)" in Designer top bar opens the Chat Drawer
        let _ = run_headless_click(&ctx, &mut state, &snap, "AI Chat (/)");
        assert!(state.show_chat_drawer);

        // 2. Empty-state quick-action chip emits SendEngineChat
        let chip_actions =
            run_headless_click(&ctx, &mut state, &snap, "Audit level reachability");
        assert!(chip_actions.contains(&DirectorAction::SendEngineChat {
            text: "Audit level reachability".to_string(),
        }));

        // 3. Typing draft + clicking Send emits SendEngineChat and clears draft
        state.chat_draft = "Add two pillars near the courtyard".to_string();
        let send_actions = run_headless_click(&ctx, &mut state, &snap, "Send");
        assert!(send_actions.contains(&DirectorAction::SendEngineChat {
            text: "Add two pillars near the courtyard".to_string(),
        }));
        assert!(state.chat_draft.is_empty());

        // 4. Agent message with batch_id renders inline Acknowledge / Revert actions
        state.chat_messages.push(sag_bus::EngineChatMessage {
            id: 1,
            role: sag_bus::ChatRole::Agent,
            text: "Placed 2 pillars.".to_string(),
            context_tag: Some("Selected: Bunker Wall".to_string()),
            batch_id: Some(7),
            affected_count: 2,
            verified_ticks: 60,
            timestamp_utc: 1_700_000_000,
        });
        let ack_actions = run_headless_click(&ctx, &mut state, &snap, "Acknowledge");
        assert!(ack_actions.contains(&DirectorAction::AcknowledgeBatch(7)));
        let rev_actions = run_headless_click(&ctx, &mut state, &snap, "Revert");
        assert!(rev_actions.contains(&DirectorAction::RevertBatch(7)));

        // 5. Clear button emits ClearEngineChat
        let clear_actions = run_headless_click(&ctx, &mut state, &snap, "Clear");
        assert!(clear_actions.contains(&DirectorAction::ClearEngineChat));

        // 6. Clicking "AI: <Provider>" in Designer top bar opens Connector Modal & emits Save/Test/Discover
        state.show_chat_drawer = false;
        let ai_btn = format!("AI: {}", state.connector.provider.label());
        let _ = run_headless_click(&ctx, &mut state, &snap, &ai_btn);
        assert!(state.show_connector_modal);
        let test_actions = run_headless_click(&ctx, &mut state, &snap, "Test Connection");
        assert!(test_actions
            .iter()
            .any(|a| matches!(a, DirectorAction::TestConnector(_))));
        let save_actions = run_headless_click(&ctx, &mut state, &snap, "Save");
        assert!(save_actions
            .iter()
            .any(|a| matches!(a, DirectorAction::SaveConnectorConfig(_))));
        assert!(!state.show_connector_modal);

        // 7. ExternalAgent snippet embeds active daemon address
        let snippet = connector_ui::external_agent_snippet(state.daemon_addr_display.as_deref());
        assert!(snippet.contains("127.0.0.1:41234"));
        assert!(snippet.contains("sag --project . state"));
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
        let batch_2 = rt.ledger.iter().find(|e| e.batch_id == 2).expect("batch 2 loaded");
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

        // `acknowledge_batch(2)` clears `FLAG_UNREVIEWED` on `ExitGate` (detach `project_root` so sample files on disk stay untouched!)
        rt.project_root = std::path::PathBuf::new();
        let _ = rt.world.set_flag(exit_gate, FLAG_UNREVIEWED).unwrap();
        assert!(rt.world.is_unreviewed(exit_gate));
        rt.acknowledge_batch(2).expect("acknowledge batch 2");
        assert!(!rt.world.is_unreviewed(exit_gate));
    }
}
