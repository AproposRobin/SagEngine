//! Immediate-mode `egui 0.30` UI for the `sag-director` Viewport Information Bridge.
//!
//! Strictly follows TDD-003: no cluttered ECS component inspectors or manual shader/script graphs.
//! Every control directly bridges human creative direction and AI agent execution.

use std::collections::BTreeMap;
use std::path::Path;

use egui::{Align2, Color32, RichText, Stroke};
use sag_assets::{AssetRegistry, AssetSource, IssueSeverity};
use sag_bus::{
    load_volume_brief, AiConnectorConfig, AiProviderKind, ChangeLedgerEntry, ChatRole,
    EntityChangeKind, InformativeVolume, ProjectRuntime, ReviewState, ReviserStatus,
    ReviserTarget, ReviserTicket, VolumeShape,
};
use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
use sag_render::RenderStats;
use sag_world::EntityId;

use crate::connector_ui::{connector_pill_label, draw_connector_modal, ConnectorUiEvent};
use crate::state::{volume_id_from_name, BridgeMode, DirectorAction, DirectorState, SelectMode};

const COLOR_EMERALD: Color32 = Color32::from_rgb(56, 208, 132);
const COLOR_AMBER: Color32 = Color32::from_rgb(245, 178, 56);
const COLOR_RED: Color32 = Color32::from_rgb(235, 88, 88);
const COLOR_CYAN: Color32 = Color32::from_rgb(72, 206, 240);
const COLOR_INDIGO: Color32 = Color32::from_rgb(138, 148, 248);
const COLOR_MUTED: Color32 = Color32::from_rgb(156, 168, 186);

/// Lightweight semantic metadata for the currently selected entity.
/// Deliberately omits raw ECS component internals per TDD-003 non-goals.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectorEntitySummary {
    pub entity_id: u64,
    pub name: String,
    pub role: String,
    pub slot_id: String,
    pub volume_id: Option<String>,
    pub human_locked: bool,
    pub unreviewed: bool,
    pub position: [f32; 3],
    /// `[yaw, pitch, roll]` degrees (glam `EulerRot::YXZ`).
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    /// Shared config documents attached to this object (`SemanticMeta::config_refs`).
    pub config_refs: Vec<String>,
}

/// Read-only view borrowed from [`ProjectRuntime`] for rendering a single `sag-director` UI frame.
pub struct DirectorViewSnapshot<'a> {
    pub selected_entity: Option<DirectorEntitySummary>,
    pub entity_count: usize,
    pub volumes: &'a BTreeMap<String, InformativeVolume>,
    pub volume_briefs: BTreeMap<String, String>,
    pub revisers: &'a BTreeMap<String, ReviserTicket>,
    pub ledger: &'a [ChangeLedgerEntry],
    pub configs: &'a ConfigStore,
    pub assets: &'a AssetRegistry,
    pub available_snapshot_ticks: Vec<u64>,
    pub current_tick: u64,
    pub fps: f32,
    pub render_stats: RenderStats,
    pub dispatcher_enabled: bool,
    /// Config name -> (attached entity count, representative role or name).
    pub config_owner_counts: BTreeMap<String, (usize, String)>,
    /// Configs attached to the `PlayerAvatar` object.
    pub player_config_refs: Vec<String>,
    /// `(remaining_sec, max_sec)` of the player's dash cooldown, filled in by `sag-app`.
    pub player_dash_cd: Option<(f32, f32)>,
}

impl<'a> DirectorViewSnapshot<'a> {
    /// Builds a zero-disk-I/O [`DirectorViewSnapshot`] directly from a live [`ProjectRuntime`].
    pub fn from_runtime(
        runtime: &'a ProjectRuntime,
        selected_entity_id: Option<u64>,
        fps: f32,
        render_stats: RenderStats,
        dispatcher_enabled: bool,
    ) -> Self {
        let selected_entity = selected_entity_id.and_then(|raw_id| {
            let eid = EntityId::upgrade_legacy_v1_raw(raw_id);
            if !runtime.world.is_alive(eid) {
                return None;
            }
            let canonical_raw = eid.raw();
            let meta = runtime.world.get_semantic_meta(eid);
            let tf = runtime.world.get_local_transform(eid);
            let pos = tf
                .map(|t| t.position.to_array())
                .unwrap_or([0.0, 0.0, 0.0]);
            let (yaw, pitch, roll) = tf
                .map(|t| t.rotation.to_euler(glam::EulerRot::YXZ))
                .unwrap_or((0.0, 0.0, 0.0));
            let scale = tf.map(|t| t.scale.to_array()).unwrap_or([1.0, 1.0, 1.0]);
            Some(DirectorEntitySummary {
                entity_id: canonical_raw,
                name: meta
                    .map(|m| m.name.clone())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| format!("Entity #{}", eid.index())),
                role: meta
                    .map(|m| m.role.clone())
                    .unwrap_or_else(|| "Environment".to_string()),
                slot_id: meta.map(|m| m.slot_id.clone()).unwrap_or_default(),
                volume_id: meta.and_then(|m| m.volume_id.clone()),
                human_locked: runtime.world.is_human_locked(eid),
                unreviewed: runtime.world.is_unreviewed(eid),
                position: pos,
                rotation_deg: [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()],
                scale,
                config_refs: meta.map(|m| m.config_refs.clone()).unwrap_or_default(),
            })
        });

        let mut config_owner_counts: BTreeMap<String, (usize, String)> = BTreeMap::new();
        let mut player_config_refs: Vec<String> = Vec::new();
        for eid in runtime.world.entities() {
            let Some(meta) = runtime.world.get_semantic_meta(eid) else {
                continue;
            };
            if meta.config_refs.is_empty() {
                continue;
            }
            let rep = if !meta.role.is_empty() {
                meta.role.clone()
            } else {
                meta.name.clone()
            };
            if meta.role == "PlayerAvatar" && player_config_refs.is_empty() {
                player_config_refs = meta.config_refs.clone();
            }
            for cfg in &meta.config_refs {
                let e = config_owner_counts
                    .entry(cfg.clone())
                    .or_insert_with(|| (0, rep.clone()));
                e.0 += 1;
            }
        }

        Self {
            selected_entity,
            entity_count: runtime.world.entity_count(),
            volumes: &runtime.volumes,
            volume_briefs: BTreeMap::new(),
            revisers: &runtime.revisers,
            ledger: &runtime.ledger,
            configs: &runtime.configs,
            assets: &runtime.assets,
            available_snapshot_ticks: runtime.world.snapshots().available_ticks(),
            current_tick: runtime.world.tick(),
            fps,
            render_stats,
            dispatcher_enabled,
            config_owner_counts,
            player_config_refs,
            player_dash_cd: None,
        }
    }

    /// Sets the live player dash cooldown readout `(remaining_sec, max_sec)`.
    pub fn with_player_dash_cd(mut self, cd: Option<(f32, f32)>) -> Self {
        self.player_dash_cd = cd;
        self
    }

    /// Attaches a preloaded Markdown brief for `volume_id` to this frame snapshot.
    pub fn with_volume_brief(
        mut self,
        volume_id: impl Into<String>,
        brief: impl Into<String>,
    ) -> Self {
        self.volume_briefs.insert(volume_id.into(), brief.into());
        self
    }

    /// Loads `brief.md` from disk for `volume_id` if the volume exists in `self.volumes`.
    pub fn load_volume_brief_from_disk(mut self, project_root: &Path, volume_id: &str) -> Self {
        if let Some(vol) = self.volumes.get(volume_id) {
            if let Some(brief) = load_volume_brief(project_root, vol) {
                self.volume_briefs.insert(volume_id.to_string(), brief);
            }
        }
        self
    }
}

/// Renders the entire `sag-director` Viewport Information Bridge HUD for the current frame
/// and returns all user-triggered [`DirectorAction`]s for `sag-app` to execute.
pub fn draw_director_ui(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
) -> Vec<DirectorAction> {
    let mut actions = Vec::new();

    let open_revisers_count = snap
        .revisers
        .values()
        .filter(|ticket| ticket.status.is_open())
        .count();
    let unreviewed_batches_count = snap
        .ledger
        .iter()
        .filter(|entry| entry.review_state == ReviewState::Unreviewed)
        .count();

    match state.mode {
        BridgeMode::Playtest => {
            draw_playtest_corner_badge(ctx, state, snap, unreviewed_batches_count);
        }
        BridgeMode::Designer => {
            draw_designer_top_bar(
                ctx,
                state,
                snap,
                open_revisers_count,
                unreviewed_batches_count,
                &mut actions,
            );

            if let Some(ref entity) = snap.selected_entity {
                draw_object_selection_card(ctx, state, snap, entity, &mut actions);
            }

            if state.show_volume_panel || state.selected_volume.is_some() {
                draw_volume_panel(ctx, state, snap, &mut actions);
            }

            if state.show_change_panel {
                draw_change_ledger_panel(ctx, state, snap, &mut actions);
            }

            if state.show_revisers_panel {
                draw_revisers_panel(ctx, state, snap, &mut actions);
            }

            if state.show_timeline {
                draw_timeline_scrubber(ctx, state, snap, &mut actions);
            }
        }
    }

    if state.show_config_drawer {
        draw_config_tuning_drawer(ctx, state, snap, &mut actions);
    }

    if state.show_chat_drawer {
        draw_chat_drawer(ctx, state, snap, &mut actions);
    }

    draw_connector_modal_host(ctx, state, &mut actions);

    if state.show_controls_help {
        draw_controls_help_overlay(ctx, state);
    }

    draw_toast_notification(ctx, state);

    actions
}

fn draw_playtest_corner_badge(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    unreviewed_batches: usize,
) {
    egui::Area::new(egui::Id::new("sag_playtest_corner_badge"))
        .anchor(Align2::LEFT_TOP, [12.0, 12.0])
        .show(ctx, |ui| {
            egui::Frame::window(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(14, 18, 26, 210))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("PLAYTEST")
                                .strong()
                                .color(COLOR_EMERALD)
                                .size(12.0),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(format!("{:.0} FPS", snap.fps))
                                .monospace()
                                .size(12.0),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new("Tab: Bridge Designer | F2: Tuning")
                                .color(COLOR_MUTED)
                                .size(11.5),
                        );
                        ui.separator();
                        if ui
                            .selectable_label(
                                state.show_controls_help,
                                RichText::new("Controls (H)").size(11.5),
                            )
                            .clicked()
                        {
                            state.toggle_controls_help();
                        }
                        if ui
                            .selectable_label(
                                state.show_chat_drawer,
                                RichText::new("AI Chat (/)").size(11.5),
                            )
                            .clicked()
                        {
                            state.show_chat_drawer = !state.show_chat_drawer;
                        }
                        if unreviewed_batches > 0 {
                            ui.separator();
                            let label = format!("{unreviewed_batches} Unreviewed AI");
                            if ui
                                .button(RichText::new(label).color(COLOR_AMBER).strong().size(11.5))
                                .clicked()
                            {
                                state.mode = BridgeMode::Designer;
                                state.show_change_panel = true;
                            }
                        }
                    });
                });
        });
}

fn draw_designer_top_bar(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    open_revisers_count: usize,
    unreviewed_batches_count: usize,
    actions: &mut Vec<DirectorAction>,
) {
    egui::TopBottomPanel::top("sag_director_top_bar")
        .frame(
            egui::Frame::side_top_panel(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 238)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                // Return to Startup Project Launcher
                if ui
                    .button("Projects")
                    .on_hover_text("Return to the Startup Project Launcher to switch or create projects")
                    .clicked()
                {
                    actions.push(DirectorAction::ReturnToLauncher);
                }

                ui.separator();

                // Mode switch: [Playtest | Bridge Designer]
                if ui
                    .selectable_label(state.mode.is_playtest(), "Playtest")
                    .clicked()
                {
                    state.mode = BridgeMode::Playtest;
                }
                if ui
                    .selectable_label(
                        state.mode.is_designer(),
                        RichText::new("Bridge Designer").strong(),
                    )
                    .clicked()
                {
                    state.mode = BridgeMode::Designer;
                }

                ui.separator();

                // Click-selection mode: [Smart | Objects | Volumes]
                ui.label(RichText::new("Select:").color(COLOR_MUTED).size(11.5));
                for mode in [SelectMode::Smart, SelectMode::Objects, SelectMode::Volumes] {
                    if ui
                        .selectable_label(state.select_mode == mode, mode.label())
                        .on_hover_text(match mode {
                            SelectMode::Smart => "Click objects; click open space to pick volumes",
                            SelectMode::Objects => "Click picks objects only",
                            SelectMode::Volumes => "Click picks informative volumes only",
                        })
                        .clicked()
                    {
                        state.select_mode = mode;
                    }
                }

                ui.separator();

                // Open Revisers toggle
                let reviser_text = format!("Open Revisers: {open_revisers_count}");
                let reviser_rich = if open_revisers_count > 0 {
                    RichText::new(reviser_text).color(COLOR_CYAN).strong()
                } else {
                    RichText::new(reviser_text)
                };
                if ui
                    .selectable_label(state.show_revisers_panel, reviser_rich)
                    .clicked()
                {
                    state.show_revisers_panel = !state.show_revisers_panel;
                }

                // Unreviewed Changes toggle
                let change_text = format!("Unreviewed Changes: {unreviewed_batches_count}");
                let change_rich = if unreviewed_batches_count > 0 {
                    RichText::new(change_text).color(COLOR_AMBER).strong()
                } else {
                    RichText::new(change_text)
                };
                if ui
                    .selectable_label(state.show_change_panel, change_rich)
                    .clicked()
                {
                    state.show_change_panel = !state.show_change_panel;
                }

                // + Volume toggle
                if ui
                    .selectable_label(state.show_volume_panel, "+ Volume")
                    .clicked()
                {
                    state.show_volume_panel = !state.show_volume_panel;
                }

                // Timeline toggle
                if ui
                    .selectable_label(state.show_timeline, "Timeline")
                    .clicked()
                {
                    state.show_timeline = !state.show_timeline;
                }

                // Tuning drawer toggle
                if ui
                    .selectable_label(state.show_config_drawer, "Tuning (F2)")
                    .clicked()
                {
                    state.show_config_drawer = !state.show_config_drawer;
                }

                // Controls Help overlay toggle
                if ui
                    .selectable_label(state.show_controls_help, "Controls (H)")
                    .clicked()
                {
                    state.toggle_controls_help();
                }

                ui.separator();

                // AI Chat + provider buttons
                if ui
                    .selectable_label(
                        state.show_chat_drawer,
                        RichText::new("AI Chat (/)").color(COLOR_INDIGO).strong(),
                    )
                    .clicked()
                {
                    state.show_chat_drawer = !state.show_chat_drawer;
                }
                if ui
                    .button(RichText::new(format!("AI: {}", state.connector.provider.label())).color(COLOR_CYAN))
                    .on_hover_text("Configure AI Connector")
                    .clicked()
                {
                    state.show_connector_modal = true;
                }

                ui.separator();

                // Capture Vision button
                if ui.button("Capture Vision").clicked() {
                    actions.push(DirectorAction::RequestVisionCapture);
                    state.push_toast("Captured Agent Vision passes", 3.0);
                }

                ui.separator();

                // Per-layer visibility toggles
                ui.label(RichText::new("Layers:").color(COLOR_MUTED).size(11.5));
                ui.checkbox(&mut state.layers.volumes, "Volumes");
                ui.checkbox(&mut state.layers.revisers, "Revisers");
                ui.checkbox(&mut state.layers.change_glow, "Change Glow");
                ui.checkbox(&mut state.layers.asset_slots, "Asset Slots");

                ui.separator();

                // Compact live stats
                ui.label(
                    RichText::new(format!(
                        "{:.0} FPS | {} draws | {} tris | {} ents | T{}",
                        snap.fps,
                        snap.render_stats.draw_calls,
                        snap.render_stats.triangle_count,
                        snap.entity_count,
                        snap.current_tick
                    ))
                    .monospace()
                    .color(COLOR_MUTED)
                    .size(11.0),
                );

                if state.agent_busy {
                    ctx.request_repaint();
                    ui.separator();
                    ui.add(egui::Spinner::new().size(14.0).color(COLOR_CYAN));
                    let badge_text = match state.agent_status_text.as_deref() {
                        Some(s) if !s.trim().is_empty() && s.contains("Agent working") => {
                            s.to_string()
                        }
                        Some(s) if !s.trim().is_empty() => format!("Agent working... ({s})"),
                        _ => "Agent working...".to_string(),
                    };
                    ui.label(
                        RichText::new(badge_text)
                            .color(COLOR_CYAN)
                            .strong()
                            .size(11.5),
                    );
                } else if let Some(ref status) = state.agent_status_text {
                    if !status.trim().is_empty() {
                        ui.separator();
                        ui.label(RichText::new(status).color(COLOR_MUTED).size(11.0));
                    }
                }
            });
        });
}

fn connector_can_dispatch(cfg: &AiConnectorConfig) -> bool {
    cfg.provider != AiProviderKind::ExternalAgent
        && !cfg.endpoint.trim().is_empty()
        && !cfg.model.trim().is_empty()
}

fn pick_next_open_reviser(
    revisers: &BTreeMap<String, ReviserTicket>,
) -> Option<&ReviserTicket> {
    revisers
        .values()
        .find(|t| {
            matches!(
                t.status,
                ReviserStatus::Open
                    | ReviserStatus::Reopened
                    | ReviserStatus::Queued
                    | ReviserStatus::NeedsHumanInput
            )
        })
        .or_else(|| revisers.values().find(|t| t.status.is_open()))
}

fn draw_controls_help_overlay(ctx: &egui::Context, state: &mut DirectorState) {
    let mut open = state.show_controls_help;
    egui::Window::new("Viewport Controls (H)")
        .open(&mut open)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .default_width(470.0)
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Press H or Esc to dismiss this reference.")
                    .color(COLOR_MUTED)
                    .size(11.5),
            );
            ui.separator();

            draw_controls_section(
                ui,
                "sag_controls_global_grid",
                "Global Shortcuts",
                COLOR_INDIGO,
                &[
                    ("Tab / F1", "Switch between Playtest and Bridge Designer"),
                    ("F2", "Toggle Live Playtest Config Tuning drawer"),
                    ("/", "Toggle Engine-Context AI Director Chat drawer"),
                    ("H", "Toggle this Controls Help overlay"),
                    ("Esc", "Clear selection (Designer) or close modal/help"),
                ],
            );

            ui.add_space(6.0);
            draw_controls_section(
                ui,
                "sag_controls_playtest_grid",
                "Playtest Mode",
                COLOR_EMERALD,
                &[
                    ("W A S D / Arrows", "Move character"),
                    ("Space", "Jump"),
                    ("Shift", "Dash"),
                    ("Right-Click + Drag", "Orbit third-person camera"),
                    ("Mouse Wheel", "Zoom camera distance (3m - 22m)"),
                ],
            );

            ui.add_space(6.0);
            draw_controls_section(
                ui,
                "sag_controls_designer_grid",
                "Bridge Designer Mode",
                COLOR_CYAN,
                &[
                    ("W A S D", "Free-fly camera horizontal / forward"),
                    ("E / Space", "Fly camera up"),
                    ("Q / Left Ctrl", "Fly camera down"),
                    ("Shift", "Boost fly speed (2.5x)"),
                    ("Right-Click + Drag", "Free-look camera orientation"),
                    ("Mouse Wheel", "Adjust free-fly speed (4 - 45 m/s)"),
                    ("Left-Click Viewport", "Pick 3D object & open Direction Card"),
                    ("C", "Toggle Semantic Change-Ledger panel"),
                    ("V", "Toggle Informative Volumes panel"),
                ],
            );
        });
    state.show_controls_help = open;
}

fn draw_controls_section(
    ui: &mut egui::Ui,
    grid_id: &str,
    title: &str,
    accent: Color32,
    rows: &[(&str, &str)],
) {
    ui.label(RichText::new(title).strong().color(accent).size(12.5));
    ui.add_space(2.0);
    egui::Grid::new(grid_id)
        .num_columns(2)
        .spacing([18.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            for (keys, desc) in rows {
                ui.label(
                    RichText::new(*keys)
                        .monospace()
                        .strong()
                        .color(Color32::WHITE)
                        .size(11.5),
                );
                ui.label(RichText::new(*desc).color(COLOR_MUTED).size(11.5));
                ui.end_row();
            }
        });
}

fn draw_object_selection_card(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    entity: &DirectorEntitySummary,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = true;
    egui::Window::new("Object Direction Card")
        .open(&mut open)
        .default_pos([12.0, 58.0])
        .default_width(340.0)
        .constrain_to(ctx.available_rect())
        .resizable(true)
        .show(ctx, |ui| {
            // Semantic header
            ui.horizontal(|ui| {
                ui.label(RichText::new(&entity.name).strong().size(15.0));
                ui.label(
                    RichText::new(format!("[{}]", entity.role))
                        .color(COLOR_CYAN)
                        .size(11.5),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("id:{}", entity.entity_id))
                            .monospace()
                            .color(COLOR_MUTED)
                            .size(11.0),
                    );
                });
            });

            ui.label(
                RichText::new(format!(
                    "Pos: ({:.2}, {:.2}, {:.2})",
                    entity.position[0], entity.position[1], entity.position[2]
                ))
                .monospace()
                .color(COLOR_MUTED)
                .size(11.0),
            );

            // Parent Volume badge
            if let Some(ref vol_id) = entity.volume_id {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Volume:").color(COLOR_MUTED));
                    if ui.link(vol_id).clicked() {
                        state.select_volume(Some(vol_id.clone()));
                    }
                });
            }

            ui.separator();

            // Asset Slot & Override Validation Badge
            if state.layers.asset_slots && !entity.slot_id.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Slot:").color(COLOR_MUTED));
                    ui.label(RichText::new(&entity.slot_id).monospace());
                });

                if let Some(mesh) = snap.assets.get_mesh(&entity.slot_id) {
                    let (source_label, source_color) = match &mesh.source {
                        AssetSource::ProceduralProxy => ("Procedural Proxy".to_string(), COLOR_MUTED),
                        AssetSource::AiPlaceholder(p) => {
                            (format!("AI Placeholder ({})", p.display()), COLOR_INDIGO)
                        }
                        AssetSource::HumanOverride(p) => {
                            (format!("Human Override ({})", p.display()), COLOR_EMERALD)
                        }
                    };
                    ui.label(RichText::new(source_label).color(source_color).size(11.5));
                }

                if let Some(report) = snap.assets.get_report(&entity.slot_id) {
                    if report.valid {
                        ui.label(
                            RichText::new(format!(
                                "Contract Valid (bounds dev {:.1}%, {} tris)",
                                report.bounds_deviation_pct, report.triangle_count
                            ))
                            .color(COLOR_EMERALD)
                            .size(11.5),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "Contract Mismatch (bounds dev {:.1}%, {} issue(s))",
                                report.bounds_deviation_pct,
                                report.issues.len()
                            ))
                            .color(COLOR_AMBER)
                            .strong()
                            .size(11.5),
                        );
                        for issue in report.issues.iter().take(3) {
                            let color = match issue.severity {
                                IssueSeverity::Error => COLOR_RED,
                                IssueSeverity::Warning => COLOR_AMBER,
                                IssueSeverity::Info => COLOR_MUTED,
                            };
                            ui.label(
                                RichText::new(format!("• [{}] {}", issue.code, issue.message))
                                    .color(color)
                                    .size(11.0),
                            );
                        }
                        if ui.button("Auto-Fit Slot Override").clicked() {
                            actions.push(DirectorAction::AutoFitSlotOverride(
                                entity.slot_id.clone(),
                            ));
                            state.push_toast(
                                format!("Auto-fitting override for {}", entity.slot_id),
                                3.0,
                            );
                        }
                    }
                }

                ui.separator();
            }

            // HumanLocked Pin Toggle
            ui.horizontal(|ui| {
                let mut locked = entity.human_locked;
                let lock_label = if locked {
                    RichText::new("HumanLocked (Pinned)").color(COLOR_AMBER).strong()
                } else {
                    RichText::new("Pin / HumanLock").color(Color32::WHITE)
                };
                if ui.checkbox(&mut locked, lock_label).changed() {
                    actions.push(DirectorAction::ToggleHumanLock {
                        entity_id: entity.entity_id,
                        locked,
                    });
                }
            });

            ui.separator();
            draw_transform_section(ui, state, entity, actions);

            if !entity.config_refs.is_empty() {
                ui.separator();
                draw_attached_configs_section(ui, snap, entity, actions);
            }

            // Recent AI Change History for this entity
            let canonical_sel = EntityId::upgrade_legacy_v1_raw(entity.entity_id).canonical();
            let recent_changes: Vec<(&ChangeLedgerEntry, &sag_bus::EntityChangeRecord)> = snap
                .ledger
                .iter()
                .rev()
                .filter_map(|entry| {
                    entry
                        .affected_entities
                        .iter()
                        .find(|r| {
                            EntityId::upgrade_legacy_v1_raw(r.entity_id).canonical()
                                == canonical_sel
                        })
                        .map(|r| (entry, r))
                })
                .take(3)
                .collect();

            if !recent_changes.is_empty() {
                ui.separator();
                ui.label(RichText::new("Recent AI Changes").strong().size(12.0));
                for (entry, rec) in recent_changes {
                    let kind_label = match rec.kind {
                        EntityChangeKind::Added => RichText::new("+ Added").color(COLOR_EMERALD),
                        EntityChangeKind::Modified => RichText::new("~ Modified").color(COLOR_AMBER),
                        EntityChangeKind::Deleted => RichText::new("- Deleted").color(COLOR_RED),
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.label(kind_label);
                        ui.label(
                            RichText::new(format!(
                                "Batch #{} ({}): {}",
                                entry.batch_id, entry.actor_label, entry.reason
                            ))
                            .size(11.5),
                        );
                    });
                    if !rec.field_diffs.is_empty() {
                        ui.label(
                            RichText::new(rec.field_diffs.join(" | "))
                                .monospace()
                                .color(COLOR_MUTED)
                                .size(10.5),
                        );
                    }
                    if entry.review_state == ReviewState::Unreviewed {
                        ui.horizontal(|ui| {
                            if ui.small_button("Acknowledge").clicked() {
                                actions.push(DirectorAction::AcknowledgeBatch(entry.batch_id));
                            }
                            if ui.small_button("Revert Batch").clicked() {
                                actions.push(DirectorAction::RevertBatch(entry.batch_id));
                            }
                        });
                    }
                }
            }

            // Existing Revisers attached to this entity
            if state.layers.revisers {
                let entity_revisers: Vec<&ReviserTicket> = snap
                    .revisers
                    .values()
                    .filter(|t| {
                        matches!(
                            t.target,
                            ReviserTarget::Entity(id)
                                if EntityId::upgrade_legacy_v1_raw(id).canonical() == canonical_sel
                        )
                    })
                    .collect();
                if !entity_revisers.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Attached Revisers ({})", entity_revisers.len()))
                            .strong()
                            .size(12.0),
                    );
                    for ticket in entity_revisers {
                        let status_color = reviser_status_color(ticket.status);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("[{:?}]", ticket.status))
                                    .color(status_color)
                                    .size(11.0),
                            );
                            ui.label(RichText::new(&ticket.id).monospace().size(11.0));
                            if ticket.status.is_open()
                                && ui
                                    .add_enabled(
                                        !state.agent_busy && connector_can_dispatch(&state.connector),
                                        egui::Button::new("Run Agent").small(),
                                    )
                                    .clicked()
                            {
                                actions.push(DirectorAction::DispatchReviser {
                                    reviser_id: ticket.id.clone(),
                                    endpoint: state.connector.endpoint.clone(),
                                    model: state.connector.model.clone(),
                                });
                            }
                        });
                        if let Some(last_msg) = ticket.thread.last() {
                            ui.label(
                                RichText::new(format!("{}: {}", last_msg.author, last_msg.body))
                                    .color(COLOR_MUTED)
                                    .size(11.0),
                            );
                        }
                    }
                }
            }

            // Note for AI Agent composer
            ui.separator();
            ui.label(RichText::new("Note for AI Agent").strong().size(12.0));
            ui.add(
                egui::TextEdit::multiline(&mut state.note_draft)
                    .hint_text("Note for AI Agent...")
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
            ui.checkbox(
                &mut state.allow_lock_override_draft,
                "Allow AI to override HumanLock",
            );

            let can_submit = !state.note_draft.trim().is_empty();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(can_submit, egui::Button::new("Save Reviser"))
                    .clicked()
                {
                    let message = state.note_draft.trim().to_string();
                    actions.push(DirectorAction::CreateReviser {
                        target: ReviserTarget::Entity(entity.entity_id),
                        message,
                        allow_lock_override: state.allow_lock_override_draft,
                        dispatch_now: false,
                    });
                    state.note_draft.clear();
                    state.allow_lock_override_draft = false;
                    state.push_toast(format!("Saved Reviser on {}", entity.name), 3.0);
                }

                let send_label = if snap.dispatcher_enabled || connector_can_dispatch(&state.connector)
                {
                    "Send to Agent Now"
                } else {
                    "Send to Agent Now (Queue)"
                };
                if ui
                    .add_enabled(can_submit && !state.agent_busy, egui::Button::new(send_label))
                    .clicked()
                {
                    let message = state.note_draft.trim().to_string();
                    actions.push(DirectorAction::CreateReviser {
                        target: ReviserTarget::Entity(entity.entity_id),
                        message,
                        allow_lock_override: state.allow_lock_override_draft,
                        dispatch_now: true,
                    });
                    state.note_draft.clear();
                    state.allow_lock_override_draft = false;
                    state.push_toast(format!("Dispatched Reviser on {}", entity.name), 3.5);
                }
            });
        });

    if !open {
        state.selected_entity = None;
    }
}

/// Ownership badge text for a shared config, e.g. "Shared across 2 TurretGuard objects".
pub(crate) fn config_owner_badge(
    owners: &BTreeMap<String, (usize, String)>,
    config: &str,
) -> String {
    match owners.get(config) {
        Some((n, rep)) if *n > 1 => format!("Shared across {n} {rep} objects"),
        Some((_, rep)) => format!("Attached to {rep}"),
        None => "Global (no owner)".to_string(),
    }
}

fn draw_transform_section(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    entity: &DirectorEntitySummary,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(
        RichText::new("Transform (Move / Rotate / Resize)")
            .strong()
            .size(12.0),
    );
    let mut pos = entity.position;
    let mut rot = entity.rotation_deg;
    let mut scale = entity.scale;
    let mut changed = false;

    ui.horizontal(|ui| {
        ui.label("Pos:");
        for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
            changed |= ui
                .add(egui::DragValue::new(&mut pos[i]).speed(0.05).prefix(*p))
                .changed();
        }
    });
    if ui
        .small_button("Drop to Floor")
        .on_hover_text("Set Y = 0 (ground level)")
        .clicked()
    {
        pos[1] = 0.0;
        changed = true;
    }
    ui.horizontal(|ui| {
        ui.label("Rot:");
        for (i, p) in ["Yaw:", "Pitch:", "Roll:"].iter().enumerate() {
            changed |= ui
                .add(
                    egui::DragValue::new(&mut rot[i])
                        .speed(0.5)
                        .prefix(*p)
                        .suffix("°"),
                )
                .changed();
        }
    });
    ui.horizontal(|ui| {
        ui.label("Scale:");
        for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
            changed |= ui
                .add(
                    egui::DragValue::new(&mut scale[i])
                        .speed(0.01)
                        .range(0.01..=1000.0)
                        .prefix(*p),
                )
                .changed();
        }
    });
    ui.horizontal(|ui| {
        ui.label("Uniform:");
        let mut uni = scale[0];
        if ui
            .add(
                egui::DragValue::new(&mut uni)
                    .speed(0.01)
                    .range(0.01..=1000.0),
            )
            .changed()
        {
            scale = [uni; 3];
            changed = true;
        }
    });
    ui.checkbox(
        &mut state.auto_lock_on_manual_edit,
        "Auto-Pin (HumanLocked) on Edit",
    );

    if changed {
        actions.push(DirectorAction::SetEntityTransform {
            entity_id: entity.entity_id,
            position: pos,
            rotation_deg: rot,
            scale,
            auto_lock: state.auto_lock_on_manual_edit,
        });
    }
}

fn draw_attached_configs_section(
    ui: &mut egui::Ui,
    snap: &DirectorViewSnapshot<'_>,
    entity: &DirectorEntitySummary,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(RichText::new("Attached Shared Configs").strong().size(12.0));
    for cfg in &entity.config_refs {
        let badge = config_owner_badge(&snap.config_owner_counts, cfg);
        ui.label(RichText::new(&badge).color(COLOR_CYAN).size(11.0));
        egui::CollapsingHeader::new(RichText::new(cfg).strong())
            .id_salt(("sag_obj_cfg", entity.entity_id, cfg.as_str()))
            .default_open(true)
            .show(ui, |ui| {
                match snap.configs.all_docs().find(|(n, _)| n.as_str() == cfg) {
                    Some((doc_name, doc)) => {
                        for (field_name, field_def) in &doc.fields {
                            draw_config_field_row(ui, doc_name, field_name, field_def, actions);
                        }
                    }
                    None => {
                        ui.label(RichText::new("Config not loaded").color(COLOR_MUTED));
                    }
                }
            });
    }
}

fn draw_selected_volume_editor(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    vol: &InformativeVolume,
    actions: &mut Vec<DirectorAction>,
) {
    if state.edit_volume_loaded_id.as_deref() != Some(vol.id.as_str()) {
        state.edit_volume_loaded_id = Some(vol.id.clone());
        state.edit_volume_name = vol.name.clone();
        state.edit_volume_brief = snap.volume_briefs.get(&vol.id).cloned().unwrap_or_default();
    }

    let mut text_changed = false;
    ui.horizontal(|ui| {
        ui.label("Name:");
        text_changed |= ui
            .add(egui::TextEdit::singleline(&mut state.edit_volume_name))
            .changed();
    });

    let mut shape_changed = false;
    let mut new_shape = vol.shape.clone();
    if let VolumeShape::OrientedBox {
        center,
        half_extents,
        yaw_deg,
    } = &mut new_shape
    {
        ui.horizontal(|ui| {
            ui.label("Center:");
            for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
                shape_changed |= ui
                    .add(egui::DragValue::new(&mut center[i]).speed(0.1).prefix(*p))
                    .changed();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Size (half):");
            for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
                shape_changed |= ui
                    .add(
                        egui::DragValue::new(&mut half_extents[i])
                            .speed(0.1)
                            .range(0.25..=250.0)
                            .prefix(*p),
                    )
                    .changed();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Yaw:");
            shape_changed |= ui
                .add(egui::DragValue::new(yaw_deg).speed(1.0).suffix("°"))
                .changed();
        });
    }

    ui.label(RichText::new("Design Intent (brief.md):").size(11.5));
    text_changed |= ui
        .add(
            egui::TextEdit::multiline(&mut state.edit_volume_brief)
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        )
        .changed();

    if shape_changed || text_changed {
        let mut updated = vol.clone();
        updated.shape = new_shape;
        let name = state.edit_volume_name.trim();
        if !name.is_empty() {
            updated.name = name.to_string();
        }
        actions.push(DirectorAction::UpdateVolume(
            updated,
            state.edit_volume_brief.clone(),
        ));
    }
}

fn draw_volume_panel(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = state.show_volume_panel || state.selected_volume.is_some();
    egui::Window::new("Informative Volumes (V)")
        .open(&mut open)
        .default_pos([12.0, 380.0])
        .default_width(350.0)
        .resizable(true)
        .show(ctx, |ui| {
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("+ Place Volume Here")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(36, 114, 194)),
                )
                .on_hover_text("Drop a new volume where the camera is looking, snapped to the floor")
                .clicked()
            {
                let name = if state.new_volume_name.trim().is_empty() {
                    format!("Volume {}", snap.volumes.len() + 1)
                } else {
                    state.new_volume_name.trim().to_string()
                };
                actions.push(DirectorAction::PlaceVolumeHere {
                    name,
                    brief: state.new_volume_brief.clone(),
                });
            }
            ui.separator();
            // Existing volumes list
            ui.label(
                RichText::new(format!("Project Volumes ({})", snap.volumes.len()))
                    .strong()
                    .size(12.5),
            );
            if snap.volumes.is_empty() {
                ui.label(RichText::new("No volumes authored yet.").color(COLOR_MUTED));
            } else {
                egui::ScrollArea::vertical()
                    .id_salt("sag_volumes_list_scroll")
                    .max_height(110.0)
                    .show(ui, |ui| {
                        for (id, vol) in snap.volumes {
                            let is_sel = state.selected_volume.as_deref() == Some(id.as_str());
                            let label = if vol.locked {
                                format!("{} [LOCKED] ({})", vol.name, vol.id)
                            } else {
                                format!("{} ({})", vol.name, vol.id)
                            };
                            if ui.selectable_label(is_sel, label).clicked() {
                                state.select_volume(Some(id.clone()));
                            }
                        }
                    });
            }

            // Selected volume detail view
            if let Some(sel_id) = state.selected_volume.clone() {
                if let Some(vol) = snap.volumes.get(&sel_id) {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&vol.name).strong().color(COLOR_CYAN));
                        if vol.locked {
                            ui.label(RichText::new("LOCKED").color(COLOR_AMBER).size(11.0));
                        }
                    });
                    ui.label(RichText::new(&vol.id).monospace().color(COLOR_MUTED).size(11.0));

                    match &vol.shape {
                        VolumeShape::OrientedBox {
                            center,
                            half_extents,
                            yaw_deg,
                        } => {
                            ui.label(
                                RichText::new(format!(
                                    "Box center=({:.1},{:.1},{:.1}) half=({:.1},{:.1},{:.1}) yaw={:.0}°",
                                    center[0],
                                    center[1],
                                    center[2],
                                    half_extents[0],
                                    half_extents[1],
                                    half_extents[2],
                                    yaw_deg
                                ))
                                .monospace()
                                .size(10.5),
                            );
                        }
                        VolumeShape::Cylinder {
                            center,
                            radius,
                            half_height,
                        } => {
                            ui.label(
                                RichText::new(format!(
                                    "Cylinder center=({:.1},{:.1},{:.1}) r={:.1} hh={:.1}",
                                    center[0], center[1], center[2], radius, half_height
                                ))
                                .monospace()
                                .size(10.5),
                            );
                        }
                        VolumeShape::SplinePrism {
                            points,
                            base_y,
                            height,
                        } => {
                            ui.label(
                                RichText::new(format!(
                                    "SplinePrism {} pts base_y={:.1} h={:.1}",
                                    points.len(),
                                    base_y,
                                    height
                                ))
                                .monospace()
                                .size(10.5),
                            );
                        }
                    }

                    draw_selected_volume_editor(ui, state, snap, vol, actions);

                    ui.label(
                        RichText::new(format!(
                            "Clearance >= {:.1}m | Jump <= {:.1}m | Max Dyn: {} | Refs: {}",
                            vol.constraints.traversal_clearance_min_m,
                            vol.constraints.max_jump_gap_m,
                            vol.constraints.max_dynamic_entities,
                            vol.ref_images.len()
                        ))
                        .color(COLOR_MUTED)
                        .size(11.0),
                    );
                    if !vol.constraints.role_tags.is_empty() {
                        ui.label(
                            RichText::new(format!("Tags: {}", vol.constraints.role_tags.join(", ")))
                                .size(11.0),
                        );
                    }
                    if let Some(brief) = snap.volume_briefs.get(&sel_id) {
                        egui::ScrollArea::vertical()
                            .id_salt("sag_selected_vol_brief_scroll")
                            .max_height(70.0)
                            .show(ui, |ui| {
                                ui.label(RichText::new(brief).size(11.0));
                            });
                    }

                    ui.horizontal(|ui| {
                        if ui
                            .small_button("Delete Volume")
                            .on_hover_text("Permanently remove this volume")
                            .clicked()
                        {
                            actions.push(DirectorAction::DeleteVolume(sel_id.clone()));
                            state.selected_volume = None;
                            state.edit_volume_loaded_id = None;
                        }
                        if ui.small_button("Load into Form").clicked() {
                            let brief = snap.volume_briefs.get(&sel_id).map(String::as_str);
                            state.load_volume_into_draft(vol, brief);
                        }
                        if !state.note_draft.trim().is_empty()
                            && ui.small_button("Attach Note to Volume").clicked()
                        {
                            let msg = state.note_draft.trim().to_string();
                            actions.push(DirectorAction::CreateReviser {
                                target: ReviserTarget::Volume(vol.id.clone()),
                                message: msg,
                                allow_lock_override: state.allow_lock_override_draft,
                                dispatch_now: false,
                            });
                            state.note_draft.clear();
                            state.push_toast(format!("Attached Reviser to {}", vol.id), 3.0);
                        }
                    });
                }
            }

            ui.separator();

            // Create / Edit OrientedBox Volume form
            ui.label(RichText::new("Author OrientedBox Volume").strong().size(12.5));
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_volume_name)
                        .hint_text("e.g. Sunken Courtyard Ambush"),
                );
            });
            if !state.new_volume_name.trim().is_empty() {
                ui.label(
                    RichText::new(format!("ID: {}", volume_id_from_name(&state.new_volume_name)))
                        .monospace()
                        .color(COLOR_MUTED)
                        .size(10.5),
                );
            }

            ui.horizontal(|ui| {
                ui.label("Center:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_center[0])
                        .speed(0.25)
                        .prefix("X:"),
                );
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_center[1])
                        .speed(0.25)
                        .prefix("Y:"),
                );
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_center[2])
                        .speed(0.25)
                        .prefix("Z:"),
                );
            });

            ui.horizontal(|ui| {
                ui.label("Half-Ext:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_half_extents[0])
                        .speed(0.25)
                        .range(0.25..=250.0)
                        .prefix("X:"),
                );
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_half_extents[1])
                        .speed(0.25)
                        .range(0.25..=250.0)
                        .prefix("Y:"),
                );
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_half_extents[2])
                        .speed(0.25)
                        .range(0.25..=250.0)
                        .prefix("Z:"),
                );
            });

            ui.horizontal(|ui| {
                ui.label("Yaw:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_yaw_deg)
                        .speed(1.0)
                        .suffix("°"),
                );
                ui.label("Clearance:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_clearance_min_m)
                        .speed(0.1)
                        .range(0.1..=20.0)
                        .suffix("m"),
                );
            });

            ui.horizontal(|ui| {
                ui.label("Max Jump:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_max_jump_gap_m)
                        .speed(0.1)
                        .range(0.0..=50.0)
                        .suffix("m"),
                );
                ui.label("Dyn Cap:");
                ui.add(
                    egui::DragValue::new(&mut state.new_volume_max_dynamic_entities)
                        .range(0..=500),
                );
            });

            ui.horizontal(|ui| {
                ui.label("Tags:");
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_volume_role_tags)
                        .hint_text("combat_arena, high_verticality"),
                );
            });

            ui.label(RichText::new("Design Intent (brief.md):").size(11.5));
            ui.add(
                egui::TextEdit::multiline(&mut state.new_volume_brief)
                    .hint_text("Describe spatial mood, sightlines, pacing, and constraints...")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );

            let can_create = !state.new_volume_name.trim().is_empty();
            if ui
                .add_enabled(can_create, egui::Button::new("Create / Save Volume"))
                .clicked()
            {
                if let Some((vol, brief)) = state.build_draft_volume() {
                    let vol_id = vol.id.clone();
                    actions.push(DirectorAction::CreateVolume(vol, brief));
                    state.selected_volume = Some(vol_id.clone());
                    state.push_toast(format!("Saved Informative Volume {vol_id}"), 3.0);
                }
            }
        });

    if !open {
        state.show_volume_panel = false;
        state.selected_volume = None;
    }
}

fn draw_change_ledger_panel(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = state.show_change_panel;
    egui::Window::new("Semantic Change-Ledger (C)")
        .open(&mut open)
        .default_pos([370.0, 82.0])
        .default_width(390.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut state.change_panel_unreviewed_only,
                    "Unreviewed Only",
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{} batch(es)", snap.ledger.len()))
                            .color(COLOR_MUTED)
                            .size(11.0),
                    );
                });
            });
            ui.separator();

            let entries: Vec<&ChangeLedgerEntry> = snap
                .ledger
                .iter()
                .rev()
                .filter(|e| {
                    !state.change_panel_unreviewed_only || e.review_state == ReviewState::Unreviewed
                })
                .collect();

            if entries.is_empty() {
                ui.label(
                    RichText::new("No matching batches in Semantic Change-Ledger.")
                        .color(COLOR_MUTED),
                );
                return;
            }

            egui::ScrollArea::vertical()
                .id_salt("sag_change_ledger_scroll")
                .max_height(340.0)
                .show(ui, |ui| {
                    for entry in entries {
                        let (badge_text, badge_color) = match entry.review_state {
                            ReviewState::Unreviewed => ("UNREVIEWED", COLOR_AMBER),
                            ReviewState::Acknowledged => ("ACKNOWLEDGED", COLOR_EMERALD),
                            ReviewState::Reverted => ("REVERTED", COLOR_MUTED),
                        };

                        egui::Frame::group(ui.style())
                            .stroke(Stroke::new(1.0_f32, badge_color.linear_multiply(0.45)))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("Batch #{}", entry.batch_id))
                                            .strong(),
                                    );
                                    ui.label(
                                        RichText::new(badge_text)
                                            .color(badge_color)
                                            .strong()
                                            .size(10.5),
                                    );
                                    ui.label(
                                        RichText::new(&entry.actor_label)
                                            .color(COLOR_CYAN)
                                            .size(11.0),
                                    );
                                    if let Some(ref rev) = entry.reviser_id {
                                        ui.label(
                                            RichText::new(format!("({rev})"))
                                                .monospace()
                                                .color(COLOR_MUTED)
                                                .size(10.5),
                                        );
                                    }
                                });

                                if !entry.reason.is_empty() {
                                    ui.label(RichText::new(&entry.reason).size(11.5));
                                }

                                for rec in &entry.affected_entities {
                                    let (prefix, color) = match rec.kind {
                                        EntityChangeKind::Added => ("+", COLOR_EMERALD),
                                        EntityChangeKind::Modified => ("~", COLOR_AMBER),
                                        EntityChangeKind::Deleted => ("-", COLOR_RED),
                                    };
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new(prefix).color(color).strong());
                                        let name_label = if rec.name.is_empty() {
                                            format!("Entity #{}", rec.entity_id)
                                        } else {
                                            rec.name.clone()
                                        };
                                        if ui.link(name_label).clicked() {
                                            state.select_entity(Some(rec.entity_id));
                                        }
                                        if !rec.field_diffs.is_empty() {
                                            ui.label(
                                                RichText::new(rec.field_diffs.join(", "))
                                                    .monospace()
                                                    .color(COLOR_MUTED)
                                                    .size(10.5),
                                            );
                                        }
                                    });
                                }

                                if entry.review_state == ReviewState::Unreviewed {
                                    ui.horizontal(|ui| {
                                        if ui.button("Acknowledge").clicked() {
                                            actions
                                                .push(DirectorAction::AcknowledgeBatch(entry.batch_id));
                                        }
                                        if ui.button("Revert Batch").clicked() {
                                            actions.push(DirectorAction::RevertBatch(entry.batch_id));
                                        }
                                    });
                                }
                            });
                        ui.add_space(4.0);
                    }
                });
        });
    state.show_change_panel = open;
}

fn draw_revisers_panel(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = state.show_revisers_panel;
    egui::Window::new("Revisers")
        .open(&mut open)
        .default_pos([370.0, 260.0])
        .default_width(340.0)
        .resizable(true)
        .show(ctx, |ui| {
            let open_tickets: Vec<&ReviserTicket> = snap.revisers.values().collect();
            let resolved_count = open_tickets
                .iter()
                .filter(|t| t.status == ReviserStatus::Resolved)
                .count();

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{} ticket(s)", open_tickets.len()))
                        .color(COLOR_MUTED)
                        .size(11.0),
                );
                let next_open = pick_next_open_reviser(snap.revisers);
                let can_run =
                    !state.agent_busy && next_open.is_some() && connector_can_dispatch(&state.connector);
                let run_btn = ui.add_enabled(
                    can_run,
                    egui::Button::new("Run Agent on Open Reviser"),
                );
                let run_resp = if let Some(ticket) = next_open {
                    run_btn.on_hover_text(format!(
                        "Dispatch {} to {} ({})",
                        ticket.id,
                        state.connector.provider.label(),
                        state.connector.model
                    ))
                } else {
                    run_btn.on_hover_text("Create a Reviser note on an entity or volume first")
                };
                if run_resp.clicked() {
                    if let Some(ticket) = next_open {
                        actions.push(DirectorAction::DispatchReviser {
                            reviser_id: ticket.id.clone(),
                            endpoint: state.connector.endpoint.clone(),
                            model: state.connector.model.clone(),
                        });
                    }
                }
                if ui
                    .add_enabled(
                        resolved_count > 0,
                        egui::Button::new(format!("Clear Resolved ({resolved_count})")),
                    )
                    .clicked()
                {
                    actions.push(DirectorAction::ClearResolvedRevisers);
                }
            });
            ui.separator();

            if open_tickets.is_empty() {
                ui.label(RichText::new("No Revisers.").color(COLOR_MUTED));
                return;
            }

            egui::ScrollArea::vertical()
                .id_salt("sag_open_revisers_scroll")
                .max_height(260.0)
                .show(ui, |ui| {
                    for ticket in open_tickets {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&ticket.id).monospace().strong());
                                ui.label(
                                    RichText::new(format!("{:?}", ticket.status))
                                        .color(reviser_status_color(ticket.status))
                                        .size(11.0),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add_enabled(
                                                ticket.status.is_open()
                                                    && !state.agent_busy
                                                    && connector_can_dispatch(&state.connector),
                                                egui::Button::new("Run Agent").small(),
                                            )
                                            .clicked()
                                        {
                                            actions.push(DirectorAction::DispatchReviser {
                                                reviser_id: ticket.id.clone(),
                                                endpoint: state.connector.endpoint.clone(),
                                                model: state.connector.model.clone(),
                                            });
                                        }
                                    },
                                );
                            });
                            match &ticket.target {
                                ReviserTarget::Entity(id) => {
                                    if ui.link(format!("Entity #{id}")).clicked() {
                                        state.select_entity(Some(*id));
                                    }
                                }
                                ReviserTarget::Volume(vol_id) => {
                                    if ui.link(format!("Volume {vol_id}")).clicked() {
                                        state.select_volume(Some(vol_id.clone()));
                                    }
                                }
                                ReviserTarget::AssetSlot(slot_id) => {
                                    ui.label(RichText::new(slot_id).monospace().size(11.0));
                                }
                                ReviserTarget::WorldPoint(p) => {
                                    ui.label(
                                        RichText::new(format!(
                                            "Point ({:.1}, {:.1}, {:.1})",
                                            p[0], p[1], p[2]
                                        ))
                                        .monospace()
                                        .size(11.0),
                                    );
                                }
                            }
                            if let Some(msg) = ticket.thread.last() {
                                ui.label(
                                    RichText::new(format!("{}: {}", msg.author, msg.body))
                                        .color(COLOR_MUTED)
                                        .size(11.0),
                                );
                            }
                            ui.horizontal(|ui| {
                                if ticket.status != ReviserStatus::Resolved
                                    && ui.small_button("Resolve").clicked()
                                {
                                    actions.push(DirectorAction::ResolveReviser(ticket.id.clone()));
                                }
                                if ui.small_button("Remove").clicked() {
                                    actions.push(DirectorAction::DeleteReviser(ticket.id.clone()));
                                }
                            });
                        });
                        ui.add_space(3.0);
                    }
                });
        });
    state.show_revisers_panel = open;
}

fn draw_timeline_scrubber(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    egui::TopBottomPanel::bottom("sag_timeline_scrubber")
        .frame(
            egui::Frame::side_top_panel(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 238)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("CoW Timeline").strong().color(COLOR_CYAN));
                ui.separator();

                let ticks = &snap.available_snapshot_ticks;
                if ticks.is_empty() {
                    ui.label(
                        RichText::new("No snapshots recorded yet.")
                            .color(COLOR_MUTED)
                            .size(11.5),
                    );
                    return;
                }

                let active_tick = state.timeline_tick.unwrap_or(snap.current_tick);
                let mut idx = ticks
                    .iter()
                    .position(|&t| t == active_tick)
                    .unwrap_or(ticks.len() - 1);

                let max_idx = ticks.len() - 1;
                let tick_label = format!("Tick {}", ticks[idx]);
                let slider_resp = ui.add(
                    egui::Slider::new(&mut idx, 0..=max_idx)
                        .show_value(false)
                        .text(tick_label),
                );
                if slider_resp.changed() {
                    let chosen = ticks[idx];
                    state.timeline_tick = Some(chosen);
                    actions.push(DirectorAction::SeekTimelineTick(Some(chosen)));
                }

                ui.separator();

                if let Some(scrub_tick) = state.timeline_tick {
                    ui.label(
                        RichText::new(format!("Viewing Snapshot T{scrub_tick}"))
                            .color(COLOR_AMBER)
                            .strong(),
                    );
                    if ui.button("Return to Live").clicked() {
                        state.timeline_tick = None;
                        actions.push(DirectorAction::SeekTimelineTick(None));
                    }
                    if ui.button("Revert World to Tick").clicked() {
                        actions.push(DirectorAction::RevertToTick(scrub_tick));
                        state.timeline_tick = None;
                        state.push_toast(format!("Reverted world to tick {scrub_tick}"), 3.5);
                    }
                } else {
                    ui.label(
                        RichText::new(format!("LIVE (T{})", snap.current_tick))
                            .color(COLOR_EMERALD)
                            .strong(),
                    );
                }
            });
        });
}

fn draw_config_tuning_drawer(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = state.show_config_drawer;
    egui::Window::new("Playtest Config Tuning (F2)")
        .open(&mut open)
        .anchor(Align2::RIGHT_TOP, [-12.0, 82.0])
        .default_width(330.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Live RON tuning — edits automatically stamp human_tuned lock.")
                    .color(COLOR_MUTED)
                    .size(11.0),
            );
            ui.separator();

            let docs: Vec<(&String, &ConfigDocument)> = snap.configs.all_docs().collect();
            if docs.is_empty() {
                ui.label(RichText::new("No tuning configs loaded.").color(COLOR_MUTED));
                return;
            }

            egui::ScrollArea::vertical()
                .id_salt("sag_config_drawer_scroll")
                .max_height(420.0)
                .show(ui, |ui| {
                    // Player configs first, with live dash cooldown readout.
                    let (player_docs, other_docs): (Vec<_>, Vec<_>) = docs
                        .into_iter()
                        .partition(|(n, _)| snap.player_config_refs.iter().any(|r| r == *n));

                    if !player_docs.is_empty() || snap.player_dash_cd.is_some() {
                        ui.label(RichText::new("Player Configs").strong().color(COLOR_EMERALD));
                        if let Some((remaining, max)) = snap.player_dash_cd {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Dash:").size(12.0));
                                if remaining <= 0.01 {
                                    ui.label(RichText::new("Ready").color(COLOR_EMERALD).strong());
                                } else {
                                    ui.label(
                                        RichText::new(format!("Cooldown {remaining:.1}s"))
                                            .color(COLOR_AMBER)
                                            .strong(),
                                    );
                                }
                                let frac = if max > 0.0 {
                                    (1.0 - remaining / max).clamp(0.0, 1.0)
                                } else {
                                    1.0
                                };
                                ui.add(egui::ProgressBar::new(frac).desired_width(90.0));
                            });
                        }
                        for (doc_name, doc) in &player_docs {
                            draw_config_doc_header(ui, doc_name, doc, snap, true, actions);
                        }
                        ui.separator();
                    }

                    if !other_docs.is_empty() {
                        let mut groups: BTreeMap<String, Vec<(&String, &ConfigDocument)>> =
                            BTreeMap::new();
                        for (n, d) in other_docs {
                            let owner = snap
                                .config_owner_counts
                                .get(n.as_str())
                                .map(|(_, rep)| rep.clone())
                                .unwrap_or_else(|| "Global / Unattached".to_string());
                            groups.entry(owner).or_default().push((n, d));
                        }
                        egui::CollapsingHeader::new(
                            RichText::new("Other Object Configs").strong().color(COLOR_INDIGO),
                        )
                        .default_open(true)
                        .show(ui, |ui| {
                            for (owner, docs) in &groups {
                                ui.label(RichText::new(owner).color(COLOR_CYAN).size(11.5));
                                for (doc_name, doc) in docs {
                                    draw_config_doc_header(ui, doc_name, doc, snap, false, actions);
                                }
                            }
                        });
                    }
                });
        });
    state.show_config_drawer = open;
}

fn draw_config_doc_header(
    ui: &mut egui::Ui,
    doc_name: &str,
    doc: &ConfigDocument,
    snap: &DirectorViewSnapshot<'_>,
    default_open: bool,
    actions: &mut Vec<DirectorAction>,
) {
    egui::CollapsingHeader::new(RichText::new(doc_name).strong())
        .id_salt(("sag_cfg_doc", doc_name))
        .default_open(default_open)
        .show(ui, |ui| {
            ui.label(
                RichText::new(config_owner_badge(&snap.config_owner_counts, doc_name))
                    .color(COLOR_MUTED)
                    .size(10.5),
            );
            for (field_name, field_def) in &doc.fields {
                draw_config_field_row(ui, doc_name, field_name, field_def, actions);
            }
        });
}

fn draw_config_field_row(
    ui: &mut egui::Ui,
    config_name: &str,
    field_name: &str,
    def: &ConfigFieldDef,
    actions: &mut Vec<DirectorAction>,
) {
    ui.push_id((config_name, field_name), |ui| {
        ui.horizontal(|ui| {
            let mut label_text = field_name.to_string();
            if let Some(ref unit) = def.unit {
                if !unit.is_empty() {
                    label_text.push_str(&format!(" ({unit})"));
                }
            }
            let lbl = ui.label(RichText::new(label_text).size(12.0));
            if !def.description.is_empty() {
                lbl.on_hover_text(&def.description);
            }

            if def.human_tuned {
                ui.label(
                    RichText::new("[human_tuned]")
                        .color(COLOR_AMBER)
                        .strong()
                        .size(10.5),
                );
            }

            if def.value != def.default_value
                && ui
                    .small_button("Reset")
                    .on_hover_text("Reset to schema default")
                    .clicked()
            {
                actions.push(DirectorAction::SetHumanConfig {
                    config: config_name.to_string(),
                    field: field_name.to_string(),
                    value: def.default_value.clone(),
                });
            }
        });

        match &def.value {
            ConfigValue::Float(cur) => {
                let mut val = *cur;
                let changed = match (def.min, def.max) {
                    (Some(lo), Some(hi)) if hi > lo => {
                        ui.add(egui::Slider::new(&mut val, lo..=hi)).changed()
                    }
                    _ => {
                        let mut dv = egui::DragValue::new(&mut val).speed(0.05);
                        if let (Some(lo), Some(hi)) = (def.min, def.max) {
                            dv = dv.range(lo..=hi);
                        }
                        ui.add(dv).changed()
                    }
                };
                if changed {
                    actions.push(DirectorAction::SetHumanConfig {
                        config: config_name.to_string(),
                        field: field_name.to_string(),
                        value: ConfigValue::Float(val),
                    });
                }
            }
            ConfigValue::Int(cur) => {
                let mut val = *cur;
                let changed = match (def.min, def.max) {
                    (Some(lo), Some(hi)) if hi > lo => {
                        ui.add(egui::Slider::new(&mut val, (lo as i64)..=(hi as i64)))
                            .changed()
                    }
                    _ => ui.add(egui::DragValue::new(&mut val)).changed(),
                };
                if changed {
                    actions.push(DirectorAction::SetHumanConfig {
                        config: config_name.to_string(),
                        field: field_name.to_string(),
                        value: ConfigValue::Int(val),
                    });
                }
            }
            ConfigValue::Bool(cur) => {
                let mut val = *cur;
                if ui.checkbox(&mut val, "Enabled").changed() {
                    actions.push(DirectorAction::SetHumanConfig {
                        config: config_name.to_string(),
                        field: field_name.to_string(),
                        value: ConfigValue::Bool(val),
                    });
                }
            }
            ConfigValue::String(cur) => {
                let mut val = cur.clone();
                if ui.text_edit_singleline(&mut val).changed() {
                    actions.push(DirectorAction::SetHumanConfig {
                        config: config_name.to_string(),
                        field: field_name.to_string(),
                        value: ConfigValue::String(val),
                    });
                }
            }
            ConfigValue::Vec3(cur) => {
                let mut arr = *cur;
                let mut changed = false;
                ui.horizontal(|ui| {
                    changed |= ui
                        .add(egui::DragValue::new(&mut arr[0]).speed(0.1).prefix("X:"))
                        .changed();
                    changed |= ui
                        .add(egui::DragValue::new(&mut arr[1]).speed(0.1).prefix("Y:"))
                        .changed();
                    changed |= ui
                        .add(egui::DragValue::new(&mut arr[2]).speed(0.1).prefix("Z:"))
                        .changed();
                });
                if changed {
                    actions.push(DirectorAction::SetHumanConfig {
                        config: config_name.to_string(),
                        field: field_name.to_string(),
                        value: ConfigValue::Vec3(arr),
                    });
                }
            }
        }
        ui.add_space(3.0);
    });
}

fn draw_toast_notification(ctx: &egui::Context, state: &mut DirectorState) {
    let Some((msg, _ttl)) = state.toast_message.clone() else {
        return;
    };

    let mut dismiss = false;
    let mut inspect_changes = false;

    egui::Area::new(egui::Id::new("sag_director_toast"))
        .anchor(Align2::RIGHT_BOTTOM, [-16.0, -48.0])
        .show(ctx, |ui| {
            egui::Frame::window(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(24, 30, 42, 238))
                .stroke(Stroke::new(1.0_f32, COLOR_AMBER))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&msg).color(Color32::WHITE).size(12.0));
                        if msg.contains("Press C") && ui.small_button("Inspect").clicked() {
                            inspect_changes = true;
                        }
                        if ui.small_button("x").clicked() {
                            dismiss = true;
                        }
                    });
                });
        });

    if inspect_changes {
        state.mode = BridgeMode::Designer;
        state.show_change_panel = true;
        state.toast_message = None;
    } else if dismiss {
        state.toast_message = None;
    }
}

fn reviser_status_color(status: ReviserStatus) -> Color32 {
    match status {
        ReviserStatus::Open | ReviserStatus::Reopened => COLOR_CYAN,
        ReviserStatus::Queued | ReviserStatus::InProgress => COLOR_INDIGO,
        ReviserStatus::ReadyForReview => COLOR_EMERALD,
        ReviserStatus::NeedsHumanInput => COLOR_AMBER,
        ReviserStatus::Resolved => COLOR_MUTED,
    }
}

// ---------------------------------------------------------------------------
// BYO-AI Connector modal host + Engine-Context AI Chat Drawer
// ---------------------------------------------------------------------------

const CHAT_QUICK_CHIPS: [&str; 3] = [
    "Add cover near where I'm looking",
    "Audit level reachability",
    "Make player dash snappier",
];

/// Human-readable live context line shown in the chat banner.
pub fn chat_context_summary(state: &DirectorState, snap: &DirectorViewSnapshot<'_>) -> String {
    let sel = if let Some(ref e) = snap.selected_entity {
        format!("Selected: {} [{}]", e.name, e.role)
    } else if let Some(ref v) = state.selected_volume {
        format!("Selected volume: {v}")
    } else {
        "Selected: none".to_string()
    };
    let look = match state.camera_look_target {
        Some(t) => format!("Looking at ({:.1}, {:.1}, {:.1})", t[0], t[1], t[2]),
        None => "Looking at: n/a".to_string(),
    };
    format!("{sel}  |  {look}")
}

fn draw_connector_modal_host(
    ctx: &egui::Context,
    state: &mut DirectorState,
    actions: &mut Vec<DirectorAction>,
) {
    if !state.show_connector_modal {
        return;
    }
    let addr = state.daemon_addr_display.clone();
    let models = state.available_models.clone();
    let status = state.connector_status.clone();
    let ev = draw_connector_modal(
        ctx,
        &mut state.connector,
        &mut state.show_connector_modal,
        &mut state.show_api_key,
        &models,
        status.as_ref(),
        state.connector_testing,
        addr.as_deref(),
    );
    match ev {
        Some(ConnectorUiEvent::Save(c)) => {
            state.show_connector_modal = false;
            actions.push(DirectorAction::SaveConnectorConfig(c));
        }
        Some(ConnectorUiEvent::Test(c)) => actions.push(DirectorAction::TestConnector(c)),
        Some(ConnectorUiEvent::Discover(c)) => {
            actions.push(DirectorAction::DiscoverConnectorModels(c))
        }
        None => {}
    }
}

fn submit_chat_draft(state: &mut DirectorState, actions: &mut Vec<DirectorAction>) {
    let text = state.chat_draft.trim().to_string();
    if text.is_empty() || state.agent_busy {
        return;
    }
    state.chat_draft.clear();
    actions.push(DirectorAction::SendEngineChat { text });
}

fn draw_chat_drawer(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    if state.agent_busy {
        ctx.request_repaint();
    }
    let input_id = egui::Id::new("sag_chat_input");
    egui::SidePanel::right("sag_chat_drawer")
        .default_width(340.0)
        .min_width(260.0)
        .resizable(true)
        .frame(
            egui::Frame::side_top_panel(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 240)),
        )
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("AI Director Chat")
                        .strong()
                        .color(COLOR_INDIGO)
                        .size(14.0),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("x").on_hover_text("Close (/)").clicked() {
                        state.show_chat_drawer = false;
                    }
                });
            });

            // Live Engine Context banner
            egui::Frame::none()
                .fill(Color32::from_rgb(20, 26, 38))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(44, 54, 74)))
                .rounding(6.0)
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("Context sent with your next message")
                            .color(COLOR_MUTED)
                            .size(10.5),
                    );
                    ui.label(RichText::new(chat_context_summary(state, snap)).size(11.5));
                    if ui
                        .button(
                            RichText::new(connector_pill_label(&state.connector))
                                .color(COLOR_CYAN)
                                .size(11.5),
                        )
                        .on_hover_text("Open AI Connector")
                        .clicked()
                    {
                        state.show_connector_modal = true;
                    }
                });
            ui.add_space(4.0);

            // Input area (bottom)
            egui::TopBottomPanel::bottom("sag_chat_input_panel")
                .frame(egui::Frame::none().inner_margin(egui::Margin::symmetric(0.0, 4.0)))
                .show_inside(ui, |ui| {
                    if state.agent_busy {
                        ui.horizontal(|ui| {
                            ui.add(egui::Spinner::new().size(14.0).color(COLOR_CYAN));
                            ui.label(
                                RichText::new("AI thinking & verifying...")
                                    .color(COLOR_CYAN)
                                    .strong()
                                    .size(11.5),
                            );
                        });
                    }
                    let focused = ctx.memory(|m| m.has_focus(input_id));
                    let mut enter = false;
                    if focused {
                        enter = ui.input_mut(|i| {
                            i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                        });
                    }
                    ui.add(
                        egui::TextEdit::multiline(&mut state.chat_draft)
                            .id(input_id)
                            .hint_text("Ask the AI to build, audit, or tune (Enter to send)")
                            .desired_rows(2)
                            .desired_width(f32::INFINITY),
                    );
                    let can_send = !state.chat_draft.trim().is_empty() && !state.agent_busy;
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(can_send, egui::Button::new("Send"))
                            .clicked()
                        {
                            enter = true;
                        }
                        if ui.button("Clear").clicked() {
                            actions.push(DirectorAction::ClearEngineChat);
                        }
                    });
                    if enter {
                        submit_chat_draft(state, actions);
                    }
                });

            // History
            egui::ScrollArea::vertical()
                .id_salt("sag_chat_history_scroll")
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if state.chat_messages.is_empty() {
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Ask anything about what you're looking at. Try:")
                                .color(COLOR_MUTED)
                                .size(12.0),
                        );
                        for chip in CHAT_QUICK_CHIPS {
                            if ui
                                .add_enabled(!state.agent_busy, egui::Button::new(chip).rounding(10.0))
                                .clicked()
                            {
                                actions.push(DirectorAction::SendEngineChat {
                                    text: chip.to_string(),
                                });
                            }
                        }
                        return;
                    }
                    let msgs = state.chat_messages.clone();
                    for m in msgs {
                        let (label, fill, accent) = match m.role {
                            ChatRole::User => ("You", Color32::from_rgb(24, 32, 48), COLOR_CYAN),
                            ChatRole::Agent => {
                                ("Agent", Color32::from_rgb(26, 24, 44), COLOR_INDIGO)
                            }
                            ChatRole::System => ("System", Color32::from_rgb(30, 30, 30), COLOR_MUTED),
                        };
                        egui::Frame::none()
                            .fill(fill)
                            .rounding(6.0)
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(label).strong().color(accent).size(11.0));
                                ui.label(RichText::new(&m.text).size(12.0));
                                if let Some(tag) = &m.context_tag {
                                    ui.label(RichText::new(tag).color(COLOR_MUTED).size(10.0));
                                }
                                if let Some(bid) = m.batch_id {
                                    egui::Frame::none()
                                        .fill(COLOR_EMERALD.gamma_multiply(0.15))
                                        .stroke(Stroke::new(1.0_f32, COLOR_EMERALD))
                                        .rounding(6.0)
                                        .inner_margin(6.0)
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Batch #{} · {} objects · Verified {} ticks",
                                                    bid, m.affected_count, m.verified_ticks
                                                ))
                                                .color(COLOR_EMERALD)
                                                .strong()
                                                .size(11.0),
                                            );
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Acknowledge").clicked() {
                                                    actions.push(DirectorAction::AcknowledgeBatch(bid));
                                                }
                                                if ui.small_button("Revert").clicked() {
                                                    actions.push(DirectorAction::RevertBatch(bid));
                                                }
                                            });
                                        });
                                }
                            });
                        ui.add_space(4.0);
                    }
                });
        });
}
