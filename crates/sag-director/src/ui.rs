//! Immediate-mode `egui 0.30` + `egui_dock 0.15` UI for the `sag-director` v2.0 Studio Workspace (`TDD-003`).
//!
//! Enforces `>= 75%` clear `MainViewport` scissor hole, Mild Object Identity (`0` transform sliders
//! until `W`/`E`/`R` mounts transient `TransformPanel`), dirty-only `ObjectEditorPreview`, `.sag/board.jsonl`
//! Message Board, virtualized `show_rows` `1,000,000`-entity Scene Filter, `< 0.50 ms` `Ctrl+K` Trigram
//! Palette, and Multi-PIE controls.

use std::collections::BTreeMap;
use std::path::Path;

use egui::{Align2, Color32, RichText, Stroke};
use egui_dock::{DockArea, Style as DockStyle, TabViewer};
use sag_assets::{AssetRegistry, AssetSource, IssueSeverity};
use sag_bus::{
    load_volume_brief, BoardMessage, ChangeLedgerEntry, EntityChangeKind, FoldedBoardEntry,
    InformativeVolume, ProjectRuntime, ReviewState, ReviserStatus, ReviserTarget, ReviserTicket,
    TerrainBusOpKind, VolumeShape,
};
use sag_config::{ConfigDocument, ConfigFieldDef, ConfigStore, ConfigValue};
use sag_net::{MeshZoneInspectorSnapshot, TopologyTelemetry};
use sag_render::{RenderStats, ViewportRect};
use sag_world::{
    EntityId, ObjectArchetypeId, PieNetMode, PieSpawnOrigin, SyntheticNetProfile,
    FLAG16_INSTANCE_LOCKED, FLAG16_TRANSFORM_LOCKED,
};

use crate::dock::DockTab;
use crate::gizmo::{TransformMode, TransformSpace};
use crate::scene_index::{EditorSceneIndex, PaletteEntryKind, VisibleSceneRow};
use crate::state::{BridgeMode, DirectorAction, DirectorState, SelectMode};
use crate::undo::TransformRecord;

const COLOR_EMERALD: Color32 = Color32::from_rgb(56, 208, 132);
const COLOR_AMBER: Color32 = Color32::from_rgb(245, 178, 56);
const COLOR_RED: Color32 = Color32::from_rgb(235, 88, 88);
const COLOR_CYAN: Color32 = Color32::from_rgb(72, 206, 240);
const COLOR_INDIGO: Color32 = Color32::from_rgb(138, 148, 248);
const COLOR_MUTED: Color32 = Color32::from_rgb(156, 168, 186);

/// Lightweight semantic metadata for the currently selected entity (`O(1)` lookup).
#[derive(Clone, Debug, PartialEq)]
pub struct DirectorEntitySummary {
    pub entity_id: u64,
    pub name: String,
    pub role: String,
    pub slot_id: String,
    pub archetype_id: String,
    pub volume_id: Option<String>,
    pub human_locked: bool,
    pub transform_locked: bool,
    pub instance_locked: bool,
    pub unreviewed: bool,
    pub position: [f32; 3],
    /// `[yaw, pitch, roll]` degrees (`glam::EulerRot::YXZ`).
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    pub config_refs: Vec<String>,
}

/// Read-only view borrowed from [`ProjectRuntime`] (and optional [`EditorSceneIndex`]) for a single UI frame.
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
    pub config_owner_counts: BTreeMap<String, (usize, String)>,
    pub player_config_refs: Vec<String>,
    pub player_dash_cd: Option<(f32, f32)>,
    pub board_entries: &'a [FoldedBoardEntry],
    pub scene_index: Option<&'a EditorSceneIndex>,
    pub net_telemetry: Option<&'a TopologyTelemetry>,
    pub mesh_inspector: Option<&'a MeshZoneInspectorSnapshot>,
}

impl<'a> DirectorViewSnapshot<'a> {
    fn extract_selected_summary(
        runtime: &ProjectRuntime,
        selected_entity_id: Option<u64>,
    ) -> Option<DirectorEntitySummary> {
        let raw_id = selected_entity_id?;
        let eid = EntityId::upgrade_legacy_v1_raw(raw_id);
        if !runtime.world.is_alive(eid) {
            return None;
        }
        let canonical_raw = eid.raw();
        let meta = runtime.world.get_semantic_meta(eid);
        let arch = runtime.world.get_archetype_instance(eid);
        let tf = runtime.world.get_local_transform(eid);
        let pos = tf
            .map(|t| t.position.to_array())
            .unwrap_or([0.0, 0.0, 0.0]);
        let (yaw, pitch, roll) = tf
            .map(|t| t.rotation.to_euler(glam::EulerRot::YXZ))
            .unwrap_or((0.0, 0.0, 0.0));
        let scale = tf.map(|t| t.scale.to_array()).unwrap_or([1.0, 1.0, 1.0]);
        let flags16 = runtime.world.flags_u16(eid);
        let slot_id = meta.map(|m| m.slot_id.clone()).unwrap_or_default();
        let archetype_id = arch
            .and_then(|a| {
                runtime
                    .assets
                    .bundles()
                    .values()
                    .find(|b| ObjectArchetypeId::from_slug(&b.archetype_id) == a.archetype_id)
                    .map(|b| b.archetype_id.clone())
            })
            .or_else(|| {
                slot_id
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            })
            .unwrap_or_default();

        Some(DirectorEntitySummary {
            entity_id: canonical_raw,
            name: meta
                .map(|m| m.name.clone())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| format!("Entity #{}", eid.index())),
            role: meta
                .map(|m| m.role.clone())
                .unwrap_or_else(|| "Environment".to_string()),
            slot_id,
            archetype_id,
            volume_id: meta.and_then(|m| m.volume_id.clone()),
            human_locked: runtime.world.is_human_locked(eid),
            transform_locked: (flags16 & FLAG16_TRANSFORM_LOCKED) != 0,
            instance_locked: (flags16 & FLAG16_INSTANCE_LOCKED) != 0,
            unreviewed: runtime.world.is_unreviewed(eid),
            position: pos,
            rotation_deg: [yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees()],
            scale,
            config_refs: meta.map(|m| m.config_refs.clone()).unwrap_or_default(),
        })
    }

    /// Zero-scan `O(1)` snapshot builder backed by [`EditorSceneIndex`] (`<= 0.01 ms` even at `1,000,000` entities!).
    pub fn from_runtime_indexed(
        runtime: &'a ProjectRuntime,
        scene_index: &'a EditorSceneIndex,
        board_entries: &'a [FoldedBoardEntry],
        selected_entity_id: Option<u64>,
        fps: f32,
        render_stats: RenderStats,
    ) -> Self {
        Self {
            selected_entity: Self::extract_selected_summary(runtime, selected_entity_id),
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
            dispatcher_enabled: false,
            config_owner_counts: scene_index.config_owner_counts.clone(),
            player_config_refs: scene_index.player_config_refs.clone(),
            player_dash_cd: None,
            board_entries,
            scene_index: Some(scene_index),
            net_telemetry: None,
            mesh_inspector: None,
        }
    }

    /// Builds a zero-disk-I/O [`DirectorViewSnapshot`] directly from a live [`ProjectRuntime`].
    pub fn from_runtime(
        runtime: &'a ProjectRuntime,
        selected_entity_id: Option<u64>,
        fps: f32,
        render_stats: RenderStats,
        dispatcher_enabled: bool,
    ) -> Self {
        let selected_entity = Self::extract_selected_summary(runtime, selected_entity_id);

        let mut config_owner_counts: BTreeMap<String, (usize, String)> = BTreeMap::new();
        let mut player_config_refs: Vec<String> = Vec::new();
        // Guard against accidental unindexed O(N) scans on 100k–1M+ worlds!
        if runtime.world.entity_count() <= 4_096 {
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
            board_entries: &[],
            scene_index: None,
            net_telemetry: None,
            mesh_inspector: None,
        }
    }

    pub fn with_player_dash_cd(mut self, cd: Option<(f32, f32)>) -> Self {
        self.player_dash_cd = cd;
        self
    }

    pub fn with_board_entries(mut self, entries: &'a [FoldedBoardEntry]) -> Self {
        self.board_entries = entries;
        self
    }

    pub fn with_scene_index(mut self, index: &'a EditorSceneIndex) -> Self {
        self.scene_index = Some(index);
        self
    }

    pub fn with_net_telemetry(mut self, tel: Option<&'a TopologyTelemetry>) -> Self {
        self.net_telemetry = tel;
        self
    }

    pub fn with_mesh_inspector(mut self, mesh: Option<&'a MeshZoneInspectorSnapshot>) -> Self {
        self.mesh_inspector = mesh;
        self
    }

    pub fn with_volume_brief(
        mut self,
        volume_id: impl Into<String>,
        brief: impl Into<String>,
    ) -> Self {
        self.volume_briefs.insert(volume_id.into(), brief.into());
        self
    }

    pub fn load_volume_brief_from_disk(mut self, project_root: &Path, volume_id: &str) -> Self {
        if let Some(vol) = self.volumes.get(volume_id) {
            if let Some(brief) = load_volume_brief(project_root, vol) {
                self.volume_briefs.insert(volume_id.to_string(), brief);
            }
        }
        self
    }
}

/// Renders the complete `sag-director` v2.0 Studio HUD for the current frame and returns
/// all user-triggered [`DirectorAction`]s for `sag-app` to execute.
pub fn draw_director_ui(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
) -> Vec<DirectorAction> {
    let mut actions = Vec::new();

    state.sync_dock_from_flags();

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
            // Fullscreen viewport during single-window Playtest
            let screen = ctx.screen_rect();
            let ppp = ctx.pixels_per_point().max(0.1);
            state.main_viewport_rect = Some(ViewportRect {
                x: (screen.min.x.max(0.0) * ppp).round() as u32,
                y: (screen.min.y.max(0.0) * ppp).round() as u32,
                width: (screen.width().max(1.0) * ppp).round() as u32,
                height: (screen.height().max(1.0) * ppp).round() as u32,
            });
            draw_playtest_corner_badge(ctx, state, snap, unreviewed_batches_count, &mut actions);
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

            if state.show_timeline {
                draw_timeline_scrubber(ctx, state, snap, &mut actions);
            }

            // Central `egui_dock` workspace with transparent `MainViewport` scissor hole!
            let work_bounds = ctx.available_rect();
            egui::CentralPanel::default()
                .frame(egui::Frame::none())
                .show(ctx, |ui| {
                    let mut dock_style = DockStyle::from_egui(ui.style().as_ref());
                    dock_style.main_surface_border_stroke = Stroke::NONE;
                    dock_style.tab.tab_body.inner_margin = egui::Margin::same(6.0);

                    //Temporarily move dock_state out to pass `state` mutably into `StudioTabViewer` cleanly.
                    let mut dock_state = std::mem::replace(
                        &mut state.dock.dock_state,
                        egui_dock::DockState::new(Vec::new()),
                    );
                    {
                        let mut viewer = StudioTabViewer {
                            state,
                            snap,
                            actions: &mut actions,
                        };
                        DockArea::new(&mut dock_state)
                            .id(egui::Id::new("sag_studio_dock_area"))
                            .style(dock_style)
                            .window_bounds(work_bounds)
                            .show_leaf_collapse_buttons(false)
                            .show_leaf_close_all_buttons(false)
                            .show_inside(ui, &mut viewer);
                    }
                    state.dock.dock_state = dock_state;
                    state.sync_flags_from_dock();
                });
        }
    }

    if state.show_palette {
        draw_palette_modal(ctx, state, snap, &mut actions);
    }

    if state.show_config_drawer {
        draw_config_tuning_drawer(ctx, state, snap, &mut actions);
    }

    if state.mode.is_playtest() && state.show_mesh_inspector {
        let mut open = state.show_mesh_inspector;
        egui::Window::new("Server Mesh & Net Telemetry (F4)")
            .open(&mut open)
            .anchor(Align2::RIGHT_TOP, [-12.0, 48.0])
            .default_width(360.0)
            .resizable(true)
            .show(ctx, |ui| {
                draw_server_mesh_pro_dock(ui, snap);
            });
        state.show_mesh_inspector = open;
    }

    if state.show_controls_help {
        draw_controls_help_overlay(ctx, state);
    }

    draw_toast_notification(ctx, state);

    // Flush any pending drag commit if pointer button was just released anywhere in the UI.
    if state.undo_stack.is_dragging() && ctx.input(|i| !i.pointer.any_down()) {
        let _ = state.undo_stack.end_drag();
    }

    actions
}

struct StudioTabViewer<'s, 'a> {
    state: &'s mut DirectorState,
    snap: &'s DirectorViewSnapshot<'a>,
    actions: &'s mut Vec<DirectorAction>,
}

impl TabViewer for StudioTabViewer<'_, '_> {
    type Tab = DockTab;

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn clear_background(&self, tab: &Self::Tab) -> bool {
        *tab != DockTab::MainViewport
    }

    fn closeable(&mut self, tab: &mut Self::Tab) -> bool {
        *tab != DockTab::MainViewport
    }

    fn allowed_in_windows(&self, tab: &mut Self::Tab) -> bool {
        *tab != DockTab::MainViewport
    }

    fn scroll_bars(&self, tab: &Self::Tab) -> [bool; 2] {
        if *tab == DockTab::MainViewport || *tab == DockTab::SceneFilter {
            [false, false]
        } else {
            [false, true]
        }
    }

    fn on_close(&mut self, tab: &mut Self::Tab) -> bool {
        match tab {
            DockTab::MainViewport => false,
            DockTab::VolumesPanel => {
                self.state.show_volume_panel = false;
                self.state.selected_volume = None;
                true
            }
            DockTab::ChangeLedger => {
                self.state.show_change_panel = false;
                true
            }
            DockTab::RevisersPanel => {
                self.state.show_revisers_panel = false;
                true
            }
            DockTab::EngineMessageBoard => {
                self.state.show_board_panel = false;
                true
            }
            DockTab::TransformPanel => {
                self.state.transform_mode = TransformMode::Off;
                true
            }
            _ => true,
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            DockTab::MainViewport => {
                let rect = ui.max_rect();
                let ppp = ui.ctx().pixels_per_point().max(0.1);
                self.state.main_viewport_rect = Some(ViewportRect {
                    x: (rect.min.x.max(0.0) * ppp).round() as u32,
                    y: (rect.min.y.max(0.0) * ppp).round() as u32,
                    width: (rect.width().max(1.0) * ppp).round() as u32,
                    height: (rect.height().max(1.0) * ppp).round() as u32,
                });

                // Render compact Mild Object Identity chip overlaid at top-left of MainViewport
                if let Some(ref entity) = self.snap.selected_entity {
                    draw_mild_object_identity_chip(
                        ui.ctx(),
                        rect,
                        self.state,
                        self.snap,
                        entity,
                        self.actions,
                    );
                }
            }
            DockTab::TransformPanel => {
                draw_transform_dock_tab(ui, self.state, self.snap, self.actions);
            }
            DockTab::EngineMessageBoard => {
                draw_message_board_dock_tab(ui, self.state, self.snap, self.actions);
            }
            DockTab::ObjectEditorPreview { archetype_id } => {
                let arch = archetype_id.clone();
                draw_object_editor_dock_tab(ui, self.state, self.snap, &arch, self.actions);
            }
            DockTab::VolumesPanel => {
                draw_volume_dock_tab(ui, self.state, self.snap, self.actions);
            }
            DockTab::RevisersPanel => {
                draw_revisers_dock_tab(ui, self.state, self.snap, self.actions);
            }
            DockTab::ChangeLedger => {
                draw_change_ledger_dock_tab(ui, self.state, self.snap, self.actions);
            }
            DockTab::SceneFilter => {
                draw_scene_filter_pro_dock(ui, self.state, self.snap, self.actions);
            }
            DockTab::WorldCellMinimap => {
                draw_world_cell_minimap_pro_dock(ui, self.snap, self.actions);
            }
            DockTab::ServerMeshInspector => {
                draw_server_mesh_pro_dock(ui, self.snap);
            }
            DockTab::TerrainBrush => {
                draw_terrain_brush_pro_dock(ui, self.state, self.actions);
            }
        }
    }
}

fn draw_playtest_corner_badge(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    unreviewed_batches: usize,
    actions: &mut Vec<DirectorAction>,
) {
    egui::Area::new(egui::Id::new("sag_playtest_corner_badge"))
        .anchor(Align2::LEFT_TOP, [12.0, 12.0])
        .show(ctx, |ui| {
            egui::Frame::window(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(14, 18, 26, 214))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("PLAYTEST (PIE)")
                                .strong()
                                .color(COLOR_EMERALD)
                                .size(12.0),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(format!("{:.0} FPS | T{}", snap.fps, snap.current_tick))
                                .monospace()
                                .size(12.0),
                        );
                        if state.pie_config.player_count > 1 {
                            ui.separator();
                            for p in 0..state.pie_config.player_count {
                                if ui
                                    .selectable_label(
                                        state.pie_focused_instance == p,
                                        format!("Audio P{}", p + 1),
                                    )
                                    .clicked()
                                {
                                    state.pie_focused_instance = p;
                                    actions.push(DirectorAction::SetPieAudioFocus(p));
                                }
                            }
                        }
                        ui.separator();
                        ui.label(
                            RichText::new("Shift+F1: Cursor | Shift+Esc: Stop | F2: Tuning | F4: Net/Mesh")
                                .color(COLOR_MUTED)
                                .size(11.5),
                        );
                        if ui.small_button("Stop PIE").clicked() {
                            state.pie_running = false;
                            state.pie_cursor_grabbed = false;
                            state.mode = BridgeMode::Designer;
                            actions.push(DirectorAction::StopPie);
                        }
                        if ui
                            .selectable_label(
                                state.show_controls_help,
                                RichText::new("Controls (H)").size(11.5),
                            )
                            .clicked()
                        {
                            state.toggle_controls_help();
                        }
                        if unreviewed_batches > 0 {
                            ui.separator();
                            let label = format!("{unreviewed_batches} Unreviewed AI");
                            if ui
                                .button(RichText::new(label).color(COLOR_AMBER).strong().size(11.5))
                                .clicked()
                            {
                                state.mode = BridgeMode::Designer;
                                state.toggle_change_panel();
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
                .fill(Color32::from_rgba_unmultiplied(15, 19, 27, 240)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Projects")
                    .on_hover_text("Return to Startup Project Launcher")
                    .clicked()
                {
                    actions.push(DirectorAction::ReturnToLauncher);
                }

                ui.separator();

                // Open Engine for Connect toggle + status pill (`TDD-002` / `TDD-003`)
                let (conn_label, conn_color) = if !state.connect_open {
                    ("Connect: Closed".to_string(), COLOR_MUTED)
                } else if let Some(ref agent) = state.connected_agent {
                    (format!("Connected ({agent})"), COLOR_EMERALD)
                } else {
                    ("Connect: Listening".to_string(), COLOR_CYAN)
                };
                if ui
                    .selectable_label(
                        state.connect_open,
                        RichText::new(conn_label).color(conn_color).strong(),
                    )
                    .on_hover_text("Toggle opt-in Open Engine for Connect loopback bus (127.0.0.1)")
                    .clicked()
                {
                    state.connect_open = !state.connect_open;
                    actions.push(DirectorAction::SetConnectOpen(state.connect_open));
                }
                if state.connect_open
                    && ui
                        .small_button("Copy Attach Cmd")
                        .on_hover_text("Copy `sag connect` command with ephemeral session token")
                        .clicked()
                {
                    actions.push(DirectorAction::CopyConnectCommand);
                }

                ui.separator();

                // 3D Gizmo Mode buttons (`Q` / `W` / `E` / `R`)
                for mode in [
                    TransformMode::Off,
                    TransformMode::Move,
                    TransformMode::Rotate,
                    TransformMode::Scale,
                ] {
                    if ui
                        .selectable_label(state.transform_mode == mode, mode.label())
                        .clicked()
                    {
                        state.set_transform_mode(mode);
                    }
                }

                ui.separator();

                // Multi-PIE Launch Controls (`F5` / `Shift+F5` / `Stop`)
                if !state.pie_running {
                    if ui
                        .button(RichText::new("Play (F5)").color(COLOR_EMERALD).strong())
                        .on_hover_text("Fork CoW PIE world at PlayerStart (EditorAuthored stays untouched)")
                        .clicked()
                    {
                        let cfg = state.prepare_pie_launch(PieSpawnOrigin::PlayerStart);
                        actions.push(DirectorAction::LaunchPie(cfg));
                    }
                    if ui
                        .small_button("Play Here")
                        .on_hover_text("Fork CoW PIE at current camera look target (Shift+F5)")
                        .clicked()
                    {
                        let cfg = state.prepare_pie_launch(PieSpawnOrigin::CameraHere);
                        actions.push(DirectorAction::LaunchPie(cfg));
                    }
                } else if ui
                    .button(RichText::new("Stop PIE").color(COLOR_RED).strong())
                    .clicked()
                {
                    state.pie_running = false;
                    state.mode = BridgeMode::Designer;
                    actions.push(DirectorAction::StopPie);
                }

                egui::ComboBox::from_id_salt("sag_pie_players_combo")
                    .width(52.0)
                    .selected_text(format!("{}P", state.pie_config.player_count))
                    .show_ui(ui, |ui| {
                        for n in 1..=4_u8 {
                            ui.selectable_value(&mut state.pie_config.player_count, n, format!("{n}P"));
                        }
                    });
                egui::ComboBox::from_id_salt("sag_pie_net_combo")
                    .width(104.0)
                    .selected_text(match state.pie_config.net_mode {
                        PieNetMode::Standalone => "Standalone".to_string(),
                        PieNetMode::ListenServer => "ListenSrv".to_string(),
                        PieNetMode::DedicatedServer => "Dedicated".to_string(),
                        PieNetMode::LocalMesh { nodes } => format!("Mesh ({nodes}N)"),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.pie_config.net_mode,
                            PieNetMode::Standalone,
                            "Standalone",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_mode,
                            PieNetMode::ListenServer,
                            "ListenServer",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_mode,
                            PieNetMode::DedicatedServer,
                            "DedicatedServer",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_mode,
                            PieNetMode::LocalMesh { nodes: 2 },
                            "LocalMesh (2 Nodes)",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_mode,
                            PieNetMode::LocalMesh { nodes: 4 },
                            "LocalMesh (4 Nodes)",
                        );
                    });
                egui::ComboBox::from_id_salt("sag_pie_net_emul_combo")
                    .width(86.0)
                    .selected_text(match state.pie_config.net_emulation {
                        None => "0ms Local",
                        Some(SyntheticNetProfile::Lan2ms) => "LAN 2ms",
                        Some(SyntheticNetProfile::GoodWifi45ms) => "WiFi 45ms",
                        Some(SyntheticNetProfile::Lossy4G120ms) => "4G 120ms",
                        Some(SyntheticNetProfile::Custom { .. }) => "Custom",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.pie_config.net_emulation,
                            None,
                            "Instant (0ms)",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_emulation,
                            Some(SyntheticNetProfile::Lan2ms),
                            "LAN (2ms)",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_emulation,
                            Some(SyntheticNetProfile::GoodWifi45ms),
                            "Good WiFi (45ms)",
                        );
                        ui.selectable_value(
                            &mut state.pie_config.net_emulation,
                            Some(SyntheticNetProfile::Lossy4G120ms),
                            "Lossy 4G (120ms, 5%)",
                        );
                    });

                ui.separator();

                // Click-selection mode: [Smart | Objects | Volumes]
                ui.label(RichText::new("Select:").color(COLOR_MUTED).size(11.5));
                for mode in [SelectMode::Smart, SelectMode::Objects, SelectMode::Volumes] {
                    if ui
                        .selectable_label(state.select_mode == mode, mode.label())
                        .clicked()
                    {
                        state.select_mode = mode;
                    }
                }

                ui.separator();

                // Summonable Studio Docks
                if ui
                    .selectable_label(
                        state.show_board_panel,
                        RichText::new(format!("Board ({})", snap.board_entries.len()))
                            .color(COLOR_INDIGO)
                            .strong(),
                    )
                    .clicked()
                {
                    state.toggle_board_panel();
                }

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
                    state.toggle_revisers_panel();
                }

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
                    state.toggle_change_panel();
                }

                if ui
                    .selectable_label(state.show_volume_panel, "+ Volume")
                    .clicked()
                {
                    state.toggle_volume_panel();
                }

                if ui
                    .selectable_label(state.show_timeline, "Timeline")
                    .clicked()
                {
                    state.toggle_timeline();
                }

                ui.menu_button("Pro Docks", |ui| {
                    for pro in [
                        DockTab::SceneFilter,
                        DockTab::WorldCellMinimap,
                        DockTab::ServerMeshInspector,
                        DockTab::TerrainBrush,
                    ] {
                        let open = state.dock.has_tab(&pro);
                        if ui.selectable_label(open, pro.title()).clicked() {
                            state.dock.toggle_tab(pro);
                            ui.close_menu();
                        }
                    }
                    ui.separator();
                    if ui.button("Reset Dock Layout").clicked() {
                        state.dock.reset_default_layout();
                        state.show_volume_panel = false;
                        state.show_change_panel = false;
                        state.show_revisers_panel = false;
                        state.show_board_panel = false;
                        state.transform_mode = TransformMode::Off;
                        actions.push(DirectorAction::ResetDockLayout);
                        ui.close_menu();
                    }
                });

                if ui
                    .selectable_label(state.show_palette, "Search (Ctrl+K)")
                    .clicked()
                {
                    state.toggle_palette();
                }

                if ui
                    .selectable_label(state.show_config_drawer, "Tuning (F2)")
                    .clicked()
                {
                    state.toggle_config_drawer();
                }

                if ui
                    .selectable_label(state.show_controls_help, "Controls (H)")
                    .clicked()
                {
                    state.toggle_controls_help();
                }

                if ui.button("Capture Vision").clicked() {
                    actions.push(DirectorAction::RequestVisionCapture);
                    state.push_toast("Captured Agent Vision passes", 3.0);
                }

                ui.separator();
                ui.checkbox(&mut state.layers.volumes, "Volumes");
                ui.checkbox(&mut state.layers.change_glow, "Glow");

                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "{:.0} FPS | {} draws | {} ents | T{}",
                        snap.fps,
                        snap.render_stats.draw_calls,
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
                }
            });
        });
}

/// Compact **Mild Object Identity** floating chip inside `MainViewport` (`TDD-003` §1 & §3):
/// **NO** raw transform sliders here — transform editing lives exclusively in the transient
/// `DockTab::TransformPanel` mounted when `W` / `E` / `R` is active!
fn draw_mild_object_identity_chip(
    ctx: &egui::Context,
    viewport_rect: egui::Rect,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    entity: &DirectorEntitySummary,
    actions: &mut Vec<DirectorAction>,
) {
    let pos = egui::pos2(viewport_rect.min.x + 12.0, viewport_rect.min.y + 12.0);
    egui::Area::new(egui::Id::new("sag_mild_object_identity_chip"))
        .fixed_pos(pos)
        .constrain_to(viewport_rect)
        .show(ctx, |ui| {
            egui::Frame::window(&ctx.style())
                .fill(Color32::from_rgba_unmultiplied(16, 20, 30, 228))
                .show(ui, |ui| {
                    ui.set_max_width(330.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&entity.name).strong().size(14.5));
                        ui.label(
                            RichText::new(format!("[{}]", entity.role))
                                .color(COLOR_CYAN)
                                .size(11.5),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("x").clicked() {
                                state.select_entity(None);
                            }
                            ui.label(
                                RichText::new(format!("id:{}", entity.entity_id))
                                    .monospace()
                                    .color(COLOR_MUTED)
                                    .size(10.5),
                            );
                        });
                    });

                    // Quick Action Pill Row (`Open in Object Editor`, `Move (W)`, `Drop to Floor`)
                    ui.horizontal_wrapped(|ui| {
                        if !entity.archetype_id.is_empty()
                            && ui.small_button("Edit Object").clicked()
                        {
                            let arch = entity.archetype_id.clone();
                            state.preview_dirty = true;
                            state.dock.open_or_focus_tab(DockTab::ObjectEditorPreview {
                                archetype_id: arch.clone(),
                            });
                            actions.push(DirectorAction::OpenObjectEditor { archetype_id: arch });
                        }
                        if ui.small_button("Move (W)").clicked() {
                            state.set_transform_mode(TransformMode::Move);
                        }
                        if ui
                            .small_button("Drop to Floor")
                            .on_hover_text("Raycast downward & align bottom of AABB to surface")
                            .clicked()
                        {
                            actions.push(DirectorAction::DropEntityToFloor(entity.entity_id));
                        }
                        if let Some(ref vol_id) = entity.volume_id {
                            if ui.link(vol_id).clicked() {
                                state.select_volume(Some(vol_id.clone()));
                            }
                        }
                    });

                    // Granular v2.0 Locks (`TransformLock` vs `InstanceLock` + `HumanLocked`)
                    ui.horizontal_wrapped(|ui| {
                        let mut tf_lock = entity.transform_locked || entity.human_locked;
                        if ui.checkbox(&mut tf_lock, "TransformLock").changed() {
                            actions.push(DirectorAction::SetEntityLocks {
                                entity_id: entity.entity_id,
                                transform_locked: Some(tf_lock),
                                instance_locked: None,
                            });
                            actions.push(DirectorAction::ToggleHumanLock {
                                entity_id: entity.entity_id,
                                locked: tf_lock,
                            });
                        }
                        let mut inst_lock = entity.instance_locked;
                        if ui.checkbox(&mut inst_lock, "InstanceLock").changed() {
                            actions.push(DirectorAction::SetEntityLocks {
                                entity_id: entity.entity_id,
                                transform_locked: None,
                                instance_locked: Some(inst_lock),
                            });
                        }
                    });

                    // Asset Contract Validation Badge (if any mismatch or slot attached)
                    if state.layers.asset_slots && !entity.slot_id.is_empty() {
                        if let Some(mesh) = snap.assets.get_mesh(&entity.slot_id) {
                            let (source_label, source_color) = match &mesh.source {
                                AssetSource::ProceduralProxy => {
                                    ("Procedural Proxy".to_string(), COLOR_MUTED)
                                }
                                AssetSource::AiPlaceholder(p) => {
                                    (format!("AI Placeholder ({})", p.display()), COLOR_INDIGO)
                                }
                                AssetSource::HumanOverride(p) => {
                                    (format!("Human Override ({})", p.display()), COLOR_EMERALD)
                                }
                            };
                            ui.label(RichText::new(source_label).color(source_color).size(11.0));
                        }
                        if let Some(report) = snap.assets.get_report(&entity.slot_id) {
                            if !report.valid {
                                ui.label(
                                    RichText::new(format!(
                                        "Contract Mismatch ({:.1}% dev, {} issue(s))",
                                        report.bounds_deviation_pct,
                                        report.issues.len()
                                    ))
                                    .color(COLOR_AMBER)
                                    .strong()
                                    .size(11.0),
                                );
                                for issue in report.issues.iter().take(2) {
                                    let c = match issue.severity {
                                        IssueSeverity::Error => COLOR_RED,
                                        IssueSeverity::Warning => COLOR_AMBER,
                                        IssueSeverity::Info => COLOR_MUTED,
                                    };
                                    ui.label(
                                        RichText::new(format!("• {}", issue.message))
                                            .color(c)
                                            .size(10.5),
                                    );
                                }
                                if ui.small_button("Auto-Fit Slot Override").clicked() {
                                    actions.push(DirectorAction::AutoFitSlotOverride(
                                        entity.slot_id.clone(),
                                    ));
                                }
                            }
                        }
                    }

                    if !entity.config_refs.is_empty() {
                        egui::CollapsingHeader::new(
                            RichText::new("Shared Configs").size(11.5).strong(),
                        )
                        .id_salt(("sag_mild_cfg", entity.entity_id))
                        .default_open(false)
                        .show(ui, |ui| {
                            draw_attached_configs_section(ui, snap, entity, actions);
                        });
                    }

                    // Compact Reviser Note Composer
                    ui.separator();
                    ui.add(
                        egui::TextEdit::multiline(&mut state.note_draft)
                            .hint_text("Note for AI Agent...")
                            .desired_rows(2)
                            .desired_width(f32::INFINITY),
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
                            state.push_toast(format!("Saved Reviser on {}", entity.name), 3.0);
                        }
                        if ui
                            .add_enabled(can_submit, egui::Button::new("Send to Agent Now"))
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
                            state.push_toast(
                                format!("Posted Reviser on {} to Message Board", entity.name),
                                3.5,
                            );
                        }
                    });
                });
        });
}

/// Transient `DockTab::TransformPanel` mounted **only** when `TransformMode != Off` (`W` / `E` / `R`).
fn draw_transform_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.transform_space, TransformSpace::World, "World");
        ui.selectable_value(&mut state.transform_space, TransformSpace::Local, "Local");
        ui.separator();
        ui.checkbox(&mut state.gizmo_snap.enabled, "Snap");
        if state.gizmo_snap.enabled {
            ui.add(
                egui::DragValue::new(&mut state.gizmo_snap.translate_snap_m)
                    .speed(0.05)
                    .range(0.05..=10.0)
                    .suffix("m"),
            );
        }
    });
    ui.separator();

    let Some(ref entity) = snap.selected_entity else {
        ui.label(
            RichText::new("Select an object in the viewport to manipulate its transform.")
                .color(COLOR_MUTED),
        );
        return;
    };

    let before_rec = TransformRecord {
        position: entity.position,
        rotation_ypr_deg: entity.rotation_deg,
        scale: entity.scale,
    };
    let mut pos = entity.position;
    let mut rot = entity.rotation_deg;
    let mut scale = entity.scale;
    let mut changed = false;

    ui.label(RichText::new(&entity.name).strong());
    ui.horizontal(|ui| {
        ui.label("Pos:");
        for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
            changed |= ui
                .add(egui::DragValue::new(&mut pos[i]).speed(0.05).prefix(*p))
                .changed();
        }
    });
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

    ui.horizontal(|ui| {
        if ui
            .button("Drop to Floor")
            .on_hover_text("Raycast downward against PhysicsWorld & align AABB bottom")
            .clicked()
        {
            actions.push(DirectorAction::DropEntityToFloor(entity.entity_id));
        }
        if ui.button("Exit Transform (Q)").clicked() {
            state.set_transform_mode(TransformMode::Off);
        }
    });
    ui.checkbox(
        &mut state.auto_lock_on_manual_edit,
        "Auto-Pin (TransformLock) on Edit",
    );

    if changed {
        if state.gizmo_snap.enabled {
            let snapped = state
                .gizmo_snap
                .snap_translate(glam::Vec3::from_array(pos));
            pos = snapped.to_array();
            rot[0] = state.gizmo_snap.snap_angle_deg(rot[0]);
        }
        let after_rec = TransformRecord {
            position: pos,
            rotation_ypr_deg: rot,
            scale,
        };
        state.undo_stack.begin_or_update_drag(
            vec![entity.entity_id],
            vec![before_rec],
            vec![after_rec],
        );
        actions.push(DirectorAction::SetEntityTransform {
            entity_id: entity.entity_id,
            position: pos,
            rotation_deg: rot,
            scale,
            auto_lock: state.auto_lock_on_manual_edit,
        });
    }
}

/// Shared `.sag/board.jsonl` Engine Message Board Dock (`TDD-002` / `TDD-003`).
fn draw_message_board_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(
        RichText::new("Append-Only Engine Message Board (.sag/board.jsonl)")
            .strong()
            .color(COLOR_INDIGO),
    );
    ui.label(
        RichText::new("External CLI agents (Claude Code, Codex, Gemini, Cursor) read & post here.")
            .color(COLOR_MUTED)
            .size(11.0),
    );
    ui.separator();

    // LevelBlockoutPrompt composer
    ui.add(
        egui::TextEdit::multiline(&mut state.board_prompt_draft)
            .hint_text("Post a LevelBlockoutPrompt for your connected CLI agent...")
            .desired_rows(2)
            .desired_width(f32::INFINITY),
    );
    let can_post = !state.board_prompt_draft.trim().is_empty();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(can_post, egui::Button::new("Post Prompt to Board"))
            .clicked()
        {
            let md = state.board_prompt_draft.trim().to_string();
            let vols = state.selected_volume.iter().cloned().collect();
            actions.push(DirectorAction::PostBoardPrompt {
                prompt_markdown: md,
                volume_ids: vols,
            });
            state.board_prompt_draft.clear();
        }
    });
    ui.separator();

    if snap.board_entries.is_empty() {
        ui.label(RichText::new("No messages in .sag/board.jsonl yet.").color(COLOR_MUTED));
        return;
    }

    egui::ScrollArea::vertical()
        .id_salt("sag_board_entries_scroll")
        .show(ui, |ui| {
            for entry in snap.board_entries.iter().rev() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("#{} {}", entry.seq, entry.author.label()))
                                .monospace()
                                .strong()
                                .color(COLOR_CYAN),
                        );
                        if !entry.acked_by.is_empty() {
                            ui.label(RichText::new("ACK").color(COLOR_EMERALD).size(10.5));
                        } else if ui.small_button("Ack").clicked() {
                            actions.push(DirectorAction::AcknowledgeBoardSeqs(vec![entry.seq]));
                        }
                    });
                    match &entry.payload {
                        BoardMessage::LevelBlockoutPrompt {
                            prompt_markdown, ..
                        } => {
                            ui.label(RichText::new("[Blockout Prompt]").color(COLOR_INDIGO).size(11.0));
                            ui.label(prompt_markdown);
                        }
                        BoardMessage::ReviserNotification {
                            reviser_id,
                            action,
                            summary,
                            ..
                        } => {
                            ui.label(
                                RichText::new(format!("[Reviser {reviser_id} {action:?}] {summary}"))
                                    .color(COLOR_CYAN),
                            );
                        }
                        BoardMessage::ObjectComponentRequest {
                            archetype_id,
                            description,
                            ..
                        } => {
                            ui.label(
                                RichText::new(format!("[Component Req: {archetype_id}]"))
                                    .color(COLOR_AMBER)
                                    .size(11.0),
                            );
                            ui.label(description);
                        }
                        BoardMessage::VolumeUpdated {
                            volume_id,
                            change_kind,
                            bounds_summary,
                        } => {
                            ui.label(format!("[Volume {volume_id} {change_kind:?}] {bounds_summary}"));
                        }
                        BoardMessage::AgentStatus {
                            agent_id,
                            state: work_state,
                            summary,
                            ..
                        } => {
                            ui.label(
                                RichText::new(format!("[{agent_id} {work_state:?}] {summary}"))
                                    .color(COLOR_CYAN),
                            );
                        }
                        BoardMessage::BatchCommitted {
                            batch_id,
                            entities_changed,
                            summary,
                            ..
                        } => {
                            ui.label(
                                RichText::new(format!(
                                    "Batch #{batch_id} ({entities_changed} ents): {summary}"
                                ))
                                .color(COLOR_EMERALD),
                            );
                            let review_state = snap
                                .ledger
                                .iter()
                                .find(|e| e.batch_id == *batch_id)
                                .map(|e| e.review_state);
                            match review_state {
                                Some(ReviewState::Unreviewed) => {
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Acknowledge").clicked() {
                                            actions.push(DirectorAction::AcknowledgeBatch(*batch_id));
                                            if entry.acked_by.is_empty() {
                                                actions.push(DirectorAction::AcknowledgeBoardSeqs(
                                                    vec![entry.seq],
                                                ));
                                            }
                                        }
                                        if ui.small_button("Revert").clicked() {
                                            actions.push(DirectorAction::RevertBatch(*batch_id));
                                        }
                                    });
                                }
                                Some(ReviewState::Acknowledged) => {
                                    ui.label(
                                        RichText::new("ACKNOWLEDGED")
                                            .color(COLOR_EMERALD)
                                            .size(10.5),
                                    );
                                }
                                Some(ReviewState::Reverted) => {
                                    ui.label(
                                        RichText::new("REVERTED").color(COLOR_MUTED).size(10.5),
                                    );
                                }
                                None => {}
                            }
                        }
                        BoardMessage::VerificationReport {
                            passed,
                            world_ticks,
                            ..
                        } => {
                            let c = if *passed { COLOR_EMERALD } else { COLOR_RED };
                            ui.label(
                                RichText::new(format!(
                                    "[Verify: {} ({world_ticks} ticks)]",
                                    if *passed { "PASS" } else { "FAIL" }
                                ))
                                .color(c),
                            );
                        }
                        BoardMessage::BoardAck { target_seqs, .. } => {
                            ui.label(
                                RichText::new(format!("Acked {:?}", target_seqs))
                                    .color(COLOR_MUTED)
                                    .size(10.5),
                            );
                        }
                    }
                });
                ui.add_space(3.0);
            }
        });
}

/// Isolated Dirty-Only Studio 3-Point Lit `ObjectEditorPreview` Dock (`TDD-003` §3).
fn draw_object_editor_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    archetype_id: &str,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(
        RichText::new(format!("Object Archetype: {archetype_id}"))
            .strong()
            .color(COLOR_CYAN)
            .size(14.0),
    );

    // Dirty-only Studio 3-point lit preview canvas (`<= 768x768`, 0.00 ms GPU when idle!)
    let side = ui.available_width().clamp(160.0, 320.0);
    if let Some(tex_id) = state.preview_texture_id {
        let resp = ui.add(
            egui::Image::new(egui::load::SizedTexture::new(tex_id, [side, side]))
                .sense(egui::Sense::drag()),
        );
        if resp.dragged() {
            let d = resp.drag_delta();
            state.preview_orbit_yaw += d.x * 0.6;
            state.preview_orbit_pitch = (state.preview_orbit_pitch + d.y * 0.4).clamp(-80.0, 80.0);
            state.preview_dirty = true;
        }
    } else {
        egui::Frame::canvas(ui.style()).show(ui, |ui| {
            ui.set_min_size(egui::vec2(side, 140.0));
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("Studio 3-Point Preview (768×768 Offscreen)")
                        .color(COLOR_MUTED)
                        .size(11.5),
                );
            });
        });
    }

    ui.horizontal(|ui| {
        if ui
            .add(
                egui::DragValue::new(&mut state.preview_orbit_yaw)
                    .speed(1.0)
                    .prefix("Yaw:")
                    .suffix("°"),
            )
            .changed()
        {
            state.preview_dirty = true;
        }
        if ui
            .add(
                egui::DragValue::new(&mut state.preview_zoom)
                    .speed(0.02)
                    .range(0.3..=3.5)
                    .prefix("Zoom:"),
            )
            .changed()
        {
            state.preview_dirty = true;
        }
    });

    if let Some(bundle) = snap.assets.get_bundle(archetype_id) {
        ui.separator();
        ui.label(format!(
            "Role: {:?} | Override: {:?}",
            bundle.semantic_role, bundle.override_policy
        ));
        ui.label(format!(
            "Bounds: min {:?} .. max {:?}",
            bundle.bounds_local.min, bundle.bounds_local.max
        ));
        ui.label(format!(
            "Sockets: {} | Audio Slots: {} | Configs: {:?}",
            bundle.sockets.len(),
            bundle.assets.audio.len(),
            bundle.config_refs
        ));
    }

    ui.separator();
    ui.label(RichText::new("Request Component / Behavior via Board").strong());
    ui.add(
        egui::TextEdit::multiline(&mut state.comp_req_draft)
            .hint_text("Describe desired Blueprint / Wasm component behavior for CLI agent...")
            .desired_rows(2)
            .desired_width(f32::INFINITY),
    );
    if ui
        .add_enabled(
            !state.comp_req_draft.trim().is_empty(),
            egui::Button::new("Request Component on Board"),
        )
        .clicked()
    {
        actions.push(DirectorAction::RequestObjectComponent {
            archetype_id: archetype_id.to_string(),
            description: state.comp_req_draft.trim().to_string(),
        });
        state.comp_req_draft.clear();
    }
}

/// Virtualized `1,000,000`-Entity `SceneFilter` Pro Dock (`<= 0.15 ms` via `show_rows`, `TDD-003` §5).
fn draw_scene_filter_pro_dock(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    ui.horizontal(|ui| {
        ui.label("Filter:");
        if ui
            .add(
                egui::TextEdit::singleline(&mut state.scene_filter_query)
                    .hint_text("Filter 1M entities / scatter groups...")
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            actions.push(DirectorAction::SetSceneFilterQuery(
                state.scene_filter_query.clone(),
            ));
        }
    });
    ui.separator();

    let Some(index) = snap.scene_index else {
        ui.label(
            RichText::new(format!("{} entities in world.", snap.entity_count)).color(COLOR_MUTED),
        );
        return;
    };

    let rows = index.visible_rows();
    egui::ScrollArea::vertical()
        .id_salt("sag_virtualized_scene_filter_scroll")
        .auto_shrink([false, false])
        .show_rows(ui, 22.0, rows.len(), |ui, row_range| {
            for idx in row_range {
                match &rows[idx] {
                    VisibleSceneRow::ArchetypeGroup {
                        group_key,
                        display_name,
                        expanded,
                        sample_entity_id,
                        ..
                    } => {
                        ui.horizontal(|ui| {
                            let arrow = if *expanded { "▼" } else { "▶" };
                            if ui.small_button(arrow).clicked() {
                                actions
                                    .push(DirectorAction::ToggleSceneGroupExpand(group_key.clone()));
                            }
                            if ui
                                .selectable_label(false, RichText::new(display_name).strong())
                                .clicked()
                            {
                                state.select_entity(Some(*sample_entity_id));
                            }
                        });
                    }
                    VisibleSceneRow::EntityRow {
                        entity_id,
                        name,
                        role,
                        locked,
                        ..
                    } => {
                        let is_sel = state.selected_entity == Some(*entity_id);
                        let label = if *locked {
                            format!("  🔒 {name} [{role}]")
                        } else {
                            format!("  • {name} [{role}]")
                        };
                        if ui.selectable_label(is_sel, label).clicked() {
                            state.select_entity(Some(*entity_id));
                        }
                    }
                }
            }
        });
}

/// Interactive `256m` `WorldCell` Streaming Minimap Pro Dock.
fn draw_world_cell_minimap_pro_dock(
    ui: &mut egui::Ui,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(
        RichText::new("256m WorldCell Streaming Map")
            .strong()
            .color(COLOR_CYAN),
    );
    let Some(index) = snap.scene_index else {
        ui.label(RichText::new("Scene index not attached.").color(COLOR_MUTED));
        return;
    };
    ui.label(
        RichText::new(format!("Active cells: {}", index.cell_counts.len()))
            .color(COLOR_MUTED)
            .size(11.5),
    );
    ui.separator();
    for (&cell, &cnt) in &index.cell_counts {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Cell ({}, {}, {}): {cnt} ents", cell[0], cell[1], cell[2]))
                    .monospace(),
            );
            if ui.small_button("Teleport").clicked() {
                actions.push(DirectorAction::TeleportCamera([
                    cell[0] as f32 * 256.0 + 128.0,
                    12.0,
                    cell[2] as f32 * 256.0 + 128.0,
                ]));
            }
        });
    }
}

/// `sag-net-mesh` Zone, `256m` Ghost Halo, & Live Replication Telemetry Inspector (`F4`, `TDD-006` §6).
fn draw_server_mesh_pro_dock(ui: &mut egui::Ui, snap: &DirectorViewSnapshot<'_>) {
    ui.label(
        RichText::new("Dynamic Server Mesh & Net Inspector (F4)")
            .strong()
            .color(COLOR_INDIGO),
    );
    ui.label(
        RichText::new("Base Tile: 256m | Hot-Split: 64m | Hysteresis: 8.0m | Ghost Halo: 256m")
            .monospace()
            .color(COLOR_MUTED)
            .size(10.5),
    );
    ui.separator();

    if let Some(tel) = snap.net_telemetry {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(&tel.topology_name).strong().color(COLOR_CYAN));
            ui.label(
                RichText::new(format!(
                    "| Peers: {} | Rep: {} ({} dorm)",
                    tel.connected_peers, tel.replicated_entities, tel.dormant_entities
                ))
                .monospace()
                .size(11.0),
            );
        });
        ui.label(
            RichText::new(format!(
                "Down: {:.2} KB/s (Peak {:.2} KB/s) | Up: {:.2} KB/s | Swaps: {}",
                tel.downstream_kbps_per_client,
                tel.peak_downstream_kbps,
                tel.upstream_kbps_per_client,
                tel.possession_swaps_completed
            ))
            .monospace()
            .color(if tel.peak_downstream_kbps <= 48.0 {
                COLOR_EMERALD
            } else {
                COLOR_AMBER
            })
            .size(11.0),
        );
        ui.separator();
    }

    if let Some(mesh) = snap.mesh_inspector {
        ui.label(
            RichText::new(format!(
                "Nodes: {} | Clients: {} | 256m Cells: {} | 64m Splits: {} | Halo Proxies: {}",
                mesh.total_nodes,
                mesh.connected_clients,
                mesh.active_256m_cells,
                mesh.active_64m_hot_splits,
                mesh.ghost_halo_proxies
            ))
            .monospace()
            .size(11.0),
        );
        ui.label(
            RichText::new(format!(
                "Fenced Handoffs: {} (max {}t) | Stale Epoch Rejects: {} | {:.2} KB/s",
                mesh.total_fenced_handoffs,
                mesh.max_handoff_ticks,
                mesh.rejected_stale_epoch_ops,
                mesh.downstream_kbps
            ))
            .monospace()
            .color(COLOR_EMERALD)
            .size(11.0),
        );
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("sag_mesh_zones_scroll")
            .max_height(240.0)
            .show(ui, |ui| {
                for z in &mesh.zones {
                    let sub_lbl = match z.sub_octant_64m {
                        Some([sx, sy, sz]) => format!("64m[{sx},{sy},{sz}]"),
                        None => "256m".to_string(),
                    };
                    let col = if z.sub_octant_64m.is_some() {
                        COLOR_AMBER
                    } else {
                        COLOR_CYAN
                    };
                    ui.label(
                        RichText::new(format!(
                            "Cell({},{},{}) {} -> Node {} | Ep {} | {} ents | {} halo | {:.2}ms",
                            z.cell[0],
                            z.cell[1],
                            z.cell[2],
                            sub_lbl,
                            z.owner_node,
                            z.epoch,
                            z.entity_count,
                            z.halo_proxy_count,
                            z.cell_cpu_ms
                        ))
                        .color(col)
                        .monospace()
                        .size(11.0),
                    );
                }
            });
        return;
    }

    if let Some(index) = snap.scene_index {
        for (&cell, &cnt) in &index.cell_counts {
            let hot = cnt > 800;
            let c = if hot { COLOR_AMBER } else { COLOR_EMERALD };
            ui.label(
                RichText::new(format!(
                    "Zone ({},{}) — {} ents [{}]",
                    cell[0],
                    cell[2],
                    cnt,
                    if hot {
                        "64m Sub-Split Candidate"
                    } else {
                        "Nominal 256m"
                    }
                ))
                .color(c)
                .monospace()
                .size(11.5),
            );
        }
    }
}

/// GPU/CPU Clipmap Terrain & Foliage Brush Pro Dock (`TDD-007`).
fn draw_terrain_brush_pro_dock(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    actions: &mut Vec<DirectorAction>,
) {
    ui.label(
        RichText::new("Terrain & Foliage Brush")
            .strong()
            .color(COLOR_EMERALD),
    );
    ui.horizontal_wrapped(|ui| {
        for (op, label) in [
            (TerrainBusOpKind::RaiseLower, "Raise / Lower"),
            (TerrainBusOpKind::Smooth, "Smooth"),
            (TerrainBusOpKind::Flatten, "Flatten"),
            (TerrainBusOpKind::PaintSplatLayer, "Paint Splat"),
            (TerrainBusOpKind::PaintFoliageDensity, "Foliage"),
        ] {
            ui.selectable_value(&mut state.terrain_brush_op, op, label);
        }
    });
    ui.add(egui::Slider::new(&mut state.terrain_brush_radius, 1.0..=64.0).text("Radius (m)"));
    ui.add(egui::Slider::new(&mut state.terrain_brush_strength, -10.0..=10.0).text("Strength"));
    if state.terrain_brush_op == TerrainBusOpKind::PaintSplatLayer {
        let max_layer = (sag_terrain::MAX_SPLAT_LAYERS as u8).saturating_sub(1);
        ui.add(egui::Slider::new(&mut state.terrain_splat_layer, 0..=max_layer).text("PBR Layer"));
        let palette = sag_terrain::default_alpine_splat_palette();
        let active_idx = (state.terrain_splat_layer as usize).min(palette.len() - 1);
        ui.label(
            RichText::new(format!("Layer {}: {}", active_idx, palette[active_idx].name))
                .size(11.0)
                .color(COLOR_MUTED),
        );
    }
    if let Some(look) = state.camera_look_target {
        if ui.button("Stamp Brush at Look Target").clicked() {
            actions.push(DirectorAction::ApplyTerrainBrush {
                center_xz: [look[0], look[2]],
                radius_m: state.terrain_brush_radius,
                strength: state.terrain_brush_strength,
                op: state.terrain_brush_op,
                splat_layer: state.terrain_splat_layer,
            });
        }
    }
}

/// `< 0.50 ms` `Ctrl+K` Trigram Semantic & Archetype Search Palette Modal (`TDD-003` §3 & §5).
fn draw_palette_modal(
    ctx: &egui::Context,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let mut open = state.show_palette;
    egui::Window::new("Semantic & Archetype Palette (Ctrl+K)")
        .open(&mut open)
        .anchor(Align2::CENTER_TOP, [0.0, 64.0])
        .collapsible(false)
        .resizable(false)
        .default_width(480.0)
        .show(ctx, |ui| {
            let resp = ui.add(
                egui::TextEdit::singleline(&mut state.palette_query)
                    .hint_text("Search ObjectArchetypes, Entities, PlayerStarts, Volumes, Revisers, WorldCells...")
                    .desired_width(f32::INFINITY),
            );
            resp.request_focus();
            ui.separator();

            if let Some(index) = snap.scene_index {
                let hits = index.search_palette(&state.palette_query, 18);
                if hits.is_empty() {
                    ui.label(RichText::new("No matching symbols.").color(COLOR_MUTED));
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("sag_palette_hits_scroll")
                        .max_height(300.0)
                        .show(ui, |ui| {
                            for hit in hits {
                                let label = format!("{}  —  {}", hit.title, hit.subtitle);
                                if ui.selectable_label(false, label).clicked() {
                                    match &hit.kind {
                                        PaletteEntryKind::Archetype { archetype_id, .. } => {
                                            state.preview_dirty = true;
                                            state.dock.open_or_focus_tab(
                                                DockTab::ObjectEditorPreview {
                                                    archetype_id: archetype_id.clone(),
                                                },
                                            );
                                            actions.push(DirectorAction::OpenObjectEditor {
                                                archetype_id: archetype_id.clone(),
                                            });
                                        }
                                        PaletteEntryKind::Entity { entity_id, .. }
                                        | PaletteEntryKind::PlayerStart { entity_id, .. } => {
                                            state.select_entity(Some(*entity_id));
                                            actions.push(DirectorAction::FocusSelection);
                                        }
                                        PaletteEntryKind::Volume { volume_id } => {
                                            state.select_volume(Some(volume_id.clone()));
                                        }
                                        PaletteEntryKind::Reviser { .. } => {
                                            state.show_revisers_panel = true;
                                            state.dock.open_or_focus_tab(DockTab::RevisersPanel);
                                        }
                                        PaletteEntryKind::WorldCell { cell, .. } => {
                                            actions.push(DirectorAction::TeleportCamera([
                                                cell[0] as f32 * 256.0 + 128.0,
                                                12.0,
                                                cell[2] as f32 * 256.0 + 128.0,
                                            ]));
                                        }
                                    }
                                    state.show_palette = false;
                                }
                            }
                        });
                }
            } else {
                ui.label(RichText::new("Scene index warming up...").color(COLOR_MUTED));
            }
        });
    if !open {
        state.show_palette = false;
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

fn draw_attached_configs_section(
    ui: &mut egui::Ui,
    snap: &DirectorViewSnapshot<'_>,
    entity: &DirectorEntitySummary,
    actions: &mut Vec<DirectorAction>,
) {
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

fn draw_volume_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    if ui
        .add(
            egui::Button::new(
                RichText::new("+ Place Volume Here")
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(Color32::from_rgb(36, 114, 194)),
        )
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

    ui.label(
        RichText::new(format!("Project Volumes ({})", snap.volumes.len()))
            .strong()
            .size(12.5),
    );
    if snap.volumes.is_empty() {
        ui.label(RichText::new("No volumes authored yet.").color(COLOR_MUTED));
    } else {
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
    }

    if let Some(sel_id) = state.selected_volume.clone() {
        if let Some(vol) = snap.volumes.get(&sel_id) {
            ui.separator();
            ui.label(RichText::new(&vol.name).strong().color(COLOR_CYAN));
            draw_selected_volume_editor(ui, state, snap, vol, actions);
            ui.horizontal(|ui| {
                if ui.small_button("Delete Volume").clicked() {
                    actions.push(DirectorAction::DeleteVolume(sel_id.clone()));
                    state.selected_volume = None;
                    state.edit_volume_loaded_id = None;
                }
                if ui.small_button("Load into Form").clicked() {
                    let brief = snap.volume_briefs.get(&sel_id).map(String::as_str);
                    state.load_volume_into_draft(vol, brief);
                }
            });
        }
    }

    ui.separator();
    ui.label(RichText::new("Author OrientedBox Volume").strong().size(12.5));
    ui.horizontal(|ui| {
        ui.label("Name:");
        ui.add(
            egui::TextEdit::singleline(&mut state.new_volume_name)
                .hint_text("e.g. Sunken Courtyard"),
        );
    });
    ui.horizontal(|ui| {
        ui.label("Center:");
        for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
            ui.add(
                egui::DragValue::new(&mut state.new_volume_center[i])
                    .speed(0.25)
                    .prefix(*p),
            );
        }
    });
    ui.horizontal(|ui| {
        ui.label("Half-Ext:");
        for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
            ui.add(
                egui::DragValue::new(&mut state.new_volume_half_extents[i])
                    .speed(0.25)
                    .range(0.25..=250.0)
                    .prefix(*p),
            );
        }
    });
    ui.horizontal(|ui| {
        ui.label("Yaw:");
        ui.add(
            egui::DragValue::new(&mut state.new_volume_yaw_deg)
                .speed(1.0)
                .suffix("°"),
        );
    });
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
}

fn draw_change_ledger_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut state.change_panel_unreviewed_only, "Unreviewed Only");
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
        .filter(|e| !state.change_panel_unreviewed_only || e.review_state == ReviewState::Unreviewed)
        .collect();

    if entries.is_empty() {
        ui.label(RichText::new("No matching batches in Change-Ledger.").color(COLOR_MUTED));
        return;
    }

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
                    ui.label(RichText::new(format!("Batch #{}", entry.batch_id)).strong());
                    ui.label(RichText::new(badge_text).color(badge_color).strong().size(10.5));
                    ui.label(RichText::new(&entry.actor_label).color(COLOR_CYAN).size(11.0));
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
                    });
                }
                if entry.review_state == ReviewState::Unreviewed {
                    ui.horizontal(|ui| {
                        if ui.button("Acknowledge").clicked() {
                            actions.push(DirectorAction::AcknowledgeBatch(entry.batch_id));
                        }
                        if ui.button("Revert Batch").clicked() {
                            actions.push(DirectorAction::RevertBatch(entry.batch_id));
                        }
                    });
                }
            });
        ui.add_space(4.0);
    }
}

fn draw_revisers_dock_tab(
    ui: &mut egui::Ui,
    state: &mut DirectorState,
    snap: &DirectorViewSnapshot<'_>,
    actions: &mut Vec<DirectorAction>,
) {
    let tickets: Vec<&ReviserTicket> = snap.revisers.values().collect();
    let resolved_count = tickets
        .iter()
        .filter(|t| t.status == ReviserStatus::Resolved)
        .count();

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!("{} ticket(s)", tickets.len()))
                .color(COLOR_MUTED)
                .size(11.0),
        );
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

    if tickets.is_empty() {
        ui.label(RichText::new("No Revisers.").color(COLOR_MUTED));
        return;
    }

    for ticket in tickets {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&ticket.id).monospace().strong());
                ui.label(
                    RichText::new(format!("{:?}", ticket.status))
                        .color(reviser_status_color(ticket.status))
                        .size(11.0),
                );
            });
            match &ticket.target {
                ReviserTarget::Entity(id) => {
                    if ui.link(format!("Entity #{id}")).clicked() {
                        state.select_entity(Some(*id));
                    }
                }
                ReviserTarget::Archetype { archetype_id, slot } => {
                    ui.label(
                        RichText::new(format!("Archetype {archetype_id} ({slot:?})"))
                            .monospace()
                            .size(11.0),
                    );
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
                        RichText::new(format!("Point ({:.1}, {:.1}, {:.1})", p[0], p[1], p[2]))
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
                if ticket.status != ReviserStatus::Resolved && ui.small_button("Resolve").clicked()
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
                if ui
                    .add(
                        egui::Slider::new(&mut idx, 0..=max_idx)
                            .show_value(false)
                            .text(tick_label),
                    )
                    .changed()
                {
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

                    for (doc_name, doc) in &other_docs {
                        draw_config_doc_header(ui, doc_name, doc, snap, false, actions);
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
            if def.value != def.default_value && ui.small_button("Reset").clicked() {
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
                    _ => ui.add(egui::DragValue::new(&mut val).speed(0.05)).changed(),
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
                    for (i, p) in ["X:", "Y:", "Z:"].iter().enumerate() {
                        changed |= ui
                            .add(egui::DragValue::new(&mut arr[i]).speed(0.1).prefix(*p))
                            .changed();
                    }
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

fn draw_controls_help_overlay(ctx: &egui::Context, state: &mut DirectorState) {
    let mut open = state.show_controls_help;
    egui::Window::new("Viewport Controls (H)")
        .open(&mut open)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .default_width(490.0)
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
                "Global & PIE Shortcuts",
                COLOR_INDIGO,
                &[
                    ("F5 / Shift+F5", "Launch CoW Play-In-Editor (Start / Play Here)"),
                    ("Shift+F1", "Release mouse cursor while keeping PIE alive"),
                    ("Shift+Esc", "Stop PIE & restore EditorAuthored world"),
                    ("Ctrl+K", "Open < 0.50ms Trigram Semantic & Archetype Palette"),
                    ("Ctrl+Z / Ctrl+Y", "Undo / Redo (256-step O(delta) ring)"),
                    ("F2", "Toggle Live Playtest Config Tuning drawer"),
                    ("F4", "Toggle Server Mesh & Net Telemetry Inspector"),
                ],
            );

            ui.add_space(6.0);
            draw_controls_section(
                ui,
                "sag_controls_designer_grid",
                "Viewport Browse (Editor Mode)",
                COLOR_CYAN,
                &[
                    ("RMB + W A S D E Q", "Free-fly camera (RMB-gated)"),
                    ("W / E / R (no RMB)", "3D Gizmo: Move / Rotate / Scale"),
                    ("Q / Esc", "Exit Transform Mode first, then clear selection"),
                    ("F", "Focus camera on active selection"),
                    ("B / C / V", "Toggle Message Board / Change-Ledger / Volumes dock"),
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
        state.toggle_change_panel();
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
