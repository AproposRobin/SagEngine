//! Local UI state, mode switching, dock synchronization, keyboard shortcuts, and semantic
//! actions emitted by the `sag-director` v2.0 Viewport Information Bridge (`TDD-003`).

use sag_bus::{
    ChangeLedgerEntry, InformativeVolume, ReviewState, ReviserTarget, TerrainBusOpKind,
    VolumeConstraints, VolumeShape,
};
use sag_config::ConfigValue;
use sag_render::{GizmoAxisId, ViewportRect};
use sag_world::{PieLaunchConfig, PieSpawnOrigin};
use serde::{Deserialize, Serialize};
use winit::keyboard::KeyCode;

use crate::dock::{DockTab, StudioDockWorkspace};
use crate::gizmo::{GizmoSnapConfig, TransformMode, TransformSpace};
use crate::undo::{EditorDelta, TransformRecord, UndoStack};

/// Active viewport interaction mode (`ViewportBrowse` = `BridgeMode::Designer` default at `Tick 0`,
/// `Playtest` = active CoW Play-In-Editor session).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default, Serialize, Deserialize)]
pub enum BridgeMode {
    /// Live CoW Play-In-Editor session with possessed `PlayerController` -> `Pawn`, minimal HUD badge,
    /// `Shift+F1` cursor release, and `F2` live tuning drawer.
    Playtest,
    /// Paused (`Tick 0`) free-fly spatial direction bridge with `>= 75%` clear `MainViewport`,
    /// `RMB`-gated fly-camera, `W/E/R/Q` 3D Gizmos, and summonable Studio Docks.
    #[default]
    Designer,
}

impl BridgeMode {
    /// Alias matching `TDD-003` §3 (`ViewportBrowse`).
    pub const VIEWPORT_BROWSE: Self = Self::Designer;

    /// Toggles between [`BridgeMode::Playtest`] and [`BridgeMode::Designer`].
    #[inline]
    pub fn toggle(&mut self) {
        *self = match *self {
            Self::Playtest => Self::Designer,
            Self::Designer => Self::Playtest,
        };
    }

    #[inline]
    pub fn is_playtest(self) -> bool {
        self == Self::Playtest
    }

    #[inline]
    pub fn is_designer(self) -> bool {
        self == Self::Designer
    }

    #[inline]
    pub fn is_viewport_browse(self) -> bool {
        self == Self::Designer
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Playtest => "Playtest (PIE)",
            Self::Designer => "Viewport Browse",
        }
    }
}

/// What a left-click in the Bridge Designer viewport selects.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum SelectMode {
    /// Prefer gizmo -> objects -> oriented volumes.
    #[default]
    Smart,
    /// Only pick scene objects.
    Objects,
    /// Only pick informative volumes via analytical ray-OBB cast.
    Volumes,
}

impl SelectMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Smart => "Smart",
            Self::Objects => "Objects",
            Self::Volumes => "Volumes",
        }
    }
}

/// Per-layer spatial overlay visibility toggles in Bridge Designer mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LayerVisibility {
    pub volumes: bool,
    pub revisers: bool,
    pub change_glow: bool,
    pub asset_slots: bool,
}

impl Default for LayerVisibility {
    fn default() -> Self {
        Self {
            volumes: true,
            revisers: true,
            change_glow: true,
            asset_slots: true,
        }
    }
}

/// Structured command emitted by `sag-director` UI interactions for `sag-app` to execute
/// cleanly against `ProjectRuntime` / `WorldManager` / `BusDaemon`.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
pub enum DirectorAction {
    /// Create or update an [`InformativeVolume`] alongside its Markdown `brief.md`.
    CreateVolume(InformativeVolume, String),
    /// Create a persistent [`sag_bus::ReviserTicket`] pinned to an entity, volume, slot, or point.
    CreateReviser {
        target: ReviserTarget,
        message: String,
        allow_lock_override: bool,
        dispatch_now: bool,
    },
    /// Acknowledge an unreviewed AI `ChangeLedgerEntry` batch, clearing `FLAG_UNREVIEWED`.
    AcknowledgeBatch(u64),
    /// Revert an AI `ChangeLedgerEntry` batch via CoW snapshot rollback.
    RevertBatch(u64),
    /// Pin or unpin `FLAG_HUMAN_LOCKED` on a live entity.
    ToggleHumanLock { entity_id: u64, locked: bool },
    /// Granular v2.0 `TransformLock` vs `InstanceLock` toggle (`TDD-003` §3).
    SetEntityLocks {
        entity_id: u64,
        transform_locked: Option<bool>,
        instance_locked: Option<bool>,
    },
    /// Apply a live human-tuned gameplay config value (stamping `human_tuned = true`).
    SetHumanConfig {
        config: String,
        field: String,
        value: ConfigValue,
    },
    /// Scrub the read-only CoW timeline view (`None` returns to live simulation head).
    SeekTimelineTick(Option<u64>),
    /// Permanently roll back the live persistent world to the selected snapshot tick.
    RevertToTick(u64),
    /// Trigger an offscreen Agent Vision capture pass (`rgb`, `depth`, `semantic_id`, `navmesh_wireframe`).
    RequestVisionCapture,
    /// Auto-fit a mismatched human `.glb` art override to its `AssetSlot` / `ObjectArchetype` bounds.
    AutoFitSlotOverride(String),
    /// Stop the current project session and return to the Startup Project Launcher screen.
    ReturnToLauncher,
    /// Mark a Reviser ticket `Resolved`.
    ResolveReviser(String),
    /// Remove a Reviser ticket from memory and disk.
    DeleteReviser(String),
    /// Remove every `Resolved` Reviser ticket.
    ClearResolvedRevisers,
    /// Drop a new volume where the camera is looking (snapped to floor).
    PlaceVolumeHere { name: String, brief: String },
    /// Live-update an existing volume (and its Markdown brief) in memory + disk.
    UpdateVolume(InformativeVolume, String),
    /// Delete a volume by canonical ID.
    DeleteVolume(String),
    /// Human move/rotate/resize of an entity. `rotation_deg` is `[yaw, pitch, roll]`
    /// (glam `EulerRot::YXZ` order). `auto_lock` pins `TransformLock` / `HumanLocked`.
    SetEntityTransform {
        entity_id: u64,
        position: [f32; 3],
        rotation_deg: [f32; 3],
        scale: [f32; 3],
        auto_lock: bool,
    },
    /// Raycast + AABB-bottom **Drop to Floor** (`TDD-003` §1 & §6).
    DropEntityToFloor(u64),
    /// Frame active selection (`F` shortcut).
    FocusSelection,
    /// Apply a popped `Ctrl+Z` / `Ctrl+Y` [`EditorDelta`] from [`UndoStack`].
    ApplyUndoDelta(EditorDelta),
    /// Toggle opt-in **Open Engine for Connect** loopback daemon (`TDD-002` §3.1).
    SetConnectOpen(bool),
    /// Copy `sag connect` attach command + ephemeral token to OS clipboard.
    CopyConnectCommand,
    /// Append a `LevelBlockoutPrompt` message to `.sag/board.jsonl`.
    PostBoardPrompt {
        prompt_markdown: String,
        volume_ids: Vec<String>,
    },
    /// Append an immutable `BoardAck` folding `acknowledged_seqs` in `.sag/board.jsonl`.
    AcknowledgeBoardSeqs(Vec<u64>),
    /// Append an `ObjectComponentRequest` to `.sag/board.jsonl` from the Object Editor.
    RequestObjectComponent {
        archetype_id: String,
        description: String,
    },
    /// Open `DockTab::ObjectEditorPreview` for `archetype_id` and mark preview dirty.
    OpenObjectEditor { archetype_id: String },
    /// Fork `EditorAuthored` into CoW `Pie*` instance(s) and start simulation (`F5` / `Shift+F5`).
    LaunchPie(PieLaunchConfig),
    /// Stop all active `Pie*` forks and restore `EditorAuthored` untouched (`Shift+Esc`).
    StopPie,
    /// Release grabbed mouse cursor during active PIE (`Shift+F1`) while keeping simulation alive.
    ReleasePieCursor,
    /// Route `MultiPieAudioFocusRouter` solo focus to `instance_index` (`0..player_count`).
    SetPieAudioFocus(u8),
    /// Teleport free-fly camera to a world-space point (e.g., from `WorldCellMinimap` or `Ctrl+K`).
    TeleportCamera([f32; 3]),
    /// Expand/collapse a folded scatter group in `EditorSceneIndex`.
    ToggleSceneGroupExpand(String),
    /// Update search query on `EditorSceneIndex`.
    SetSceneFilterQuery(String),
    /// Apply a GPU/CPU terrain sculpt or splat paint stroke (`DockTab::TerrainBrush`).
    ApplyTerrainBrush {
        center_xz: [f32; 2],
        radius_m: f32,
        strength: f32,
        op: TerrainBusOpKind,
        splat_layer: u8,
    },
    /// Reset `StudioDockWorkspace` back to the clean `>= 75%` `MainViewport` layout.
    ResetDockLayout,
}

/// Complete client-side UI state for the `sag-director` v2.0 Viewport Information Bridge.
#[derive(Clone, Debug)]
pub struct DirectorState {
    pub mode: BridgeMode,
    pub dock: StudioDockWorkspace,
    /// Physical-pixel bounds of `DockTab::MainViewport` reported each frame for scissor & picking.
    pub main_viewport_rect: Option<ViewportRect>,

    // Open-for-Connect status (`TDD-002` / `TDD-003`)
    pub connect_open: bool,
    pub connected_agent: Option<String>,
    pub daemon_addr_display: Option<String>,
    pub session_token_preview: Option<String>,
    pub agent_busy: bool,
    pub agent_status_text: Option<String>,

    // Panel / overlay flags (synchronized bidirectionally with `StudioDockWorkspace`)
    pub show_config_drawer: bool,
    pub show_change_panel: bool,
    pub show_volume_panel: bool,
    pub show_revisers_panel: bool,
    pub show_board_panel: bool,
    pub show_mesh_inspector: bool,
    pub show_timeline: bool,
    pub show_controls_help: bool,
    pub show_palette: bool,
    pub palette_query: String,
    pub scene_filter_query: String,
    pub change_panel_unreviewed_only: bool,
    pub layers: LayerVisibility,

    // Selection, 3D Gizmos & Undo/Redo
    pub select_mode: SelectMode,
    pub selected_entity: Option<u64>,
    pub multi_selection: Vec<u64>,
    pub selected_volume: Option<String>,
    pub transform_mode: TransformMode,
    pub transform_space: TransformSpace,
    pub gizmo_snap: GizmoSnapConfig,
    pub active_gizmo_axis: GizmoAxisId,
    pub gizmo_drag_accum_delta_px: [f32; 2],
    pub gizmo_drag_pivot_initial: Option<TransformRecord>,
    pub gizmo_drag_initial: Vec<(u64, TransformRecord)>,
    pub auto_lock_on_manual_edit: bool,
    pub rmb_camera_held: bool,
    pub undo_stack: UndoStack,

    // Authoring drafts (Revisers, Volumes, Message Board, Object Editor)
    pub note_draft: String,
    pub allow_lock_override_draft: bool,
    pub board_prompt_draft: String,
    pub comp_req_draft: String,
    pub new_volume_name: String,
    pub new_volume_brief: String,
    pub new_volume_center: [f32; 3],
    pub new_volume_half_extents: [f32; 3],
    pub new_volume_yaw_deg: f32,
    pub new_volume_clearance_min_m: f32,
    pub new_volume_max_jump_gap_m: f32,
    pub new_volume_max_dynamic_entities: u32,
    pub new_volume_role_tags: String,
    pub edit_volume_loaded_id: Option<String>,
    pub edit_volume_name: String,
    pub edit_volume_brief: String,

    // Dirty-only Object Editor Preview state (`<= 1024x1024`)
    pub preview_orbit_yaw: f32,
    pub preview_orbit_pitch: f32,
    pub preview_zoom: f32,
    pub preview_texture_id: Option<egui::TextureId>,
    pub preview_dirty: bool,

    // Multi-PIE & CoW Timeline
    pub pie_config: PieLaunchConfig,
    pub pie_running: bool,
    pub pie_cursor_grabbed: bool,
    pub pie_focused_instance: u8,
    pub timeline_tick: Option<u64>,
    pub camera_look_target: Option<[f32; 3]>,

    // Terrain Brush Pro Dock
    pub terrain_brush_op: TerrainBusOpKind,
    pub terrain_brush_radius: f32,
    pub terrain_brush_strength: f32,
    pub terrain_splat_layer: u8,
    pub terrain_foliage_archetype: String,

    // Toast & Ledger observation
    pub toast_message: Option<(String, f32)>,
    pub last_seen_batch_id: u64,
}

impl Default for DirectorState {
    fn default() -> Self {
        Self {
            mode: BridgeMode::Designer,
            dock: StudioDockWorkspace::new_default(),
            main_viewport_rect: None,
            connect_open: false,
            connected_agent: None,
            daemon_addr_display: None,
            session_token_preview: None,
            agent_busy: false,
            agent_status_text: None,
            show_config_drawer: false,
            show_change_panel: false,
            show_volume_panel: false,
            show_revisers_panel: false,
            show_board_panel: false,
            show_mesh_inspector: false,
            show_timeline: false,
            show_controls_help: false,
            show_palette: false,
            palette_query: String::new(),
            scene_filter_query: String::new(),
            change_panel_unreviewed_only: false,
            layers: LayerVisibility::default(),
            select_mode: SelectMode::Smart,
            selected_entity: None,
            multi_selection: Vec::new(),
            selected_volume: None,
            transform_mode: TransformMode::Off,
            transform_space: TransformSpace::World,
            gizmo_snap: GizmoSnapConfig::default(),
            active_gizmo_axis: GizmoAxisId::None,
            gizmo_drag_accum_delta_px: [0.0, 0.0],
            gizmo_drag_pivot_initial: None,
            gizmo_drag_initial: Vec::new(),
            auto_lock_on_manual_edit: true,
            rmb_camera_held: false,
            undo_stack: UndoStack::new(),
            note_draft: String::new(),
            allow_lock_override_draft: false,
            board_prompt_draft: String::new(),
            comp_req_draft: String::new(),
            new_volume_name: String::new(),
            new_volume_brief: String::new(),
            new_volume_center: [0.0, 2.0, 0.0],
            new_volume_half_extents: [6.0, 3.0, 6.0],
            new_volume_yaw_deg: 0.0,
            new_volume_clearance_min_m: 1.2,
            new_volume_max_jump_gap_m: 3.5,
            new_volume_max_dynamic_entities: 32,
            new_volume_role_tags: "combat_arena".to_string(),
            edit_volume_loaded_id: None,
            edit_volume_name: String::new(),
            edit_volume_brief: String::new(),
            preview_orbit_yaw: 35.0,
            preview_orbit_pitch: 22.0,
            preview_zoom: 1.0,
            preview_texture_id: None,
            preview_dirty: true,
            pie_config: PieLaunchConfig::default(),
            pie_running: false,
            pie_cursor_grabbed: false,
            pie_focused_instance: 0,
            timeline_tick: None,
            camera_look_target: None,
            terrain_brush_op: TerrainBusOpKind::RaiseLower,
            terrain_brush_radius: 6.0,
            terrain_brush_strength: 1.0,
            terrain_splat_layer: 0,
            terrain_foliage_archetype: String::new(),
            toast_message: None,
            last_seen_batch_id: 0,
        }
    }
}

impl DirectorState {
    /// Creates a fresh [`DirectorState`] starting in [`BridgeMode::Designer`] (`ViewportBrowse`, `Tick 0`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Synchronizes panel boolean flags (`show_volume_panel`, `show_change_panel`, `show_revisers_panel`,
    /// `show_board_panel`, and transient `TransformPanel`) into `self.dock`.
    pub fn sync_dock_from_flags(&mut self) {
        let vol_wanted = self.show_volume_panel || self.selected_volume.is_some();
        Self::sync_one_tab(&mut self.dock, DockTab::VolumesPanel, vol_wanted);
        Self::sync_one_tab(&mut self.dock, DockTab::ChangeLedger, self.show_change_panel);
        Self::sync_one_tab(&mut self.dock, DockTab::RevisersPanel, self.show_revisers_panel);
        Self::sync_one_tab(&mut self.dock, DockTab::EngineMessageBoard, self.show_board_panel);
        Self::sync_one_tab(&mut self.dock, DockTab::ServerMeshInspector, self.show_mesh_inspector);
        self.dock
            .sync_transient_transform_tab(self.transform_mode.is_active());
    }

    /// Synchronizes boolean panel flags from `self.dock`'s open tabs (used after loading `dock_layout.ron`
    /// and after `egui_dock` renders so closing a tab's `X` button updates the toggle flag!).
    pub fn sync_flags_from_dock(&mut self) {
        self.show_volume_panel = self.dock.has_tab(&DockTab::VolumesPanel);
        self.show_change_panel = self.dock.has_tab(&DockTab::ChangeLedger);
        self.show_revisers_panel = self.dock.has_tab(&DockTab::RevisersPanel);
        self.show_board_panel = self.dock.has_tab(&DockTab::EngineMessageBoard);
        self.show_mesh_inspector = self.dock.has_tab(&DockTab::ServerMeshInspector);
    }

    fn sync_one_tab(dock: &mut StudioDockWorkspace, tab: DockTab, wanted: bool) {
        let open = dock.has_tab(&tab);
        if wanted && !open {
            dock.open_or_focus_tab(tab);
        } else if !wanted && open {
            dock.close_tab(&tab);
        }
    }

    /// Toggles between [`BridgeMode::Playtest`] and [`BridgeMode::Designer`].
    pub fn toggle_mode(&mut self) {
        self.mode.toggle();
    }

    pub fn toggle_config_drawer(&mut self) {
        self.show_config_drawer = !self.show_config_drawer;
    }

    pub fn toggle_change_panel(&mut self) {
        self.show_change_panel = !self.show_change_panel;
        Self::sync_one_tab(&mut self.dock, DockTab::ChangeLedger, self.show_change_panel);
    }

    pub fn toggle_volume_panel(&mut self) {
        self.show_volume_panel = !self.show_volume_panel;
        if !self.show_volume_panel {
            self.selected_volume = None;
        }
        Self::sync_one_tab(&mut self.dock, DockTab::VolumesPanel, self.show_volume_panel);
    }

    pub fn toggle_revisers_panel(&mut self) {
        self.show_revisers_panel = !self.show_revisers_panel;
        Self::sync_one_tab(&mut self.dock, DockTab::RevisersPanel, self.show_revisers_panel);
    }

    pub fn toggle_board_panel(&mut self) {
        self.show_board_panel = !self.show_board_panel;
        Self::sync_one_tab(&mut self.dock, DockTab::EngineMessageBoard, self.show_board_panel);
    }

    /// Toggles `ServerMeshInspector` (`F4`, `TDD-006` §6) in both Designer dock and Playtest overlay!
    pub fn toggle_mesh_inspector(&mut self) {
        self.show_mesh_inspector = !self.show_mesh_inspector;
        Self::sync_one_tab(
            &mut self.dock,
            DockTab::ServerMeshInspector,
            self.show_mesh_inspector,
        );
    }

    pub fn toggle_timeline(&mut self) {
        self.show_timeline = !self.show_timeline;
    }

    pub fn toggle_controls_help(&mut self) {
        self.show_controls_help = !self.show_controls_help;
    }

    pub fn toggle_palette(&mut self) {
        self.show_palette = !self.show_palette;
    }

    /// Clears transient 3D gizmo drag accumulators when pointer is released or TransformMode exits.
    pub fn clear_gizmo_drag(&mut self) {
        self.active_gizmo_axis = GizmoAxisId::None;
        self.gizmo_drag_accum_delta_px = [0.0, 0.0];
        self.gizmo_drag_pivot_initial = None;
        self.gizmo_drag_initial.clear();
    }

    /// Commits any pending two-phase drag, exits `TransformMode`, and transitions into `Playtest`
    /// returning the `PieLaunchConfig` for `DirectorAction::LaunchPie` (`TDD-003` §2 state machine).
    pub fn prepare_pie_launch(&mut self, spawn_origin: PieSpawnOrigin) -> PieLaunchConfig {
        let _ = self.undo_stack.end_drag();
        self.clear_gizmo_drag();
        self.set_transform_mode(TransformMode::Off);
        let mut cfg = self.pie_config.clone();
        cfg.spawn_origin = spawn_origin;
        if spawn_origin == PieSpawnOrigin::CameraHere {
            if let Some(look) = self.camera_look_target {
                cfg.camera_here_pose =
                    Some((glam::Vec3::from_array(look), glam::Quat::IDENTITY));
            }
        }
        self.pie_running = true;
        self.mode = BridgeMode::Playtest;
        cfg
    }

    /// Sets `transform_mode` and immediately mounts or unmounts the transient `TransformPanel` dock tab.
    pub fn set_transform_mode(&mut self, mode: TransformMode) {
        if self.transform_mode != mode {
            self.clear_gizmo_drag();
        }
        self.transform_mode = mode;
        if !mode.is_active() {
            self.active_gizmo_axis = GizmoAxisId::None;
        }
        self.dock.sync_transient_transform_tab(mode.is_active());
    }

    /// Selects an entity by raw `EntityId` (clearing any selected volume when `Some`).
    pub fn select_entity(&mut self, entity_id: Option<u64>) {
        self.selected_entity = entity_id;
        self.multi_selection.clear();
        if let Some(id) = entity_id {
            self.multi_selection.push(id);
            self.selected_volume = None;
        } else {
            self.set_transform_mode(TransformMode::Off);
        }
    }

    /// Toggles multi-selection (`Shift+Click`) for `entity_id`.
    pub fn toggle_multi_select_entity(&mut self, entity_id: u64) {
        if let Some(pos) = self.multi_selection.iter().position(|&x| x == entity_id) {
            self.multi_selection.remove(pos);
            self.selected_entity = self.multi_selection.last().copied();
        } else {
            self.multi_selection.push(entity_id);
            self.selected_entity = Some(entity_id);
            self.selected_volume = None;
        }
    }

    /// Selects an informative volume by canonical ID (clearing any selected entity when `Some`).
    pub fn select_volume(&mut self, volume_id: Option<String>) {
        self.selected_volume = volume_id;
        if self.selected_volume.is_some() {
            self.selected_entity = None;
            self.multi_selection.clear();
            self.show_volume_panel = true;
            self.dock.open_or_focus_tab(DockTab::VolumesPanel);
        }
    }

    pub fn push_toast(&mut self, message: impl Into<String>, duration_secs: f32) {
        self.toast_message = Some((message.into(), duration_secs.max(0.5)));
    }

    pub fn tick_toast(&mut self, dt_secs: f32) {
        if dt_secs <= 0.0 {
            return;
        }
        let clear = if let Some((_, ref mut ttl)) = self.toast_message {
            *ttl -= dt_secs;
            *ttl <= 0.0
        } else {
            false
        };
        if clear {
            self.toast_message = None;
        }
    }

    pub fn observe_ledger_updates(&mut self, ledger: &[ChangeLedgerEntry]) {
        let mut newest_unreviewed: Option<&ChangeLedgerEntry> = None;
        let mut max_seen = self.last_seen_batch_id;

        for entry in ledger {
            if entry.batch_id > max_seen {
                max_seen = entry.batch_id;
                if entry.review_state == ReviewState::Unreviewed {
                    newest_unreviewed = Some(entry);
                }
            }
        }

        self.last_seen_batch_id = max_seen;
        if let Some(entry) = newest_unreviewed {
            let count = entry.affected_entities.len();
            let reviser_tag = match &entry.reviser_id {
                Some(rev) => format!(" ({rev})"),
                None => format!(" (Batch #{})", entry.batch_id),
            };
            self.push_toast(
                format!(
                    "{} updated {} object(s){} — Press C to inspect",
                    entry.actor_label, count, reviser_tag
                ),
                6.0,
            );
        }
    }

    /// Full v2.0 modifier-aware shortcut router (`TDD-003` §3 & §7 Risk #5):
    /// - `RMB` held (`rmb_held == true`) reserves `W/A/S/D/E/Q` exclusively for camera fly-mode!
    /// - Unmodified `W` / `E` / `R` / `Q` (when `!rmb_held`) switches 3D Gizmo modes!
    /// - `Ctrl+K` toggles Trigram Palette; `Ctrl+Z` / `Ctrl+Y` undo/redo; `F5` / `Shift+F5` LaunchPie;
    ///   `Shift+F1` releases PIE cursor; `Shift+Esc` stops PIE!
    pub fn handle_editor_shortcut(
        &mut self,
        key: KeyCode,
        ctrl: bool,
        shift: bool,
        rmb_held: bool,
    ) -> (bool, Option<DirectorAction>) {
        // Modifier combos first
        if ctrl {
            match key {
                KeyCode::KeyK => {
                    self.toggle_palette();
                    return (true, None);
                }
                KeyCode::KeyZ if shift => {
                    if let Some(delta) = self.undo_stack.redo() {
                        return (true, Some(DirectorAction::ApplyUndoDelta(delta)));
                    }
                    return (true, None);
                }
                KeyCode::KeyZ => {
                    if let Some(delta) = self.undo_stack.undo() {
                        return (true, Some(DirectorAction::ApplyUndoDelta(delta)));
                    }
                    return (true, None);
                }
                KeyCode::KeyY => {
                    if let Some(delta) = self.undo_stack.redo() {
                        return (true, Some(DirectorAction::ApplyUndoDelta(delta)));
                    }
                    return (true, None);
                }
                _ => return (false, None),
            }
        }

        if shift {
            match key {
                KeyCode::F1 if self.pie_running || self.mode.is_playtest() => {
                    self.pie_cursor_grabbed = false;
                    return (true, Some(DirectorAction::ReleasePieCursor));
                }
                KeyCode::Escape if self.pie_running || self.mode.is_playtest() => {
                    self.pie_running = false;
                    self.pie_cursor_grabbed = false;
                    self.mode = BridgeMode::Designer;
                    return (true, Some(DirectorAction::StopPie));
                }
                KeyCode::F5 => {
                    let cfg = self.prepare_pie_launch(PieSpawnOrigin::CameraHere);
                    return (true, Some(DirectorAction::LaunchPie(cfg)));
                }
                _ => {}
            }
        }

        if key == KeyCode::F5 {
            let cfg = self.prepare_pie_launch(PieSpawnOrigin::PlayerStart);
            return (true, Some(DirectorAction::LaunchPie(cfg)));
        }

        // `Tab` / `F1` must launch or stop an isolated CoW PIE fork (`DirectorAction::LaunchPie` / `StopPie`)
        // rather than flipping `BridgeMode` directly onto `EditorAuthored` (`TDD-003` §2, `TDD-004` §2)!
        if matches!(key, KeyCode::Tab | KeyCode::F1) {
            if self.pie_running || self.mode.is_playtest() {
                self.pie_running = false;
                self.pie_cursor_grabbed = false;
                self.mode = BridgeMode::Designer;
                return (true, Some(DirectorAction::StopPie));
            } else {
                let cfg = self.prepare_pie_launch(PieSpawnOrigin::PlayerStart);
                return (true, Some(DirectorAction::LaunchPie(cfg)));
            }
        }

        // When RMB is held in Designer mode, W/A/S/D/E/Q belong exclusively to camera fly-mode!
        if rmb_held && self.mode.is_designer() {
            return (false, None);
        }

        if self.mode.is_designer() {
            match key {
                KeyCode::KeyW => {
                    self.set_transform_mode(TransformMode::Move);
                    return (true, None);
                }
                KeyCode::KeyE => {
                    self.set_transform_mode(TransformMode::Rotate);
                    return (true, None);
                }
                KeyCode::KeyR => {
                    self.set_transform_mode(TransformMode::Scale);
                    return (true, None);
                }
                KeyCode::KeyQ => {
                    if self.transform_mode.is_active() {
                        self.set_transform_mode(TransformMode::Off);
                        return (true, None);
                    }
                }
                KeyCode::KeyF => {
                    if self.selected_entity.is_some() || self.selected_volume.is_some() {
                        return (true, Some(DirectorAction::FocusSelection));
                    }
                }
                KeyCode::KeyB => {
                    self.toggle_board_panel();
                    return (true, None);
                }
                _ => {}
            }
        }

        let handled = self.handle_key_shortcut(key);
        (handled, None)
    }

    /// Backwards-compatible unmodified key shortcut handler.
    pub fn handle_key_shortcut(&mut self, key: KeyCode) -> bool {
        match key {
            KeyCode::Tab | KeyCode::F1 => {
                self.toggle_mode();
                true
            }
            KeyCode::F2 => {
                self.toggle_config_drawer();
                true
            }
            KeyCode::F4 => {
                self.toggle_mesh_inspector();
                true
            }
            KeyCode::Slash => {
                self.toggle_board_panel();
                true
            }
            KeyCode::KeyH => {
                self.toggle_controls_help();
                true
            }
            KeyCode::KeyC if self.mode.is_designer() => {
                self.toggle_change_panel();
                true
            }
            KeyCode::KeyV if self.mode.is_designer() => {
                self.toggle_volume_panel();
                true
            }
            KeyCode::Escape => {
                if self.show_palette {
                    self.show_palette = false;
                    true
                } else if self.mode.is_designer() && self.transform_mode.is_active() {
                    // First Esc exits Transform Mode (unmounting TransformPanel) while keeping selection!
                    self.set_transform_mode(TransformMode::Off);
                    true
                } else if self.mode.is_designer()
                    && (self.selected_entity.is_some() || self.selected_volume.is_some())
                {
                    self.select_entity(None);
                    self.selected_volume = None;
                    true
                } else if self.show_controls_help {
                    self.show_controls_help = false;
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Populates the draft volume authoring form from an existing [`InformativeVolume`].
    pub fn load_volume_into_draft(&mut self, volume: &InformativeVolume, brief: Option<&str>) {
        self.new_volume_name = volume.name.clone();
        self.new_volume_brief = brief.unwrap_or_default().to_string();
        match &volume.shape {
            VolumeShape::OrientedBox {
                center,
                half_extents,
                yaw_deg,
            } => {
                self.new_volume_center = *center;
                self.new_volume_half_extents = *half_extents;
                self.new_volume_yaw_deg = *yaw_deg;
            }
            _ => {
                let (min, max) = volume.shape.aabb();
                let center = (min + max) * 0.5;
                let half_extents = ((max - min) * 0.5).max(glam::Vec3::splat(0.5));
                self.new_volume_center = center.to_array();
                self.new_volume_half_extents = half_extents.to_array();
                self.new_volume_yaw_deg = 0.0;
            }
        }
        self.new_volume_clearance_min_m = volume.constraints.traversal_clearance_min_m;
        self.new_volume_max_jump_gap_m = volume.constraints.max_jump_gap_m;
        self.new_volume_max_dynamic_entities = volume.constraints.max_dynamic_entities;
        self.new_volume_role_tags = volume.constraints.role_tags.join(", ");
    }

    /// Builds an [`InformativeVolume`] from the current volume authoring draft fields.
    pub fn build_draft_volume(&self) -> Option<(InformativeVolume, String)> {
        let name = self.new_volume_name.trim();
        if name.is_empty() {
            return None;
        }
        let id = volume_id_from_name(name);
        let role_tags = self
            .new_volume_role_tags
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        let half_extents = [
            self.new_volume_half_extents[0].abs().max(0.25),
            self.new_volume_half_extents[1].abs().max(0.25),
            self.new_volume_half_extents[2].abs().max(0.25),
        ];
        let volume = InformativeVolume {
            id,
            name: name.to_string(),
            shape: VolumeShape::OrientedBox {
                center: self.new_volume_center,
                half_extents,
                yaw_deg: self.new_volume_yaw_deg,
            },
            brief_path: "brief.md".to_string(),
            ref_images: Vec::new(),
            constraints: VolumeConstraints {
                traversal_clearance_min_m: self.new_volume_clearance_min_m.max(0.1),
                max_jump_gap_m: self.new_volume_max_jump_gap_m.max(0.0),
                max_dynamic_entities: self.new_volume_max_dynamic_entities,
                role_tags,
                portals: Vec::new(),
            },
            locked: false,
        };
        Some((volume, self.new_volume_brief.clone()))
    }
}

/// Derives a deterministic canonical volume ID (e.g. `"vol/courtyard_ambush"`) from a display name.
pub fn volume_id_from_name(name: &str) -> String {
    let trimmed = name.trim();
    let stripped = trimmed.strip_prefix("vol/").unwrap_or(trimmed);
    let mut slug = String::with_capacity(stripped.len());
    let mut prev_underscore = false;
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore {
            slug.push('_');
            prev_underscore = true;
        }
    }
    let clean = slug.trim_matches('_');
    if clean.is_empty() {
        "vol/unnamed_volume".to_string()
    } else {
        format!("vol/{clean}")
    }
}
