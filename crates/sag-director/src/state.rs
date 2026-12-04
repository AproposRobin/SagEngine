//! Local UI state, mode switching, layer visibility, and semantic actions emitted by
//! the `sag-director` Viewport Information Bridge.

use sag_bus::{
    AiConnectorConfig, EngineChatMessage, ChangeLedgerEntry, InformativeVolume, ReviewState, ReviserTarget, VolumeConstraints,
    VolumeShape,
};
use sag_config::ConfigValue;
use serde::{Deserialize, Serialize};
use winit::keyboard::KeyCode;

/// Active viewport interaction mode toggled via `Tab` / `F1`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default, Serialize, Deserialize)]
pub enum BridgeMode {
    /// Live playable build with full player controls, minimal HUD badge, and optional `F2` tuning drawer.
    #[default]
    Playtest,
    /// Free-fly spatial direction bridge with Volumes, Object Notes/Revisers, Change-Ledger, and Timeline Scrub.
    Designer,
}

impl BridgeMode {
    /// Toggles between [`BridgeMode::Playtest`] and [`BridgeMode::Designer`].
    #[inline]
    pub fn toggle(&mut self) {
        *self = match *self {
            Self::Playtest => Self::Designer,
            Self::Designer => Self::Playtest,
        };
    }

    /// Returns `true` when in [`BridgeMode::Playtest`].
    #[inline]
    pub fn is_playtest(self) -> bool {
        self == Self::Playtest
    }

    /// Returns `true` when in [`BridgeMode::Designer`].
    #[inline]
    pub fn is_designer(self) -> bool {
        self == Self::Designer
    }

    /// Human-readable label for the top bar and corner HUD badge.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Playtest => "Playtest",
            Self::Designer => "Bridge Designer",
        }
    }
}

/// What a left-click in the Bridge Designer viewport selects.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum SelectMode {
    /// Prefer objects; fall through to volumes when clicking empty space or the floor.
    #[default]
    Smart,
    /// Only pick scene objects.
    Objects,
    /// Only pick informative volumes via ray cast.
    Volumes,
}

impl SelectMode {
    /// Human-readable label for the top-bar selector pill.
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
/// cleanly against `ProjectRuntime` / `BusDaemon`.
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
    /// Auto-fit a mismatched human `.glb` art override to its `AssetSlot` contract bounds.
    AutoFitSlotOverride(String),
    /// Dispatch an existing open Reviser ticket to the configured local Ollama/OpenAI LLM endpoint.
    DispatchReviser {
        reviser_id: String,
        endpoint: String,
        model: String,
    },
    /// Query `{endpoint}/api/tags` on a background thread to populate `DirectorState::available_models`.
    RefreshOllamaModels(String),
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
    /// Persist the BYO-AI connector config to user-local storage.
    SaveConnectorConfig(AiConnectorConfig),
    /// Test connectivity of the given connector config.
    TestConnector(AiConnectorConfig),
    /// Discover available models for the given connector config.
    DiscoverConnectorModels(AiConnectorConfig),
    /// Send a chat message with live engine context.
    SendEngineChat { text: String },
    /// Clear the engine chat history.
    ClearEngineChat,
    /// Human move/rotate/resize of an entity. `rotation_deg` is `[yaw, pitch, roll]`
    /// (glam `EulerRot::YXZ` order). `auto_lock` pins the entity `HumanLocked`.
    SetEntityTransform {
        entity_id: u64,
        position: [f32; 3],
        rotation_deg: [f32; 3],
        scale: [f32; 3],
        auto_lock: bool,
    },
}

/// Complete client-side UI state for the `sag-director` Viewport Information Bridge.
#[derive(Clone, Debug)]
pub struct DirectorState {
    pub mode: BridgeMode,
    pub show_config_drawer: bool,
    pub show_change_panel: bool,
    pub show_volume_panel: bool,
    pub show_revisers_panel: bool,
    pub show_timeline: bool,
    pub show_controls_help: bool,
    pub change_panel_unreviewed_only: bool,
    pub layers: LayerVisibility,
    pub selected_entity: Option<u64>,
    pub selected_volume: Option<String>,
    pub note_draft: String,
    pub allow_lock_override_draft: bool,
    pub new_volume_name: String,
    pub new_volume_brief: String,
    pub new_volume_center: [f32; 3],
    pub new_volume_half_extents: [f32; 3],
    pub new_volume_yaw_deg: f32,
    pub new_volume_clearance_min_m: f32,
    pub new_volume_max_jump_gap_m: f32,
    pub new_volume_max_dynamic_entities: u32,
    pub new_volume_role_tags: String,
    pub timeline_tick: Option<u64>,
    pub toast_message: Option<(String, f32)>,
    pub last_seen_batch_id: u64,
    pub connector: AiConnectorConfig,
    pub show_connector_modal: bool,
    pub show_api_key: bool,
    pub connector_status: Option<(bool, String)>,
    pub connector_testing: bool,
    pub daemon_addr_display: Option<String>,
    pub show_chat_drawer: bool,
    pub chat_messages: Vec<EngineChatMessage>,
    pub chat_draft: String,
    pub next_chat_id: u64,
    /// Live camera look-at point (set each frame by `sag-app`) shown in the chat context banner.
    pub camera_look_target: Option<[f32; 3]>,
    pub available_models: Vec<String>,
    pub agent_busy: bool,
    pub agent_status_text: Option<String>,
    pub select_mode: SelectMode,
    pub auto_lock_on_manual_edit: bool,
    /// Volume ID whose name/brief drafts are loaded into `edit_volume_*`.
    pub edit_volume_loaded_id: Option<String>,
    pub edit_volume_name: String,
    pub edit_volume_brief: String,
}

impl Default for DirectorState {
    fn default() -> Self {
        Self {
            mode: BridgeMode::Playtest,
            show_config_drawer: false,
            show_change_panel: false,
            show_volume_panel: false,
            show_revisers_panel: false,
            show_timeline: false,
            show_controls_help: false,
            change_panel_unreviewed_only: false,
            layers: LayerVisibility::default(),
            selected_entity: None,
            selected_volume: None,
            note_draft: String::new(),
            allow_lock_override_draft: false,
            new_volume_name: String::new(),
            new_volume_brief: String::new(),
            new_volume_center: [0.0, 2.0, 0.0],
            new_volume_half_extents: [6.0, 3.0, 6.0],
            new_volume_yaw_deg: 0.0,
            new_volume_clearance_min_m: 1.2,
            new_volume_max_jump_gap_m: 3.5,
            new_volume_max_dynamic_entities: 32,
            new_volume_role_tags: "combat_arena".to_string(),
            timeline_tick: None,
            toast_message: None,
            last_seen_batch_id: 0,
            connector: AiConnectorConfig::default(),
            show_connector_modal: false,
            show_api_key: false,
            connector_status: None,
            connector_testing: false,
            daemon_addr_display: None,
            show_chat_drawer: false,
            chat_messages: Vec::new(),
            chat_draft: String::new(),
            next_chat_id: 1,
            camera_look_target: None,
            available_models: Vec::new(),
            agent_busy: false,
            agent_status_text: None,
            select_mode: SelectMode::Smart,
            auto_lock_on_manual_edit: true,
            edit_volume_loaded_id: None,
            edit_volume_name: String::new(),
            edit_volume_brief: String::new(),
        }
    }
}

impl DirectorState {
    /// Creates a fresh [`DirectorState`] starting in [`BridgeMode::Playtest`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Toggles between [`BridgeMode::Playtest`] and [`BridgeMode::Designer`].
    pub fn toggle_mode(&mut self) {
        self.mode.toggle();
    }

    /// Toggles the Playtest Config Tuning Drawer (`F2`).
    pub fn toggle_config_drawer(&mut self) {
        self.show_config_drawer = !self.show_config_drawer;
    }

    /// Toggles the Semantic Change-Ledger Panel (`C`).
    pub fn toggle_change_panel(&mut self) {
        self.show_change_panel = !self.show_change_panel;
    }

    /// Toggles the Informative Volume Panel (`V`).
    pub fn toggle_volume_panel(&mut self) {
        self.show_volume_panel = !self.show_volume_panel;
    }

    /// Toggles the CoW Timeline Scrubber bar.
    pub fn toggle_timeline(&mut self) {
        self.show_timeline = !self.show_timeline;
    }

    /// Toggles the Controls Help overlay (`H`).
    pub fn toggle_controls_help(&mut self) {
        self.show_controls_help = !self.show_controls_help;
    }

    /// Toggles the Engine-Context AI Chat Drawer (`/`).
    pub fn toggle_chat_drawer(&mut self) {
        self.show_chat_drawer = !self.show_chat_drawer;
    }

    /// Selects an entity by raw `EntityId` (clearing any selected volume when `Some`).
    pub fn select_entity(&mut self, entity_id: Option<u64>) {
        self.selected_entity = entity_id;
        if entity_id.is_some() {
            self.selected_volume = None;
        }
    }

    /// Selects an informative volume by canonical ID (clearing any selected entity when `Some`).
    pub fn select_volume(&mut self, volume_id: Option<String>) {
        self.selected_volume = volume_id;
        if self.selected_volume.is_some() {
            self.selected_entity = None;
            self.show_volume_panel = true;
        }
    }

    /// Displays a non-intrusive toast notification for `duration_secs` seconds.
    pub fn push_toast(&mut self, message: impl Into<String>, duration_secs: f32) {
        self.toast_message = Some((message.into(), duration_secs.max(0.5)));
    }

    /// Advances the active toast countdown timer and clears it once expired.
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

    /// Observes the semantic change ledger and emits a non-intrusive toast when a new
    /// unreviewed AI batch arrives.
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

    /// Handles Viewport Information Bridge keyboard shortcuts.
    ///
    /// Callers should skip invoking this while `EguiOverlayRenderer::wants_keyboard_input()`
    /// is `true` so text fields receive typing normally.
    /// Returns `true` if the key press was handled by `sag-director`.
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
            KeyCode::Slash => {
                self.toggle_chat_drawer();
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
                if self.show_connector_modal {
                    self.show_connector_modal = false;
                    true
                } else if self.mode.is_designer()
                    && (self.selected_entity.is_some() || self.selected_volume.is_some())
                {
                    self.selected_entity = None;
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

    /// Populates the draft volume authoring form from an existing [`InformativeVolume`]
    /// and optional Markdown brief for quick editing.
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
    ///
    /// Returns `None` if `new_volume_name` is blank.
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
