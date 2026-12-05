//! `egui_dock 0.15` Studio Workspace (`DockTab` 11 variants, `>= 75%` clear `MainViewport`
//! scissor hole, transient `TransformPanel` mounting, and monitor-clamped `dock_layout.ron`
//! persistence per `TDD-003` §2–§3 & §7 Risk #6).

use egui_dock::{DockState, NodeIndex, Surface, SurfaceIndex};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// All 11 `TDD-003` §3 dockable Studio panels (7 core + 4 summonable Pro Docks).
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum DockTab {
    /// Transparent central scissor hole (`clear_background = false`, `>= 75%` default area).
    MainViewport,
    /// Isolated dirty-only Studio 3-point lit 3D preview (`<= 1024x1024`, `768x768` nominal).
    ObjectEditorPreview { archetype_id: String },
    /// Shared `.sag/board.jsonl` feed: `LevelBlockoutPrompt`, `AgentStatus`, `BatchCommitted`, `VerificationReport`.
    EngineMessageBoard,
    /// Transient panel mounted **only** while `TransformMode != Off` (`W` / `E` / `R`).
    TransformPanel,
    /// 3D & slot-granular Reviser tickets (`world/revisers/*.ron`).
    RevisersPanel,
    /// Oriented `InformativeVolume` authoring (`yaw_deg` preserved + cached `brief.md`).
    VolumesPanel,
    /// Semantic `CommandBatch` history + `O(1)` highlight layer toggles.
    ChangeLedger,
    // Summonable Pro Docks (closed by default; opt-in for 100k–1M+ open worlds & MMOs):
    /// Virtualized `egui::ScrollArea::show_rows` outliner with scatter/archetype folding.
    SceneFilter,
    /// Interactive `256m` `WorldCell` streaming, HLOD & `.sag_state` WAL minimap.
    WorldCellMinimap,
    /// `sag-net-mesh` node zones, `64m` hot-cell splits & `256m` Ghost Halo inspector.
    ServerMeshInspector,
    /// `TDD-007` GPU clipmap terrain sculpt, PBR splat paint & foliage scatter brush dock.
    TerrainBrush,
}

impl DockTab {
    pub fn title(&self) -> String {
        match self {
            Self::MainViewport => "Level Viewport".to_string(),
            Self::ObjectEditorPreview { archetype_id } => format!("Object: {archetype_id}"),
            Self::EngineMessageBoard => "Message Board".to_string(),
            Self::TransformPanel => "Transform (W/E/R)".to_string(),
            Self::RevisersPanel => "Revisers".to_string(),
            Self::VolumesPanel => "Volumes".to_string(),
            Self::ChangeLedger => "Change-Ledger".to_string(),
            Self::SceneFilter => "Scene Filter (1M)".to_string(),
            Self::WorldCellMinimap => "World Cells (256m)".to_string(),
            Self::ServerMeshInspector => "Server Mesh Zones".to_string(),
            Self::TerrainBrush => "Terrain & Foliage".to_string(),
        }
    }

    #[inline]
    pub fn is_pro_dock(&self) -> bool {
        matches!(
            self,
            Self::SceneFilter
                | Self::WorldCellMinimap
                | Self::ServerMeshInspector
                | Self::TerrainBrush
        )
    }
}

/// Manages the `egui_dock::DockState<DockTab>`, transient `TransformPanel` lifecycle,
/// and monitor-clamped `dock_layout.ron` persistence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StudioDockWorkspace {
    pub dock_state: DockState<DockTab>,
}

impl Default for StudioDockWorkspace {
    fn default() -> Self {
        Self::new_default()
    }
}

impl StudioDockWorkspace {
    /// Creates the clean `ViewportBrowse` default layout (`100% >= 75%` clear `MainViewport` area,
    /// zero mandatory sidebars, zero Pro Docks open).
    pub fn new_default() -> Self {
        Self {
            dock_state: DockState::new(vec![DockTab::MainViewport]),
        }
    }

    /// Resets the dock layout back to the clean `>= 75%` `MainViewport` default (`TDD-003` Risk #6).
    pub fn reset_default_layout(&mut self) {
        self.dock_state = DockState::new(vec![DockTab::MainViewport]);
    }

    /// Returns `true` if `tab` is currently open anywhere in the dock tree or floating windows.
    pub fn has_tab(&self, tab: &DockTab) -> bool {
        self.dock_state.find_tab(tab).is_some()
    }

    /// Opens `tab` (splitting at `0.78` on the right so `MainViewport` retains `>= 75%` clear area!)
    /// or focuses it if already open.
    pub fn open_or_focus_tab(&mut self, tab: DockTab) {
        if let Some((surf, node, tab_idx)) = self.dock_state.find_tab(&tab) {
            self.dock_state.set_active_tab((surf, node, tab_idx));
            self.dock_state.set_focused_node_and_surface((surf, node));
            return;
        }

        // Guarantee MainViewport exists at root if somehow closed.
        if !self.has_tab(&DockTab::MainViewport) {
            self.dock_state = DockState::new(vec![DockTab::MainViewport]);
        }

        // If another right-hand dock already exists alongside MainViewport, append as a tab there
        // so MainViewport ALWAYS keeps >= 75% of the workspace width!
        let existing_side_node: Option<(SurfaceIndex, NodeIndex)> = self
            .dock_state
            .iter_all_tabs()
            .find(|(_, t)| **t != DockTab::MainViewport)
            .map(|(loc, _)| loc);

        if let Some((surf, node)) = existing_side_node {
            self.dock_state.set_focused_node_and_surface((surf, node));
            self.dock_state.push_to_focused_leaf(tab);
        } else {
            let [_, _right] =
                self.dock_state
                    .main_surface_mut()
                    .split_right(NodeIndex::root(), 0.78, vec![tab]);
        }
    }

    /// Closes `tab` if open (`MainViewport` is never removed).
    pub fn close_tab(&mut self, tab: &DockTab) -> bool {
        if *tab == DockTab::MainViewport {
            return false;
        }
        if let Some(loc) = self.dock_state.find_tab(tab) {
            self.dock_state.remove_tab(loc);
            return true;
        }
        false
    }

    /// Toggles a summonable dock tab open or closed.
    pub fn toggle_tab(&mut self, tab: DockTab) {
        if self.has_tab(&tab) {
            self.close_tab(&tab);
        } else {
            self.open_or_focus_tab(tab);
        }
    }

    /// Synchronizes the transient `DockTab::TransformPanel`: mounted **only** when
    /// `transform_mode_active == true`, and automatically unmounted when exiting (`Q`/`Esc`).
    pub fn sync_transient_transform_tab(&mut self, transform_mode_active: bool) {
        if transform_mode_active {
            if !self.has_tab(&DockTab::TransformPanel) {
                self.open_or_focus_tab(DockTab::TransformPanel);
            }
        } else {
            let _ = self.close_tab(&DockTab::TransformPanel);
        }
    }

    /// Clamps any floating window positions inside `work_area` so unplugged secondary monitors
    /// never strand docks off-screen (`TDD-003` §7 Risk #6).
    pub fn clamp_floating_windows(&mut self, work_area: egui::Rect) {
        let min_w = 220.0_f32;
        let min_h = 140.0_f32;
        let safe_w = work_area.width().max(min_w);
        let safe_h = work_area.height().max(min_h);
        // Ensure MainViewport is always present after deserialization.
        if !self.has_tab(&DockTab::MainViewport) {
            self.dock_state = DockState::new(vec![DockTab::MainViewport]);
        }

        for surface in self.dock_state.iter_surfaces_mut() {
            if let Surface::Window(_, win_state) = surface {
                let r = win_state.rect();
                if r.is_positive()
                    && r.min.x.is_finite()
                    && r.min.y.is_finite()
                    && r.max.x.is_finite()
                    && r.max.y.is_finite()
                {
                    let w = r.width().clamp(min_w, safe_w);
                    let h = r.height().clamp(min_h, safe_h);
                    let max_x = (work_area.max.x - w).max(work_area.min.x);
                    let max_y = (work_area.max.y - h).max(work_area.min.y);
                    let clamped_x = r.min.x.clamp(work_area.min.x, max_x);
                    let clamped_y = r.min.y.clamp(work_area.min.y, max_y);
                    win_state.set_size(egui::vec2(w, h));
                    win_state.set_position(egui::pos2(clamped_x, clamped_y));
                } else if let Ok(val) = serde_json::to_value(&*win_state) {
                    // Handle windows saved with `next_position` / `next_size` before first draw.
                    let w = val
                        .get("next_size")
                        .and_then(|s| s.get("x"))
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(min_w, safe_w))
                        .unwrap_or(360.0_f32.min(safe_w));
                    let h = val
                        .get("next_size")
                        .and_then(|s| s.get("y"))
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(min_h, safe_h))
                        .unwrap_or(280.0_f32.min(safe_h));
                    if let Some(np) = val.get("next_position").filter(|v| !v.is_null()) {
                        let px = np.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let py = np.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let max_x = (work_area.max.x - w).max(work_area.min.x);
                        let max_y = (work_area.max.y - h).max(work_area.min.y);
                        win_state.set_size(egui::vec2(w, h));
                        win_state.set_position(egui::pos2(
                            px.clamp(work_area.min.x, max_x),
                            py.clamp(work_area.min.y, max_y),
                        ));
                    }
                }
            }
        }
    }

    /// Default user-local path `%APPDATA%/SagittariusEngine/dock_layout.ron`.
    pub fn default_layout_path() -> PathBuf {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            PathBuf::from(appdata)
                .join("SagittariusEngine")
                .join("dock_layout.ron")
        } else if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home)
                .join(".config")
                .join("SagittariusEngine")
                .join("dock_layout.ron")
        } else {
            PathBuf::from("dock_layout.ron")
        }
    }

    /// Saves `dock_layout.ron` atomically (`temp` + `rename`).
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let encoded = ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| e.to_string())?;
        let tmp = path.with_extension("ron.tmp");
        std::fs::write(&tmp, encoded).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Loads `dock_layout.ron` and clamps floating windows to `work_area` (falling back cleanly on corrupt files).
    pub fn load_from_file_clamped(path: &Path, work_area: egui::Rect) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::new_default();
        };
        let mut loaded: Self = ron::de::from_str(&raw).unwrap_or_else(|_| Self::new_default());
        loaded.clamp_floating_windows(work_area);
        loaded
    }
}
