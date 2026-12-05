//! Full-viewport dark-studio Startup Project Launcher for `sag-director` v2.0.
//!
//! Rendered by `sag-app` / `Sagittarius.exe` when launched without `--project`, or whenever
//! the user clicks `"Projects"` (`DirectorAction::ReturnToLauncher`) in the Studio bar.

use std::path::PathBuf;

use egui::{Color32, RichText, Stroke};
use serde::{Deserialize, Serialize};

const COLOR_BG: Color32 = Color32::from_rgb(12, 15, 22);
const COLOR_CARD: Color32 = Color32::from_rgb(20, 25, 36);
const COLOR_CARD_BORDER: Color32 = Color32::from_rgb(44, 54, 74);
const COLOR_EMERALD: Color32 = Color32::from_rgb(56, 208, 132);
const COLOR_CYAN: Color32 = Color32::from_rgb(72, 206, 240);
const COLOR_INDIGO: Color32 = Color32::from_rgb(138, 148, 248);
const COLOR_RED: Color32 = Color32::from_rgb(235, 88, 88);
const COLOR_MUTED: Color32 = Color32::from_rgb(156, 168, 186);

/// Persisted recent project entry displayed on the Startup Launcher.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RecentProject {
    pub name: String,
    pub path: PathBuf,
    pub last_opened_utc: u64,
}

/// Bundled showcase sample project card displayed on the Startup Project Launcher.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BundledSampleEntry {
    pub slug: String,
    pub title: String,
    pub subtitle: String,
    pub path: PathBuf,
}

/// Starter template offered when scaffolding a brand-new Sagittarius v2.0 project.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default, Serialize, Deserialize)]
pub enum ProjectTemplate {
    /// Playable 3D arena with GameModeRules, PlayerStart, ObjectArchetypes, and cover volumes.
    #[default]
    Arena3D,
    /// Minimal 3D sandbox with ground plane, PlayerStart, starter volume, and Message Board.
    EmptySandbox3D,
    /// Streaming `256m` WorldCell terrain & foliage starter for open-world / MMO blockouts.
    OpenWorldTerrain3D,
}

impl ProjectTemplate {
    /// Short display label for UI selectors.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Arena3D => "3D Arena Starter",
            Self::EmptySandbox3D => "Empty 3D Sandbox",
            Self::OpenWorldTerrain3D => "Open-World Terrain 3D",
        }
    }

    /// Concise summary shown underneath each template option.
    #[inline]
    pub fn description(self) -> &'static str {
        match self {
            Self::Arena3D => {
                "Playable 3D arena with GameModeRules, PlayerStart, ObjectArchetypes, and starter zone."
            }
            Self::EmptySandbox3D => {
                "Clean 3D floor, PlayerStart, starter volume, and Open-for-Connect CLI quickstart."
            }
            Self::OpenWorldTerrain3D => {
                "256m WorldCell terrain & foliage starter with GameModeRules and MMO streaming layout."
            }
        }
    }
}

/// Action emitted by [`draw_launcher_ui`] for `sag-app` to execute.
#[derive(Clone, Debug, PartialEq)]
pub enum LauncherAction {
    /// Open an existing Sagittarius project directory.
    OpenProject(PathBuf),
    /// Open a native OS folder picker to choose a project directory.
    BrowseFolder,
    /// Scaffold and open a new project under `parent_dir`.
    CreateProject {
        name: String,
        parent_dir: PathBuf,
        template: ProjectTemplate,
    },
    /// Launch the bundled `samples/arena_proving_ground` demo project.
    OpenBuiltInSample,
}

/// Client-side UI state for the full-viewport Startup Project Launcher.
#[derive(Clone, Debug)]
pub struct LauncherState {
    pub recent: Vec<RecentProject>,
    pub bundled_samples: Vec<BundledSampleEntry>,
    pub sample_available: bool,
    pub new_name: String,
    pub new_parent_dir: String,
    pub new_template: ProjectTemplate,
    pub error_banner: Option<String>,
}

impl Default for LauncherState {
    fn default() -> Self {
        Self {
            recent: Vec::new(),
            bundled_samples: Vec::new(),
            sample_available: false,
            new_name: "my_sagittarius_game".to_string(),
            new_parent_dir: String::new(),
            new_template: ProjectTemplate::Arena3D,
            error_banner: None,
        }
    }
}

impl LauncherState {
    /// Creates a [`LauncherState`] pre-populated with recent projects, sample availability,
    /// and a default parent directory for new projects.
    pub fn new(
        recent: Vec<RecentProject>,
        sample_available: bool,
        default_parent_dir: impl Into<String>,
    ) -> Self {
        Self {
            recent,
            bundled_samples: Vec::new(),
            sample_available,
            new_name: "my_sagittarius_game".to_string(),
            new_parent_dir: default_parent_dir.into(),
            new_template: ProjectTemplate::Arena3D,
            error_banner: None,
        }
    }

    /// Attaches discovered bundled sample worlds (`Kovir Outpost FPS`, `Whispering Woods`, `Arena Proving Ground`).
    pub fn with_bundled_samples(mut self, bundled_samples: Vec<BundledSampleEntry>) -> Self {
        if !bundled_samples.is_empty() {
            self.sample_available = true;
        }
        self.bundled_samples = bundled_samples;
        self
    }
}

/// Renders the full-viewport dark-studio Startup Project Launcher and returns any user-triggered
/// [`LauncherAction`] for `sag-app` to perform.
pub fn draw_launcher_ui(ctx: &egui::Context, state: &mut LauncherState) -> Option<LauncherAction> {
    let mut action: Option<LauncherAction> = None;

    egui::CentralPanel::default()
        .frame(egui::Frame::none().fill(COLOR_BG).inner_margin(28.0))
        .show(ctx, |ui| {
            let max_width = ui.available_width().min(980.0);
            let side_pad = ((ui.available_width() - max_width) * 0.5).max(0.0);

            egui::ScrollArea::vertical()
                .id_salt("sag_launcher_root_scroll")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if side_pad > 0.0 {
                            ui.add_space(side_pad);
                        }
                        ui.vertical(|ui| {
                            ui.set_max_width(max_width);

                            // Header
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("SAGITTARIUS ENGINE")
                                        .strong()
                                        .color(Color32::WHITE)
                                        .size(26.0),
                                );
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("v2.0  |  AI-First 3D & MMO Studio")
                                        .monospace()
                                        .color(COLOR_CYAN)
                                        .size(12.5),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new("Open-for-Connect CLI Bus (.sag/board.jsonl)")
                                                .monospace()
                                                .color(COLOR_INDIGO)
                                                .size(11.5),
                                        );
                                    },
                                );
                            });
                            ui.label(
                                RichText::new(
                                    "Dockable Viewport Information Bridge, CoW Multi-PIE & External AI Agent Control Plane",
                                )
                                .color(COLOR_MUTED)
                                .size(13.0),
                            );
                            ui.add_space(14.0);

                            // Optional error banner
                            let mut clear_err = false;
                            if let Some(ref err_msg) = state.error_banner {
                                egui::Frame::none()
                                    .fill(Color32::from_rgba_unmultiplied(64, 22, 26, 235))
                                    .stroke(Stroke::new(1.0_f32, COLOR_RED))
                                    .rounding(6.0)
                                    .inner_margin(10.0)
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(err_msg)
                                                    .color(Color32::WHITE)
                                                    .size(12.0),
                                            );
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui.small_button("Dismiss").clicked() {
                                                        clear_err = true;
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(12.0);
                            }
                            if clear_err {
                                state.error_banner = None;
                            }

                            // Two-column studio layout: Recent & Quick Launch | + New Game Project
                            ui.columns(2, |cols| {
                                draw_quick_actions_and_recent(&mut cols[0], state, &mut action);
                                draw_new_project_card(&mut cols[1], state, &mut action);
                            });
                        });
                    });
                });
        });

    action
}

fn draw_quick_actions_and_recent(
    ui: &mut egui::Ui,
    state: &LauncherState,
    action: &mut Option<LauncherAction>,
) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("Quick Start")
                .strong()
                .color(COLOR_EMERALD)
                .size(15.0),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Explore the bundled Phase 3 flagship worlds in 1 click or open any existing project folder.",
            )
            .color(COLOR_MUTED)
            .size(12.0),
        );
        ui.add_space(10.0);

        if !state.bundled_samples.is_empty() {
            for (sidx, sample) in state.bundled_samples.iter().enumerate() {
                ui.push_id(("bundled_sample", sidx), |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgb(15, 20, 30))
                        .stroke(Stroke::new(1.0_f32, COLOR_CARD_BORDER))
                        .rounding(6.0)
                        .inner_margin(9.0)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(&sample.title)
                                            .strong()
                                            .color(Color32::WHITE)
                                            .size(13.5),
                                    );
                                    ui.label(
                                        RichText::new(&sample.subtitle)
                                            .color(COLOR_MUTED)
                                            .size(11.0),
                                    );
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Launch").strong().size(12.5),
                                                )
                                                .min_size(egui::vec2(76.0, 28.0)),
                                            )
                                            .clicked()
                                        {
                                            *action = Some(LauncherAction::OpenProject(
                                                sample.path.clone(),
                                            ));
                                        }
                                    },
                                );
                            });
                        });
                });
                ui.add_space(6.0);
            }
            ui.add_space(4.0);
            if ui
                .add(
                    egui::Button::new(RichText::new("Open Project Folder...").size(13.0))
                        .min_size(egui::vec2(170.0, 30.0)),
                )
                .clicked()
            {
                *action = Some(LauncherAction::BrowseFolder);
            }
        } else {
            ui.horizontal_wrapped(|ui| {
                let sample_btn = ui.add_enabled(
                    state.sample_available,
                    egui::Button::new(
                        RichText::new("Launch Arena Proving Ground")
                            .strong()
                            .size(13.0),
                    )
                    .min_size(egui::vec2(210.0, 32.0)),
                );
                if sample_btn.clicked() {
                    *action = Some(LauncherAction::OpenBuiltInSample);
                }

                if ui
                    .add(
                        egui::Button::new(RichText::new("Open Project Folder...").size(13.0))
                            .min_size(egui::vec2(160.0, 32.0)),
                    )
                    .clicked()
                {
                    *action = Some(LauncherAction::BrowseFolder);
                }
            });

            if !state.sample_available {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Bundled samples not found in samples/.")
                        .color(COLOR_MUTED)
                        .size(11.0),
                );
            }
        }
    });

    ui.add_space(14.0);

    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Recent Projects")
                    .strong()
                    .color(COLOR_CYAN)
                    .size(15.0),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} saved", state.recent.len()))
                        .color(COLOR_MUTED)
                        .size(11.5),
                );
            });
        });
        ui.add_space(6.0);

        if state.recent.is_empty() {
            ui.label(
                RichText::new(
                    "No recent projects yet. Launch the sample or create a new project on the right.",
                )
                .color(COLOR_MUTED)
                .size(12.0),
            );
            return;
        }

        egui::ScrollArea::vertical()
            .id_salt("sag_launcher_recent_scroll")
            .max_height(340.0)
            .show(ui, |ui| {
                for (idx, proj) in state.recent.iter().enumerate() {
                    ui.push_id(idx, |ui| {
                        egui::Frame::none()
                            .fill(Color32::from_rgb(15, 19, 28))
                            .stroke(Stroke::new(1.0_f32, COLOR_CARD_BORDER))
                            .rounding(6.0)
                            .inner_margin(10.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new(&proj.name)
                                                .strong()
                                                .color(Color32::WHITE)
                                                .size(13.5),
                                        );
                                        ui.label(
                                            RichText::new(proj.path.display().to_string())
                                                .monospace()
                                                .color(COLOR_MUTED)
                                                .size(11.0),
                                        );
                                    });
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.button("Open").clicked() {
                                                *action = Some(LauncherAction::OpenProject(
                                                    proj.path.clone(),
                                                ));
                                            }
                                        },
                                    );
                                });
                            });
                    });
                    ui.add_space(6.0);
                }
            });
    });
}

fn draw_new_project_card(
    ui: &mut egui::Ui,
    state: &mut LauncherState,
    action: &mut Option<LauncherAction>,
) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("+ New Game Project")
                .strong()
                .color(COLOR_INDIGO)
                .size(15.0),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Scaffold a complete Sagittarius v2.0 project with ObjectArchetypes, GameModeRules, Informative Volumes, and Agent Message Board.",
            )
            .color(COLOR_MUTED)
            .size(12.0),
        );
        ui.add_space(12.0);

        ui.label(RichText::new("Project Name").strong().size(12.0));
        ui.add(
            egui::TextEdit::singleline(&mut state.new_name)
                .hint_text("e.g. cyber_courtyard")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(8.0);

        ui.label(RichText::new("Parent Directory").strong().size(12.0));
        ui.add(
            egui::TextEdit::singleline(&mut state.new_parent_dir)
                .hint_text("e.g. C:\\Users\\You\\Documents\\SagittariusProjects")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(10.0);

        ui.label(RichText::new("Template").strong().size(12.0));
        ui.add_space(4.0);
        for tmpl in [
            ProjectTemplate::Arena3D,
            ProjectTemplate::EmptySandbox3D,
            ProjectTemplate::OpenWorldTerrain3D,
        ] {
            let selected = state.new_template == tmpl;
            if ui
                .radio(selected, RichText::new(tmpl.label()).strong().size(12.5))
                .clicked()
            {
                state.new_template = tmpl;
            }
            ui.label(
                RichText::new(tmpl.description())
                    .color(COLOR_MUTED)
                    .size(11.0),
            );
            ui.add_space(6.0);
        }

        ui.add_space(8.0);
        let name_trimmed = state.new_name.trim();
        let parent_trimmed = state.new_parent_dir.trim();
        let can_create = !name_trimmed.is_empty() && !parent_trimmed.is_empty();

        if ui
            .add_enabled(
                can_create,
                egui::Button::new(RichText::new("Create & Open Project").strong().size(13.0))
                    .min_size(egui::vec2(ui.available_width(), 34.0)),
            )
            .clicked()
        {
            *action = Some(LauncherAction::CreateProject {
                name: name_trimmed.to_string(),
                parent_dir: PathBuf::from(parent_trimmed),
                template: state.new_template,
            });
        }
    });
}

fn card_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(COLOR_CARD)
        .stroke(Stroke::new(1.0_f32, COLOR_CARD_BORDER))
        .rounding(8.0)
        .inner_margin(16.0)
}
