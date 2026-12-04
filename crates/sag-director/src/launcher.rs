//! Full-viewport dark-studio Startup Project Launcher for `sag-director`.
//!
//! Rendered by `sag-app` / `Sagittarius.exe` when launched without `--project`, or whenever
//! the user clicks `"Projects"` (`DirectorAction::ReturnToLauncher`) in Bridge Designer mode.

use std::path::PathBuf;

use egui::{Color32, RichText, Stroke};
use sag_bus::AiConnectorConfig;
use serde::{Deserialize, Serialize};

use crate::connector_ui::{connector_pill_label, draw_connector_modal, ConnectorUiEvent};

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

/// Starter template offered when scaffolding a brand-new Sagittarius project.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Default, Serialize, Deserialize)]
pub enum ProjectTemplate {
    /// Playable 3D arena with movement/dash configs, cover volumes, and starter entities.
    #[default]
    Arena3D,
    /// Minimal 3D sandbox with ground plane, player spawn, and one starter Informative Volume.
    EmptySandbox3D,
}

impl ProjectTemplate {
    /// Short display label for UI selectors.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Arena3D => "3D Arena Starter",
            Self::EmptySandbox3D => "Empty 3D Sandbox",
        }
    }

    /// Concise summary shown underneath each template option.
    #[inline]
    pub fn description(self) -> &'static str {
        match self {
            Self::Arena3D => {
                "Playable 3D arena with movement & dash configs, cover slots, and starter zone."
            }
            Self::EmptySandbox3D => {
                "Clean 3D floor, player spawn, starter volume, and AI agent quickstart."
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
    /// Persist the BYO-AI connector config.
    SaveConnectorConfig(AiConnectorConfig),
    /// Test the BYO-AI connector.
    TestConnector(AiConnectorConfig),
    /// Discover models for the connector.
    DiscoverConnectorModels(AiConnectorConfig),
}

/// Client-side UI state for the full-viewport Startup Project Launcher.
#[derive(Clone, Debug)]
pub struct LauncherState {
    pub recent: Vec<RecentProject>,
    pub sample_available: bool,
    pub new_name: String,
    pub new_parent_dir: String,
    pub new_template: ProjectTemplate,
    pub error_banner: Option<String>,
    pub connector: AiConnectorConfig,
    pub show_connector_modal: bool,
    pub show_api_key: bool,
    pub available_models: Vec<String>,
    pub connector_status: Option<(bool, String)>,
    pub connector_testing: bool,
}

impl Default for LauncherState {
    fn default() -> Self {
        Self {
            recent: Vec::new(),
            sample_available: false,
            new_name: "my_sagittarius_game".to_string(),
            new_parent_dir: String::new(),
            new_template: ProjectTemplate::Arena3D,
            error_banner: None,
            connector: AiConnectorConfig::default(),
            show_connector_modal: false,
            show_api_key: false,
            available_models: Vec::new(),
            connector_status: None,
            connector_testing: false,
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
            sample_available,
            new_name: "my_sagittarius_game".to_string(),
            new_parent_dir: default_parent_dir.into(),
            new_template: ProjectTemplate::Arena3D,
            error_banner: None,
            connector: AiConnectorConfig::default(),
            show_connector_modal: false,
            show_api_key: false,
            available_models: Vec::new(),
            connector_status: None,
            connector_testing: false,
        }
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
                                    RichText::new("v0.1  |  AI-First 3D Studio")
                                        .monospace()
                                        .color(COLOR_CYAN)
                                        .size(12.5),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let label = connector_pill_label(&state.connector);
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(label)
                                                        .strong()
                                                        .color(COLOR_INDIGO)
                                                        .size(12.5),
                                                )
                                                .rounding(12.0),
                                            )
                                            .on_hover_text("Configure AI Connector")
                                            .clicked()
                                        {
                                            state.show_connector_modal = true;
                                        }
                                    },
                                );
                            });
                            ui.label(
                                RichText::new(
                                    "Viewport Information Bridge, Deterministic 3D Sandbox & Local AI Control Plane",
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
                                // Left column: Quick actions + Recent Projects
                                draw_quick_actions_and_recent(&mut cols[0], state, &mut action);

                                // Right column: + New Game Project form
                                draw_new_project_card(&mut cols[1], state, &mut action);
                            });
                        });
                    });
                });
        });

    let ev = draw_connector_modal(
        ctx,
        &mut state.connector,
        &mut state.show_connector_modal,
        &mut state.show_api_key,
        &state.available_models,
        state.connector_status.as_ref(),
        state.connector_testing,
        None,
    );
    match ev {
        Some(ConnectorUiEvent::Save(c)) => {
            state.show_connector_modal = false;
            action = Some(LauncherAction::SaveConnectorConfig(c));
        }
        Some(ConnectorUiEvent::Test(c)) => action = Some(LauncherAction::TestConnector(c)),
        Some(ConnectorUiEvent::Discover(c)) => {
            action = Some(LauncherAction::DiscoverConnectorModels(c))
        }
        None => {}
    }

    action
}

fn draw_quick_actions_and_recent(
    ui: &mut egui::Ui,
    state: &LauncherState,
    action: &mut Option<LauncherAction>,
) {
    // Quick Launch card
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
                "Explore the bundled playable 3D proving ground or open any existing project folder.",
            )
            .color(COLOR_MUTED)
            .size(12.0),
        );
        ui.add_space(10.0);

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
                RichText::new("Bundled sample not found in samples/arena_proving_ground.")
                    .color(COLOR_MUTED)
                    .size(11.0),
            );
        }
    });

    ui.add_space(14.0);

    // Recent Projects card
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
                "Scaffold a complete Sagittarius project with RON configs, Informative Volumes, Asset Slots, and Agent Quickstart.",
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
        for tmpl in [ProjectTemplate::Arena3D, ProjectTemplate::EmptySandbox3D] {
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
