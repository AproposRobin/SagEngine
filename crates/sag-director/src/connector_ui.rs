//! Shared BYO-AI Connector modal used by both the Startup Launcher and the Bridge Designer.

use egui::{Align2, Color32, RichText};
use sag_bus::{AiConnectorConfig, AiProviderKind};

const COLOR_EMERALD: Color32 = Color32::from_rgb(56, 208, 132);
const COLOR_RED: Color32 = Color32::from_rgb(235, 88, 88);
const COLOR_CYAN: Color32 = Color32::from_rgb(72, 206, 240);
const COLOR_INDIGO: Color32 = Color32::from_rgb(138, 148, 248);
const COLOR_MUTED: Color32 = Color32::from_rgb(156, 168, 186);

/// Event emitted by [`draw_connector_modal`].
#[derive(Clone, Debug, PartialEq)]
pub enum ConnectorUiEvent {
    Save(AiConnectorConfig),
    Test(AiConnectorConfig),
    Discover(AiConnectorConfig),
}

/// Short pill label such as `AI: Ollama (qwen2.5-coder:14b)`.
pub fn connector_pill_label(cfg: &AiConnectorConfig) -> String {
    if cfg.model.trim().is_empty() {
        format!("AI: {}", cfg.provider.label())
    } else {
        format!("AI: {} ({})", cfg.provider.label(), cfg.model)
    }
}

/// Concise `sag` CLI snippet for External Agent mode.
pub fn external_agent_snippet(daemon_addr: Option<&str>) -> String {
    let addr = daemon_addr.unwrap_or("127.0.0.1:<port>");
    format!(
        "# Daemon: {addr}  (also in <project>/.sag_cache/daemon.json)\nsag --project . state\nsag --project . batch --file batch.json"
    )
}

/// Draws the modal while `*show_modal` is true.
#[allow(clippy::too_many_arguments)]
pub fn draw_connector_modal(
    ctx: &egui::Context,
    connector: &mut AiConnectorConfig,
    show_modal: &mut bool,
    show_api_key: &mut bool,
    available_models: &[String],
    status: Option<&(bool, String)>,
    testing: bool,
    daemon_addr: Option<&str>,
) -> Option<ConnectorUiEvent> {
    if !*show_modal {
        return None;
    }
    let mut event = None;
    let mut open = true;
    if testing {
        ctx.request_repaint();
    }
    egui::Window::new("AI Connector")
        .open(&mut open)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .default_width(460.0)
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Bring your own AI — pick a provider, test it, and save.")
                    .color(COLOR_MUTED)
                    .size(12.0),
            );
            ui.add_space(6.0);

            ui.label(RichText::new("Provider").strong().size(12.0));
            let before = connector.provider;
            egui::ComboBox::from_id_salt("sag_connector_provider")
                .selected_text(connector.provider.label())
                .width(260.0)
                .show_ui(ui, |ui| {
                    for p in AiProviderKind::ALL {
                        ui.selectable_value(&mut connector.provider, *p, p.label());
                    }
                });
            if connector.provider != before {
                let p = connector.provider;
                connector.switch_provider(p);
                if p.supports_model_discovery() {
                    event = Some(ConnectorUiEvent::Discover(connector.clone()));
                }
            }
            ui.add_space(6.0);

            let is_external = connector.provider == AiProviderKind::ExternalAgent;
            if is_external {
                ui.label(
                    RichText::new("External agents drive the engine through the local sag-bus daemon.")
                        .color(COLOR_CYAN)
                        .size(12.0),
                );
                let daemon_line = match daemon_addr {
                    Some(addr) => format!("Active sag-bus daemon: {addr}"),
                    None => "Open a project to launch the local sag-bus daemon (127.0.0.1:<port>)".to_string(),
                };
                ui.label(RichText::new(daemon_line).monospace().color(COLOR_EMERALD).size(11.5));
                let snippet = external_agent_snippet(daemon_addr);
                ui.add_space(4.0);
                egui::Frame::none()
                    .fill(Color32::from_rgb(10, 13, 19))
                    .rounding(6.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(&snippet).monospace().size(11.0));
                    });
                if ui
                    .button("Copy")
                    .on_hover_text("Copy sag CLI snippet to clipboard")
                    .clicked()
                {
                    ctx.copy_text(snippet);
                }
            } else {
                ui.label(RichText::new("Endpoint").strong().size(12.0));
                ui.add(
                    egui::TextEdit::singleline(&mut connector.endpoint)
                        .hint_text(connector.provider.default_endpoint())
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(4.0);

                if connector.provider.requires_api_key()
                    || connector.provider == AiProviderKind::CustomOpenAi
                {
                    ui.label(RichText::new("API Key").strong().size(12.0));
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut connector.api_key)
                                .password(!*show_api_key)
                                .hint_text("paste key")
                                .desired_width(330.0),
                        );
                        let lbl = if *show_api_key { "Hide" } else { "Show" };
                        if ui.button(lbl).clicked() {
                            *show_api_key = !*show_api_key;
                        }
                    });
                    ui.add_space(4.0);
                }

                ui.label(RichText::new("Model").strong().size(12.0));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("sag_connector_model_combo")
                        .selected_text(if connector.model.is_empty() {
                            "(select model)"
                        } else {
                            connector.model.as_str()
                        })
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            if available_models.is_empty() {
                                ui.label(
                                    RichText::new("No models fetched — Refresh Models")
                                        .color(COLOR_MUTED)
                                        .size(11.0),
                                );
                            }
                            for m in available_models {
                                ui.selectable_value(&mut connector.model, m.clone(), m);
                            }
                        });
                    if ui.button("Refresh Models").clicked() {
                        event = Some(ConnectorUiEvent::Discover(connector.clone()));
                    }
                });
                ui.add(
                    egui::TextEdit::singleline(&mut connector.model)
                        .hint_text("or type a custom model name")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(4.0);

                ui.add(egui::Slider::new(&mut connector.temperature, 0.0..=1.5).text("Temperature"));
                ui.add(egui::Slider::new(&mut connector.max_attempts, 1..=6).text("Max Retries"));
            }

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!testing, egui::Button::new("Test Connection"))
                    .clicked()
                {
                    event = Some(ConnectorUiEvent::Test(connector.clone()));
                }
                if testing {
                    ui.add(egui::Spinner::new().size(14.0).color(COLOR_CYAN));
                    ui.label(RichText::new("Testing...").color(COLOR_CYAN).size(11.5));
                } else if let Some((ok, msg)) = status {
                    let color = if *ok { COLOR_EMERALD } else { COLOR_RED };
                    let mark = if *ok { "OK" } else { "FAILED" };
                    egui::Frame::none()
                        .fill(color.gamma_multiply(0.18))
                        .stroke(egui::Stroke::new(1.0_f32, color))
                        .rounding(10.0)
                        .inner_margin(egui::Margin::symmetric(8.0, 2.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("{mark}: {msg}"))
                                    .color(color)
                                    .size(11.5),
                            );
                        });
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui
                    .button(RichText::new("Save").strong().color(COLOR_INDIGO))
                    .clicked()
                {
                    event = Some(ConnectorUiEvent::Save(connector.clone()));
                }
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "Stored locally in %APPDATA%\\SagittariusEngine\\ai_connector.json — never saved inside your game project.",
                )
                .color(COLOR_MUTED)
                .size(10.5),
            );
        });
    if !open {
        *show_modal = false;
    }
    event
}
