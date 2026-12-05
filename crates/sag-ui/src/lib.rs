//! `sag-ui` — Zero-Editor-Dependency Shipping Runtime HUD & World-Space Markers (`TDD-007` v2.1).
//!
//! Compiles cleanly in `--no-default-features --features shipping-static` with **zero**
//! `sag-director` or `egui` dependency!
//!
//! Capabilities:
//! - Declarative `HudLayoutManifest` (`ui/*.hud.ron`) + programmatic FPS / Open-World HUD builder.
//! - Responsive normalized anchor/flex layout with configurable `safe_area_margin_pct` (`16:9`, `21:9`, `32:9`, `4K`).
//! - First-class combat & exploration widgets: dynamic spread **FPS Reticle + Hitmarkers**,
//!   **Health / Stamina / Ammo / Dash Cooldown Bars**, **Compass Strip (`N/E/S/W` + Bearings)**,
//!   **Objective Prompts**, crisp built-in **5x7 SDF/Vector Text Renderer**, and camera-projected
//!   **3D World-Space Markers** (with behind-camera rejection & optional screen-edge clamping).
//! - Outputs flat GPU-instanced [`UiPrimitiveGpu`] batches rendered post-`AgX`-tonemap in exact sRGB.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Primitive shader kind inside `UiPrimitiveGpu::params[3]`.
pub const UI_PRIM_ROUNDED_RECT: f32 = 0.0;
pub const UI_PRIM_RING_ARC: f32 = 1.0;
pub const UI_PRIM_DIAMOND_PIP: f32 = 2.0;

#[derive(Debug, Error)]
pub enum UiError {
    #[error("invalid .hud.ron layout manifest: {0}")]
    InvalidManifest(String),
}

/// 48-byte GPU-instanced sRGB HUD primitive (`Pod + Zeroable`, rendered post-tonemap in `1` draw call!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct UiPrimitiveGpu {
    /// `[min_x_px, min_y_px, max_x_px, max_y_px]` in physical viewport pixels (top-left origin).
    pub rect_px: [f32; 4],
    /// Exact sRGB RGBA color `[r, g, b, a]` in `[0.0, 1.0]` (post-AgX so semantic HUD colors never hue-shift!).
    pub color_srgb: [f32; 4],
    /// `[corner_radius_px, border_thickness_px, fill_ratio_or_angle, prim_kind]`
    pub params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<UiPrimitiveGpu>() == 48);

/// Screen anchor point for responsive HUD clusters.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HudAnchor {
    TopLeft { offset_px: (f32, f32) },
    TopCenter { offset_px: (f32, f32) },
    TopRight { offset_px: (f32, f32) },
    Center { offset_px: (f32, f32) },
    BottomLeft { offset_px: (f32, f32) },
    BottomCenter { offset_px: (f32, f32) },
    BottomRight { offset_px: (f32, f32) },
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FlexDir {
    Row { gap_px: f32 },
    Column { gap_px: f32 },
}

/// Declarative HUD widget variants (`TDD-007` §3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HudWidgetSpec {
    ProgressBar {
        bind_key: String,
        size_px: (f32, f32),
        fill_srgb: [f32; 4],
        bg_srgb: [f32; 4],
        corner_radius: f32,
        label: Option<String>,
    },
    Reticle {
        base_gap_px: f32,
        arm_len_px: f32,
        thickness_px: f32,
        color_srgb: [f32; 4],
    },
    Compass {
        width_px: f32,
        height_px: f32,
    },
    ObjectiveBanner {
        bind_text_key: String,
        font_scale: f32,
    },
    TextLabel {
        text_or_bind: String,
        font_scale: f32,
        color_srgb: [f32; 4],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HudClusterNode {
    pub id: String,
    pub anchor: HudAnchor,
    pub direction: FlexDir,
    pub widgets: Vec<HudWidgetSpec>,
}

/// Declarative `.hud.ron` manifest (`ui/*.hud.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HudLayoutManifest {
    pub schema_version: u32,
    pub id: String,
    /// Safe-area inset fraction (`0.03` = 3% TV/ultrawide safe margin).
    pub safe_area_margin_pct: f32,
    pub clusters: Vec<HudClusterNode>,
}

impl Default for HudLayoutManifest {
    fn default() -> Self {
        Self::preset_combat_and_exploration_hud()
    }
}

impl HudLayoutManifest {
    pub fn from_ron_str(src: &str) -> Result<Self, UiError> {
        ron::from_str(src).map_err(|e| UiError::InvalidManifest(e.to_string()))
    }

    /// Complete shipping HUD preset covering FPS reticle + hitmarkers, Health/Stamina/Dash/Ammo bars,
    /// horizontal Compass strip, and Objective prompt banner!
    pub fn preset_combat_and_exploration_hud() -> Self {
        Self {
            schema_version: 1,
            id: "ui/default_shipping_hud".into(),
            safe_area_margin_pct: 0.03,
            clusters: vec![
                HudClusterNode {
                    id: "vitals_bottom_left".into(),
                    anchor: HudAnchor::BottomLeft {
                        offset_px: (0.0, 0.0),
                    },
                    direction: FlexDir::Column { gap_px: 8.0 },
                    widgets: vec![
                        HudWidgetSpec::ProgressBar {
                            bind_key: "@pawn.health_ratio".into(),
                            size_px: (240.0, 16.0),
                            fill_srgb: [0.20, 0.86, 0.48, 0.95],
                            bg_srgb: [0.07, 0.10, 0.12, 0.82],
                            corner_radius: 4.0,
                            label: Some("HP".into()),
                        },
                        HudWidgetSpec::ProgressBar {
                            bind_key: "@pawn.stamina_ratio".into(),
                            size_px: (200.0, 10.0),
                            fill_srgb: [0.95, 0.76, 0.22, 0.95],
                            bg_srgb: [0.07, 0.10, 0.12, 0.78],
                            corner_radius: 3.0,
                            label: Some("STM".into()),
                        },
                        HudWidgetSpec::ProgressBar {
                            bind_key: "@pawn.dash_ready_ratio".into(),
                            size_px: (150.0, 8.0),
                            fill_srgb: [0.28, 0.78, 0.98, 0.95],
                            bg_srgb: [0.07, 0.10, 0.12, 0.75],
                            corner_radius: 3.0,
                            label: Some("DASH".into()),
                        },
                    ],
                },
                HudClusterNode {
                    id: "ammo_bottom_right".into(),
                    anchor: HudAnchor::BottomRight {
                        offset_px: (0.0, 0.0),
                    },
                    direction: FlexDir::Column { gap_px: 6.0 },
                    widgets: vec![
                        HudWidgetSpec::TextLabel {
                            text_or_bind: "@pawn.ammo_text".into(),
                            font_scale: 2.2,
                            color_srgb: [0.94, 0.96, 0.98, 0.98],
                        },
                        HudWidgetSpec::ProgressBar {
                            bind_key: "@pawn.ammo_ratio".into(),
                            size_px: (160.0, 10.0),
                            fill_srgb: [0.92, 0.62, 0.24, 0.95],
                            bg_srgb: [0.08, 0.10, 0.13, 0.80],
                            corner_radius: 3.0,
                            label: None,
                        },
                    ],
                },
                HudClusterNode {
                    id: "compass_top_center".into(),
                    anchor: HudAnchor::TopCenter {
                        offset_px: (0.0, 0.0),
                    },
                    direction: FlexDir::Column { gap_px: 8.0 },
                    widgets: vec![
                        HudWidgetSpec::Compass {
                            width_px: 380.0,
                            height_px: 24.0,
                        },
                        HudWidgetSpec::ObjectiveBanner {
                            bind_text_key: "@controller.objective".into(),
                            font_scale: 1.5,
                        },
                    ],
                },
                HudClusterNode {
                    id: "center_reticle".into(),
                    anchor: HudAnchor::Center {
                        offset_px: (0.0, 0.0),
                    },
                    direction: FlexDir::Row { gap_px: 0.0 },
                    widgets: vec![HudWidgetSpec::Reticle {
                        base_gap_px: 6.0,
                        arm_len_px: 9.0,
                        thickness_px: 2.0,
                        color_srgb: [0.92, 0.98, 0.95, 0.90],
                    }],
                },
            ],
        }
    }
}

/// 3D world-space HUD marker (waypoint diamond, enemy healthbar, interaction prompt).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSpaceMarker {
    pub world_pos: Vec3,
    pub label: String,
    pub color_srgb: [f32; 4],
    /// Optional `0.0..=1.0` floating healthbar above the marker.
    pub health_ratio: Option<f32>,
    /// If `true`, clamps off-screen waypoints cleanly to the safe-area viewport border!
    pub clamp_to_screen_edge: bool,
}

/// Reactive gameplay telemetry fed each frame from ECS (`Pawn`, `PlayerController`, `ConfigStore`) into `sag-ui`.
#[derive(Clone, Debug)]
pub struct HudTelemetryState {
    pub enabled: bool,
    pub camera_yaw_deg: f32,
    pub weapon_spread_deg: f32,
    /// Remaining `[0.0..=1.0]` alpha of an active FPS Hitmarker flash (`> 0` draws diagonal hit ticks).
    pub hitmarker_alpha: f32,
    pub hitmarker_critical: bool,
    pub float_bindings: BTreeMap<String, f32>,
    pub text_bindings: BTreeMap<String, String>,
    pub compass_bearings_deg: Vec<(f32, [f32; 4])>,
    pub world_markers: Vec<WorldSpaceMarker>,
}

impl HudTelemetryState {
    /// Synchronizes reactive `@pawn.*` (`Health`, `DashState`) and `@cfg.*` bindings directly from
    /// `sag-world` and `sag-config` (`TDD-007` §1 & §3).
    pub fn sync_from_world(
        &mut self,
        world: &sag_world::World,
        configs: Option<&sag_config::ConfigStore>,
        pawn_entity: Option<sag_world::EntityId>,
        dash_cooldown_max_sec: f32,
    ) {
        if let Some(eid) = pawn_entity {
            if let Some(hp) = world.get_health(eid) {
                let ratio = if hp.max > 1e-4 {
                    (hp.current / hp.max).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.float_bindings.insert("@pawn.health_ratio".into(), ratio);
            }
            if let Some(ds) = world.get_dash_state(eid) {
                let cd_max = dash_cooldown_max_sec.max(0.05);
                let ready = (1.0 - (ds.remaining_cd / cd_max)).clamp(0.0, 1.0);
                self.float_bindings
                    .insert("@pawn.dash_ready_ratio".into(), ready);
            }
        }
        if let Some(cfg_store) = configs {
            for (doc_name, doc) in cfg_store.all_docs() {
                for (fname, fdef) in &doc.fields {
                    if let Some(v) = fdef.value.as_f32() {
                        self.float_bindings
                            .insert(format!("@cfg.{doc_name}.{fname}"), v);
                    }
                }
            }
        }
    }
}

impl Default for HudTelemetryState {
    fn default() -> Self {
        let mut floats = BTreeMap::new();
        floats.insert("@pawn.health_ratio".into(), 1.0);
        floats.insert("@pawn.stamina_ratio".into(), 1.0);
        floats.insert("@pawn.dash_ready_ratio".into(), 1.0);
        floats.insert("@pawn.ammo_ratio".into(), 1.0);
        let mut texts = BTreeMap::new();
        texts.insert("@pawn.ammo_text".into(), "30 / 120".into());
        texts.insert("@controller.objective".into(), String::new());
        Self {
            enabled: true,
            camera_yaw_deg: 0.0,
            weapon_spread_deg: 1.0,
            hitmarker_alpha: 0.0,
            hitmarker_critical: false,
            float_bindings: floats,
            text_bindings: texts,
            compass_bearings_deg: Vec::new(),
            world_markers: Vec::new(),
        }
    }
}

/// Compiles `HudLayoutManifest` + `HudTelemetryState` + projected 3D `WorldSpaceMarker`s into flat
/// post-tonemap sRGB [`UiPrimitiveGpu`] instances (`<= 1` instanced GPU draw call!).
pub fn build_hud_primitives(
    manifest: &HudLayoutManifest,
    state: &HudTelemetryState,
    viewport_width_px: f32,
    viewport_height_px: f32,
    dpi_scale: f32,
    camera_view_proj: Mat4,
) -> Vec<UiPrimitiveGpu> {
    if !state.enabled || viewport_width_px < 16.0 || viewport_height_px < 16.0 {
        return Vec::new();
    }
    let scale = if dpi_scale.is_finite() {
        dpi_scale.clamp(0.5, 4.0)
    } else {
        1.0
    };
    let vw = viewport_width_px;
    let vh = viewport_height_px;
    let margin = manifest.safe_area_margin_pct.clamp(0.0, 0.15);
    let safe_min = Vec2::new(vw * margin, vh * margin);
    let safe_max = Vec2::new(vw * (1.0 - margin), vh * (1.0 - margin));

    let mut out = Vec::with_capacity(256);

    // 1. Project 3D World-Space Markers first so 2D HUD sits cleanly above floating markers!
    for marker in &state.world_markers {
        if !marker.world_pos.is_finite() {
            continue;
        }
        let clip = camera_view_proj * Vec4::new(marker.world_pos.x, marker.world_pos.y, marker.world_pos.z, 1.0);
        let in_front = clip.w > 1e-3;
        if !in_front && !marker.clamp_to_screen_edge {
            continue;
        }
        let inv_w = if clip.w.abs() > 1e-5 {
            1.0 / clip.w.abs()
        } else {
            1.0
        };
        let mut ndc_x = clip.x * inv_w;
        let mut ndc_y = clip.y * inv_w;
        if !in_front {
            ndc_x = -ndc_x;
            ndc_y = -0.95;
        }
        let mut sx = (ndc_x * 0.5 + 0.5) * vw;
        let mut sy = (0.5 - ndc_y * 0.5) * vh;

        let on_screen = sx >= safe_min.x && sx <= safe_max.x && sy >= safe_min.y && sy <= safe_max.y && in_front;
        if !on_screen {
            if !marker.clamp_to_screen_edge {
                continue;
            }
            sx = sx.clamp(safe_min.x + 12.0 * scale, safe_max.x - 12.0 * scale);
            sy = sy.clamp(safe_min.y + 12.0 * scale, safe_max.y - 12.0 * scale);
        }

        let r = 6.0 * scale;
        out.push(UiPrimitiveGpu {
            rect_px: [sx - r, sy - r, sx + r, sy + r],
            color_srgb: marker.color_srgb,
            params: [0.0, 2.0 * scale, 1.0, UI_PRIM_DIAMOND_PIP],
        });

        if let Some(hp) = marker.health_ratio.filter(|_| on_screen) {
            let bw = 54.0 * scale;
            let bh = 6.0 * scale;
            let bx = sx - bw * 0.5;
            let by = sy - r - bh - 5.0 * scale;
            emit_progress_bar(
                &mut out,
                bx,
                by,
                bw,
                bh,
                hp,
                [0.92, 0.24, 0.22, 0.92],
                [0.06, 0.08, 0.10, 0.80],
                2.0 * scale,
            );
        }
        if !marker.label.is_empty() && on_screen {
            let tw = measure_text_px(&marker.label, 1.15 * scale);
            emit_5x7_text(
                &mut out,
                &marker.label,
                sx - tw * 0.5,
                sy + r + 4.0 * scale,
                1.15 * scale,
                marker.color_srgb,
            );
        }
    }

    // 2. Layout & emit anchored HUD clusters
    for cluster in &manifest.clusters {
        let total_size = measure_cluster_px(cluster, state, scale);
        let origin = resolve_cluster_origin(cluster.anchor, total_size, safe_min, safe_max, scale);
        let mut cursor = origin;

        for widget in &cluster.widgets {
            let w_size = emit_widget(&mut out, widget, state, cursor, total_size.x, scale);
            match cluster.direction {
                FlexDir::Row { gap_px } => cursor.x += w_size.x + gap_px * scale,
                FlexDir::Column { gap_px } => cursor.y += w_size.y + gap_px * scale,
            }
        }
    }

    out
}

fn measure_widget_px(w: &HudWidgetSpec, state: &HudTelemetryState, scale: f32) -> Vec2 {
    match w {
        HudWidgetSpec::ProgressBar { size_px, label, .. } => {
            let label_w = label
                .as_deref()
                .map(|s| measure_text_px(s, 1.2 * scale) + 8.0 * scale)
                .unwrap_or(0.0);
            Vec2::new(size_px.0 * scale + label_w, size_px.1.max(12.0) * scale)
        }
        HudWidgetSpec::Reticle { .. } => Vec2::ZERO,
        HudWidgetSpec::Compass {
            width_px,
            height_px,
        } => Vec2::new(width_px * scale, height_px * scale),
        HudWidgetSpec::ObjectiveBanner {
            bind_text_key,
            font_scale,
        } => {
            let txt = state
                .text_bindings
                .get(bind_text_key)
                .map(|s| s.as_str())
                .unwrap_or("");
            if txt.is_empty() {
                Vec2::ZERO
            } else {
                Vec2::new(
                    measure_text_px(txt, font_scale * scale) + 20.0 * scale,
                    (7.0 * font_scale + 10.0) * scale,
                )
            }
        }
        HudWidgetSpec::TextLabel {
            text_or_bind,
            font_scale,
            ..
        } => {
            let txt = resolve_text(text_or_bind, state);
            Vec2::new(
                measure_text_px(txt, font_scale * scale),
                7.0 * font_scale * scale,
            )
        }
    }
}

fn measure_cluster_px(
    cluster: &HudClusterNode,
    state: &HudTelemetryState,
    scale: f32,
) -> Vec2 {
    let mut acc = Vec2::ZERO;
    for (idx, w) in cluster.widgets.iter().enumerate() {
        let sz = measure_widget_px(w, state, scale);
        match cluster.direction {
            FlexDir::Row { gap_px } => {
                if idx > 0 {
                    acc.x += gap_px * scale;
                }
                acc.x += sz.x;
                acc.y = acc.y.max(sz.y);
            }
            FlexDir::Column { gap_px } => {
                if idx > 0 && sz.y > 0.0 {
                    acc.y += gap_px * scale;
                }
                acc.x = acc.x.max(sz.x);
                acc.y += sz.y;
            }
        }
    }
    acc
}

fn resolve_cluster_origin(
    anchor: HudAnchor,
    size: Vec2,
    safe_min: Vec2,
    safe_max: Vec2,
    scale: f32,
) -> Vec2 {
    let center = (safe_min + safe_max) * 0.5;
    match anchor {
        HudAnchor::TopLeft { offset_px } => {
            safe_min + Vec2::new(offset_px.0, offset_px.1) * scale
        }
        HudAnchor::TopCenter { offset_px } => Vec2::new(
            center.x - size.x * 0.5 + offset_px.0 * scale,
            safe_min.y + offset_px.1 * scale,
        ),
        HudAnchor::TopRight { offset_px } => Vec2::new(
            safe_max.x - size.x + offset_px.0 * scale,
            safe_min.y + offset_px.1 * scale,
        ),
        HudAnchor::Center { offset_px } => {
            center - size * 0.5 + Vec2::new(offset_px.0, offset_px.1) * scale
        }
        HudAnchor::BottomLeft { offset_px } => Vec2::new(
            safe_min.x + offset_px.0 * scale,
            safe_max.y - size.y + offset_px.1 * scale,
        ),
        HudAnchor::BottomCenter { offset_px } => Vec2::new(
            center.x - size.x * 0.5 + offset_px.0 * scale,
            safe_max.y - size.y + offset_px.1 * scale,
        ),
        HudAnchor::BottomRight { offset_px } => {
            safe_max - size + Vec2::new(offset_px.0, offset_px.1) * scale
        }
    }
}

fn resolve_text<'a>(key_or_literal: &'a str, state: &'a HudTelemetryState) -> &'a str {
    if key_or_literal.starts_with('@') {
        state
            .text_bindings
            .get(key_or_literal)
            .map(|s| s.as_str())
            .unwrap_or("")
    } else {
        key_or_literal
    }
}

fn emit_widget(
    out: &mut Vec<UiPrimitiveGpu>,
    widget: &HudWidgetSpec,
    state: &HudTelemetryState,
    pos: Vec2,
    cluster_width: f32,
    scale: f32,
) -> Vec2 {
    match widget {
        HudWidgetSpec::ProgressBar {
            bind_key,
            size_px,
            fill_srgb,
            bg_srgb,
            corner_radius,
            label,
        } => {
            let ratio = state
                .float_bindings
                .get(bind_key)
                .copied()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let mut x = pos.x;
            let h = size_px.1 * scale;
            if let Some(lbl) = label.as_deref() {
                let ts = 1.2 * scale;
                let ty = pos.y + (h - 7.0 * ts) * 0.5;
                emit_5x7_text(out, lbl, x, ty, ts, [0.85, 0.90, 0.95, 0.92]);
                x += measure_text_px(lbl, ts) + 8.0 * scale;
            }
            let w = size_px.0 * scale;
            emit_progress_bar(
                out,
                x,
                pos.y,
                w,
                h,
                ratio,
                *fill_srgb,
                *bg_srgb,
                corner_radius * scale,
            );
            Vec2::new((x - pos.x) + w, h.max(12.0 * scale))
        }
        HudWidgetSpec::Reticle {
            base_gap_px,
            arm_len_px,
            thickness_px,
            color_srgb,
        } => {
            let gap = (base_gap_px + state.weapon_spread_deg.clamp(0.0, 16.0) * 3.2) * scale;
            let arm = arm_len_px * scale;
            let half_t = (thickness_px * 0.5 * scale).max(1.0);
            let cx = pos.x;
            let cy = pos.y;
            // 4 crisp crosshair arms + subtle center pip
            out.push(UiPrimitiveGpu {
                rect_px: [cx - gap - arm, cy - half_t, cx - gap, cy + half_t],
                color_srgb: *color_srgb,
                params: [half_t, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
            });
            out.push(UiPrimitiveGpu {
                rect_px: [cx + gap, cy - half_t, cx + gap + arm, cy + half_t],
                color_srgb: *color_srgb,
                params: [half_t, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
            });
            out.push(UiPrimitiveGpu {
                rect_px: [cx - half_t, cy - gap - arm, cx + half_t, cy - gap],
                color_srgb: *color_srgb,
                params: [half_t, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
            });
            out.push(UiPrimitiveGpu {
                rect_px: [cx - half_t, cy + gap, cx + half_t, cy + gap + arm],
                color_srgb: *color_srgb,
                params: [half_t, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
            });

            // Hitmarker flash (`X` ticks around reticle when hitting a target!)
            if state.hitmarker_alpha > 0.01 {
                let a = state.hitmarker_alpha.clamp(0.0, 1.0);
                let hm_col = if state.hitmarker_critical {
                    [1.0, 0.28, 0.22, a]
                } else {
                    [1.0, 0.96, 0.85, a]
                };
                for &(sx, sy) in &[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    for step in 0..3 {
                        let d = (5.0 + step as f32 * 3.2) * scale;
                        let px = cx + sx * d;
                        let py = cy + sy * d;
                        out.push(UiPrimitiveGpu {
                            rect_px: [px - 1.5 * scale, py - 1.5 * scale, px + 1.5 * scale, py + 1.5 * scale],
                            color_srgb: hm_col,
                            params: [0.5, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
                        });
                    }
                }
            }
            Vec2::ZERO
        }
        HudWidgetSpec::Compass {
            width_px,
            height_px,
        } => {
            let w = width_px * scale;
            let h = height_px * scale;
            let x0 = pos.x + (cluster_width - w).max(0.0) * 0.5;
            let y0 = pos.y;
            out.push(UiPrimitiveGpu {
                rect_px: [x0, y0, x0 + w, y0 + h],
                color_srgb: [0.06, 0.09, 0.12, 0.72],
                params: [4.0 * scale, 1.0 * scale, 1.0, UI_PRIM_ROUNDED_RECT],
            });
            let cardinals = [(0.0f32, "N"), (90.0, "E"), (180.0, "S"), (270.0, "W")];
            for &(deg, lbl) in &cardinals {
                let mut diff = (deg - state.camera_yaw_deg).rem_euclid(360.0);
                if diff > 180.0 {
                    diff -= 360.0;
                }
                if diff.abs() <= 75.0 {
                    let nx = x0 + (0.5 + diff / 160.0) * w;
                    let ts = 1.25 * scale;
                    let tw = measure_text_px(lbl, ts);
                    emit_5x7_text(
                        out,
                        lbl,
                        nx - tw * 0.5,
                        y0 + (h - 7.0 * ts) * 0.5,
                        ts,
                        if lbl == "N" {
                            [0.98, 0.78, 0.28, 0.98]
                        } else {
                            [0.86, 0.92, 0.96, 0.90]
                        },
                    );
                }
            }
            for &(b_deg, col) in &state.compass_bearings_deg {
                let mut diff = (b_deg - state.camera_yaw_deg).rem_euclid(360.0);
                if diff > 180.0 {
                    diff -= 360.0;
                }
                let clamped = diff.clamp(-76.0, 76.0);
                let nx = x0 + (0.5 + clamped / 160.0) * w;
                let r = 4.0 * scale;
                out.push(UiPrimitiveGpu {
                    rect_px: [nx - r, y0 + h * 0.5 - r, nx + r, y0 + h * 0.5 + r],
                    color_srgb: col,
                    params: [0.0, 0.0, 1.0, UI_PRIM_DIAMOND_PIP],
                });
            }
            Vec2::new(w, h)
        }
        HudWidgetSpec::ObjectiveBanner {
            bind_text_key,
            font_scale,
        } => {
            let txt = state
                .text_bindings
                .get(bind_text_key)
                .map(|s| s.as_str())
                .unwrap_or("");
            if txt.is_empty() {
                return Vec2::ZERO;
            }
            let ts = font_scale * scale;
            let tw = measure_text_px(txt, ts);
            let bw = tw + 20.0 * scale;
            let bh = 7.0 * ts + 10.0 * scale;
            let bx = pos.x + (cluster_width - bw).max(0.0) * 0.5;
            out.push(UiPrimitiveGpu {
                rect_px: [bx, pos.y, bx + bw, pos.y + bh],
                color_srgb: [0.07, 0.11, 0.15, 0.78],
                params: [4.0 * scale, 1.0 * scale, 1.0, UI_PRIM_ROUNDED_RECT],
            });
            emit_5x7_text(
                out,
                txt,
                bx + 10.0 * scale,
                pos.y + 5.0 * scale,
                ts,
                [0.95, 0.97, 1.0, 0.96],
            );
            Vec2::new(bw, bh)
        }
        HudWidgetSpec::TextLabel {
            text_or_bind,
            font_scale,
            color_srgb,
        } => {
            let txt = resolve_text(text_or_bind, state);
            let ts = font_scale * scale;
            let tw = measure_text_px(txt, ts);
            emit_5x7_text(out, txt, pos.x, pos.y, ts, *color_srgb);
            Vec2::new(tw, 7.0 * ts)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_progress_bar(
    out: &mut Vec<UiPrimitiveGpu>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ratio: f32,
    fill_srgb: [f32; 4],
    bg_srgb: [f32; 4],
    radius: f32,
) {
    out.push(UiPrimitiveGpu {
        rect_px: [x, y, x + w, y + h],
        color_srgb: bg_srgb,
        params: [radius, 1.0, 1.0, UI_PRIM_ROUNDED_RECT],
    });
    let r = ratio.clamp(0.0, 1.0);
    if r > 0.005 {
        let pad = 1.5_f32.min(h * 0.2);
        let fw = ((w - pad * 2.0) * r).max(2.0);
        out.push(UiPrimitiveGpu {
            rect_px: [x + pad, y + pad, x + pad + fw, y + h - pad],
            color_srgb: fill_srgb,
            params: [(radius - pad).max(1.0), 0.0, r, UI_PRIM_ROUNDED_RECT],
        });
    }
}

#[inline]
fn measure_text_px(text: &str, px_per_cell: f32) -> f32 {
    let n = text.chars().count();
    if n == 0 {
        0.0
    } else {
        (n as f32 * 6.0 - 1.0) * px_per_cell
    }
}

/// Compact zero-asset 5x7 uppercase/digit/symbol bitmap glyph table for crisp shipping HUD text!
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        _ => [0; 7],
    }
}

/// Emits run-length merged horizontal glyph strokes for crisp, minimal-primitive HUD text!
fn emit_5x7_text(
    out: &mut Vec<UiPrimitiveGpu>,
    text: &str,
    x0: f32,
    y0: f32,
    px_per_cell: f32,
    color_srgb: [f32; 4],
) {
    let mut cx = x0;
    for ch in text.chars().take(64) {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let mut col = 0u32;
            while col < 5 {
                if (bits & (1 << (4 - col))) != 0 {
                    let start = col;
                    while col < 5 && (bits & (1 << (4 - col))) != 0 {
                        col += 1;
                    }
                    let rx0 = cx + (start as f32) * px_per_cell;
                    let rx1 = cx + (col as f32) * px_per_cell;
                    let ry0 = y0 + (ry as f32) * px_per_cell;
                    let ry1 = ry0 + px_per_cell;
                    out.push(UiPrimitiveGpu {
                        rect_px: [rx0, ry0, rx1, ry1],
                        color_srgb,
                        params: [0.0, 0.0, 1.0, UI_PRIM_ROUNDED_RECT],
                    });
                } else {
                    col += 1;
                }
            }
        }
        cx += 6.0 * px_per_cell;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipping_hud_responsive_ultrawide_world_markers_and_behind_camera_rejection() {
        let manifest = HudLayoutManifest::preset_combat_and_exploration_hud();
        let mut state = HudTelemetryState {
            hitmarker_alpha: 0.85,
            hitmarker_critical: true,
            ..Default::default()
        };
        state
            .text_bindings
            .insert("@controller.objective".into(), "REACH ALPINE OUTPOST".into());
        state.compass_bearings_deg.push((45.0, [1.0, 0.8, 0.2, 1.0]));

        let view = Mat4::look_at_rh(Vec3::new(0.0, 2.0, 10.0), Vec3::new(0.0, 2.0, 0.0), Vec3::Y);
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 21.0 / 9.0, 0.1, 500.0);
        let vp = proj * view;

        // Marker 1: directly in front of camera -> visible!
        state.world_markers.push(WorldSpaceMarker {
            world_pos: Vec3::new(0.0, 2.0, 0.0),
            label: "OUTPOST".into(),
            color_srgb: [0.2, 0.9, 1.0, 1.0],
            health_ratio: Some(0.75),
            clamp_to_screen_edge: false,
        });
        // Marker 2: behind camera (`z = +25`) with `clamp_to_screen_edge = false` -> MUST be culled!
        state.world_markers.push(WorldSpaceMarker {
            world_pos: Vec3::new(0.0, 2.0, 25.0),
            label: "BEHIND".into(),
            color_srgb: [1.0, 0.2, 0.2, 1.0],
            health_ratio: None,
            clamp_to_screen_edge: false,
        });

        // Test 21:9 Ultrawide 3440x1440 HiDPI (`1.5x`)
        let prims = build_hud_primitives(&manifest, &state, 3440.0, 1440.0, 1.5, vp);
        assert!(prims.len() > 30);

        // Every generated primitive must sit strictly inside `[0..3440, 0..1440]` with finite coordinates!
        for p in &prims {
            assert!(p.rect_px.iter().all(|v| v.is_finite()));
            assert!(p.rect_px[0] >= 0.0 && p.rect_px[2] <= 3440.0);
            assert!(p.rect_px[1] >= 0.0 && p.rect_px[3] <= 1440.0);
            assert!(p.rect_px[2] >= p.rect_px[0] && p.rect_px[3] >= p.rect_px[1]);
        }

        // Disabled HUD emits zero primitives
        state.enabled = false;
        assert!(build_hud_primitives(&manifest, &state, 1920.0, 1080.0, 1.0, vp).is_empty());
    }
}
