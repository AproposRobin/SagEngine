//! Native `egui 0.30` + `egui-wgpu 0.30` + `egui-winit 0.30` overlay renderer and spatial
//! highlight / volume wireframe bridge helpers for `sag-render`.

use std::collections::BTreeMap;

use glam::Vec3;
use sag_bus::{
    ChangeLedgerEntry, EntityChangeKind, InformativeVolume, ReviewState, VolumeShape,
};
use sag_net::MeshZoneInspectorSnapshot;
use sag_render::{
    VolumeOverlayBox, HIGHLIGHT_HUMAN_LOCKED, HIGHLIGHT_NONE, HIGHLIGHT_SELECTED,
    HIGHLIGHT_UNREVIEWED_ADDED, HIGHLIGHT_UNREVIEWED_MODIFIED,
};
use sag_world::{EntityId, FLAG_HUMAN_LOCKED, FLAG_UNREVIEWED};

use crate::state::LayerVisibility;

struct PreparedEguiFrame {
    paint_jobs: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,
}

/// Native `wgpu 23` + `winit 0.30` + `egui 0.30` HUD overlay renderer designed to composite
/// cleanly inside [`sag_render::WgpuRenderer::render_frame_with_overlay`].
pub struct EguiOverlayRenderer {
    ctx: egui::Context,
    winit_state: egui_winit::State,
    renderer: egui_wgpu::Renderer,
    pending_frame: Option<PreparedEguiFrame>,
    pending_textures_set: Vec<(egui::TextureId, egui::epaint::ImageDelta)>,
    pending_textures_free: Vec<egui::TextureId>,
}

impl EguiOverlayRenderer {
    /// Initializes an [`EguiOverlayRenderer`] bound to the given `wgpu::Device`,
    /// swapchain/offscreen `surface_format`, and `winit` [`winit::window::Window`].
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        window: &winit::window::Window,
    ) -> Self {
        let ctx = egui::Context::default();
        apply_director_theme(&ctx);

        let max_texture_side = device.limits().max_texture_dimension_2d as usize;
        let winit_state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(max_texture_side),
        );
        let renderer = egui_wgpu::Renderer::new(device, surface_format, None, 1, false);

        Self {
            ctx,
            winit_state,
            renderer,
            pending_frame: None,
            pending_textures_set: Vec::new(),
            pending_textures_free: Vec::new(),
        }
    }

    /// Forwards a `winit` [`winit::event::WindowEvent`] to `egui-winit`.
    ///
    /// Check `response.consumed` before routing viewport clicks or camera controls to gameplay.
    pub fn on_window_event(
        &mut self,
        window: &winit::window::Window,
        event: &winit::event::WindowEvent,
    ) -> egui_winit::EventResponse {
        self.winit_state.on_window_event(window, event)
    }

    /// Returns a reference to the underlying [`egui::Context`].
    pub fn context(&self) -> &egui::Context {
        &self.ctx
    }

    /// Returns `true` if `egui` currently wants pointer input (e.g. hovering or dragging a panel).
    pub fn wants_pointer_input(&self) -> bool {
        self.ctx.wants_pointer_input()
    }

    /// Returns `true` if `egui` currently wants keyboard input (e.g. typing inside a note/brief box).
    pub fn wants_keyboard_input(&self) -> bool {
        self.ctx.wants_keyboard_input()
    }

    /// Returns `true` if the pointer is currently positioned over any `egui` HUD area.
    pub fn is_pointer_over_area(&self) -> bool {
        self.ctx.is_pointer_over_area()
    }

    /// Runs `run_ui` for the current frame, handles `winit` platform outputs (cursor, clipboard),
    /// tessellates paint jobs, and queues texture updates for [`Self::render_prepared`].
    ///
    /// Splitting [`Self::prepare_frame`] from [`Self::render_prepared`] allows `sag-app` to collect
    /// [`crate::DirectorAction`]s before invoking `WgpuRenderer::render_frame_with_overlay`.
    pub fn prepare_frame<R>(
        &mut self,
        window: &winit::window::Window,
        mut run_ui: impl FnMut(&egui::Context) -> R,
    ) -> R {
        let raw_input = self.winit_state.take_egui_input(window);
        let mut result: Option<R> = None;
        let full_output = self.ctx.run(raw_input, |ctx| {
            result = Some(run_ui(ctx));
        });

        self.winit_state
            .handle_platform_output(window, full_output.platform_output);

        let pixels_per_point = full_output.pixels_per_point;
        let paint_jobs = self.ctx.tessellate(full_output.shapes, pixels_per_point);

        self.pending_textures_set
            .extend(full_output.textures_delta.set);
        self.pending_textures_free
            .extend(full_output.textures_delta.free);
        self.pending_frame = Some(PreparedEguiFrame {
            paint_jobs,
            pixels_per_point,
        });

        result.expect("egui::Context::run always invokes the UI closure exactly once")
    }

    /// Uploads queued `egui` textures/buffers and encodes the HUD render pass over `target_view`
    /// using `LoadOp::Load` so the 3D scene rendered by `sag-render` stays intact beneath the HUD.
    pub fn render_prepared(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let Some(prepared) = self.pending_frame.take() else {
            return;
        };

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: prepared.pixels_per_point.max(0.1),
        };

        for (id, image_delta) in self.pending_textures_set.drain(..) {
            self.renderer.update_texture(device, queue, id, &image_delta);
        }

        let extra_cmds = self.renderer.update_buffers(
            device,
            queue,
            encoder,
            &prepared.paint_jobs,
            &screen_descriptor,
        );
        if !extra_cmds.is_empty() {
            queue.submit(extra_cmds);
        }

        {
            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_director_egui_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut render_pass = render_pass.forget_lifetime();
            self.renderer
                .render(&mut render_pass, &prepared.paint_jobs, &screen_descriptor);
        }

        for id in self.pending_textures_free.drain(..) {
            self.renderer.free_texture(&id);
        }
    }

    /// Single-step convenience combining [`Self::prepare_frame`] and [`Self::render_prepared`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_overlay<R>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        window: &winit::window::Window,
        width: u32,
        height: u32,
        run_ui: impl FnMut(&egui::Context) -> R,
    ) -> R {
        let out = self.prepare_frame(window, run_ui);
        self.render_prepared(device, queue, encoder, target_view, width, height);
        out
    }

    /// Registers or updates an offscreen `wgpu::TextureView` (such as `ObjectEditorPreview`)
    /// directly in `egui_wgpu::Renderer` with zero CPU readback (`TDD-003` §3).
    pub fn register_or_update_preview_texture(
        &mut self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        existing: Option<egui::TextureId>,
    ) -> egui::TextureId {
        if let Some(id) = existing {
            self.renderer.update_egui_texture_from_wgpu_texture(
                device,
                view,
                wgpu::FilterMode::Linear,
                id,
            );
            id
        } else {
            self.renderer
                .register_native_texture(device, view, wgpu::FilterMode::Linear)
        }
    }
}

/// Applies the clean, high-contrast translucent dark theme for the Viewport Information Bridge.
pub fn apply_director_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_rgba_unmultiplied(18, 22, 30, 232);
    visuals.panel_fill = egui::Color32::from_rgba_unmultiplied(15, 19, 26, 228);
    visuals.extreme_bg_color = egui::Color32::from_rgb(11, 14, 20);
    visuals.selection.bg_fill = egui::Color32::from_rgb(36, 114, 194);
    visuals.window_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 70, 92));
    ctx.set_visuals(visuals);
}

/// Converts active [`InformativeVolume`] entries into deterministic [`VolumeOverlayBox`] wireframes
/// for [`sag_render::RenderFrameInput::volumes`].
pub fn build_volume_overlays(
    volumes: &BTreeMap<String, InformativeVolume>,
    selected_volume: Option<&str>,
    visible: bool,
) -> Vec<VolumeOverlayBox> {
    if !visible {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(volumes.len());
    for volume in volumes.values() {
        let selected = selected_volume.is_some_and(|sel| sel == volume.id);
        let (center, half_extents) = match &volume.shape {
            VolumeShape::OrientedBox {
                center,
                half_extents,
                ..
            } => (
                Vec3::from_array(*center),
                Vec3::from_array(*half_extents).abs().max(Vec3::splat(0.05)),
            ),
            _ => {
                let (min, max) = volume.shape.aabb();
                (
                    (min + max) * 0.5,
                    ((max - min) * 0.5).max(Vec3::splat(0.05)),
                )
            }
        };

        let color = if selected {
            [0.20, 0.88, 1.00, 0.92]
        } else if volume.locked {
            [0.98, 0.78, 0.22, 0.72]
        } else {
            [0.24, 0.64, 0.96, 0.52]
        };

        out.push(VolumeOverlayBox {
            volume_id: volume.id.clone(),
            center,
            half_extents,
            color,
            selected,
        });
    }

    out
}

/// Converts live `sag-net-mesh` authority zones (`256m` `WorldCell`s + `64m` hot-split sub-cells)
/// into color-coded 3D viewport wireframe overlays when `ServerMeshInspector` (`F4`) is active (`TDD-006` §6).
pub fn build_mesh_zone_overlays(
    mesh: Option<&MeshZoneInspectorSnapshot>,
    visible: bool,
) -> Vec<VolumeOverlayBox> {
    if !visible {
        return Vec::new();
    }
    let Some(snap) = mesh else {
        return Vec::new();
    };
    const NODE_PALETTE: [[f32; 4]; 4] = [
        [0.22, 0.85, 0.55, 0.85],
        [0.28, 0.78, 0.96, 0.85],
        [0.96, 0.70, 0.22, 0.85],
        [0.72, 0.48, 0.98, 0.85],
    ];
    let mut out = Vec::with_capacity(snap.zones.len());
    for z in &snap.zones {
        let color = NODE_PALETTE[(z.owner_node as usize) % NODE_PALETTE.len()];
        let (center, half_extents) = if let Some([sx, _sy, sz]) = z.sub_octant_64m {
            let cx = (z.cell[0] as f32) * 256.0 - 128.0 + (sx as f32) * 64.0 + 32.0;
            let cz = (z.cell[2] as f32) * 256.0 - 128.0 + (sz as f32) * 64.0 + 32.0;
            (Vec3::new(cx, 12.0, cz), Vec3::new(31.8, 12.0, 31.8))
        } else {
            let cx = (z.cell[0] as f32) * 256.0;
            let cz = (z.cell[2] as f32) * 256.0;
            (Vec3::new(cx, 16.0, cz), Vec3::new(127.6, 16.0, 127.6))
        };
        out.push(VolumeOverlayBox {
            volume_id: format!(
                "mesh_zone_{}_{}_{}_n{}",
                z.cell[0], z.cell[1], z.cell[2], z.owner_node
            ),
            center,
            half_extents,
            color,
            selected: z.sub_octant_64m.is_some(),
        });
    }
    out
}

/// Computes the deterministic `sag-render` [`sag_render::MeshInstanceInput::highlight_mode`]
/// for a live entity following strict priority:
///
/// `Selected > UnreviewedAdded > UnreviewedModified > HumanLocked > None`.
pub fn compute_entity_highlight(
    entity_id: u64,
    flags: u8,
    selected_entity: Option<u64>,
    ledger: &[ChangeLedgerEntry],
    layers: &LayerVisibility,
) -> u32 {
    let target_canonical = EntityId::upgrade_legacy_v1_raw(entity_id).canonical();

    if selected_entity
        .is_some_and(|sel| EntityId::upgrade_legacy_v1_raw(sel).canonical() == target_canonical)
    {
        return HIGHLIGHT_SELECTED;
    }

    if layers.change_glow {
        let mut saw_unreviewed_added = false;
        let mut saw_unreviewed_modified = false;

        for entry in ledger.iter().rev() {
            if entry.review_state != ReviewState::Unreviewed {
                continue;
            }
            for rec in &entry.affected_entities {
                if EntityId::upgrade_legacy_v1_raw(rec.entity_id).canonical() == target_canonical {
                    match rec.kind {
                        EntityChangeKind::Added => saw_unreviewed_added = true,
                        EntityChangeKind::Modified => saw_unreviewed_modified = true,
                        EntityChangeKind::Deleted => {}
                    }
                }
            }
        }

        if saw_unreviewed_added {
            return HIGHLIGHT_UNREVIEWED_ADDED;
        }
        if saw_unreviewed_modified || (flags & FLAG_UNREVIEWED) != 0 {
            return HIGHLIGHT_UNREVIEWED_MODIFIED;
        }
    }

    if (flags & FLAG_HUMAN_LOCKED) != 0 {
        return HIGHLIGHT_HUMAN_LOCKED;
    }

    HIGHLIGHT_NONE
}
