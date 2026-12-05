use std::collections::BTreeMap;
use std::path::PathBuf;

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Highlight mode constants for [`MeshInstanceInput::highlight_mode`] (Director Information Bridge).
pub const HIGHLIGHT_NONE: u32 = 0;
pub const HIGHLIGHT_SELECTED: u32 = 1;
pub const HIGHLIGHT_UNREVIEWED_ADDED: u32 = 2;
pub const HIGHLIGHT_UNREVIEWED_MODIFIED: u32 = 3;
pub const HIGHLIGHT_HUMAN_LOCKED: u32 = 4;

/// Maximum number of active point lights supported per frame in Forward+ uniforms.
pub const MAX_POINT_LIGHTS: usize = 32;

/// Projection mode for [`CameraUniformData`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CameraMode {
    /// Right-handed 3D perspective projection (`wgpu` `[0, 1]` NDC depth).
    Perspective3D {
        fov_y_deg: f32,
        near: f32,
        far: f32,
    },
    /// Right-handed 2D/2.5D orthographic projection (`wgpu` `[0, 1]` NDC depth).
    Orthographic2D {
        half_height: f32,
        near: f32,
        far: f32,
    },
}

impl Default for CameraMode {
    fn default() -> Self {
        Self::Perspective3D {
            fov_y_deg: 60.0,
            near: 0.1,
            far: 500.0,
        }
    }
}

/// Camera transform and projection parameters submitted per render frame.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraUniformData {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub mode: CameraMode,
}

impl Default for CameraUniformData {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 10.0, 16.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            mode: CameraMode::default(),
        }
    }
}

impl CameraUniformData {
    /// Computes a safe right-handed look-at view matrix.
    ///
    /// Guards against degenerate `position == target` or parallel `forward`/`up` vectors so
    /// the returned matrix is always finite.
    pub fn view(&self) -> Mat4 {
        let mut forward = self.target - self.position;
        if forward.length_squared() < 1e-8 {
            forward = Vec3::NEG_Z;
        } else {
            forward = forward.normalize();
        }

        let mut up = if self.up.length_squared() < 1e-8 {
            Vec3::Y
        } else {
            self.up.normalize()
        };

        if forward.dot(up).abs() > 0.999 {
            up = if forward.y.abs() > 0.9 {
                Vec3::Z
            } else {
                Vec3::Y
            };
        }

        Mat4::look_at_rh(self.position, self.position + forward, up)
    }

    /// Computes a right-handed `wgpu`-compatible projection matrix (`z` in `[0, 1]`).
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let safe_aspect = if aspect.is_finite() && aspect > 1e-4 {
            aspect
        } else {
            1.0
        };

        match self.mode {
            CameraMode::Perspective3D {
                fov_y_deg,
                near,
                far,
            } => {
                let fov = fov_y_deg.clamp(1.0, 175.0).to_radians();
                let n = near.max(1e-4);
                let f = far.max(n + 1e-3);
                Mat4::perspective_rh(fov, safe_aspect, n, f)
            }
            CameraMode::Orthographic2D {
                half_height,
                near,
                far,
            } => {
                let hh = half_height.abs().max(1e-4);
                let hw = hh * safe_aspect;
                let (n, f) = if (far - near).abs() < 1e-4 {
                    (near, near + 1.0)
                } else {
                    (near, far)
                };
                Mat4::orthographic_rh(-hw, hw, -hh, hh, n, f)
            }
        }
    }

    /// Computes combined `proj * view` matrix for the given viewport aspect ratio (`width / height`).
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// Returns `(near, far)` clip plane distances for this camera mode.
    pub fn near_far(&self) -> (f32, f32) {
        match self.mode {
            CameraMode::Perspective3D { near, far, .. } => {
                let n = near.max(1e-4);
                (n, far.max(n + 1e-3))
            }
            CameraMode::Orthographic2D { near, far, .. } => (near, far),
        }
    }

    /// Returns `true` if the camera uses [`CameraMode::Orthographic2D`].
    pub fn is_orthographic(&self) -> bool {
        matches!(self.mode, CameraMode::Orthographic2D { .. })
    }
}

/// Dynamic point light description for the Forward+ light buffer.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointLightInput {
    pub position: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for PointLightInput {
    fn default() -> Self {
        Self {
            position: [0.0, 3.0, 0.0],
            radius: 10.0,
            color: [1.0, 0.9, 0.75],
            intensity: 4.0,
        }
    }
}

/// Primary directional sun light with shadow casting.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLightInput {
    /// World-space light travel direction (from sun toward scene).
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Default for DirectionalLightInput {
    fn default() -> Self {
        Self {
            direction: [-0.45, -0.82, -0.35],
            color: [1.0, 0.96, 0.88],
            intensity: 2.6,
        }
    }
}

/// Single renderable 3D mesh instance referencing an asset slot in `sag-assets`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshInstanceInput {
    pub entity_id: u64,
    pub slot_id: String,
    pub model: Mat4,
    /// `0 = None`, `1 = Selected`, `2 = UnreviewedAdded`, `3 = UnreviewedModified`, `4 = HumanLocked`.
    pub highlight_mode: u32,
}

/// 48-byte instanced 2D/2.5D sprite quad submitted in orthographic or mixed scenes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize)]
pub struct SpriteInstance2D {
    /// `[x, y, scale_x, scale_y]` in world coordinates.
    pub pos_scale: [f32; 4],
    /// Linear RGBA tint color.
    pub color: [f32; 4],
    /// Depth/sort layer (smaller renders first / farther back).
    pub z_layer: f32,
    pub _pad: [f32; 3],
}

impl SpriteInstance2D {
    pub const fn new(pos_scale: [f32; 4], color: [f32; 4], z_layer: f32) -> Self {
        Self {
            pos_scale,
            color,
            z_layer,
            _pad: [0.0; 3],
        }
    }
}

/// Physical-pixel sub-rectangle of the window swapchain occupied by `DockTab::MainViewport`
/// (`TDD-003` §2 & Risk #4: zero-blit central scissor hole).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ViewportRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ViewportRect {
    /// Clamps this rect safely inside `[0..max_w, 0..max_h]` with at least `1x1` extent.
    pub fn clamp_to_surface(self, max_w: u32, max_h: u32) -> Self {
        let mw = max_w.max(1);
        let mh = max_h.max(1);
        let x = self.x.min(mw - 1);
        let y = self.y.min(mh - 1);
        let width = self.width.max(1).min(mw - x);
        let height = self.height.max(1).min(mh - y);
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn aspect_ratio(self) -> f32 {
        self.width.max(1) as f32 / self.height.max(1) as f32
    }
}

/// Active 3D manipulation gizmo mode (`W` = Move, `E` = Rotate, `R` = Scale, `TDD-003` §1–§3).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum GizmoModeKind {
    Move,
    Rotate,
    Scale,
}

/// Hovered or dragged 3D gizmo handle highlighted in bright gold.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum GizmoAxisId {
    #[default]
    None,
    X,
    Y,
    Z,
    XY,
    XZ,
    YZ,
    Uniform,
}

/// Screen-constant 3D Transform Gizmo draw specification rendered post-scene with cleared depth.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GizmoDrawSpec {
    pub origin: Vec3,
    pub rotation: Quat,
    pub world_scale: f32,
    pub mode: GizmoModeKind,
    pub active_axis: GizmoAxisId,
}

/// Rich semantic legend entry written to `semantic_legend.json` during `sag capture` (`TDD-002` §2).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SemanticLegendEntry {
    pub entity_id: u64,
    pub slot_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archetype_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_id: Option<String>,
}

/// Wireframe / translucent bounding box overlay for Informative Volumes and debug zones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumeOverlayBox {
    pub volume_id: String,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub color: [f32; 4],
    pub selected: bool,
}

/// Complete double-buffered render snapshot extracted from `sag-world` each frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderFrameInput {
    pub camera: CameraUniformData,
    pub sun: DirectionalLightInput,
    pub point_lights: Vec<PointLightInput>,
    pub instances: Vec<MeshInstanceInput>,
    pub sprites_2d: Vec<SpriteInstance2D>,
    pub volumes: Vec<VolumeOverlayBox>,
    pub show_wireframes: bool,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
}

impl Default for RenderFrameInput {
    fn default() -> Self {
        Self {
            camera: CameraUniformData::default(),
            sun: DirectionalLightInput::default(),
            point_lights: Vec::new(),
            instances: Vec::new(),
            sprites_2d: Vec::new(),
            volumes: Vec::new(),
            show_wireframes: false,
            fog_color: [0.16, 0.21, 0.28],
            fog_density: 0.008,
        }
    }
}

impl RenderFrameInput {
    /// Deterministically groups mesh instances by `slot_id` (using `BTreeMap`) for GPU instancing.
    ///
    /// Preserves insertion order within each slot bucket and orders slot keys lexicographically.
    pub fn batch_instances_by_slot(&self) -> BTreeMap<&str, Vec<&MeshInstanceInput>> {
        let mut batches: BTreeMap<&str, Vec<&MeshInstanceInput>> = BTreeMap::new();
        for inst in &self.instances {
            batches.entry(inst.slot_id.as_str()).or_default().push(inst);
        }
        batches
    }

    /// Returns a back-to-front deterministically sorted copy of `sprites_2d` ordered by `z_layer`.
    pub fn sorted_sprites_2d(&self) -> Vec<SpriteInstance2D> {
        let mut sorted = self.sprites_2d.clone();
        sorted.sort_by(|a, b| a.z_layer.total_cmp(&b.z_layer));
        sorted
    }
}

/// Offscreen perception render pass produced for AI multimodal agents (`sag capture`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VisionPassKind {
    Rgb,
    Depth,
    SemanticId,
    NavmeshWireframe,
}

impl VisionPassKind {
    /// Canonical snake_case key used in [`VisionCaptureResult::files`].
    pub const fn key(&self) -> &'static str {
        match self {
            VisionPassKind::Rgb => "rgb",
            VisionPassKind::Depth => "depth",
            VisionPassKind::SemanticId => "semantic_id",
            VisionPassKind::NavmeshWireframe => "navmesh_wireframe",
        }
    }

    /// Output PNG filename written inside `out_dir`.
    pub const fn file_name(&self) -> &'static str {
        match self {
            VisionPassKind::Rgb => "rgb.png",
            VisionPassKind::Depth => "depth.png",
            VisionPassKind::SemanticId => "semantic_id.png",
            VisionPassKind::NavmeshWireframe => "navmesh_wireframe.png",
        }
    }
}

/// Request describing resolution and pass set for an offscreen Agent Vision capture.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionCaptureRequest {
    pub width: u32,
    pub height: u32,
    pub passes: Vec<VisionPassKind>,
}

impl Default for VisionCaptureRequest {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 576,
            passes: vec![
                VisionPassKind::Rgb,
                VisionPassKind::Depth,
                VisionPassKind::SemanticId,
                VisionPassKind::NavmeshWireframe,
            ],
        }
    }
}

/// Artifact paths and semantic color legend returned by `capture_vision_passes`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionCaptureResult {
    /// Map from pass key (e.g. `"rgb"`, `"depth"`, `"semantic_id"`, `"navmesh_wireframe"`,
    /// `"semantic_legend"`) to the written output file path.
    pub files: BTreeMap<String, PathBuf>,
    /// Map from `#RRGGBB` flat color in `semantic_id.png` to canonical `entity_id`.
    pub semantic_legend: BTreeMap<String, u64>,
}

/// Per-frame draw call and resource statistics reported to telemetry and Director HUD.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub triangle_count: u32,
    pub instance_count: u32,
    pub gpu_mesh_count: usize,
}

/// Errors produced by `sag-render` initialization, rendering, or offscreen capture.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,

    #[error("failed to create GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    #[error("failed to create wgpu surface: {0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),

    #[error("surface acquisition failed: {0}")]
    Surface(#[from] wgpu::SurfaceError),

    #[error("surface reported no supported formats or present modes")]
    SurfaceUnsupported,

    #[error("invalid render target dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("failed to map GPU staging buffer: {0}")]
    BufferMap(String),

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to encode vision PNG image: {0}")]
    Image(#[from] image::ImageError),

    #[error("failed to serialize vision legend JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("render backend error: {0}")]
    Backend(String),
}

/// Deterministically derives a bright, non-black RGB triplet for a given `entity_id`
/// (with an optional collision-avoidance `salt`).
pub fn entity_id_to_rgb(entity_id: u64, salt: u32) -> [u8; 3] {
    let mut bytes = [0u8; 12];
    bytes[..8].copy_from_slice(&entity_id.to_le_bytes());
    bytes[8..12].copy_from_slice(&salt.to_le_bytes());
    let digest = sag_kernel::hash_bytes(&bytes);
    // Keep channels in [36, 248] so entities stay visually distinct from [0, 0, 0] background.
    let r = 36 + (digest[0] % 213);
    let g = 36 + (digest[1] % 213);
    let b = 36 + (digest[2] % 213);
    [r, g, b]
}

/// Formats an RGB triplet as an uppercase `#RRGGBB` hex string.
pub fn rgb_to_hex(rgb: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2])
}
