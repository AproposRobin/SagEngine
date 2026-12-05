use std::path::Path;

use sag_assets::{AssetRegistry, MeshData};

use crate::types::{
    RenderError, RenderFrameInput, RenderStats, VisionCaptureRequest, VisionCaptureResult,
};

/// Platform-agnostic Rendering Hardware Interface (RHI) abstraction.
///
/// Desktop & Mobile use [`crate::WgpuRenderer`] over `wgpu` (DX12, Vulkan, Metal), while
/// Phase 4 console ports (PS5 AGC / Xbox GDK / Switch NVN) can implement this exact trait without altering
/// gameplay, `sag-assets`, or Agent Vision orchestration.
pub trait RenderBackend {
    /// Uploads (or hot-swaps if the content hash changed) a CPU [`MeshData`] mesh for `slot_id`.
    fn upload_mesh(&mut self, slot_id: &str, mesh: &MeshData) -> Result<(), RenderError>;

    /// Renders a complete frame (shadows, Forward+ PBR 3D, 2D sprites, volume wireframes, and
    /// GPU pick target), automatically syncing any hot-swapped meshes from `registry`.
    fn render_frame(
        &mut self,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
    ) -> Result<(), RenderError>;

    /// Reads the rendered semantic Entity-ID target at pixel coordinates `(px, py)` and returns
    /// the corresponding `entity_id`, or `None` if the pixel hit the background or is out of bounds.
    fn pick_entity_at(&self, px: u32, py: u32) -> Option<u64>;

    /// Executes requested offscreen Agent Vision passes (`rgb`, `depth`, `semantic_id`,
    /// `navmesh_wireframe`) without disturbing the interactive swapchain, writing PNG artifacts
    /// and the semantic color legend JSON into `out_dir`.
    fn capture_vision_passes(
        &mut self,
        req: &VisionCaptureRequest,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
        out_dir: &Path,
    ) -> Result<VisionCaptureResult, RenderError>;

    /// Resizes viewport-dependent swapchain, depth, and pick buffers.
    fn resize(&mut self, width: u32, height: u32);

    /// Returns draw call, triangle, instance, and resident GPU mesh statistics from the last frame.
    fn stats(&self) -> RenderStats;
}
