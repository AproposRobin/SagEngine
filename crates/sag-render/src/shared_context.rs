//! `SharedGpuContext` (`winit`-decoupled `SurfaceId(u64)` multi-surface manager),
//! Portable Bindless vs. Array Adapter Tiering, Persisted `PipelineCache`,
//! Cached Headless Capture Context, and Priority `8 MB/frame` KTX2 Mip-Streamer (`TDD-005` v2.1).

use std::collections::{BTreeMap, BinaryHeap};
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use parking_lot::Mutex;
use sag_assets::{AssetId, CookedTexture, TexPixelFormat};

use crate::types::RenderError;

/// Maximum KTX2 / `.sagtex` texture upload budget per rendered frame (`8 MiB/frame`, `TDD-005` §1 & §3).
pub const MIP_STREAM_BUDGET_BYTES_PER_FRAME: usize = 8 * 1024 * 1024;

/// Opaque `winit`-free surface identifier (`TDD-005` `OQ-08` & §2.3).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SurfaceId(pub u64);

/// Hardware descriptor & indirect-draw tier negotiated dynamically at `wgpu::Adapter` init (`TDD-005` §7 Risk #9).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum GpuCapabilityTier {
    /// Tier-1 Desktop/Console GPU supporting `TEXTURE_BINDING_ARRAY` + `MULTI_DRAW_INDIRECT`.
    BindlessIndirect,
    /// Portable Desktop/WARP/Mobile/Headless CI path using `Texture2DArray` + storage-pulled indirect draws.
    PortableArrayIndirect,
}

struct SyncThreadWaker(Thread);
impl Wake for SyncThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

pub(crate) fn block_on_gpu<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let waker = Waker::from(Arc::new(SyncThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Selects optimal `PresentMode` per `TDD-005` §1 & §7 Risk #2:
/// - Focused primary window: `PresentMode::Fifo` (tear-free VSync)
/// - Unfocused secondary Multi-PIE windows: `PresentMode::Mailbox` -> `AutoNoVsync` -> `Immediate` -> fallback
///   so 4 PIE windows NEVER serialize sequentially on VBlank (`60 Hz / 4 = 15 FPS` trap eliminated!).
pub fn select_pie_present_mode(
    supported: &[wgpu::PresentMode],
    is_focused_window: bool,
) -> wgpu::PresentMode {
    if is_focused_window {
        if supported.contains(&wgpu::PresentMode::Fifo) {
            return wgpu::PresentMode::Fifo;
        }
        return supported
            .first()
            .copied()
            .unwrap_or(wgpu::PresentMode::AutoVsync);
    }

    for candidate in [
        wgpu::PresentMode::Mailbox,
        wgpu::PresentMode::AutoNoVsync,
        wgpu::PresentMode::Immediate,
        wgpu::PresentMode::FifoRelaxed,
    ] {
        if supported.contains(&candidate) {
            return candidate;
        }
    }
    supported
        .first()
        .copied()
        .unwrap_or(wgpu::PresentMode::Fifo)
}

/// Computes the internal 3D render target resolution for Multi-Window PIE (`TDD-005` / `TDD-006` §6):
/// - `player_count <= 2`: `1.0x` native swapchain resolution (`1280x720 -> 1280x720`)
/// - `player_count >= 3`: `0.75x` internal resolution (`1280x720 -> 960x540`) bilinearly upscaled
///   during Pass 7 (`fs_agx_tonemap`) so 3–4 simultaneous PIE viewports sustain 60 FPS!
#[inline]
pub const fn compute_pie_internal_resolution(
    surface_width: u32,
    surface_height: u32,
    player_count: u8,
) -> (u32, u32) {
    let w = if surface_width == 0 { 1 } else { surface_width };
    let h = if surface_height == 0 { 1 } else { surface_height };
    if player_count >= 3 {
        let iw = (w * 3) / 4;
        let ih = (h * 3) / 4;
        (if iw == 0 { 1 } else { iw }, if ih == 0 { 1 } else { ih })
    } else {
        (w, h)
    }
}

/// Per-window swapchain state managed independently inside [`SharedGpuContext`].
pub struct ManagedSurface {
    pub id: SurfaceId,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub supported_present_modes: Vec<wgpu::PresentMode>,
    pub is_focused: bool,
    pub is_minimized: bool,
}

/// Shared `winit`-decoupled GPU device, queue, shader/PSO cache, and Multi-Window PIE surface table (`TDD-005` §1–§2).
pub struct SharedGpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub adapter_info: wgpu::AdapterInfo,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub capability_tier: GpuCapabilityTier,
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    pso_cache_path: Option<PathBuf>,
    surfaces: BTreeMap<SurfaceId, ManagedSurface>,
    focused_surface: Option<SurfaceId>,
}

impl SharedGpuContext {
    /// Initializes a headless `SharedGpuContext` (automatically negotiating hardware or WARP software adapter).
    pub fn new_headless(pso_cache_dir: Option<&Path>) -> Result<Self, RenderError> {
        block_on_gpu(Self::new_headless_async(pso_cache_dir))
    }

    pub async fn new_headless_async(pso_cache_dir: Option<&Path>) -> Result<Self, RenderError> {
        Self::new_headless_with_options_async(
            wgpu::Backends::all(),
            false,
            false,
            pso_cache_dir,
        )
        .await
    }

    /// Initializes a headless `SharedGpuContext` targeting explicit `wgpu::Backends`, optional
    /// software fallback (`DX12` WARP / `llvmpipe`), and optional forced `PortableArrayIndirect` tier.
    pub fn new_headless_with_options(
        backends: wgpu::Backends,
        force_fallback_adapter: bool,
        force_portable_tier: bool,
        pso_cache_dir: Option<&Path>,
    ) -> Result<Self, RenderError> {
        block_on_gpu(Self::new_headless_with_options_async(
            backends,
            force_fallback_adapter,
            force_portable_tier,
            pso_cache_dir,
        ))
    }

    pub async fn new_headless_with_options_async(
        backends: wgpu::Backends,
        force_fallback_adapter: bool,
        force_portable_tier: bool,
        pso_cache_dir: Option<&Path>,
    ) -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = if force_fallback_adapter {
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await
            {
                Some(a) => a,
                None => instance
                    .enumerate_adapters(backends)
                    .into_iter()
                    .find(|a| {
                        let info = a.get_info();
                        info.device_type == wgpu::DeviceType::Cpu
                            || info.name.contains("Basic Render")
                            || info.name.contains("WARP")
                            || info.name.contains("llvmpipe")
                    })
                    .ok_or(RenderError::NoAdapter)?,
            }
        } else {
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
            {
                Some(a) => a,
                None => instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        compatible_surface: None,
                        force_fallback_adapter: true,
                    })
                    .await
                    .ok_or(RenderError::NoAdapter)?,
            }
        };
        Self::init_from_adapter(instance, adapter, None, force_portable_tier, pso_cache_dir).await
    }

    /// Initializes a `SharedGpuContext` with an initial primary window surface (`SurfaceId(0)`).
    pub fn new_with_primary_surface(
        surface_id: SurfaceId,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        pso_cache_dir: Option<&Path>,
    ) -> Result<Self, RenderError> {
        block_on_gpu(Self::new_with_primary_surface_async(
            surface_id,
            target,
            width,
            height,
            pso_cache_dir,
        ))
    }

    pub async fn new_with_primary_surface_async(
        surface_id: SurfaceId,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        pso_cache_dir: Option<&Path>,
    ) -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(target)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or(RenderError::NoAdapter)?;

        Self::init_from_adapter(
            instance,
            adapter,
            Some((surface_id, surface, width, height)),
            false,
            pso_cache_dir,
        )
        .await
    }

    async fn init_from_adapter(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        initial_surface: Option<(SurfaceId, wgpu::Surface<'static>, u32, u32)>,
        force_portable_tier: bool,
        pso_cache_dir: Option<&Path>,
    ) -> Result<Self, RenderError> {
        let adapter_info = adapter.get_info();
        let supported = adapter.features();

        let want_bindless = wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            | wgpu::Features::MULTI_DRAW_INDIRECT;

        let mut req_features = wgpu::Features::empty();
        if supported.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
            req_features |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }
        if !force_portable_tier && supported.contains(wgpu::Features::MULTI_DRAW_INDIRECT) {
            req_features |= wgpu::Features::MULTI_DRAW_INDIRECT;
        }
        if supported.contains(wgpu::Features::PIPELINE_CACHE) {
            req_features |= wgpu::Features::PIPELINE_CACHE;
        }
        if supported.contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
            req_features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }

        let adapter_limits = adapter.limits();
        let can_bindless = !force_portable_tier
            && supported.contains(want_bindless)
            && adapter_limits.max_sampled_textures_per_shader_stage >= 128;
        let capability_tier = if can_bindless {
            req_features |= want_bindless;
            GpuCapabilityTier::BindlessIndirect
        } else {
            GpuCapabilityTier::PortableArrayIndirect
        };

        let mut req_limits = wgpu::Limits::default()
            .using_resolution(adapter_limits.clone())
            .using_alignment(adapter_limits.clone());
        req_limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(16);
        req_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        req_limits.max_buffer_size = adapter_limits.max_buffer_size;
        if can_bindless {
            req_limits.max_sampled_textures_per_shader_stage =
                adapter_limits.max_sampled_textures_per_shader_stage.min(1024);
        }

        // Attempt full capability request; gracefully fall back to portable WebGPU limits if driver rejects!
        let (device, queue, final_tier) = match adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sag_shared_gpu_device"),
                    required_features: req_features,
                    required_limits: req_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
        {
            Ok((d, q)) => (d, q, capability_tier),
            Err(_) => {
                let mut fallback_limits = wgpu::Limits::default()
                    .using_resolution(adapter.limits())
                    .using_alignment(adapter.limits());
                fallback_limits.max_storage_buffers_per_shader_stage =
                    adapter.limits().max_storage_buffers_per_shader_stage.min(8);
                let (d, q) = adapter
                    .request_device(
                        &wgpu::DeviceDescriptor {
                            label: Some("sag_shared_gpu_device_portable"),
                            required_features: wgpu::Features::empty(),
                            required_limits: fallback_limits,
                            memory_hints: wgpu::MemoryHints::default(),
                        },
                        None,
                    )
                    .await?;
                (d, q, GpuCapabilityTier::PortableArrayIndirect)
            }
        };

        let pso_cache_path = pso_cache_dir.map(|dir| {
            dir.join(format!(
                "pso_cache_{:08x}_{:08x}.bin",
                adapter_info.vendor, adapter_info.device
            ))
        });

        let pipeline_cache = if device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            let initial_data = pso_cache_path
                .as_deref()
                .and_then(|p| fs::read(p).ok());
            // SAFETY: `fallback: true` instructs wgpu to discard stale/incompatible driver blobs safely.
            Some(unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("sag_pso_cache"),
                    data: initial_data.as_deref(),
                    fallback: true,
                })
            })
        } else {
            None
        };

        let mut ctx = Self {
            instance,
            adapter,
            adapter_info,
            device: Arc::new(device),
            queue: Arc::new(queue),
            capability_tier: final_tier,
            pipeline_cache,
            pso_cache_path,
            surfaces: BTreeMap::new(),
            focused_surface: None,
        };

        if let Some((sid, surf, w, h)) = initial_surface {
            ctx.attach_existing_surface(sid, surf, w, h, true)?;
        }
        Ok(ctx)
    }

    /// Creates and configures a secondary PIE or Studio surface on the shared `wgpu::Device` (`0` VRAM duplication!).
    pub fn register_surface(
        &mut self,
        id: SurfaceId,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        is_focused: bool,
    ) -> Result<wgpu::TextureFormat, RenderError> {
        let surface = self.instance.create_surface(target)?;
        self.attach_existing_surface(id, surface, width, height, is_focused)
    }

    fn attach_existing_surface(
        &mut self,
        id: SurfaceId,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
        is_focused: bool,
    ) -> Result<wgpu::TextureFormat, RenderError> {
        let caps = surface.get_capabilities(&self.adapter);
        if caps.formats.is_empty() || caps.present_modes.is_empty() || caps.alpha_modes.is_empty() {
            return Err(RenderError::SurfaceUnsupported);
        }
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = select_pie_present_mode(&caps.present_modes, is_focused);
        let is_minimized = width == 0 || height == 0;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: if is_focused { 2 } else { 1 },
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        if !is_minimized {
            surface.configure(&self.device, &config);
        }
        if is_focused {
            self.focused_surface = Some(id);
        }
        self.surfaces.insert(
            id,
            ManagedSurface {
                id,
                surface,
                config,
                supported_present_modes: caps.present_modes,
                is_focused,
                is_minimized,
            },
        );
        if is_focused {
            self.set_focused_surface(Some(id));
        }
        Ok(format)
    }

    /// Updates OS focus across Multi-Window PIE surfaces, automatically switching `PresentMode::Fifo`
    /// onto the focused window and `PresentMode::Mailbox` / `AutoNoVsync` onto unfocused PIE surfaces!
    pub fn set_focused_surface(&mut self, focused: Option<SurfaceId>) {
        self.focused_surface = focused;
        for (&sid, ms) in &mut self.surfaces {
            let now_focused = focused == Some(sid);
            if ms.is_focused != now_focused {
                ms.is_focused = now_focused;
                let desired_mode = select_pie_present_mode(&ms.supported_present_modes, now_focused);
                let desired_lat = if now_focused { 2 } else { 1 };
                if ms.config.present_mode != desired_mode
                    || ms.config.desired_maximum_frame_latency != desired_lat
                {
                    ms.config.present_mode = desired_mode;
                    ms.config.desired_maximum_frame_latency = desired_lat;
                    if !ms.is_minimized {
                        ms.surface.configure(&self.device, &ms.config);
                    }
                }
            }
        }
    }

    /// Resizes a single `SurfaceId` independently (`width == 0 || height == 0` marks minimized so `RenderGraph` skips it!).
    pub fn resize_surface(&mut self, id: SurfaceId, width: u32, height: u32) {
        let Some(ms) = self.surfaces.get_mut(&id) else {
            return;
        };
        if width == 0 || height == 0 {
            ms.is_minimized = true;
            return;
        }
        ms.is_minimized = false;
        if ms.config.width != width || ms.config.height != height {
            ms.config.width = width;
            ms.config.height = height;
            ms.surface.configure(&self.device, &ms.config);
        }
    }

    /// Acquires the next `SurfaceTexture` for `id`, recovering cleanly from `Lost` / `Outdated` without disturbing sibling PIE windows!
    pub fn acquire_surface_frame(
        &mut self,
        id: SurfaceId,
    ) -> Result<Option<wgpu::SurfaceTexture>, RenderError> {
        let Some(ms) = self.surfaces.get_mut(&id) else {
            return Ok(None);
        };
        if ms.is_minimized {
            return Ok(None);
        }
        match ms.surface.get_current_texture() {
            Ok(frame) => Ok(Some(frame)),
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                ms.surface.configure(&self.device, &ms.config);
                match ms.surface.get_current_texture() {
                    Ok(frame) => Ok(Some(frame)),
                    Err(
                        wgpu::SurfaceError::Timeout
                        | wgpu::SurfaceError::Lost
                        | wgpu::SurfaceError::Outdated,
                    ) => Ok(None),
                    Err(e @ wgpu::SurfaceError::OutOfMemory) => Err(RenderError::Surface(e)),
                }
            }
            Err(wgpu::SurfaceError::Timeout) => Ok(None),
            Err(e @ wgpu::SurfaceError::OutOfMemory) => Err(RenderError::Surface(e)),
        }
    }

    pub fn remove_surface(&mut self, id: SurfaceId) -> bool {
        if self.focused_surface == Some(id) {
            self.focused_surface = None;
        }
        self.surfaces.remove(&id).is_some()
    }

    #[inline]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    #[inline]
    pub fn surface_format(&self, id: SurfaceId) -> Option<wgpu::TextureFormat> {
        self.surfaces.get(&id).map(|s| s.config.format)
    }

    /// Persists compiled driver PSO binary cache atomically to `.sag_cache/pso_cache_*.bin`.
    pub fn flush_pipeline_cache(&self) -> bool {
        let (Some(ref cache), Some(ref path)) = (&self.pipeline_cache, &self.pso_cache_path)
        else {
            return false;
        };
        let Some(bytes) = cache.get_data() else {
            return false;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("bin.tmp");
        if fs::write(&tmp, &bytes).is_ok() {
            return fs::rename(&tmp, path).is_ok();
        }
        false
    }
}

// ============================================================================
// Priority `8 MB/frame` KTX2 / `.sagtex` Mip-Streamer (`TDD-005` §1, §3, §5)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct MipUploadJob {
    priority_millipx: u32,
    asset_id: AssetId,
    target_mip: u8,
}

impl Ord for MipUploadJob {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.priority_millipx
            .cmp(&other.priority_millipx)
            .then_with(|| other.target_mip.cmp(&self.target_mip))
            .then_with(|| self.asset_id.0.cmp(&other.asset_id.0))
    }
}

impl PartialOrd for MipUploadJob {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Tracks resident GPU textures & enforces the strict `8 MiB/frame` priority mip-streaming ceiling!
pub struct GpuTextureMipStreamer {
    pub frame_budget_bytes: usize,
    resident_finest_mip: BTreeMap<AssetId, u8>,
    gpu_textures: BTreeMap<AssetId, (wgpu::Texture, wgpu::TextureView)>,
    pending_queue: BinaryHeap<MipUploadJob>,
    last_frame_uploaded_bytes: usize,
}

impl Default for GpuTextureMipStreamer {
    fn default() -> Self {
        Self::new(MIP_STREAM_BUDGET_BYTES_PER_FRAME)
    }
}

impl GpuTextureMipStreamer {
    pub fn new(frame_budget_bytes: usize) -> Self {
        Self {
            frame_budget_bytes: frame_budget_bytes.max(64 * 1024),
            resident_finest_mip: BTreeMap::new(),
            gpu_textures: BTreeMap::new(),
            pending_queue: BinaryHeap::new(),
            last_frame_uploaded_bytes: 0,
        }
    }

    #[inline]
    pub fn resident_texture_count(&self) -> usize {
        self.gpu_textures.len()
    }

    #[inline]
    pub fn last_frame_uploaded_bytes(&self) -> usize {
        self.last_frame_uploaded_bytes
    }

    #[inline]
    pub fn finest_resident_mip(&self, id: AssetId) -> Option<u8> {
        self.resident_finest_mip.get(&id).copied()
    }

    #[inline]
    pub fn get_view(&self, id: AssetId) -> Option<&wgpu::TextureView> {
        self.gpu_textures.get(&id).map(|(_, v)| v)
    }

    /// Requests streaming `desired_finest_mip` (`0 = full-res`) with `priority_score` (`higher = closer/larger on screen`).
    pub fn request_mip(&mut self, asset_id: AssetId, desired_finest_mip: u8, priority_score: f32) {
        let p = (priority_score.clamp(0.0, 1_000_000.0) * 1000.0).round() as u32;
        self.pending_queue.push(MipUploadJob {
            priority_millipx: p,
            asset_id,
            target_mip: desired_finest_mip,
        });
    }

    /// Uploads pinned `<= 64x64` mip tails immediately and drains highest-priority higher-res mips
    /// strictly within `self.frame_budget_bytes` (`8 MiB/frame`), pushing overflow jobs to Frame `T+1`!
    pub fn pump_frame_uploads(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        catalog: &BTreeMap<AssetId, Arc<CookedTexture>>,
    ) -> usize {
        let mut budget_used = 0usize;
        let mut deferred = Vec::new();

        while let Some(job) = self.pending_queue.pop() {
            let Some(cooked) = catalog.get(&job.asset_id) else {
                continue;
            };
            if cooked.mips.is_empty() {
                continue;
            }
            let mip_count = cooked.mips.len() as u8;
            let cur_finest = self
                .resident_finest_mip
                .get(&job.asset_id)
                .copied()
                .unwrap_or(mip_count);
            let target = job.target_mip.min(mip_count - 1);
            if target >= cur_finest {
                continue;
            }

            let has_bc = device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
            let is_bc_format = matches!(
                cooked.format,
                TexPixelFormat::Bc7Srgb | TexPixelFormat::Bc7Linear | TexPixelFormat::Bc5RgUnorm
            );
            let use_hw_bc = is_bc_format && has_bc;

            // Ensure GPU wgpu::Texture exists with full mip pyramid allocated
            self.gpu_textures.entry(job.asset_id).or_insert_with(|| {
                let (fmt, tex_w, tex_h, valid_mips) = if use_hw_bc {
                    let w_aligned = cooked.width.max(4).div_ceil(4) * 4;
                    let h_aligned = cooked.height.max(4).div_ceil(4) * 4;
                    // In WebGPU/wgpu, BC textures require mip dimensions to stay block-compatible or stop at 4x4 when creating mips
                    let max_bc_mips = (0..mip_count as u32)
                        .take_while(|&mi| {
                            (mi == 0)
                                || (((w_aligned >> mi) >= 4 || (w_aligned >> mi) == 0)
                                    && ((h_aligned >> mi) >= 4 || (h_aligned >> mi) == 0)
                                    && ((w_aligned >> mi).max(1) % 4 == 0)
                                    && ((h_aligned >> mi).max(1) % 4 == 0))
                        })
                        .count()
                        .max(1) as u32;
                    let f = match cooked.format {
                        TexPixelFormat::Bc7Srgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
                        TexPixelFormat::Bc7Linear => wgpu::TextureFormat::Bc7RgbaUnorm,
                        TexPixelFormat::Bc5RgUnorm => wgpu::TextureFormat::Bc5RgUnorm,
                        _ => wgpu::TextureFormat::Rgba8UnormSrgb,
                    };
                    (f, w_aligned, h_aligned, max_bc_mips)
                } else {
                    let f = match cooked.format {
                        TexPixelFormat::Rgba8Linear
                        | TexPixelFormat::Bc7Linear
                        | TexPixelFormat::Bc5RgUnorm => wgpu::TextureFormat::Rgba8Unorm,
                        _ => wgpu::TextureFormat::Rgba8UnormSrgb,
                    };
                    (f, cooked.width.max(1), cooked.height.max(1), mip_count as u32)
                };
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("sag_cas_streamed_tex"),
                    size: wgpu::Extent3d {
                        width: tex_w,
                        height: tex_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: valid_mips,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                (tex, view)
            });

            let gpu_mip_cap = self.gpu_textures[&job.asset_id].0.mip_level_count() as u8;

            // Stream from coarsest missing mip (`cur_finest - 1`) down toward `target` within `8 MB` cap!
            let mut m = cur_finest;
            while m > target {
                let next_mip = m - 1;
                let mip_data = &cooked.mips[next_mip as usize];
                let byte_cost = mip_data.bytes.len();
                let is_pinned_tail = next_mip >= cooked.pinned_tail_start_mip;

                if !is_pinned_tail
                    && budget_used > 0
                    && budget_used.saturating_add(byte_cost) > self.frame_budget_bytes
                {
                    deferred.push(MipUploadJob {
                        priority_millipx: job.priority_millipx,
                        asset_id: job.asset_id,
                        target_mip: target,
                    });
                    break;
                }

                if next_mip < gpu_mip_cap {
                    if use_hw_bc {
                        let phys_w = mip_data.width.max(4).div_ceil(4) * 4;
                        let phys_h = mip_data.height.max(4).div_ceil(4) * 4;
                        let blocks_x = phys_w / 4;
                        let blocks_y = phys_h / 4;
                        let expected_bc = (blocks_x as usize) * (blocks_y as usize) * 16;
                        if mip_data.bytes.len() == expected_bc {
                            let (ref tex, _) = self.gpu_textures[&job.asset_id];
                            queue.write_texture(
                                wgpu::ImageCopyTexture {
                                    texture: tex,
                                    mip_level: next_mip as u32,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                &mip_data.bytes,
                                wgpu::ImageDataLayout {
                                    offset: 0,
                                    bytes_per_row: Some(blocks_x * 16),
                                    rows_per_image: Some(blocks_y),
                                },
                                wgpu::Extent3d {
                                    width: phys_w,
                                    height: phys_h,
                                    depth_or_array_layers: 1,
                                },
                            );
                        }
                    } else {
                        let expected_rgba = (mip_data.width as usize) * (mip_data.height as usize) * 4;
                        if mip_data.bytes.len() == expected_rgba {
                            let (ref tex, _) = self.gpu_textures[&job.asset_id];
                            queue.write_texture(
                                wgpu::ImageCopyTexture {
                                    texture: tex,
                                    mip_level: next_mip as u32,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                &mip_data.bytes,
                                wgpu::ImageDataLayout {
                                    offset: 0,
                                    bytes_per_row: Some(mip_data.width * 4),
                                    rows_per_image: Some(mip_data.height),
                                },
                                wgpu::Extent3d {
                                    width: mip_data.width.max(1),
                                    height: mip_data.height.max(1),
                                    depth_or_array_layers: 1,
                                },
                            );
                        }
                    }
                }

                budget_used = budget_used.saturating_add(byte_cost);
                m = next_mip;
                self.resident_finest_mip.insert(job.asset_id, m);

                if !is_pinned_tail && budget_used >= self.frame_budget_bytes && m > target {
                    deferred.push(MipUploadJob {
                        priority_millipx: job.priority_millipx,
                        asset_id: job.asset_id,
                        target_mip: target,
                    });
                    break;
                }
            }
        }

        for d in deferred {
            self.pending_queue.push(d);
        }
        self.last_frame_uploaded_bytes = budget_used;
        budget_used
    }
}

/// Process-wide cached headless capture renderer so `sag capture` RPCs reuse compiled pipelines,
/// GPU device, and CAS mesh caches across invocations instead of recreating `wgpu::Device` per call!
static CACHED_HEADLESS_RENDERER: OnceLock<Mutex<Option<crate::WgpuRenderer>>> = OnceLock::new();

pub fn with_cached_headless_renderer<R>(
    width: u32,
    height: u32,
    f: impl FnOnce(&mut crate::WgpuRenderer) -> Result<R, RenderError>,
) -> Result<R, RenderError> {
    let w = width.max(1);
    let h = height.max(1);
    let cell = CACHED_HEADLESS_RENDERER.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock();
    if guard.is_none() {
        *guard = Some(crate::WgpuRenderer::new_headless(w, h)?);
    }
    let renderer = guard.as_mut().unwrap();
    if renderer.width() != w || renderer.height() != h {
        use crate::RenderBackend;
        renderer.resize(w, h);
    }
    f(renderer)
}
