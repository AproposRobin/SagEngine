use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use glam::{Mat4, Quat, Vec3, Vec4};
use image::{GrayImage, RgbaImage};
use sag_assets::{AssetRegistry, AssetSource, MeshData, ProxyVertex};
use wgpu::util::DeviceExt;

use crate::backend::RenderBackend;
use crate::shaders::{
    DEPTH_VISION_WGSL, ID_PICK_WGSL, PBR_FORWARD_PLUS_WGSL, SHADOW_WGSL, SPRITE_2D_WGSL,
    WIREFRAME_WGSL,
};
use crate::types::{
    entity_id_to_rgb, rgb_to_hex, CameraMode, CameraUniformData, GizmoAxisId, GizmoDrawSpec,
    GizmoModeKind, RenderError, RenderFrameInput, RenderStats, SpriteInstance2D, ViewportRect,
    VisionCaptureRequest, VisionCaptureResult, VisionPassKind, VolumeOverlayBox, HIGHLIGHT_NONE,
    MAX_POINT_LIGHTS,
};

const SHADOW_MAP_SIZE: u32 = 2048;

/// Zero-dependency blocking executor for synchronous `wgpu` adapter/device initialization.
struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::park(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniformsGpu {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    /// `[cam_x, cam_y, cam_z, near]`
    camera_pos: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, sun_intensity]`
    sun_dir_intensity: [f32; 4],
    /// `[sun_r, sun_g, sun_b, far]`
    sun_color_far: [f32; 4],
    /// `[fog_r, fog_g, fog_b, fog_density]`
    fog_color_density: [f32; 4],
    /// `[grid_scale_m, grid_strength, ambient_strength, is_ortho]`
    grid_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PointLightGpu {
    pos_radius: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PointLightBufferGpu {
    count_pad: [u32; 4],
    lights: [PointLightGpu; MAX_POINT_LIGHTS],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceGpu {
    model_col0: [f32; 4],
    model_col1: [f32; 4],
    model_col2: [f32; 4],
    model_col3: [f32; 4],
    entity_pick_id: u32,
    highlight_mode: u32,
    is_proxy: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct WireframeVertex {
    position: [f32; 3],
    color: [f32; 4],
}

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    triangle_count: u32,
    is_proxy: bool,
    /// Pairs of local-space edge endpoints cached for debug / navmesh wireframe overlays.
    wireframe_edges: Vec<[f32; 3]>,
}

#[derive(Clone)]
struct DrawBatch {
    cache_key: (String, [u8; 32]),
    instance_range: Range<u32>,
}

struct ObjectPreviewTarget {
    size: u32,
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    uniform_buf: wgpu::Buffer,
    light_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    pbr_bind_group: wgpu::BindGroup,
    last_state_key: Option<u64>,
}

struct PreparedScene {
    batches: Vec<DrawBatch>,
    instance_count: u32,
    triangle_count: u32,
    pick_id_table: Vec<u64>,
    wire_line_count: u32,
    wire_tri_count: u32,
    gizmo_line_count: u32,
    gizmo_tri_count: u32,
    sprite_count: u32,
}

/// Primary `wgpu 23` implementation of [`RenderBackend`] supporting both interactive windowed
/// rendering (with `egui-wgpu` overlay hooks) and headless offscreen Agent Vision captures.
pub struct WgpuRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    surface_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    // Uniforms & bind groups
    frame_uniform_buf: wgpu::Buffer,
    point_light_buf: wgpu::Buffer,
    pbr_bgl: wgpu::BindGroupLayout,
    pbr_bind_group: wgpu::BindGroup,
    frame_only_bind_group: wgpu::BindGroup,
    shadow_sampler: wgpu::Sampler,

    // Pipelines
    pbr_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    id_pick_pipeline: wgpu::RenderPipeline,
    depth_vision_pipeline: wgpu::RenderPipeline,
    wire_line_pipeline: wgpu::RenderPipeline,
    wire_tri_pipeline: wgpu::RenderPipeline,
    sprite_2d_pipeline: wgpu::RenderPipeline,

    // Persistent GPU attachments
    _shadow_texture: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    pick_texture: wgpu::Texture,
    pick_view: wgpu::TextureView,
    _pick_depth_texture: wgpu::Texture,
    pick_depth_view: wgpu::TextureView,
    _headless_color_texture: Option<wgpu::Texture>,
    headless_color_view: Option<wgpu::TextureView>,

    // Dynamic per-frame buffers (reused and grown as needed)
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    wire_line_buffer: wgpu::Buffer,
    wire_line_capacity: usize,
    wire_tri_buffer: wgpu::Buffer,
    wire_tri_capacity: usize,
    sprite_buffer: wgpu::Buffer,
    sprite_capacity: usize,

    // Mesh cache keyed by `(slot_id, content_hash)` for automatic < 50 ms live hot-swap
    mesh_cache: BTreeMap<(String, [u8; 32]), GpuMesh>,
    latest_slot_hash: BTreeMap<String, [u8; 32]>,

    // Last rendered frame metadata & v2.0 Studio viewport extensions
    pick_id_table: Vec<u64>,
    last_pick_batches: Vec<DrawBatch>,
    viewport_rect: Option<ViewportRect>,
    volume_yaws: BTreeMap<String, f32>,
    gizmo_overlay: Option<GizmoDrawSpec>,
    gizmo_line_buffer: wgpu::Buffer,
    gizmo_line_capacity: usize,
    gizmo_tri_buffer: wgpu::Buffer,
    gizmo_tri_capacity: usize,
    object_preview: Option<ObjectPreviewTarget>,
    stats: RenderStats,
}

impl WgpuRenderer {
    /// Creates a headless offscreen `WgpuRenderer` (used by `sag capture --headless` and tests).
    pub fn new_headless(width: u32, height: u32) -> Result<Self, RenderError> {
        block_on(Self::new_headless_async(width, height))
    }

    /// Async variant of [`Self::new_headless`].
    pub async fn new_headless_async(width: u32, height: u32) -> Result<Self, RenderError> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = match instance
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
        };

        Self::init_with_adapter(adapter, None, width, height).await
    }

    /// Creates a windowed `WgpuRenderer` bound to any `'static` surface target (e.g. `Arc<winit::window::Window>`).
    pub fn new_windowed(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        block_on(Self::new_windowed_async(target, width, height))
    }

    /// Async variant of [`Self::new_windowed`].
    pub async fn new_windowed_async(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let w = width.max(1);
        let h = height.max(1);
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

        Self::init_with_adapter(adapter, Some(surface), w, h).await
    }

    /// Creates an auxiliary headless `WgpuRenderer` sharing an existing [`crate::shared_context::SharedGpuContext`]
    /// (`0` duplicate `wgpu::Device` creation — used for Studio `ObjectEditorPreview`, `8x8` `R32Uint` picking,
    /// and 4-pass Agent Vision captures alongside `ClusteredPhase3Engine`!).
    pub fn new_on_shared_context(
        ctx: &crate::shared_context::SharedGpuContext,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        Self::init_with_device_queue(
            Arc::clone(&ctx.device),
            Arc::clone(&ctx.queue),
            None,
            None,
            surface_format,
            width.max(1),
            height.max(1),
            ctx.pipeline_cache.as_ref(),
        )
    }

    async fn init_with_adapter(
        adapter: wgpu::Adapter,
        surface: Option<wgpu::Surface<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sag_render_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::default(),
                },
                None,
            )
            .await?;

        let (surface_format, surface_config) = if let Some(ref surf) = surface {
            let caps = surf.get_capabilities(&adapter);
            if caps.formats.is_empty() || caps.present_modes.is_empty() || caps.alpha_modes.is_empty()
            {
                return Err(RenderError::SurfaceUnsupported);
            }
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| f.is_srgb())
                .unwrap_or(caps.formats[0]);
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
                wgpu::PresentMode::Fifo
            } else {
                caps.present_modes[0]
            };
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: width.max(1),
                height: height.max(1),
                present_mode,
                desired_maximum_frame_latency: 2,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
            };
            surf.configure(&device, &config);
            (format, Some(config))
        } else {
            (wgpu::TextureFormat::Rgba8UnormSrgb, None)
        };

        Self::init_with_device_queue(
            Arc::new(device),
            Arc::new(queue),
            surface,
            surface_config,
            surface_format,
            width,
            height,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_with_device_queue(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface: Option<wgpu::Surface<'static>>,
        surface_config: Option<wgpu::SurfaceConfiguration>,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        _cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self, RenderError> {

        // Uniform buffers
        let frame_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_frame_uniforms"),
            contents: bytemuck::bytes_of(&FrameUniformsGpu {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0, 10.0, 16.0, 0.1],
                sun_dir_intensity: [-0.45, -0.82, -0.35, 2.6],
                sun_color_far: [1.0, 0.96, 0.88, 500.0],
                fog_color_density: [0.16, 0.21, 0.28, 0.008],
                grid_params: [1.0, 0.22, 0.30, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let point_light_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_point_lights"),
            contents: bytemuck::bytes_of(&PointLightBufferGpu {
                count_pad: [0; 4],
                lights: [PointLightGpu {
                    pos_radius: [0.0; 4],
                    color_intensity: [0.0; 4],
                }; MAX_POINT_LIGHTS],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Shadow map & comparison sampler
        let (shadow_texture, shadow_view) = create_depth_texture(
            &device,
            "sag_shadow_map",
            SHADOW_MAP_SIZE,
            SHADOW_MAP_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sag_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: Some(wgpu::CompareFunction::LessEqual),
            anisotropy_clamp: 1,
            border_color: None,
        });

        // Bind group layouts
        let pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_pbr_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let frame_only_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_frame_only_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pbr_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_pbr_bind_group"),
            layout: &pbr_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: point_light_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let frame_only_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_frame_only_bind_group"),
            layout: &frame_only_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            }],
        });

        // Shader modules
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_pbr_forward_plus_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(PBR_FORWARD_PLUS_WGSL)),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_shadow_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADOW_WGSL)),
        });
        let id_pick_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_id_pick_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(ID_PICK_WGSL)),
        });
        let wire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_wireframe_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(WIREFRAME_WGSL)),
        });
        let depth_vision_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_depth_vision_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(DEPTH_VISION_WGSL)),
        });
        let sprite_2d_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_sprite_2d_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SPRITE_2D_WGSL)),
        });

        let pbr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_pbr_pipeline_layout"),
            bind_group_layouts: &[&pbr_bgl],
            push_constant_ranges: &[],
        });
        let frame_only_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sag_frame_only_pipeline_layout"),
                bind_group_layouts: &[&frame_only_bgl],
                push_constant_ranges: &[],
            });

        let mesh_buffers = [proxy_vertex_layout(), instance_gpu_layout()];

        // 1. PBR Forward+ pipeline
        let pbr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_pbr_forward_plus_pipeline"),
            layout: Some(&pbr_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &mesh_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 2. Shadow map depth-only pipeline
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_shadow_pipeline"),
            layout: Some(&frame_only_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &mesh_buffers,
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 3. Semantic Entity-ID R32Uint pick pipeline
        let id_pick_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_id_pick_pipeline"),
            layout: Some(&frame_only_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &id_pick_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &mesh_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &id_pick_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Uint,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 4. Linear depth offscreen vision pipeline (Rgba8Unorm linear target)
        let depth_vision_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sag_depth_vision_pipeline"),
                layout: Some(&frame_only_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &depth_vision_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &mesh_buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_vision_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // 5. Wireframe lines pipeline (volumes, navmesh, debug mesh edges)
        let wire_line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_wireframe_line_pipeline"),
            layout: Some(&frame_only_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &wire_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wireframe_vertex_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &wire_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 6. Translucent volume box faces pipeline
        let wire_tri_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_wireframe_tri_pipeline"),
            layout: Some(&frame_only_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &wire_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wireframe_vertex_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &wire_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 7. Instanced 2D sprite quad pipeline
        let sprite_2d_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_sprite_2d_pipeline"),
            layout: Some(&frame_only_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sprite_2d_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[sprite_instance_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sprite_2d_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Viewport-sized attachments
        let w = width.max(1);
        let h = height.max(1);
        let (depth_texture, depth_view) = create_depth_texture(
            &device,
            "sag_main_depth",
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (pick_texture, pick_view) = create_pick_texture(&device, "sag_pick_id", w, h);
        let (pick_depth_texture, pick_depth_view) = create_depth_texture(
            &device,
            "sag_pick_depth",
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (headless_color_texture, headless_color_view) = if surface.is_none() {
            let (tex, view) = create_color_texture(&device, "sag_headless_color", w, h, surface_format);
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        // Initial dynamic buffers
        let initial_instances = 64usize;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_instance_buffer"),
            size: (initial_instances * std::mem::size_of::<InstanceGpu>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_wire = 256usize;
        let wire_line_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_wire_line_buffer"),
            size: (initial_wire * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wire_tri_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_wire_tri_buffer"),
            size: (initial_wire * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_sprites = 64usize;
        let sprite_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_sprite_2d_buffer"),
            size: (initial_sprites * std::mem::size_of::<SpriteInstance2D>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_gizmo = 512usize;
        let gizmo_line_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_gizmo_line_buffer"),
            size: (initial_gizmo * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gizmo_tri_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_gizmo_tri_buffer"),
            size: (initial_gizmo * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            surface,
            surface_config,
            surface_format,
            width: w,
            height: h,
            frame_uniform_buf,
            point_light_buf,
            pbr_bgl,
            pbr_bind_group,
            frame_only_bind_group,
            shadow_sampler,
            pbr_pipeline,
            shadow_pipeline,
            id_pick_pipeline,
            depth_vision_pipeline,
            wire_line_pipeline,
            wire_tri_pipeline,
            sprite_2d_pipeline,
            _shadow_texture: shadow_texture,
            shadow_view,
            _depth_texture: depth_texture,
            depth_view,
            pick_texture,
            pick_view,
            _pick_depth_texture: pick_depth_texture,
            pick_depth_view,
            _headless_color_texture: headless_color_texture,
            headless_color_view,
            instance_buffer,
            instance_capacity: initial_instances,
            wire_line_buffer,
            wire_line_capacity: initial_wire,
            wire_tri_buffer,
            wire_tri_capacity: initial_wire,
            sprite_buffer,
            sprite_capacity: initial_sprites,
            mesh_cache: BTreeMap::new(),
            latest_slot_hash: BTreeMap::new(),
            pick_id_table: Vec::new(),
            last_pick_batches: Vec::new(),
            viewport_rect: None,
            volume_yaws: BTreeMap::new(),
            gizmo_overlay: None,
            gizmo_line_buffer,
            gizmo_line_capacity: initial_gizmo,
            gizmo_tri_buffer,
            gizmo_tri_capacity: initial_gizmo,
            object_preview: None,
            stats: RenderStats::default(),
        })
    }

    /// Exposes the underlying `wgpu::Device` for `sag-director` (`egui-wgpu`) integration.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Exposes the underlying `wgpu::Queue` for `sag-director` (`egui-wgpu`) integration.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Exposes the active swapchain/offscreen color target format for `egui-wgpu`.
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    /// Current viewport width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Current viewport height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns `true` if initialized in headless offscreen mode without a swapchain surface.
    pub fn is_headless(&self) -> bool {
        self.surface.is_none()
    }

    /// Returns `true` if the GPU mesh cache currently holds an entry for `(slot_id, content_hash)`.
    pub fn has_cached_mesh(&self, slot_id: &str, content_hash: [u8; 32]) -> bool {
        self.mesh_cache
            .contains_key(&(slot_id.to_string(), content_hash))
    }

    /// Configures the docked `MainViewport` physical-pixel sub-rectangle (`set_viewport` + `set_scissor_rect`, `TDD-003` §2).
    pub fn set_viewport_rect(&mut self, rect: Option<ViewportRect>) {
        self.viewport_rect = rect;
    }

    pub fn viewport_rect(&self) -> Option<ViewportRect> {
        self.viewport_rect
    }

    /// Sets per-volume `yaw_deg` rotations so `OrientedBox` `InformativeVolume` wireframes rotate accurately (`TDD-003` §3).
    pub fn set_volume_yaws(&mut self, yaws: BTreeMap<String, f32>) {
        self.volume_yaws = yaws;
    }

    /// Configures the post-scene depth-cleared 3D Transform Gizmo overlay (`W` Move / `E` Rotate / `R` Scale).
    pub fn set_gizmo_overlay(&mut self, gizmo: Option<GizmoDrawSpec>) {
        self.gizmo_overlay = gizmo;
    }

    /// Returns shared references to `(device, preview_color_view)` after `render_object_preview_if_dirty`
    /// so `egui_wgpu::Renderer` can bind the offscreen texture with zero CPU readback.
    pub fn object_preview_device_and_view(&self) -> Option<(&wgpu::Device, &wgpu::TextureView)> {
        self.object_preview
            .as_ref()
            .map(|p| (&*self.device, &p.color_view))
    }

    /// Synchronizes GPU mesh buffers and pick batch metadata without executing full-frame Phase-2 shading
    /// (used when `ClusteredPhase3Engine` renders the primary 3D viewport while `WgpuRenderer` services
    /// on-demand cropped `8x8` `R32Uint` entity picking!).
    pub fn sync_pick_state(
        &mut self,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
    ) -> Result<(), RenderError> {
        self.sync_meshes_from_registry(frame, registry)?;
        let (eff_w, eff_h) = self
            .viewport_rect
            .map(|r| {
                let clamped = r.clamp_to_surface(self.width, self.height);
                (clamped.width, clamped.height)
            })
            .unwrap_or((self.width, self.height));
        let prepared = self.prepare_scene(frame, eff_w, eff_h, false);
        self.last_pick_batches = prepared.batches;
        self.pick_id_table = prepared.pick_id_table;
        Ok(())
    }

    /// Renders the isolated Studio 3-point lit `ObjectEditorPreview` target (`<= 1024x1024`, `768x768` nominal)
    /// **strictly when dirty** (`0.00 ms` GPU cost when `orbit`/`zoom`/`mesh` are unchanged, `TDD-003` §5).
    /// Returns `(color_texture_view, was_rendered_this_call)`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_object_preview_if_dirty(
        &mut self,
        slot_or_archetype_id: &str,
        orbit_yaw_rad: f32,
        orbit_pitch_rad: f32,
        zoom_dist: f32,
        requested_size: u32,
        force_dirty: bool,
        registry: &AssetRegistry,
    ) -> Result<(&wgpu::TextureView, bool), RenderError> {
        let size = requested_size.clamp(64, 1024);
        let Some(mesh) = registry.get_mesh(slot_or_archetype_id) else {
            return Err(RenderError::Backend(format!(
                "ObjectEditorPreview mesh '{}' not found in AssetRegistry",
                slot_or_archetype_id
            )));
        };
        let mesh_hash = mesh.content_hash();
        let cache_key = (slot_or_archetype_id.to_string(), mesh_hash);
        if !self.mesh_cache.contains_key(&cache_key) {
            self.upload_mesh(slot_or_archetype_id, mesh)?;
        }

        // Compute deterministic 64-bit dirty state key.
        let mut key_buf = Vec::with_capacity(slot_or_archetype_id.len() + 52);
        key_buf.extend_from_slice(slot_or_archetype_id.as_bytes());
        key_buf.extend_from_slice(&mesh_hash);
        key_buf.extend_from_slice(&orbit_yaw_rad.to_bits().to_le_bytes());
        key_buf.extend_from_slice(&orbit_pitch_rad.to_bits().to_le_bytes());
        key_buf.extend_from_slice(&zoom_dist.to_bits().to_le_bytes());
        key_buf.extend_from_slice(&size.to_le_bytes());
        let digest = sag_kernel::hash_bytes(&key_buf);
        let key_u64 = u64::from_le_bytes(digest[..8].try_into().unwrap());

        let needs_realloc = self
            .object_preview
            .as_ref()
            .is_none_or(|p| p.size != size);
        if needs_realloc {
            let (color_tex, color_view) = create_color_texture(
                &self.device,
                "sag_object_preview_color",
                size,
                size,
                self.surface_format,
            );
            let (depth_tex, depth_view) = create_depth_texture(
                &self.device,
                "sag_object_preview_depth",
                size,
                size,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_preview_uniforms"),
                size: std::mem::size_of::<FrameUniformsGpu>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let light_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_preview_lights"),
                size: std::mem::size_of::<PointLightBufferGpu>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_preview_instance"),
                size: std::mem::size_of::<InstanceGpu>() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pbr_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_preview_pbr_bg"),
                layout: &self.pbr_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: light_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                ],
            });
            self.object_preview = Some(ObjectPreviewTarget {
                size,
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                uniform_buf,
                light_buf,
                instance_buf,
                pbr_bind_group,
                last_state_key: None,
            });
        }

        let preview = self.object_preview.as_mut().expect("allocated above");
        if !force_dirty && preview.last_state_key == Some(key_u64) {
            return Ok((&preview.color_view, false));
        }

        let bounds = mesh.bounds;
        let center_y = (bounds.min[1] + bounds.max[1]) * 0.5;
        let focus = Vec3::new(0.0, center_y, 0.0);
        let dist = zoom_dist.clamp(0.6, 50.0);
        let pitch = orbit_pitch_rad.clamp(-1.35, 1.35);
        let cam_pos = focus
            + Vec3::new(
                dist * pitch.cos() * orbit_yaw_rad.sin(),
                dist * pitch.sin(),
                dist * pitch.cos() * orbit_yaw_rad.cos(),
            );
        let cam = CameraUniformData {
            position: cam_pos,
            target: focus,
            up: Vec3::Y,
            mode: CameraMode::Perspective3D {
                fov_y_deg: 45.0,
                near: 0.05,
                far: 200.0,
            },
        };
        let vp = cam.view_proj(1.0);
        let uniforms = FrameUniformsGpu {
            view_proj: vp.to_cols_array_2d(),
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 0.05],
            // Studio 3-point key directional light
            sun_dir_intensity: [-0.52, -0.72, -0.45, 2.8],
            sun_color_far: [1.0, 0.97, 0.92, 200.0],
            fog_color_density: [0.09, 0.11, 0.15, 0.0],
            grid_params: [0.5, 0.18, 0.42, 0.0],
        };
        self.queue
            .write_buffer(&preview.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // Studio fill + rim point lights
        let mut lights = PointLightBufferGpu {
            count_pad: [2, 0, 0, 0],
            lights: [PointLightGpu {
                pos_radius: [0.0; 4],
                color_intensity: [0.0; 4],
            }; MAX_POINT_LIGHTS],
        };
        lights.lights[0] = PointLightGpu {
            pos_radius: [3.5, center_y + 2.5, 3.5, 16.0],
            color_intensity: [0.65, 0.80, 1.0, 3.2],
        };
        lights.lights[1] = PointLightGpu {
            pos_radius: [-3.5, center_y + 2.8, -3.5, 16.0],
            color_intensity: [1.0, 0.85, 0.65, 3.8],
        };
        self.queue
            .write_buffer(&preview.light_buf, 0, bytemuck::bytes_of(&lights));

        let gpu_mesh = self.mesh_cache.get(&cache_key).expect("uploaded above");
        let inst = InstanceGpu {
            model_col0: [1.0, 0.0, 0.0, 0.0],
            model_col1: [0.0, 1.0, 0.0, 0.0],
            model_col2: [0.0, 0.0, 1.0, 0.0],
            model_col3: [0.0, 0.0, 0.0, 1.0],
            entity_pick_id: 1,
            highlight_mode: HIGHLIGHT_NONE,
            is_proxy: u32::from(gpu_mesh.is_proxy),
            _pad: 0,
        };
        self.queue
            .write_buffer(&preview.instance_buf, 0, bytemuck::bytes_of(&inst));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sag_object_preview_encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_object_preview_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &preview.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.10,
                            b: 0.14,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &preview.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pbr_pipeline);
            pass.set_bind_group(0, &preview.pbr_bind_group, &[]);
            pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, preview.instance_buf.slice(..));
            pass.set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        preview.last_state_key = Some(key_u64);
        Ok((&preview.color_view, true))
    }

    /// Renders a frame to the swapchain (or headless color texture) and invokes `overlay_fn` on
    /// the same command encoder and color target view before submitting and presenting.
    ///
    /// Designed for `sag-director` (`egui-wgpu`) to composite its HUD cleanly over the 3D scene
    /// in a single GPU submission with zero extra copies.
    pub fn render_frame_with_overlay<F>(
        &mut self,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
        overlay_fn: F,
    ) -> Result<(), RenderError>
    where
        F: FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    {
        self.sync_meshes_from_registry(frame, registry)?;
        let (eff_w, eff_h) = self
            .viewport_rect
            .map(|r| {
                let clamped = r.clamp_to_surface(self.width, self.height);
                (clamped.width, clamped.height)
            })
            .unwrap_or((self.width, self.height));
        let prepared = self.prepare_scene(frame, eff_w, eff_h, false);

        if self.surface.is_some() {
            let surface_tex = self.acquire_surface_texture()?;
            let target_view = surface_tex
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sag_main_frame_encoder"),
                });

            // On-demand cropped `8x8` R32Uint pick replaces the unconditional per-frame full-screen pick pass!
            let draw_calls = self.encode_main_passes(
                &mut encoder,
                &target_view,
                &self.depth_view,
                None,
                frame,
                &prepared,
            );

            overlay_fn(&self.device, &self.queue, &mut encoder, &target_view);

            self.queue.submit(std::iter::once(encoder.finish()));
            surface_tex.present();

            self.last_pick_batches = prepared.batches;
            self.pick_id_table = prepared.pick_id_table;
            self.stats = RenderStats {
                draw_calls,
                triangle_count: prepared.triangle_count,
                instance_count: prepared.instance_count,
                gpu_mesh_count: self.mesh_cache.len(),
            };
            Ok(())
        } else {
            let Some(ref target_view) = self.headless_color_view else {
                return Err(RenderError::Backend(
                    "headless color target missing".to_string(),
                ));
            };
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sag_headless_frame_encoder"),
                });

            let draw_calls = self.encode_main_passes(
                &mut encoder,
                target_view,
                &self.depth_view,
                None,
                frame,
                &prepared,
            );

            overlay_fn(&self.device, &self.queue, &mut encoder, target_view);

            self.queue.submit(std::iter::once(encoder.finish()));

            self.last_pick_batches = prepared.batches;
            self.pick_id_table = prepared.pick_id_table;
            self.stats = RenderStats {
                draw_calls,
                triangle_count: prepared.triangle_count,
                instance_count: prepared.instance_count,
                gpu_mesh_count: self.mesh_cache.len(),
            };
            Ok(())
        }
    }

    /// Encodes the shadow, Forward+ PBR 3D, wireframe overlay, 2D sprite, and pick passes into
    /// a caller-supplied `CommandEncoder` and `TextureView` (for custom swapchain loops).
    pub fn render_to_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
    ) -> Result<(), RenderError> {
        self.sync_meshes_from_registry(frame, registry)?;
        let prepared = self.prepare_scene(frame, self.width, self.height, false);
        let draw_calls = self.encode_main_passes(
            encoder,
            target_view,
            &self.depth_view,
            None,
            frame,
            &prepared,
        );
        self.last_pick_batches = prepared.batches;
        self.pick_id_table = prepared.pick_id_table;
        self.stats = RenderStats {
            draw_calls,
            triangle_count: prepared.triangle_count,
            instance_count: prepared.instance_count,
            gpu_mesh_count: self.mesh_cache.len(),
        };
        Ok(())
    }

    fn acquire_surface_texture(&self) -> Result<wgpu::SurfaceTexture, RenderError> {
        let surface = self
            .surface
            .as_ref()
            .ok_or_else(|| RenderError::Backend("no surface configured".to_string()))?;
        match surface.get_current_texture() {
            Ok(tex) => Ok(tex),
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                if let Some(ref cfg) = self.surface_config {
                    surface.configure(&self.device, cfg);
                }
                Ok(surface.get_current_texture()?)
            }
            Err(err) => Err(RenderError::Surface(err)),
        }
    }

    fn sync_meshes_from_registry(
        &mut self,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
    ) -> Result<(), RenderError> {
        let mut needed_slots = BTreeSet::new();
        for inst in &frame.instances {
            needed_slots.insert(inst.slot_id.as_str());
        }
        for slot_id in needed_slots {
            if let Some(mesh) = registry.get_mesh(slot_id) {
                let hash = mesh.content_hash();
                let key = (slot_id.to_string(), hash);
                if !self.mesh_cache.contains_key(&key) {
                    self.upload_mesh(slot_id, mesh)?;
                }
            }
        }
        Ok(())
    }

    fn ensure_instance_buffer(&mut self, needed: usize) {
        if needed <= self.instance_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(64);
        self.instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_instance_buffer"),
            size: (new_cap * std::mem::size_of::<InstanceGpu>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.instance_capacity = new_cap;
    }

    fn ensure_wire_line_buffer(&mut self, needed: usize) {
        if needed <= self.wire_line_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(256);
        self.wire_line_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_wire_line_buffer"),
            size: (new_cap * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.wire_line_capacity = new_cap;
    }

    fn ensure_wire_tri_buffer(&mut self, needed: usize) {
        if needed <= self.wire_tri_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(256);
        self.wire_tri_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_wire_tri_buffer"),
            size: (new_cap * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.wire_tri_capacity = new_cap;
    }

    fn ensure_sprite_buffer(&mut self, needed: usize) {
        if needed <= self.sprite_capacity {
            return;
        }
        let new_cap = needed.next_power_of_two().max(64);
        self.sprite_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_sprite_2d_buffer"),
            size: (new_cap * std::mem::size_of::<SpriteInstance2D>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.sprite_capacity = new_cap;
    }

    fn prepare_scene(
        &mut self,
        frame: &RenderFrameInput,
        width: u32,
        height: u32,
        force_navmesh_overlay: bool,
    ) -> PreparedScene {
        let aspect = width as f32 / height.max(1) as f32;
        let view_proj = frame.camera.view_proj(aspect);
        let light_view_proj = compute_sun_light_view_proj(frame);
        let (near, far) = frame.camera.near_far();

        let uniforms = FrameUniformsGpu {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [
                frame.camera.position.x,
                frame.camera.position.y,
                frame.camera.position.z,
                near,
            ],
            sun_dir_intensity: [
                frame.sun.direction[0],
                frame.sun.direction[1],
                frame.sun.direction[2],
                frame.sun.intensity,
            ],
            sun_color_far: [
                frame.sun.color[0],
                frame.sun.color[1],
                frame.sun.color[2],
                far,
            ],
            fog_color_density: [
                frame.fog_color[0],
                frame.fog_color[1],
                frame.fog_color[2],
                frame.fog_density,
            ],
            grid_params: [
                1.0,
                0.22,
                0.30,
                if frame.camera.is_orthographic() { 1.0 } else { 0.0 },
            ],
        };
        self.queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // Pack up to MAX_POINT_LIGHTS dynamic point lights
        let mut light_buf = PointLightBufferGpu {
            count_pad: [0; 4],
            lights: [PointLightGpu {
                pos_radius: [0.0; 4],
                color_intensity: [0.0; 4],
            }; MAX_POINT_LIGHTS],
        };
        let active_lights = frame.point_lights.len().min(MAX_POINT_LIGHTS);
        light_buf.count_pad[0] = active_lights as u32;
        for (i, pl) in frame.point_lights.iter().take(active_lights).enumerate() {
            light_buf.lights[i] = PointLightGpu {
                pos_radius: [pl.position[0], pl.position[1], pl.position[2], pl.radius],
                color_intensity: [pl.color[0], pl.color[1], pl.color[2], pl.intensity],
            };
        }
        self.queue
            .write_buffer(&self.point_light_buf, 0, bytemuck::bytes_of(&light_buf));

        // Deterministic slot batching via BTreeMap
        let grouped = frame.batch_instances_by_slot();
        let mut gpu_instances: Vec<InstanceGpu> = Vec::with_capacity(frame.instances.len());
        let mut pick_id_table: Vec<u64> = Vec::with_capacity(frame.instances.len());
        let mut batches: Vec<DrawBatch> = Vec::with_capacity(grouped.len());
        let mut total_triangles: u32 = 0;

        for (slot_id, insts) in grouped {
            let Some(&hash) = self.latest_slot_hash.get(slot_id) else {
                continue;
            };
            let key = (slot_id.to_string(), hash);
            let Some(gpu_mesh) = self.mesh_cache.get(&key) else {
                continue;
            };
            if gpu_mesh.index_count == 0 {
                continue;
            }
            let start = gpu_instances.len() as u32;
            let is_proxy = if gpu_mesh.is_proxy { 1u32 } else { 0u32 };

            for inst in insts {
                pick_id_table.push(inst.entity_id);
                let pick_id = pick_id_table.len() as u32; // 1-based; 0 = background
                let cols = inst.model.to_cols_array_2d();
                gpu_instances.push(InstanceGpu {
                    model_col0: cols[0],
                    model_col1: cols[1],
                    model_col2: cols[2],
                    model_col3: cols[3],
                    entity_pick_id: pick_id,
                    highlight_mode: inst.highlight_mode,
                    is_proxy,
                    _pad: 0,
                });
            }
            let end = gpu_instances.len() as u32;
            let count = end - start;
            if count > 0 {
                total_triangles = total_triangles.saturating_add(gpu_mesh.triangle_count.saturating_mul(count));
                batches.push(DrawBatch {
                    cache_key: key,
                    instance_range: start..end,
                });
            }
        }

        if !gpu_instances.is_empty() {
            self.ensure_instance_buffer(gpu_instances.len());
            self.queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&gpu_instances),
            );
        }

        // Build wireframe / volume overlay geometry
        let mut wire_lines: Vec<WireframeVertex> = Vec::new();
        let mut wire_tris: Vec<WireframeVertex> = Vec::new();

        if force_navmesh_overlay {
            append_navmesh_ground_grid(&mut wire_lines, frame);
        }

        for vol in &frame.volumes {
            let yaw_deg = self.volume_yaws.get(&vol.volume_id).copied().unwrap_or(0.0);
            append_volume_box(&mut wire_lines, &mut wire_tris, vol, yaw_deg);
        }

        if frame.show_wireframes || force_navmesh_overlay {
            let wire_color = if force_navmesh_overlay {
                [0.25, 0.85, 0.95, 0.85]
            } else {
                [0.85, 0.92, 1.0, 0.55]
            };
            for inst in &frame.instances {
                let Some(&hash) = self.latest_slot_hash.get(inst.slot_id.as_str()) else {
                    continue;
                };
                let key = (inst.slot_id.clone(), hash);
                let Some(mesh) = self.mesh_cache.get(&key) else {
                    continue;
                };
                for edge_pt in &mesh.wireframe_edges {
                    let wp = inst.model * Vec4::new(edge_pt[0], edge_pt[1], edge_pt[2], 1.0);
                    wire_lines.push(WireframeVertex {
                        position: [wp.x, wp.y, wp.z],
                        color: wire_color,
                    });
                }
            }
        }

        if !wire_lines.is_empty() {
            self.ensure_wire_line_buffer(wire_lines.len());
            self.queue
                .write_buffer(&self.wire_line_buffer, 0, bytemuck::cast_slice(&wire_lines));
        }
        if !wire_tris.is_empty() {
            self.ensure_wire_tri_buffer(wire_tris.len());
            self.queue
                .write_buffer(&self.wire_tri_buffer, 0, bytemuck::cast_slice(&wire_tris));
        }

        // Sort 2D sprites deterministically back-to-front by z_layer
        let sorted_sprites = frame.sorted_sprites_2d();
        if !sorted_sprites.is_empty() {
            self.ensure_sprite_buffer(sorted_sprites.len());
            self.queue.write_buffer(
                &self.sprite_buffer,
                0,
                bytemuck::cast_slice(&sorted_sprites),
            );
        }

        // Build post-scene 3D Transform Gizmo geometry (if active)
        let mut gizmo_lines: Vec<WireframeVertex> = Vec::new();
        let mut gizmo_tris: Vec<WireframeVertex> = Vec::new();
        if !force_navmesh_overlay {
            if let Some(ref gizmo) = self.gizmo_overlay {
                append_gizmo_geometry(&mut gizmo_lines, &mut gizmo_tris, gizmo);
            }
        }
        if !gizmo_lines.is_empty() {
            if gizmo_lines.len() > self.gizmo_line_capacity {
                let cap = gizmo_lines.len().next_power_of_two().max(512);
                self.gizmo_line_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sag_gizmo_line_buffer"),
                    size: (cap * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.gizmo_line_capacity = cap;
            }
            self.queue.write_buffer(
                &self.gizmo_line_buffer,
                0,
                bytemuck::cast_slice(&gizmo_lines),
            );
        }
        if !gizmo_tris.is_empty() {
            if gizmo_tris.len() > self.gizmo_tri_capacity {
                let cap = gizmo_tris.len().next_power_of_two().max(512);
                self.gizmo_tri_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sag_gizmo_tri_buffer"),
                    size: (cap * std::mem::size_of::<WireframeVertex>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.gizmo_tri_capacity = cap;
            }
            self.queue.write_buffer(
                &self.gizmo_tri_buffer,
                0,
                bytemuck::cast_slice(&gizmo_tris),
            );
        }

        PreparedScene {
            batches,
            instance_count: gpu_instances.len() as u32,
            triangle_count: total_triangles,
            pick_id_table,
            wire_line_count: wire_lines.len() as u32,
            wire_tri_count: wire_tris.len() as u32,
            gizmo_line_count: gizmo_lines.len() as u32,
            gizmo_tri_count: gizmo_tris.len() as u32,
            sprite_count: sorted_sprites.len() as u32,
        }
    }

    fn encode_main_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        pick_targets: Option<(&wgpu::TextureView, &wgpu::TextureView)>,
        frame: &RenderFrameInput,
        prepared: &PreparedScene,
    ) -> u32 {
        let mut draw_calls: u32 = 0;

        // 1. Directional Shadow Map Pass
        {
            let mut shadow_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            shadow_pass.set_pipeline(&self.shadow_pipeline);
            shadow_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            for batch in &prepared.batches {
                if let Some(mesh) = self.mesh_cache.get(&batch.cache_key) {
                    shadow_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    shadow_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                    shadow_pass.set_index_buffer(
                        mesh.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    shadow_pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                    draw_calls += 1;
                }
            }
        }

        // 2. Main Stylized PBR Forward+ Pass (+ Volumes + Wireframes + 2D Sprites)
        {
            let clear_rgb = frame.fog_color;
            let mut main_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_pbr_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear_rgb[0] as f64,
                            g: clear_rgb[1] as f64,
                            b: clear_rgb[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if let Some(vp_rect) = self.viewport_rect {
                let r = vp_rect.clamp_to_surface(self.width, self.height);
                main_pass.set_viewport(
                    r.x as f32,
                    r.y as f32,
                    r.width as f32,
                    r.height as f32,
                    0.0,
                    1.0,
                );
                main_pass.set_scissor_rect(r.x, r.y, r.width, r.height);
            }

            if !prepared.batches.is_empty() {
                main_pass.set_pipeline(&self.pbr_pipeline);
                main_pass.set_bind_group(0, &self.pbr_bind_group, &[]);
                for batch in &prepared.batches {
                    if let Some(mesh) = self.mesh_cache.get(&batch.cache_key) {
                        main_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        main_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                        main_pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        main_pass.draw_indexed(
                            0..mesh.index_count,
                            0,
                            batch.instance_range.clone(),
                        );
                        draw_calls += 1;
                    }
                }
            }

            // Translucent volume faces
            if prepared.wire_tri_count > 0 {
                main_pass.set_pipeline(&self.wire_tri_pipeline);
                main_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
                main_pass.set_vertex_buffer(0, self.wire_tri_buffer.slice(..));
                main_pass.draw(0..prepared.wire_tri_count, 0..1);
                draw_calls += 1;
            }

            // Crisp wireframe lines (volumes & optional mesh wireframes)
            if prepared.wire_line_count > 0 {
                main_pass.set_pipeline(&self.wire_line_pipeline);
                main_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
                main_pass.set_vertex_buffer(0, self.wire_line_buffer.slice(..));
                main_pass.draw(0..prepared.wire_line_count, 0..1);
                draw_calls += 1;
            }

            // Instanced 2D orthographic sprites
            if prepared.sprite_count > 0 {
                main_pass.set_pipeline(&self.sprite_2d_pipeline);
                main_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
                main_pass.set_vertex_buffer(0, self.sprite_buffer.slice(..));
                main_pass.draw(0..6, 0..prepared.sprite_count);
                draw_calls += 1;
            }
        }

        // 2b. Post-Scene Depth-Cleared 3D Transform Gizmo Pass (`TDD-003` §1–§3)
        if prepared.gizmo_line_count > 0 || prepared.gizmo_tri_count > 0 {
            let mut gizmo_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_gizmo_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(vp_rect) = self.viewport_rect {
                let r = vp_rect.clamp_to_surface(self.width, self.height);
                gizmo_pass.set_viewport(
                    r.x as f32,
                    r.y as f32,
                    r.width as f32,
                    r.height as f32,
                    0.0,
                    1.0,
                );
                gizmo_pass.set_scissor_rect(r.x, r.y, r.width, r.height);
            }
            if prepared.gizmo_tri_count > 0 {
                gizmo_pass.set_pipeline(&self.wire_tri_pipeline);
                gizmo_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
                gizmo_pass.set_vertex_buffer(0, self.gizmo_tri_buffer.slice(..));
                gizmo_pass.draw(0..prepared.gizmo_tri_count, 0..1);
                draw_calls += 1;
            }
            if prepared.gizmo_line_count > 0 {
                gizmo_pass.set_pipeline(&self.wire_line_pipeline);
                gizmo_pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
                gizmo_pass.set_vertex_buffer(0, self.gizmo_line_buffer.slice(..));
                gizmo_pass.draw(0..prepared.gizmo_line_count, 0..1);
                draw_calls += 1;
            }
        }

        // 3. Semantic Entity-ID GPU Pick Pass (R32Uint)
        if let Some((pick_view, pick_depth_view)) = pick_targets {
            draw_calls += self.encode_id_pick_pass(encoder, pick_view, pick_depth_view, prepared);
        }

        draw_calls
    }

    fn encode_id_pick_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pick_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        prepared: &PreparedScene,
    ) -> u32 {
        let mut draw_calls: u32 = 0;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sag_id_pick_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: pick_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if !prepared.batches.is_empty() {
            pass.set_pipeline(&self.id_pick_pipeline);
            pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            for batch in &prepared.batches {
                if let Some(mesh) = self.mesh_cache.get(&batch.cache_key) {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                    draw_calls += 1;
                }
            }
        }

        draw_calls
    }

    fn encode_depth_vision_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        prepared: &PreparedScene,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sag_depth_vision_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: depth_color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if !prepared.batches.is_empty() {
            pass.set_pipeline(&self.depth_vision_pipeline);
            pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            for batch in &prepared.batches {
                if let Some(mesh) = self.mesh_cache.get(&batch.cache_key) {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                }
            }
        }
    }

    fn encode_navmesh_wireframe_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        prepared: &PreparedScene,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sag_navmesh_wireframe_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.04,
                        g: 0.06,
                        b: 0.09,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if prepared.wire_tri_count > 0 {
            pass.set_pipeline(&self.wire_tri_pipeline);
            pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            pass.set_vertex_buffer(0, self.wire_tri_buffer.slice(..));
            pass.draw(0..prepared.wire_tri_count, 0..1);
        }

        if prepared.wire_line_count > 0 {
            pass.set_pipeline(&self.wire_line_pipeline);
            pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            pass.set_vertex_buffer(0, self.wire_line_buffer.slice(..));
            pass.draw(0..prepared.wire_line_count, 0..1);
        }
    }

    fn readback_texture_bytes(
        &self,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        bytes_per_pixel: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let unpadded_bpr = width * bytes_per_pixel;
        let padded_bpr = align_to(unpadded_bpr, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging_size = (padded_bpr as u64) * (height as u64);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_readback_staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sag_readback_encoder"),
            });

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(format!("{e:?}")))?;

        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((unpadded_bpr * height) as usize);
        for row in 0..height {
            let start = (row * padded_bpr) as usize;
            let end = start + unpadded_bpr as usize;
            out.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    fn save_color_texture_png(
        &self,
        texture: &wgpu::Texture,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        path: &Path,
    ) -> Result<(), RenderError> {
        let mut bytes = self.readback_texture_bytes(texture, width, height, 4)?;
        if matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for px in bytes.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        let img = RgbaImage::from_raw(width, height, bytes).ok_or_else(|| {
            RenderError::Backend("failed to construct RGBA image from GPU readback".to_string())
        })?;
        img.save(path)?;
        Ok(())
    }
}

impl RenderBackend for WgpuRenderer {
    fn upload_mesh(&mut self, slot_id: &str, mesh: &MeshData) -> Result<(), RenderError> {
        let content_hash = mesh.content_hash();
        let key = (slot_id.to_string(), content_hash);
        if self.mesh_cache.contains_key(&key) {
            self.latest_slot_hash.insert(slot_id.to_string(), content_hash);
            return Ok(());
        }

        // Evict previous revision for this slot_id to prevent VRAM leaks across hot-swaps.
        if let Some(prev_hash) = self.latest_slot_hash.get(slot_id).copied() {
            if prev_hash != content_hash {
                self.mesh_cache.remove(&(slot_id.to_string(), prev_hash));
            }
        }

        const DUMMY_VERTEX: ProxyVertex = ProxyVertex {
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
            color: [1.0; 4],
        };
        const DUMMY_INDICES: [u32; 3] = [0; 3];

        let vertex_bytes: &[u8] = if mesh.vertices.is_empty() {
            bytemuck::bytes_of(&DUMMY_VERTEX)
        } else {
            bytemuck::cast_slice(&mesh.vertices)
        };

        let index_bytes: &[u8] = if mesh.indices.is_empty() {
            bytemuck::cast_slice(&DUMMY_INDICES)
        } else {
            bytemuck::cast_slice(&mesh.indices)
        };

        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("sag_vb_{slot_id}")),
                contents: vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });

        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("sag_ib_{slot_id}")),
                contents: index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });

        let wireframe_edges = extract_wireframe_edges(mesh);

        let gpu_mesh = GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
            triangle_count: mesh.triangle_count(),
            is_proxy: matches!(mesh.source, AssetSource::ProceduralProxy),
            wireframe_edges,
        };

        self.mesh_cache.insert(key, gpu_mesh);
        self.latest_slot_hash
            .insert(slot_id.to_string(), content_hash);
        self.stats.gpu_mesh_count = self.mesh_cache.len();

        tracing::debug!(
            slot_id = %slot_id,
            triangles = mesh.triangle_count(),
            "uploaded GPU mesh to WgpuRenderer cache"
        );
        Ok(())
    }

    fn render_frame(
        &mut self,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
    ) -> Result<(), RenderError> {
        self.render_frame_with_overlay(frame, registry, |_, _, _, _| {})
    }

    fn pick_entity_at(&self, px: u32, py: u32) -> Option<u64> {
        if px >= self.width
            || py >= self.height
            || self.pick_id_table.is_empty()
            || self.last_pick_batches.is_empty()
        {
            return None;
        }

        // Encode an on-demand cropped `8x8` scissor R32Uint pick pass around `(px, py)` (`TDD-003` §5)
        // instead of wasting GPU rasterization on a full-resolution R32Uint pass every frame!
        let crop_x = px.saturating_sub(4);
        let crop_y = py.saturating_sub(4);
        let crop_w = 8.min(self.width - crop_x).max(1);
        let crop_h = 8.min(self.height - crop_y).max(1);

        let padded_bpr = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_pick_cropped_staging"),
            size: padded_bpr as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sag_pick_8x8_encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_cropped_8x8_pick_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.pick_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.pick_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(vp_rect) = self.viewport_rect {
                let r = vp_rect.clamp_to_surface(self.width, self.height);
                pass.set_viewport(
                    r.x as f32,
                    r.y as f32,
                    r.width as f32,
                    r.height as f32,
                    0.0,
                    1.0,
                );
            }
            pass.set_scissor_rect(crop_x, crop_y, crop_w, crop_h);
            pass.set_pipeline(&self.id_pick_pipeline);
            pass.set_bind_group(0, &self.frame_only_bind_group, &[]);
            for batch in &self.last_pick_batches {
                if let Some(mesh) = self.mesh_cache.get(&batch.cache_key) {
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, batch.instance_range.clone());
                }
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.pick_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if rx.recv().ok()?.is_err() {
            return None;
        }

        let data = slice.get_mapped_range();
        let pick_id = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        drop(data);
        staging.unmap();

        if pick_id == 0 {
            None
        } else {
            self.pick_id_table.get((pick_id - 1) as usize).copied()
        }
    }

    fn capture_vision_passes(
        &mut self,
        req: &VisionCaptureRequest,
        frame: &RenderFrameInput,
        registry: &AssetRegistry,
        out_dir: &Path,
    ) -> Result<VisionCaptureResult, RenderError> {
        if req.width == 0 || req.height == 0 {
            return Err(RenderError::InvalidDimensions {
                width: req.width,
                height: req.height,
            });
        }

        std::fs::create_dir_all(out_dir).map_err(|source| RenderError::Io {
            path: out_dir.to_path_buf(),
            source,
        })?;

        self.sync_meshes_from_registry(frame, registry)?;

        let want_rgb = req.passes.contains(&VisionPassKind::Rgb);
        let want_depth = req.passes.contains(&VisionPassKind::Depth);
        let want_semantic = req.passes.contains(&VisionPassKind::SemanticId);
        let want_navmesh = req.passes.contains(&VisionPassKind::NavmeshWireframe);

        let mut result = VisionCaptureResult::default();

        // Standard scene prep for RGB / Depth / SemanticId
        if want_rgb || want_depth || want_semantic {
            let prepared = self.prepare_scene(frame, req.width, req.height, false);

            let (_off_depth_tex, off_depth_view) = create_depth_texture(
                &self.device,
                "sag_vision_depth",
                req.width,
                req.height,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );

            if want_rgb {
                let (rgb_tex, rgb_view) = create_color_texture(
                    &self.device,
                    "sag_vision_rgb",
                    req.width,
                    req.height,
                    self.surface_format,
                );
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sag_vision_rgb_encoder"),
                        });
                self.encode_main_passes(&mut encoder, &rgb_view, &off_depth_view, None, frame, &prepared);
                self.queue.submit(std::iter::once(encoder.finish()));

                let path = out_dir.join(VisionPassKind::Rgb.file_name());
                self.save_color_texture_png(&rgb_tex, self.surface_format, req.width, req.height, &path)?;
                result
                    .files
                    .insert(VisionPassKind::Rgb.key().to_string(), path);
            }

            if want_depth {
                let (depth_color_tex, depth_color_view) = create_color_texture(
                    &self.device,
                    "sag_vision_linear_depth",
                    req.width,
                    req.height,
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sag_vision_depth_encoder"),
                        });
                self.encode_depth_vision_pass(
                    &mut encoder,
                    &depth_color_view,
                    &off_depth_view,
                    &prepared,
                );
                self.queue.submit(std::iter::once(encoder.finish()));

                let rgba = self.readback_texture_bytes(&depth_color_tex, req.width, req.height, 4)?;
                let mut gray = Vec::with_capacity((req.width * req.height) as usize);
                for px in rgba.as_chunks::<4>().0 {
                    gray.push(px[0]);
                }
                let img = GrayImage::from_raw(req.width, req.height, gray).ok_or_else(|| {
                    RenderError::Backend(
                        "failed to construct depth GrayImage from GPU readback".to_string(),
                    )
                })?;
                let path = out_dir.join(VisionPassKind::Depth.file_name());
                img.save(&path)?;
                result
                    .files
                    .insert(VisionPassKind::Depth.key().to_string(), path);
            }

            if want_semantic {
                let (sem_tex, sem_view) =
                    create_pick_texture(&self.device, "sag_vision_semantic", req.width, req.height);
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("sag_vision_semantic_encoder"),
                        });
                self.encode_id_pick_pass(&mut encoder, &sem_view, &off_depth_view, &prepared);
                self.queue.submit(std::iter::once(encoder.finish()));

                let raw_bytes = self.readback_texture_bytes(&sem_tex, req.width, req.height, 4)?;

                // Assign collision-free deterministic RGB per unique entity_id in the scene
                let mut entity_to_rgb: BTreeMap<u64, [u8; 3]> = BTreeMap::new();
                let mut used_rgb: BTreeSet<[u8; 3]> = BTreeSet::new();
                for &entity_id in &prepared.pick_id_table {
                    if entity_to_rgb.contains_key(&entity_id) {
                        continue;
                    }
                    let mut salt = 0u32;
                    let rgb = loop {
                        let candidate = entity_id_to_rgb(entity_id, salt);
                        if !used_rgb.contains(&candidate) {
                            break candidate;
                        }
                        salt = salt.wrapping_add(1);
                    };
                    used_rgb.insert(rgb);
                    entity_to_rgb.insert(entity_id, rgb);
                }

                let mut rgba_out = Vec::with_capacity((req.width * req.height * 4) as usize);
                for chunk in raw_bytes.as_chunks::<4>().0 {
                    let pick_id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if pick_id == 0 {
                        rgba_out.extend_from_slice(&[0, 0, 0, 255]);
                    } else if let Some(&entity_id) =
                        prepared.pick_id_table.get((pick_id - 1) as usize)
                    {
                        let rgb = entity_to_rgb[&entity_id];
                        rgba_out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                        result.semantic_legend.insert(rgb_to_hex(rgb), entity_id);
                    } else {
                        rgba_out.extend_from_slice(&[0, 0, 0, 255]);
                    }
                }

                let sem_path = out_dir.join(VisionPassKind::SemanticId.file_name());
                let img = RgbaImage::from_raw(req.width, req.height, rgba_out).ok_or_else(|| {
                    RenderError::Backend(
                        "failed to construct semantic_id RGBA image".to_string(),
                    )
                })?;
                img.save(&sem_path)?;
                result
                    .files
                    .insert(VisionPassKind::SemanticId.key().to_string(), sem_path);

                let legend_path = out_dir.join("semantic_legend.json");
                let legend_json = serde_json::to_string_pretty(&result.semantic_legend)?;
                std::fs::write(&legend_path, legend_json).map_err(|source| RenderError::Io {
                    path: legend_path.clone(),
                    source,
                })?;
                result
                    .files
                    .insert("semantic_legend".to_string(), legend_path);
            }
        }

        // Dedicated NavMesh / Collision / Volume wireframe pass
        if want_navmesh {
            let prepared_nav = self.prepare_scene(frame, req.width, req.height, true);
            let (nav_tex, nav_view) = create_color_texture(
                &self.device,
                "sag_vision_navmesh",
                req.width,
                req.height,
                self.surface_format,
            );
            let (_nav_depth_tex, nav_depth_view) = create_depth_texture(
                &self.device,
                "sag_vision_navmesh_depth",
                req.width,
                req.height,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            );

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sag_vision_navmesh_encoder"),
                });
            self.encode_navmesh_wireframe_pass(&mut encoder, &nav_view, &nav_depth_view, &prepared_nav);
            self.queue.submit(std::iter::once(encoder.finish()));

            let path = out_dir.join(VisionPassKind::NavmeshWireframe.file_name());
            self.save_color_texture_png(&nav_tex, self.surface_format, req.width, req.height, &path)?;
            result
                .files
                .insert(VisionPassKind::NavmeshWireframe.key().to_string(), path);
        }

        Ok(result)
    }

    fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;

        if let (Some(ref surface), Some(ref mut config)) = (&self.surface, &mut self.surface_config)
        {
            config.width = w;
            config.height = h;
            surface.configure(&self.device, config);
        } else {
            let (tex, view) = create_color_texture(
                &self.device,
                "sag_headless_color",
                w,
                h,
                self.surface_format,
            );
            self._headless_color_texture = Some(tex);
            self.headless_color_view = Some(view);
        }

        let (depth_tex, depth_view) = create_depth_texture(
            &self.device,
            "sag_main_depth",
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        self._depth_texture = depth_tex;
        self.depth_view = depth_view;

        let (pick_tex, pick_view) = create_pick_texture(&self.device, "sag_pick_id", w, h);
        self.pick_texture = pick_tex;
        self.pick_view = pick_view;

        let (pick_depth_tex, pick_depth_view) = create_depth_texture(
            &self.device,
            "sag_pick_depth",
            w,
            h,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        self._pick_depth_texture = pick_depth_tex;
        self.pick_depth_view = pick_depth_view;
    }

    fn stats(&self) -> RenderStats {
        self.stats
    }
}

fn align_to(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

fn create_depth_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_color_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn create_pick_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn proxy_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 12,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 24,
            shader_location: 2,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 3,
        },
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<ProxyVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ATTRS,
    }
}

fn instance_gpu_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 4,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 5,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 32,
            shader_location: 6,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 48,
            shader_location: 7,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint32,
            offset: 64,
            shader_location: 8,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint32,
            offset: 68,
            shader_location: 9,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Uint32,
            offset: 72,
            shader_location: 10,
        },
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceGpu>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: ATTRS,
    }
}

fn wireframe_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 12,
            shader_location: 1,
        },
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<WireframeVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: ATTRS,
    }
}

fn sprite_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: &[wgpu::VertexAttribute] = &[
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x4,
            offset: 16,
            shader_location: 1,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32,
            offset: 32,
            shader_location: 2,
        },
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<SpriteInstance2D>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: ATTRS,
    }
}

fn compute_sun_light_view_proj(frame: &RenderFrameInput) -> Mat4 {
    let raw_dir = Vec3::from(frame.sun.direction);
    let sun_dir = if raw_dir.length_squared() > 1e-6 {
        raw_dir.normalize()
    } else {
        Vec3::new(-0.45, -0.82, -0.35).normalize()
    };

    let focus = frame.camera.target;
    let mut radius = 32.0f32;
    for inst in &frame.instances {
        let pos = inst.model.col(3).truncate();
        let dist = (pos - focus).length() + 6.0;
        if dist > radius {
            radius = dist.min(120.0);
        }
    }

    let light_pos = focus - sun_dir * (radius * 1.6);
    let up = if sun_dir.y.abs() > 0.96 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    let light_view = Mat4::look_at_rh(light_pos, focus, up);
    let light_proj =
        Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.5, radius * 3.6);
    light_proj * light_view
}

fn extract_wireframe_edges(mesh: &MeshData) -> Vec<[f32; 3]> {
    let mut unique_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for tri in mesh.indices.as_chunks::<3>().0 {
        let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in pairs {
            let edge = if a < b { (a, b) } else { (b, a) };
            unique_edges.insert(edge);
        }
    }

    let mut out = Vec::with_capacity(unique_edges.len() * 2);
    for (a, b) in unique_edges {
        if let (Some(va), Some(vb)) = (mesh.vertices.get(a as usize), mesh.vertices.get(b as usize))
        {
            out.push(va.position);
            out.push(vb.position);
        }
    }
    out
}

fn append_volume_box(
    lines: &mut Vec<WireframeVertex>,
    tris: &mut Vec<WireframeVertex>,
    vol: &VolumeOverlayBox,
    yaw_deg: f32,
) {
    let c = vol.center;
    let h = vol.half_extents.abs();
    let rot = if yaw_deg.abs() > 1e-4 {
        Quat::from_rotation_y(yaw_deg.to_radians())
    } else {
        Quat::IDENTITY
    };
    let local_offsets = [
        Vec3::new(-h.x, -h.y, -h.z), // 0
        Vec3::new(h.x, -h.y, -h.z),  // 1
        Vec3::new(h.x, h.y, -h.z),   // 2
        Vec3::new(-h.x, h.y, -h.z),  // 3
        Vec3::new(-h.x, -h.y, h.z),  // 4
        Vec3::new(h.x, -h.y, h.z),   // 5
        Vec3::new(h.x, h.y, h.z),    // 6
        Vec3::new(-h.x, h.y, h.z),   // 7
    ];
    let corners: [[f32; 3]; 8] = local_offsets.map(|off| (c + rot * off).to_array());

    let edge_color = if vol.selected {
        [
            (vol.color[0] * 1.25).min(1.0),
            (vol.color[1] * 1.25).min(1.0),
            (vol.color[2] * 1.25).min(1.0),
            0.98,
        ]
    } else {
        let alpha = if vol.color[3].is_finite() {
            vol.color[3].clamp(0.55, 0.95)
        } else {
            0.55
        };
        [vol.color[0], vol.color[1], vol.color[2], alpha]
    };

    const EDGES: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];

    for (a, b) in EDGES {
        lines.push(WireframeVertex {
            position: corners[a],
            color: edge_color,
        });
        lines.push(WireframeVertex {
            position: corners[b],
            color: edge_color,
        });
    }

    let face_alpha = if vol.selected {
        (vol.color[3] * 0.28).clamp(0.10, 0.35)
    } else {
        (vol.color[3] * 0.14).clamp(0.05, 0.20)
    };
    let face_color = [vol.color[0], vol.color[1], vol.color[2], face_alpha];

    const FACE_TRIS: [usize; 36] = [
        0, 2, 1, 0, 3, 2, // -Z
        4, 5, 6, 4, 6, 7, // +Z
        0, 4, 7, 0, 7, 3, // -X
        1, 2, 6, 1, 6, 5, // +X
        3, 7, 6, 3, 6, 2, // +Y
        0, 1, 5, 0, 5, 4, // -Y
    ];

    for idx in FACE_TRIS {
        tris.push(WireframeVertex {
            position: corners[idx],
            color: face_color,
        });
    }
}

fn append_navmesh_ground_grid(lines: &mut Vec<WireframeVertex>, frame: &RenderFrameInput) {
    let mut extent = 16i32;
    for inst in &frame.instances {
        let p = inst.model.col(3).truncate();
        let max_axis = p.x.abs().max(p.z.abs()).ceil() as i32 + 4;
        extent = extent.max(max_axis.min(64));
    }
    for vol in &frame.volumes {
        let max_axis = (vol.center.x.abs() + vol.half_extents.x.abs())
            .max(vol.center.z.abs() + vol.half_extents.z.abs())
            .ceil() as i32
            + 2;
        extent = extent.max(max_axis.min(64));
    }

    let y = 0.02f32;
    let minor = [0.10, 0.45, 0.36, 0.38];
    let major = [0.16, 0.82, 0.56, 0.72];

    for i in -extent..=extent {
        let f = i as f32;
        let col = if i % 4 == 0 { major } else { minor };
        let e = extent as f32;
        lines.push(WireframeVertex {
            position: [f, y, -e],
            color: col,
        });
        lines.push(WireframeVertex {
            position: [f, y, e],
            color: col,
        });
        lines.push(WireframeVertex {
            position: [-e, y, f],
            color: col,
        });
        lines.push(WireframeVertex {
            position: [e, y, f],
            color: col,
        });
    }
}

fn append_gizmo_geometry(
    lines: &mut Vec<WireframeVertex>,
    tris: &mut Vec<WireframeVertex>,
    gizmo: &GizmoDrawSpec,
) {
    let o = gizmo.origin;
    let rot = gizmo.rotation;
    let s = gizmo.world_scale.max(0.1);
    let gold = [1.0, 0.88, 0.22, 1.0];
    let col_x = if matches!(gizmo.active_axis, GizmoAxisId::X | GizmoAxisId::XY | GizmoAxisId::XZ | GizmoAxisId::Uniform) {
        gold
    } else {
        [0.95, 0.26, 0.26, 0.98]
    };
    let col_y = if matches!(gizmo.active_axis, GizmoAxisId::Y | GizmoAxisId::XY | GizmoAxisId::YZ | GizmoAxisId::Uniform) {
        gold
    } else {
        [0.26, 0.90, 0.42, 0.98]
    };
    let col_z = if matches!(gizmo.active_axis, GizmoAxisId::Z | GizmoAxisId::XZ | GizmoAxisId::YZ | GizmoAxisId::Uniform) {
        gold
    } else {
        [0.28, 0.56, 0.98, 0.98]
    };

    let ax = rot * Vec3::X;
    let ay = rot * Vec3::Y;
    let az = rot * Vec3::Z;

    match gizmo.mode {
        GizmoModeKind::Move => {
            for (dir, perp1, perp2, col) in [
                (ax, ay, az, col_x),
                (ay, az, ax, col_y),
                (az, ax, ay, col_z),
            ] {
                let tip = o + dir * s;
                let base = o + dir * (s * 0.80);
                let r = s * 0.06;
                lines.push(WireframeVertex { position: o.to_array(), color: col });
                lines.push(WireframeVertex { position: tip.to_array(), color: col });
                let p0 = base + perp1 * r;
                let p1 = base + perp2 * r;
                let p2 = base - perp1 * r;
                let p3 = base - perp2 * r;
                for (a, b) in [(p0, p1), (p1, p2), (p2, p3), (p3, p0)] {
                    tris.push(WireframeVertex { position: tip.to_array(), color: col });
                    tris.push(WireframeVertex { position: a.to_array(), color: col });
                    tris.push(WireframeVertex { position: b.to_array(), color: col });
                }
            }
            // Planar translation quads (XY, XZ, YZ)
            for (u, v, axis_id, col) in [
                (ax, ay, GizmoAxisId::XY, [0.95, 0.85, 0.25, 0.36]),
                (ax, az, GizmoAxisId::XZ, [0.25, 0.85, 0.55, 0.36]),
                (ay, az, GizmoAxisId::YZ, [0.35, 0.65, 0.98, 0.36]),
            ] {
                let c = if gizmo.active_axis == axis_id {
                    [1.0, 0.9, 0.25, 0.72]
                } else {
                    col
                };
                let lo = s * 0.20;
                let hi = s * 0.38;
                let q0 = o + u * lo + v * lo;
                let q1 = o + u * hi + v * lo;
                let q2 = o + u * hi + v * hi;
                let q3 = o + u * lo + v * hi;
                for pt in [q0, q1, q2, q0, q2, q3] {
                    tris.push(WireframeVertex { position: pt.to_array(), color: c });
                }
            }
        }
        GizmoModeKind::Rotate => {
            const SEGS: usize = 48;
            for (u, v, col) in [(ay, az, col_x), (az, ax, col_y), (ax, ay, col_z)] {
                for i in 0..SEGS {
                    let a0 = (i as f32 / SEGS as f32) * core::f32::consts::TAU;
                    let a1 = ((i + 1) as f32 / SEGS as f32) * core::f32::consts::TAU;
                    let p0 = o + (u * a0.cos() + v * a0.sin()) * s;
                    let p1 = o + (u * a1.cos() + v * a1.sin()) * s;
                    lines.push(WireframeVertex { position: p0.to_array(), color: col });
                    lines.push(WireframeVertex { position: p1.to_array(), color: col });
                }
            }
        }
        GizmoModeKind::Scale => {
            for (dir, perp1, perp2, col) in [
                (ax, ay, az, col_x),
                (ay, az, ax, col_y),
                (az, ax, ay, col_z),
            ] {
                let end = o + dir * s;
                lines.push(WireframeVertex { position: o.to_array(), color: col });
                lines.push(WireframeVertex { position: end.to_array(), color: col });
                let hs = s * 0.065;
                for (u, v, n) in [(perp1, perp2, dir), (perp1, perp2, -dir)] {
                    let fc = end + n * hs;
                    let c0 = fc - u * hs - v * hs;
                    let c1 = fc + u * hs - v * hs;
                    let c2 = fc + u * hs + v * hs;
                    let c3 = fc - u * hs + v * hs;
                    for pt in [c0, c1, c2, c0, c2, c3] {
                        tris.push(WireframeVertex { position: pt.to_array(), color: col });
                    }
                }
            }
        }
    }
}
