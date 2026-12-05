//! Phase 3 GPU-Driven Clustered Forward+ PBR, 2-Phase Reprojected `2x2` Reverse-Z Hi-Z Occlusion Culling,
//! Multi-Species Voxel-Nanite `4x4x4` `u64`-Bitmask DDA + 6-Byte SGGX Canopy Pipeline + Band-2 Horizon Vistas,
//! `4096^2` 4-Cascade Texel-Stabilized Shadow Atlas, `16x9x24` 3D Froxel Light Culler, Hillaire Sky, and
//! `GTAO -> Ping-Pong YCoCg TAA -> 3-Pass Dual-Kawase Bloom -> AgX Tonemap -> sag-ui HUD` (`TDD-005` / `TDD-007` v2.1).

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use sag_anim::GpuBoneMat3x4;
use sag_assets::{
    synthesize_horizon_vista_cell_bricks, AssetId, AssetRegistry, CookedMesh, CookedTexture,
    PositionUvVertex, ShadingAttrVertex, SparseVoxelBrick4x4x4, TexPixelFormat,
    VoxelDistanceConfig, VoxelNaniteClusterDag,
};
use sag_terrain::{ScatteredFoliageInstanceGpu, TerrainClipmapRingGpu, TerrainWorld};
use sag_ui::UiPrimitiveGpu;
use sag_vfx::GpuVfxParticle;
use wgpu::util::DeviceExt;

use crate::phase3_shaders::{
    build_clustered_pbr_bindless_wgsl, build_clustered_pbr_portable_wgsl,
    build_terrain_clipmap_bindless_wgsl, build_terrain_clipmap_portable_wgsl,
    FROXEL_LIGHT_CULL_WGSL, GPU_CULL_HIZ_WGSL, GTAO_PHASE3_WGSL, HIZ_DOWNSAMPLE_WGSL,
    HIZ_SEED_FROM_DEPTH_WGSL, OPAQUE_MERGE_P2_WGSL, POST_TONEMAP_LINE_PHASE3_WGSL,
    SHADOW_CSM_PHASE3_WGSL, SKY_AND_POST_PHASE3_WGSL, TAA_RESOLVE_PHASE3_WGSL,
    VFX_PARTICLE_PHASE3_WGSL, VNANITE_BAND0_HERO_WGSL, VNANITE_BRICK_WGSL, VNANITE_CULL_WGSL,
    VNANITE_MERGE_P2_WGSL,
};
use crate::render_graph::{build_phase3_viewport_render_graph, TransientTextureHeap};
use crate::shared_context::{GpuCapabilityTier, SharedGpuContext};
use crate::types::{
    CameraMode, CameraUniformData, DirectionalLightInput, GizmoAxisId, GizmoDrawSpec,
    GizmoModeKind, PointLightInput, RenderError, VolumeOverlayBox,
};

pub const SHADOW_ATLAS_DIM: u32 = 4096;
pub const SHADOW_CASCADE_DIM: u32 = 2048;
pub const FROXEL_COUNT: usize = 16 * 9 * 24; // 3,456 exponential-Z clusters
pub const MAX_FROXEL_INDICES: usize = FROXEL_COUNT * 96;
pub const MAX_CLUSTERED_LIGHTS: usize = 4096;
pub const MAT_TEXTURE_SLOTS: usize = 64;
const MAT_PORTABLE_DIM: u32 = 64;
const TERRAIN_HASH_CAP: usize = 512;
const VNANITE_P2_BRICK_CAP: usize = 65_536;
const MAX_VNANITE_SPECIES: usize = 8;
/// Object flag bit (`ids_and_flags.w`) skipping CSM directional shadow casting (e.g. first-person viewmodels).
pub const OBJ_FLAG_NO_SHADOW_CAST: u32 = 4;

/// Dynamic Spot Light input complementing [`PointLightInput`] in the `16x9x24` 3D Froxel Light Culler.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpotLightInput {
    pub position: [f32; 3],
    pub radius: f32,
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub inner_cone_deg: f32,
    pub outer_cone_deg: f32,
}

/// 96-byte persistent GPU scene object record (`Pod + Zeroable`, 6x `vec4` WGSL-aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuObjectRecord {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    /// Anchor/camera-relative bounding sphere `[cx, cy, cz, radius_m]`.
    pub sphere_bounds: [f32; 4],
    /// `[mesh_id, material_id, bone_palette_offset, highlight_flags]`
    pub ids_and_flags: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuObjectRecord>() == 96);

/// 80-byte GPU PBR Material record supporting Bindless (`binding_array`) & Portable (`texture_2d_array`) sampling.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuMaterialRecord {
    pub base_color: [f32; 4],
    /// `[metallic, roughness, emissive, is_proxy_grid]`
    pub mr_emissive_proxy: [f32; 4],
    pub mesh_aabb_min: [f32; 4],
    pub mesh_aabb_span: [f32; 4],
    /// `[albedo_tex_slot, normal_tex_slot, orm_tex_slot, uv_scale_milli]`
    pub tex_indices: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMaterialRecord>() == 80);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GpuMeshLodTable {
    lod0: [u32; 4],
    lod1: [u32; 4],
    lod2: [u32; 4],
    lod3: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct VNaniteSpeciesGpu {
    brick_ranges: [u32; 4],
    errors_and_radius: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawIndexedIndirectPod {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawIndirectPod {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GpuClusteredLight {
    pos_radius: [f32; 4],
    color_spot_outer: [f32; 4],
    spot_dir_inner: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CullUniformsGpu {
    hiz_view_mat: [[f32; 4]; 4],
    hiz_proj_rev_z: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    counts_and_hiz: [u32; 4],
    params: [f32; 4],
    cam_delta: [f32; 4],
    hiz_cam_shift: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VNaniteCullUniformsGpu {
    view_mat: [[f32; 4]; 4],
    proj_rev_z: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    band_distances: [f32; 4],
    cam_origin_and_scale: [f32; 4],
    counts: [u32; 4],
    hiz_and_sse: [f32; 4],
    vista_and_species: [u32; 4],
    hiz_cam_shift_and_phase: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TerrainGlobalsGpu {
    cam_world_and_tiles: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TerrainTileMetaGpu {
    cell_and_base: [i32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TerrainSampleGpu {
    height_m: f32,
    splat_lo: u32,
    splat_hi: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TerrainSplatLayerGpu {
    albedo_rough: [f32; 4],
    metal_scale_hbias: [f32; 4],
}

/// Band-2 (`> horizon_hlod_start_m`) distant `256m` `WorldCell` horizon vista descriptor.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HorizonVistaCellInput {
    pub cell_xz: [i32; 2],
    pub base_elevation_m: f32,
    pub canopy_density: f32,
}

/// Camera-relative sRGB wireframe vertex rendered *after* `AgX` tonemapping (`0` bloom/hue shift).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PostTonemapLineVertex {
    pub pos_rte: [f32; 3],
    pub color_srgb: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FroxelUniformsGpu {
    view_mat: [[f32; 4]; 4],
    inv_proj_std: [[f32; 4]; 4],
    z_and_proj: [f32; 4],
    fov_and_count: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ScenePhase3UniformsGpu {
    view_mat: [[f32; 4]; 4],
    proj_rev_z: [[f32; 4]; 4],
    view_proj_rev_z: [[f32; 4]; 4],
    inv_view_proj_rev_z: [[f32; 4]; 4],
    csm_view_proj: [[[f32; 4]; 4]; 4],
    csm_splits_view_z: [f32; 4],
    sun_dir_intensity: [f32; 4],
    sun_color_time: [f32; 4],
    fog_color_density: [f32; 4],
    viewport_and_z: [f32; 4],
    wind_params: [f32; 4],
    ibl_ambient: [f32; 4],
    obj_cam_delta: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PostUniformsGpu {
    inv_view_proj_rev_z: [[f32; 4]; 4],
    prev_view_proj_rev_z: [[f32; 4]; 4],
    sun_dir_intensity: [f32; 4],
    sun_color_time: [f32; 4],
    viewport_bloom_taa: [f32; 4],
    exposure_ao_fog: [f32; 4],
    fog_color_srgb: [f32; 4],
    cam_delta_taa: [f32; 4],
}

/// Computes an Infinite Reverse-Z right-handed perspective projection (`near -> 1.0`, `far -> 0.0`).
pub fn compute_infinite_reverse_z_proj(fov_y_deg: f32, aspect: f32, near: f32) -> Mat4 {
    let safe_aspect = if aspect.is_finite() && aspect > 1e-4 {
        aspect
    } else {
        1.0
    };
    let fov_rad = fov_y_deg.clamp(5.0, 170.0).to_radians();
    let f = 1.0 / (fov_rad * 0.5).tan();
    let n = near.max(0.02);
    Mat4::from_cols(
        Vec4::new(f / safe_aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, -1.0),
        Vec4::new(0.0, 0.0, n, 0.0),
    )
}

/// Extracts 6 inward-pointing normalized camera frustum planes `(nx, ny, nz, d)` from standard `view_proj`.
pub fn extract_frustum_planes(view_proj_std: Mat4) -> [[f32; 4]; 6] {
    let m = view_proj_std.transpose();
    let r0 = m.col(0);
    let r1 = m.col(1);
    let r2 = m.col(2);
    let r3 = m.col(3);

    let raw = [
        r3 + r0, // Left
        r3 - r0, // Right
        r3 + r1, // Bottom
        r3 - r1, // Top
        r2,      // Near (wgpu z >= 0)
        r3 - r2, // Far  (wgpu z <= w)
    ];
    let mut out = [[0.0f32; 4]; 6];
    for (i, pl) in raw.into_iter().enumerate() {
        let len = pl.truncate().length().max(1e-6);
        let n = pl / len;
        out[i] = n.to_array();
    }
    out
}

/// Computes 4 texel-grid-stabilized Cascaded Shadow Map (`CSM`) matrices for a `4096^2` Shadow Atlas
/// (`4x 2048^2` quadrants) centered in Camera-Relative (`RTE`) space (`0` shimmer during camera pan!).
pub fn compute_stabilized_csm_cascades(
    sun_dir: Vec3,
    camera_world_pos: Vec3,
    camera_forward: Vec3,
    max_shadow_dist_m: f32,
) -> ([[[f32; 4]; 4]; 4], [f32; 4]) {
    let dir = if sun_dir.length_squared() > 1e-6 {
        sun_dir.normalize()
    } else {
        Vec3::new(-0.45, -0.82, -0.35).normalize()
    };
    let up = if dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
    let max_d = max_shadow_dist_m.clamp(64.0, 2048.0);
    let splits = [max_d * 0.045, max_d * 0.14, max_d * 0.38, max_d];

    let mut mats = [[[0.0f32; 4]; 4]; 4];
    let mut prev_s = 0.0f32;
    let fwd = camera_forward.normalize_or_zero();

    for c in 0..4 {
        let s_end = splits[c];
        let radius = ((s_end - prev_s) * 0.68).max(8.0);
        let slice_center_rel = fwd * ((prev_s + s_end) * 0.45);
        prev_s = s_end;

        // Snap cascade sphere center in sun-view texel increments using absolute world offset!
        let light_rot = Mat4::look_to_rh(Vec3::ZERO, dir, up);
        let world_slice_center = camera_world_pos + slice_center_rel;
        let ls_center = light_rot.transform_point3(world_slice_center);
        let world_units_per_texel = (radius * 2.0) / (SHADOW_CASCADE_DIM as f32);
        let snapped_ls_x = (ls_center.x / world_units_per_texel).floor() * world_units_per_texel;
        let snapped_ls_y = (ls_center.y / world_units_per_texel).floor() * world_units_per_texel;
        let snap_delta_ls = Vec3::new(snapped_ls_x - ls_center.x, snapped_ls_y - ls_center.y, 0.0);
        let snapped_rel_center =
            slice_center_rel + light_rot.inverse().transform_vector3(snap_delta_ls);

        let eye = snapped_rel_center - dir * (radius * 3.0);
        let view = Mat4::look_at_rh(eye, snapped_rel_center, up);
        let proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.5, radius * 6.5);
        mats[c] = (proj * view).to_cols_array_2d();
    }

    (mats, splits)
}

/// Builds camera-relative post-tonemap sRGB line segments for oriented (`yaw_deg`) [`VolumeOverlayBox`]es
/// and 3D Transform [`GizmoDrawSpec`]s (`Move` cones + planar handles, `Rotate` rings, `Scale` cubes — `TDD-005` §2).
pub fn build_post_tonemap_gizmo_and_volume_lines(
    cam_world_pos: Vec3,
    volumes: &[VolumeOverlayBox],
    volume_yaws_deg: &BTreeMap<String, f32>,
    gizmo: Option<&GizmoDrawSpec>,
) -> Vec<PostTonemapLineVertex> {
    let mut out = Vec::new();
    let push_seg = |buf: &mut Vec<PostTonemapLineVertex>, a: Vec3, b: Vec3, col: [f32; 4]| {
        buf.push(PostTonemapLineVertex {
            pos_rte: (a - cam_world_pos).to_array(),
            color_srgb: col,
        });
        buf.push(PostTonemapLineVertex {
            pos_rte: (b - cam_world_pos).to_array(),
            color_srgb: col,
        });
    };

    for vol in volumes {
        let center = vol.center;
        let half = vol.half_extents;
        let yaw_rad = volume_yaws_deg
            .get(&vol.volume_id)
            .copied()
            .unwrap_or(0.0)
            .to_radians();
        let rot = glam::Quat::from_rotation_y(yaw_rad);
        let corners: [Vec3; 8] = std::array::from_fn(|i| {
            let lx = if (i & 1) != 0 { half.x } else { -half.x };
            let ly = if (i & 2) != 0 { half.y } else { -half.y };
            let lz = if (i & 4) != 0 { half.z } else { -half.z };
            center + rot * Vec3::new(lx, ly, lz)
        });
        let col = if vol.selected {
            [1.0, 0.90, 0.28, 1.0]
        } else {
            [
                vol.color[0],
                vol.color[1],
                vol.color[2],
                vol.color[3].max(0.85),
            ]
        };
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        for (a, b) in EDGES {
            push_seg(&mut out, corners[a], corners[b], col);
        }
    }

    if let Some(gz) = gizmo {
        let o = gz.origin;
        let s = gz.world_scale.max(0.15);
        let hl = gz.active_axis;
        let gold = [1.0, 0.92, 0.25, 1.0];
        let c_x = if matches!(hl, GizmoAxisId::X | GizmoAxisId::XY | GizmoAxisId::XZ | GizmoAxisId::Uniform) {
            gold
        } else {
            [0.95, 0.26, 0.26, 1.0]
        };
        let c_y = if matches!(hl, GizmoAxisId::Y | GizmoAxisId::XY | GizmoAxisId::YZ | GizmoAxisId::Uniform) {
            gold
        } else {
            [0.25, 0.90, 0.45, 1.0]
        };
        let c_z = if matches!(hl, GizmoAxisId::Z | GizmoAxisId::XZ | GizmoAxisId::YZ | GizmoAxisId::Uniform) {
            gold
        } else {
            [0.28, 0.58, 0.98, 1.0]
        };

        let ax_x = gz.rotation * Vec3::X;
        let ax_y = gz.rotation * Vec3::Y;
        let ax_z = gz.rotation * Vec3::Z;

        match gz.mode {
            GizmoModeKind::Move => {
                for (axis, perp_a, perp_b, col) in [
                    (ax_x, ax_y, ax_z, c_x),
                    (ax_y, ax_z, ax_x, c_y),
                    (ax_z, ax_x, ax_y, c_z),
                ] {
                    let tip = o + axis * s;
                    let base = o + axis * (s * 0.80);
                    let cr = s * 0.075;
                    push_seg(&mut out, o, tip, col);
                    for dir in [perp_a, -perp_a, perp_b, -perp_b] {
                        push_seg(&mut out, tip, base + dir * cr, col);
                    }
                }
                // Dual-axis planar brackets
                let p_off = s * 0.28;
                push_seg(&mut out, o + ax_x * p_off, o + (ax_x + ax_y) * p_off, c_x);
                push_seg(&mut out, o + ax_y * p_off, o + (ax_x + ax_y) * p_off, c_y);
                push_seg(&mut out, o + ax_x * p_off, o + (ax_x + ax_z) * p_off, c_x);
                push_seg(&mut out, o + ax_z * p_off, o + (ax_x + ax_z) * p_off, c_z);
                push_seg(&mut out, o + ax_y * p_off, o + (ax_y + ax_z) * p_off, c_y);
                push_seg(&mut out, o + ax_z * p_off, o + (ax_y + ax_z) * p_off, c_z);
            }
            GizmoModeKind::Rotate => {
                const SEGS: usize = 24;
                for (u_ax, v_ax, col) in [
                    (ax_y, ax_z, c_x),
                    (ax_z, ax_x, c_y),
                    (ax_x, ax_y, c_z),
                ] {
                    for i in 0..SEGS {
                        let a0 = (i as f32 / SEGS as f32) * std::f32::consts::TAU;
                        let a1 = ((i + 1) as f32 / SEGS as f32) * std::f32::consts::TAU;
                        let p0 = o + (u_ax * a0.cos() + v_ax * a0.sin()) * s;
                        let p1 = o + (u_ax * a1.cos() + v_ax * a1.sin()) * s;
                        push_seg(&mut out, p0, p1, col);
                    }
                }
            }
            GizmoModeKind::Scale => {
                let bh = s * 0.065;
                for (axis, perp_a, perp_b, col) in [
                    (ax_x, ax_y, ax_z, c_x),
                    (ax_y, ax_z, ax_x, c_y),
                    (ax_z, ax_x, ax_y, c_z),
                ] {
                    let tip = o + axis * s;
                    push_seg(&mut out, o, tip, col);
                    for s1 in [-1.0f32, 1.0] {
                        for s2 in [-1.0f32, 1.0] {
                            let c0 = tip - axis * bh + perp_a * (s1 * bh) + perp_b * (s2 * bh);
                            let c1 = tip + axis * bh + perp_a * (s1 * bh) + perp_b * (s2 * bh);
                            push_seg(&mut out, c0, c1, col);
                        }
                    }
                }
            }
        }
    }

    out
}

/// Complete scene input submitted to [`ClusteredPhase3Engine::render_frame_phase3`].
pub struct Phase3SceneInput<'a> {
    pub camera: CameraUniformData,
    pub sun: DirectionalLightInput,
    pub point_lights: &'a [PointLightInput],
    pub spot_lights: &'a [SpotLightInput],
    /// `(mesh_batch_idx, model_world_mat4, (bone_palette_idx << 16) | highlight_flags)`
    pub opaque_instances: &'a [(u32, Mat4, u32)],
    pub bone_palettes_3x4: &'a [GpuBoneMat3x4],
    pub terrain_clipmap_rings: &'a [TerrainClipmapRingGpu],
    pub vnanite_trees: &'a [ScatteredFoliageInstanceGpu],
    pub horizon_vista_cells: &'a [HorizonVistaCellInput],
    pub voxel_distance_cfg: VoxelDistanceConfig,
    pub vfx_particles: &'a [GpuVfxParticle],
    pub post_tonemap_lines: &'a [PostTonemapLineVertex],
    pub hud_primitives: &'a [UiPrimitiveGpu],
    pub time_sec: f32,
    pub wind_dir_xz: [f32; 2],
    pub wind_speed: f32,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub bloom_intensity: f32,
    pub exposure: f32,
}

/// Quantitative execution & scale telemetry emitted by [`ClusteredPhase3Engine`].
#[derive(Clone, Debug)]
pub struct Phase3FrameTelemetry {
    pub capability_tier: GpuCapabilityTier,
    pub submitted_pbr_instances: u32,
    pub submitted_vnanite_trees: u32,
    pub submitted_dynamic_lights: u32,
    pub active_render_graph_passes: usize,
    pub culled_dead_passes: usize,
    pub unaliased_transient_bytes: usize,
    pub aliased_transient_bytes: usize,
    pub indirect_draw_calls_issued: u32,
    pub encode_and_submit_ms: f64,
}

struct RegisteredMegaMesh {
    lods: [(u32, u32); 4], // [(index_count, first_index); 4]
    base_vertex: i32,
    local_center: Vec3,
    local_radius: f32,
    material_id: u32,
}

/// Persistent GPU-Driven Clustered PBR + Voxel-Nanite SGGX Engine running over [`SharedGpuContext`].
pub struct ClusteredPhase3Engine {
    width: u32,
    height: u32,
    out_format: wgpu::TextureFormat,
    capability_tier: GpuCapabilityTier,

    // Persistent MegaBuffers
    pos_uv_mega: wgpu::Buffer,
    shading_mega: wgpu::Buffer,
    index_mega: wgpu::Buffer,
    mega_vtx_used: u32,
    mega_idx_used: u32,
    registered_meshes: Vec<RegisteredMegaMesh>,
    materials_cpu: Vec<GpuMaterialRecord>,
    materials_buf: wgpu::Buffer,
    mesh_lods_cpu: Vec<GpuMeshLodTable>,
    mesh_lods_buf: wgpu::Buffer,

    // Bindless (`TextureViewArray`) OR Portable (`Texture2DArray`) PBR Material Textures (`group(1)`)
    _mat_bindless_textures: Vec<wgpu::Texture>,
    mat_bindless_views: Vec<wgpu::TextureView>,
    mat_portable_array_tex: wgpu::Texture,
    _mat_portable_array_view: wgpu::TextureView,
    mat_tex_used: usize,
    mat_repeat_sampler: wgpu::Sampler,
    mat_tex_bgl: wgpu::BindGroupLayout,
    mat_tex_bg: wgpu::BindGroup,

    // Multi-Species Voxel-Nanite DAG brick templates + Band-2 Horizon Vista bricks + Band-0 Hero Mesh
    brick_templates_cpu: Vec<SparseVoxelBrick4x4x4>,
    brick_templates_buf: wgpu::Buffer,
    species_cpu: Vec<VNaniteSpeciesGpu>,
    species_buf: wgpu::Buffer,
    vista_brick_range: [u32; 2],
    first_dag_uploaded: bool,
    hero_tree_mesh_idx: Option<u32>,
    species_hero_meshes: Vec<Option<u32>>,

    // O(1) Spatial-Hashed GPU Clipmap Terrain resident tile buffers
    terrain_u_buf: wgpu::Buffer,
    terrain_rings_buf: wgpu::Buffer,
    terrain_tile_metas_buf: wgpu::Buffer,
    terrain_tile_samples_buf: wgpu::Buffer,
    terrain_palette_buf: wgpu::Buffer,
    terrain_tile_count: u32,

    // Dynamic capacity-grown GPU storage buffers (Phase 1 & Phase 2 separated for 0-overdraw disocclusion!)
    objects_buf: wgpu::Buffer,
    objects_cap: usize,
    visible_remap_buf: wgpu::Buffer,
    visible_remap_p2_buf: wgpu::Buffer,
    phase1_rejected_buf: wgpu::Buffer,
    indirect_batches_buf: wgpu::Buffer,
    indirect_batches_p2_buf: wgpu::Buffer,
    indirect_batches_cap: usize,

    trees_buf: wgpu::Buffer,
    trees_cap: usize,
    tree_phase1_rejected_buf: wgpu::Buffer,
    visible_bricks_buf: wgpu::Buffer,
    visible_bricks_p2_buf: wgpu::Buffer,
    visible_bricks_cap: usize,
    vnanite_draw_args_buf: wgpu::Buffer,
    vnanite_draw_args_p2_buf: wgpu::Buffer,
    band0_hero_indices_buf: wgpu::Buffer,
    band0_hero_indices_p2_buf: wgpu::Buffer,
    band0_draw_args_buf: wgpu::Buffer,
    band0_draw_args_p2_buf: wgpu::Buffer,

    lights_buf: wgpu::Buffer,
    froxel_headers_buf: wgpu::Buffer,
    froxel_indices_buf: wgpu::Buffer,

    vfx_buf: wgpu::Buffer,
    vfx_cap: usize,
    bones_buf: wgpu::Buffer,
    bones_cap: usize,
    post_line_buf: wgpu::Buffer,
    post_line_cap: usize,
    ui_buf: wgpu::Buffer,
    ui_cap: usize,

    // Uniform buffers
    cull_u_buf: wgpu::Buffer,
    cull_p2_u_buf: wgpu::Buffer,
    vcull_u_buf: wgpu::Buffer,
    vcull_p2_u_buf: wgpu::Buffer,
    frox_u_buf: wgpu::Buffer,
    scene_u_buf: wgpu::Buffer,
    post_u_buf: wgpu::Buffer,
    post_noknee_u_buf: wgpu::Buffer,
    csm_cascade_bgs: [wgpu::BindGroup; 4],

    // Persistent Depth32Float Reverse-Z, Hi-Z Pyramid, Ping-Pong TAA History, 4096^2 Shadow Atlas, & Output
    depth_rev_z_tex: wgpu::Texture,
    depth_rev_z_view: wgpu::TextureView,
    hiz_tex: wgpu::Texture,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_read_views: Vec<wgpu::TextureView>,
    hiz_mip_storage_views: Vec<wgpu::TextureView>,
    hiz_mips: u32,
    taa_history_textures: [wgpu::Texture; 2],
    taa_history_views: [wgpu::TextureView; 2],
    taa_frame_idx: usize,
    has_valid_taa_history: bool,
    _shadow_atlas_tex: wgpu::Texture,
    shadow_atlas_view: wgpu::TextureView,
    shadow_cmp_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    headless_out_tex: wgpu::Texture,
    headless_out_view: wgpu::TextureView,
    transient_heap: TransientTextureHeap,
    compiled_rg: crate::render_graph::CompiledRenderGraph,
    rg_handles: crate::render_graph::Phase3ViewportGraphHandles,
    hiz_seed_bg: wgpu::BindGroup,
    hiz_mip_bgs: Vec<wgpu::BindGroup>,

    // Compute & Render Pipelines + BindGroupLayouts
    cull_bgl: wgpu::BindGroupLayout,
    cull_pipe: wgpu::ComputePipeline,
    hiz_seed_bgl: wgpu::BindGroupLayout,
    hiz_seed_pipe: wgpu::ComputePipeline,
    hiz_bgl: wgpu::BindGroupLayout,
    hiz_pipe: wgpu::ComputePipeline,
    vcull_bgl: wgpu::BindGroupLayout,
    vcull_pipe: wgpu::ComputePipeline,
    vmerge_bgl: wgpu::BindGroupLayout,
    vmerge_copy_pipe: wgpu::ComputePipeline,
    vmerge_fin_pipe: wgpu::ComputePipeline,
    omerge_bgl: wgpu::BindGroupLayout,
    omerge_pipe: wgpu::ComputePipeline,
    frox_bgl: wgpu::BindGroupLayout,
    frox_pipe: wgpu::ComputePipeline,

    depth_only_bgl: wgpu::BindGroupLayout,
    pbr_bgl: wgpu::BindGroupLayout,
    depth_prepass_pipe: wgpu::RenderPipeline,
    shadow_csm_pipe: wgpu::RenderPipeline,
    pbr_color_pipe: wgpu::RenderPipeline,

    vnanite_shadow_bgl: wgpu::BindGroupLayout,
    vnanite_bgl: wgpu::BindGroupLayout,
    vnanite_depth_pipe: wgpu::RenderPipeline,
    vnanite_shadow_pipe: wgpu::RenderPipeline,
    vnanite_sggx_pipe: wgpu::RenderPipeline,

    band0_depth_bgl: wgpu::BindGroupLayout,
    band0_pbr_bgl: wgpu::BindGroupLayout,
    band0_depth_pipe: wgpu::RenderPipeline,
    band0_shadow_pipe: wgpu::RenderPipeline,
    band0_pbr_pipe: wgpu::RenderPipeline,

    terrain_depth_bgl: wgpu::BindGroupLayout,
    terrain_pbr_bgl: wgpu::BindGroupLayout,
    terrain_depth_pipe: wgpu::RenderPipeline,
    terrain_pbr_pipe: wgpu::RenderPipeline,

    vfx_bgl: wgpu::BindGroupLayout,
    vfx_pipe: wgpu::RenderPipeline,

    gtao_bgl: wgpu::BindGroupLayout,
    gtao_pipe: wgpu::RenderPipeline,
    taa_bgl: wgpu::BindGroupLayout,
    taa_ao_pipe: wgpu::RenderPipeline,
    post_bgl: wgpu::BindGroupLayout,
    sky_pipe: wgpu::RenderPipeline,
    kawase_pipe: wgpu::RenderPipeline,
    kawase_up_pipe: wgpu::RenderPipeline,
    agx_pipe: wgpu::RenderPipeline,
    post_line_bgl: wgpu::BindGroupLayout,
    post_line_pipe: wgpu::RenderPipeline,
    sag_ui_pipe: wgpu::RenderPipeline,

    has_valid_prev_hiz: bool,
    prev_view_mat: Mat4,
    prev_proj_rev_z: Mat4,
    prev_view_proj_rev_z: Mat4,
    prev_cam_world_pos: Vec3,

    mesh_id_lookup: BTreeMap<AssetId, u32>,
    tex_id_lookup: BTreeMap<AssetId, u32>,
    persistent_obj_count: usize,
    persistent_obj_anchor: Vec3,
    persistent_batch_template: Vec<DrawIndexedIndirectPod>,
    persistent_tree_count: usize,
}

impl ClusteredPhase3Engine {
    pub const MEGA_MAX_VERTICES: u32 = 262_144;
    pub const MEGA_MAX_INDICES: u32 = 1_048_576;

    pub fn new(
        ctx: &SharedGpuContext,
        width: u32,
        height: u32,
        out_format: wgpu::TextureFormat,
    ) -> Self {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let cache = ctx.pipeline_cache.as_ref();
        let capability_tier = ctx.capability_tier;
        let w = width.max(1);
        let h = height.max(1);

        let pos_uv_mega = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_pos_uv_megabuffer"),
            size: (Self::MEGA_MAX_VERTICES as u64) * 16,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shading_mega = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_shading_megabuffer"),
            size: (Self::MEGA_MAX_VERTICES as u64) * 12,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_mega = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_index_megabuffer"),
            size: (Self::MEGA_MAX_INDICES as u64) * 4,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_materials = vec![GpuMaterialRecord {
            base_color: [0.85, 0.85, 0.85, 1.0],
            mr_emissive_proxy: [0.05, 0.65, 0.0, 0.0],
            mesh_aabb_min: [-0.5, 0.0, -0.5, 0.0],
            mesh_aabb_span: [1.0, 1.0, 1.0, 0.0],
            tex_indices: [0, 1, 2, 1000],
        }];
        let materials_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_materials_storage"),
            contents: bytemuck::cast_slice(&init_materials),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let init_lods = vec![GpuMeshLodTable::default()];
        let mesh_lods_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_mesh_lods_storage"),
            contents: bytemuck::cast_slice(&init_lods),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Pre-seed Band-2 `256m` `WorldCell` Horizon Vista canopy bricks at `[0..16)`!
        let vista_bricks = synthesize_horizon_vista_cell_bricks();
        let vista_count = vista_bricks.len() as u32;
        let brick_templates_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_vnanite_brick_templates"),
            contents: bytemuck::cast_slice(&vista_bricks),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let init_species = vec![VNaniteSpeciesGpu {
            brick_ranges: [0, vista_count, 0, vista_count],
            errors_and_radius: [0.12, 0.42, 9.0, 0.0],
        }];
        let species_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_vnanite_species_table"),
            contents: bytemuck::cast_slice(&init_species),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let init_obj_cap = 4096usize;
        let objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_gpu_object_records"),
            size: (init_obj_cap * std::mem::size_of::<GpuObjectRecord>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_remap_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_visible_remap_p1"),
            size: (init_obj_cap * 4 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_remap_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_visible_remap_p2"),
            size: (init_obj_cap * 4 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let phase1_rejected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_phase1_rejected"),
            size: (init_obj_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_batch_cap = 64usize;
        let indirect_batches_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_indirect_batches_p1"),
            size: (init_batch_cap * 20) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_batches_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_indirect_batches_p2"),
            size: (init_batch_cap * 20) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let init_tree_cap = 4096usize;
        let init_vis_brick_cap = 32_768usize;
        let trees_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_trees"),
            size: (init_tree_cap * 48) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let tree_phase1_rejected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_tree_p1_rejected"),
            size: (init_tree_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_bricks_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_visible_bricks_p1"),
            size: (init_vis_brick_cap * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let visible_bricks_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_visible_bricks_p2"),
            size: (VNANITE_P2_BRICK_CAP * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ind_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let vnanite_draw_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_vnanite_indirect_args_p1"),
            contents: bytemuck::bytes_of(&DrawIndirectPod {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
            usage: ind_usage,
        });
        let vnanite_draw_args_p2_buf =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sag_vnanite_indirect_args_p2"),
                contents: bytemuck::bytes_of(&DrawIndirectPod {
                    vertex_count: 6,
                    instance_count: 0,
                    first_vertex: 0,
                    first_instance: 0,
                }),
                usage: ind_usage,
            });
        let init_b0_stride = init_tree_cap.div_ceil(4).max(1024);
        let band0_hero_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_band0_hero_p1"),
            size: (MAX_VNANITE_SPECIES * init_b0_stride * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let band0_hero_indices_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_band0_hero_p2"),
            size: (MAX_VNANITE_SPECIES * init_b0_stride * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let band0_draw_args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_vnanite_band0_draw_args_p1"),
            contents: bytemuck::cast_slice(&[DrawIndexedIndirectPod::default(); MAX_VNANITE_SPECIES]),
            usage: ind_usage,
        });
        let band0_draw_args_p2_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_vnanite_band0_draw_args_p2"),
            contents: bytemuck::cast_slice(&[DrawIndexedIndirectPod::default(); MAX_VNANITE_SPECIES]),
            usage: ind_usage,
        });

        let terrain_u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_terrain_globals_u"),
            contents: bytemuck::bytes_of(&TerrainGlobalsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let terrain_rings_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_terrain_clipmap_rings"),
            contents: bytemuck::bytes_of(&[TerrainClipmapRingGpu::default(); 8]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let terrain_tile_metas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_terrain_tile_metas"),
            contents: bytemuck::cast_slice(&vec![TerrainTileMetaGpu::default(); TERRAIN_HASH_CAP]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let terrain_tile_samples_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_terrain_tile_samples"),
            contents: bytemuck::bytes_of(&TerrainSampleGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let def_pal = sag_terrain::default_alpine_splat_palette();
        let init_palette: [TerrainSplatLayerGpu; 8] = std::array::from_fn(|i| {
            let p = &def_pal[i];
            TerrainSplatLayerGpu {
                albedo_rough: [
                    p.base_color_rgb[0],
                    p.base_color_rgb[1],
                    p.base_color_rgb[2],
                    p.roughness,
                ],
                metal_scale_hbias: [p.metallic, p.uv_scale_per_m, p.intrinsic_height_bias, 0.0],
            }
        });
        let terrain_palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_terrain_splat_palette"),
            contents: bytemuck::cast_slice(&init_palette),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_clustered_lights_4096"),
            size: (MAX_CLUSTERED_LIGHTS * 48) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let froxel_headers_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_froxel_headers_3456"),
            size: (FROXEL_COUNT * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let froxel_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_froxel_indices"),
            size: (MAX_FROXEL_INDICES * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vfx_cap = 2048usize;
        let vfx_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vfx_particles"),
            size: (vfx_cap * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bones_cap = 1024usize;
        let bones_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_skin_bones_3x4"),
            contents: bytemuck::cast_slice(&vec![GpuBoneMat3x4::IDENTITY; bones_cap]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let post_line_cap = 1024usize;
        let post_line_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_post_tonemap_lines"),
            size: (post_line_cap * std::mem::size_of::<PostTonemapLineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ui_cap = 1024usize;
        let ui_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_ui_primitives"),
            size: (ui_cap * 48) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mk_ubuf = |lbl: &str, sz: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: sz as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let cull_u_buf = mk_ubuf("sag_cull_u_p1", std::mem::size_of::<CullUniformsGpu>());
        let cull_p2_u_buf = mk_ubuf("sag_cull_u_p2", std::mem::size_of::<CullUniformsGpu>());
        let vcull_u_buf = mk_ubuf("sag_vcull_u_p1", std::mem::size_of::<VNaniteCullUniformsGpu>());
        let vcull_p2_u_buf =
            mk_ubuf("sag_vcull_u_p2", std::mem::size_of::<VNaniteCullUniformsGpu>());
        let frox_u_buf = mk_ubuf("sag_frox_u", std::mem::size_of::<FroxelUniformsGpu>());
        let scene_u_buf = mk_ubuf("sag_scene_p3_u", std::mem::size_of::<ScenePhase3UniformsGpu>());
        let post_u_buf = mk_ubuf("sag_post_p3_u", std::mem::size_of::<PostUniformsGpu>());
        let post_noknee_u_buf =
            mk_ubuf("sag_post_p3_noknee_u", std::mem::size_of::<PostUniformsGpu>());

        let (
            depth_rev_z_tex,
            depth_rev_z_view,
            hiz_tex,
            hiz_full_view,
            hiz_mip_read_views,
            hiz_mip_storage_views,
            hiz_mips,
            taa_history_textures,
            taa_history_views,
            headless_out_tex,
            headless_out_view,
        ) = create_viewport_depth_hiz_taa_and_out(device, w, h, out_format);

        let shadow_atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sag_shadow_atlas_4096"),
            size: wgpu::Extent3d {
                width: SHADOW_ATLAS_DIM,
                height: SHADOW_ATLAS_DIM,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_atlas_view =
            shadow_atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sag_shadow_atlas_cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sag_post_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mat_repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sag_mat_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Build Bindless (`TextureViewArray`) + Portable (`Texture2DArray`) Material Texture Slots!
        let (
            mat_bindless_textures,
            mat_bindless_views,
            mat_portable_array_tex,
            mat_portable_array_view,
            mat_tex_bgl,
            mat_tex_bg,
        ) = init_material_texture_table(device, queue, capability_tier, &mat_repeat_sampler);

        // Compile all WGSL modules & pipelines!
        let cull_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_cull_hiz_mod"),
            source: wgpu::ShaderSource::Wgsl(GPU_CULL_HIZ_WGSL.into()),
        });
        let hiz_seed_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_hiz_seed_mod"),
            source: wgpu::ShaderSource::Wgsl(HIZ_SEED_FROM_DEPTH_WGSL.into()),
        });
        let hiz_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_hiz_down_mod"),
            source: wgpu::ShaderSource::Wgsl(HIZ_DOWNSAMPLE_WGSL.into()),
        });
        let vcull_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_vcull_mod"),
            source: wgpu::ShaderSource::Wgsl(VNANITE_CULL_WGSL.into()),
        });
        let frox_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_frox_mod"),
            source: wgpu::ShaderSource::Wgsl(FROXEL_LIGHT_CULL_WGSL.into()),
        });
        let pbr_wgsl = match capability_tier {
            GpuCapabilityTier::BindlessIndirect => build_clustered_pbr_bindless_wgsl(),
            GpuCapabilityTier::PortableArrayIndirect => build_clustered_pbr_portable_wgsl(),
        };
        let pbr_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_pbr_p3_mod"),
            source: wgpu::ShaderSource::Wgsl(pbr_wgsl.into()),
        });
        let shadow_csm_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_shadow_csm_p3_mod"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_CSM_PHASE3_WGSL.into()),
        });
        let vbrick_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_vnanite_brick_mod"),
            source: wgpu::ShaderSource::Wgsl(VNANITE_BRICK_WGSL.into()),
        });
        let band0_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_vnanite_band0_mod"),
            source: wgpu::ShaderSource::Wgsl(VNANITE_BAND0_HERO_WGSL.into()),
        });
        let terrain_wgsl = match ctx.capability_tier {
            GpuCapabilityTier::BindlessIndirect => build_terrain_clipmap_bindless_wgsl(),
            GpuCapabilityTier::PortableArrayIndirect => build_terrain_clipmap_portable_wgsl(),
        };
        let terrain_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_terrain_clipmap_mod"),
            source: wgpu::ShaderSource::Wgsl(terrain_wgsl.into()),
        });
        let post_line_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_post_line_mod"),
            source: wgpu::ShaderSource::Wgsl(POST_TONEMAP_LINE_PHASE3_WGSL.into()),
        });
        let vfx_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_vfx_p3_mod"),
            source: wgpu::ShaderSource::Wgsl(VFX_PARTICLE_PHASE3_WGSL.into()),
        });
        let gtao_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_gtao_p3_mod"),
            source: wgpu::ShaderSource::Wgsl(GTAO_PHASE3_WGSL.into()),
        });
        let taa_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_taa_ycocg_mod"),
            source: wgpu::ShaderSource::Wgsl(TAA_RESOLVE_PHASE3_WGSL.into()),
        });
        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_post_p3_mod"),
            source: wgpu::ShaderSource::Wgsl(SKY_AND_POST_PHASE3_WGSL.into()),
        });

        let ub_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sb_entry =
            |binding: u32, vis: wgpu::ShaderStages, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };

        let cs = wgpu::ShaderStages::COMPUTE;
        let vs = wgpu::ShaderStages::VERTEX;
        let vs_fs = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_cull_bgl"),
            entries: &[
                ub_entry(0, cs),
                sb_entry(1, cs, true),
                sb_entry(2, cs, true),
                sb_entry(3, cs, false),
                sb_entry(4, cs, false),
                sb_entry(5, cs, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_cull_pl"),
            bind_group_layouts: &[&cull_bgl],
            push_constant_ranges: &[],
        });
        let cull_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_cull_pipe"),
            layout: Some(&cull_pl),
            module: &cull_mod,
            entry_point: Some("cs_cull_objects"),
            compilation_options: Default::default(),
            cache,
        });

        let hiz_seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_hiz_seed_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let hiz_seed_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_hiz_seed_pl"),
            bind_group_layouts: &[&hiz_seed_bgl],
            push_constant_ranges: &[],
        });
        let hiz_seed_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_hiz_seed_pipe"),
            layout: Some(&hiz_seed_pl),
            module: &hiz_seed_mod,
            entry_point: Some("cs_hiz_seed"),
            compilation_options: Default::default(),
            cache,
        });

        let hiz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_hiz_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: cs,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let hiz_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_hiz_pl"),
            bind_group_layouts: &[&hiz_bgl],
            push_constant_ranges: &[],
        });
        let hiz_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_hiz_pipe"),
            layout: Some(&hiz_pl),
            module: &hiz_mod,
            entry_point: Some("cs_hiz_downsample"),
            compilation_options: Default::default(),
            cache,
        });

        let vcull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_vcull_bgl"),
            entries: &[
                ub_entry(0, cs),
                sb_entry(1, cs, true),
                sb_entry(2, cs, false),
                sb_entry(3, cs, false),
                sb_entry(4, cs, false),
                sb_entry(5, cs, false),
                sb_entry(6, cs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sb_entry(8, cs, false),
            ],
        });
        let vcull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vcull_pl"),
            bind_group_layouts: &[&vcull_bgl],
            push_constant_ranges: &[],
        });
        let vcull_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_vcull_pipe"),
            layout: Some(&vcull_pl),
            module: &vcull_mod,
            entry_point: Some("cs_cull_vnanite_trees"),
            compilation_options: Default::default(),
            cache,
        });

        let vmerge_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_vmerge_p2_mod"),
            source: wgpu::ShaderSource::Wgsl(VNANITE_MERGE_P2_WGSL.into()),
        });
        let vmerge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_vmerge_bgl"),
            entries: &[
                sb_entry(0, cs, false),
                sb_entry(1, cs, true),
                sb_entry(2, cs, false),
                sb_entry(3, cs, true),
                sb_entry(4, cs, false),
                sb_entry(5, cs, true),
                sb_entry(6, cs, false),
                sb_entry(7, cs, true),
            ],
        });
        let vmerge_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vmerge_pl"),
            bind_group_layouts: &[&vmerge_bgl],
            push_constant_ranges: &[],
        });
        let vmerge_copy_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_vmerge_copy_pipe"),
            layout: Some(&vmerge_pl),
            module: &vmerge_mod,
            entry_point: Some("cs_copy_vnanite_p2"),
            compilation_options: Default::default(),
            cache,
        });
        let vmerge_fin_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_vmerge_fin_pipe"),
            layout: Some(&vmerge_pl),
            module: &vmerge_mod,
            entry_point: Some("cs_finalize_vnanite_p2"),
            compilation_options: Default::default(),
            cache,
        });

        let omerge_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sag_omerge_p2_mod"),
            source: wgpu::ShaderSource::Wgsl(OPAQUE_MERGE_P2_WGSL.into()),
        });
        let omerge_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_omerge_bgl"),
            entries: &[
                sb_entry(0, cs, false),
                sb_entry(1, cs, true),
                sb_entry(2, cs, false),
                sb_entry(3, cs, true),
            ],
        });
        let omerge_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_omerge_pl"),
            bind_group_layouts: &[&omerge_bgl],
            push_constant_ranges: &[],
        });
        let omerge_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_omerge_pipe"),
            layout: Some(&omerge_pl),
            module: &omerge_mod,
            entry_point: Some("cs_merge_opaque_p2"),
            compilation_options: Default::default(),
            cache,
        });

        let frox_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_frox_bgl"),
            entries: &[
                ub_entry(0, cs),
                sb_entry(1, cs, true),
                sb_entry(2, cs, false),
                sb_entry(3, cs, false),
            ],
        });
        let frox_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_frox_pl"),
            bind_group_layouts: &[&frox_bgl],
            push_constant_ranges: &[],
        });
        let frox_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sag_frox_pipe"),
            layout: Some(&frox_pl),
            module: &frox_mod,
            entry_point: Some("cs_cull_froxel_lights"),
            compilation_options: Default::default(),
            cache,
        });

        let csm_cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_csm_cascade_idx_bgl"),
            entries: &[ub_entry(0, vs)],
        });
        let csm_cascade_bgs: [wgpu::BindGroup; 4] = std::array::from_fn(|c| {
            let b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sag_csm_cascade_idx_ubuf"),
                contents: bytemuck::bytes_of(&[c as u32, 0u32, 0u32, 0u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_csm_cascade_idx_bg"),
                layout: &csm_cascade_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: b.as_entire_binding(),
                }],
            })
        });

        let depth_only_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_depth_only_bgl"),
            entries: &[
                ub_entry(0, vs),
                sb_entry(1, vs, true),
                sb_entry(2, vs, true),
                sb_entry(3, vs, true),
                sb_entry(4, vs, true),
            ],
        });
        let depth_only_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_depth_only_pl"),
            bind_group_layouts: &[&depth_only_bgl],
            push_constant_ranges: &[],
        });
        let shadow_csm_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_shadow_csm_pl"),
            bind_group_layouts: &[&depth_only_bgl, &csm_cascade_bgl],
            push_constant_ranges: &[],
        });

        let pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_pbr_p3_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                sb_entry(1, vs, true),
                sb_entry(2, vs, true),
                sb_entry(3, vs_fs, true),
                sb_entry(4, vs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                sb_entry(7, fs, true),
                sb_entry(8, fs, true),
                sb_entry(9, fs, true),
            ],
        });
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_pbr_p3_pl"),
            bind_group_layouts: &[&pbr_bgl, &mat_tex_bgl],
            push_constant_ranges: &[],
        });

        let pos_uv_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PositionUvVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Unorm16x4,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint16x4,
                    offset: 8,
                    shader_location: 1,
                },
            ],
        };
        let shading_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ShadingAttrVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Snorm16x4,
                    offset: 0,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Unorm8x4,
                    offset: 8,
                    shader_location: 3,
                },
            ],
        };

        let depth_prepass_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_rev_z_depth_prepass_pipe"),
            layout: Some(&depth_only_pl),
            vertex: wgpu::VertexState {
                module: &pbr_mod,
                entry_point: Some("vs_depth_prepass"),
                buffers: std::slice::from_ref(&pos_uv_layout),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let shadow_csm_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_shadow_csm_pipe"),
            layout: Some(&shadow_csm_pl),
            vertex: wgpu::VertexState {
                module: &shadow_csm_mod,
                entry_point: Some("vs_shadow_csm"),
                buffers: std::slice::from_ref(&pos_uv_layout),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let pbr_color_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_clustered_pbr_hdr_pipe"),
            layout: Some(&pbr_pl),
            vertex: wgpu::VertexState {
                module: &pbr_mod,
                entry_point: Some("vs_clustered_pbr"),
                buffers: &[pos_uv_layout.clone(), shading_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_mod,
                entry_point: Some("fs_clustered_pbr"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let vnanite_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_vnanite_shadow_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                sb_entry(1, vs_fs, true),
                sb_entry(2, vs_fs, true),
            ],
        });
        let vnanite_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vnanite_depth_pl"),
            bind_group_layouts: &[&vnanite_shadow_bgl],
            push_constant_ranges: &[],
        });
        let vnanite_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vnanite_shadow_pl"),
            bind_group_layouts: &[&vnanite_shadow_bgl, &csm_cascade_bgl],
            push_constant_ranges: &[],
        });

        let vnanite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_vnanite_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                sb_entry(1, vs_fs, true),
                sb_entry(2, vs_fs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                sb_entry(5, fs, true),
                sb_entry(6, fs, true),
                sb_entry(7, fs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let vnanite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vnanite_pl"),
            bind_group_layouts: &[&vnanite_bgl],
            push_constant_ranges: &[],
        });

        let vnanite_depth_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_vnanite_depth_pipe"),
            layout: Some(&vnanite_depth_pl),
            vertex: wgpu::VertexState {
                module: &vbrick_mod,
                entry_point: Some("vs_vnanite_brick"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &vbrick_mod,
                entry_point: Some("fs_vnanite_depth"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let vnanite_shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_vnanite_shadow_pipe"),
            layout: Some(&vnanite_shadow_pl),
            vertex: wgpu::VertexState {
                module: &vbrick_mod,
                entry_point: Some("vs_vnanite_brick_shadow"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let vnanite_sggx_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_vnanite_sggx_pipe"),
            layout: Some(&vnanite_pl),
            vertex: wgpu::VertexState {
                module: &vbrick_mod,
                entry_point: Some("vs_vnanite_brick"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &vbrick_mod,
                entry_point: Some("fs_vnanite_sggx"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        // Band-0 Hero 3D Tree (`meshopt` multi-species opaque botanical boughs + hole-free transition + CSM shadows)
        let band0_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_band0_depth_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                ub_entry(1, vs_fs),
                sb_entry(2, vs, true),
                sb_entry(3, vs, true),
                sb_entry(4, vs, true),
                sb_entry(5, vs, true),
            ],
        });
        let band0_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_band0_depth_pl"),
            bind_group_layouts: &[&band0_depth_bgl],
            push_constant_ranges: &[],
        });
        let band0_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_band0_shadow_pl"),
            bind_group_layouts: &[&band0_depth_bgl, &csm_cascade_bgl],
            push_constant_ranges: &[],
        });
        let band0_depth_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_band0_depth_pipe"),
            layout: Some(&band0_depth_pl),
            vertex: wgpu::VertexState {
                module: &band0_mod,
                entry_point: Some("vs_band0_hero_depth"),
                buffers: std::slice::from_ref(&pos_uv_layout),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &band0_mod,
                entry_point: Some("fs_band0_hero_depth"),
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });
        let band0_shadow_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_band0_shadow_pipe"),
            layout: Some(&band0_shadow_pl),
            vertex: wgpu::VertexState {
                module: &band0_mod,
                entry_point: Some("vs_band0_hero_shadow"),
                buffers: std::slice::from_ref(&pos_uv_layout),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.5,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let band0_pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_band0_pbr_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                ub_entry(1, vs_fs),
                sb_entry(2, vs, true),
                sb_entry(3, vs, true),
                sb_entry(4, vs, true),
                sb_entry(5, vs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                sb_entry(8, fs, true),
                sb_entry(9, fs, true),
                sb_entry(10, fs, true),
            ],
        });
        let band0_pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_band0_pbr_pl"),
            bind_group_layouts: &[&band0_pbr_bgl],
            push_constant_ranges: &[],
        });
        let band0_pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_band0_pbr_pipe"),
            layout: Some(&band0_pbr_pl),
            vertex: wgpu::VertexState {
                module: &band0_mod,
                entry_point: Some("vs_band0_hero_pbr"),
                buffers: &[pos_uv_layout, shading_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &band0_mod,
                entry_point: Some("fs_band0_hero_pbr"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        // O(1) Spatial-Hashed GPU Geometry Clipmap Terrain Pipelines
        let terrain_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_terrain_depth_bgl"),
            entries: &[
                ub_entry(0, vs),
                ub_entry(1, vs),
                sb_entry(2, vs, true),
                sb_entry(3, vs, true),
                sb_entry(4, vs, true),
            ],
        });
        let terrain_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_terrain_depth_pl"),
            bind_group_layouts: &[&terrain_depth_bgl],
            push_constant_ranges: &[],
        });
        let terrain_depth_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_terrain_depth_pipe"),
            layout: Some(&terrain_depth_pl),
            vertex: wgpu::VertexState {
                module: &terrain_mod,
                entry_point: Some("vs_terrain_clipmap"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let terrain_pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_terrain_pbr_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                ub_entry(1, vs_fs),
                sb_entry(2, vs, true),
                sb_entry(3, vs_fs, true),
                sb_entry(4, vs_fs, true),
                sb_entry(5, fs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                sb_entry(8, fs, true),
                sb_entry(9, fs, true),
                sb_entry(10, fs, true),
            ],
        });
        let terrain_pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_terrain_pbr_pl"),
            bind_group_layouts: &[&terrain_pbr_bgl, &mat_tex_bgl],
            push_constant_ranges: &[],
        });
        let terrain_pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_terrain_pbr_pipe"),
            layout: Some(&terrain_pbr_pl),
            vertex: wgpu::VertexState {
                module: &terrain_mod,
                entry_point: Some("vs_terrain_clipmap"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &terrain_mod,
                entry_point: Some("fs_terrain_clipmap_pbr"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let vfx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_vfx_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                sb_entry(1, vs_fs, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                sb_entry(3, fs, true),
                sb_entry(4, fs, true),
                sb_entry(5, fs, true),
            ],
        });
        let vfx_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_vfx_pl"),
            bind_group_layouts: &[&vfx_bgl],
            push_constant_ranges: &[],
        });
        let vfx_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_vfx_hdr_pipe"),
            layout: Some(&vfx_pl),
            vertex: wgpu::VertexState {
                module: &vfx_mod,
                entry_point: Some("vs_vfx_particle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &vfx_mod,
                entry_point: Some("fs_vfx_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let gtao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_gtao_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let gtao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_gtao_pl"),
            bind_group_layouts: &[&gtao_bgl],
            push_constant_ranges: &[],
        });
        let gtao_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_gtao_pipe"),
            layout: Some(&gtao_pl),
            vertex: wgpu::VertexState {
                module: &gtao_mod,
                entry_point: Some("vs_fullscreen_tri"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gtao_mod,
                entry_point: Some("fs_gtao"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        // Ping-Pong YCoCg Variance-Clipped TAA Pipeline
        let filt_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fs,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_taa_ycocg_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                filt_tex_entry(1),
                filt_tex_entry(2),
                filt_tex_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: fs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let taa_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_taa_ycocg_pl"),
            bind_group_layouts: &[&taa_bgl],
            push_constant_ranges: &[],
        });
        let taa_ao_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_taa_ycocg_pipe"),
            layout: Some(&taa_pl),
            vertex: wgpu::VertexState {
                module: &taa_mod,
                entry_point: Some("vs_fullscreen_tri"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &taa_mod,
                entry_point: Some("fs_taa_resolve_ycocg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_post_bgl"),
            entries: &[
                ub_entry(0, vs_fs),
                filt_tex_entry(1),
                filt_tex_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: fs,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_post_pl"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let mk_fs_pipe = |lbl: &str, ep: &str, fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(lbl),
                layout: Some(&post_pl),
                vertex: wgpu::VertexState {
                    module: &post_mod,
                    entry_point: Some("vs_fullscreen_tri"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_mod,
                    entry_point: Some(ep),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache,
            })
        };

        let sky_pipe = mk_fs_pipe(
            "sag_hillaire_sky_pipe",
            "fs_hillaire_sky",
            wgpu::TextureFormat::Rgba16Float,
        );
        let kawase_pipe = mk_fs_pipe(
            "sag_kawase_down_pipe",
            "fs_kawase_downsample",
            wgpu::TextureFormat::Rgba16Float,
        );
        let kawase_up_pipe = mk_fs_pipe(
            "sag_kawase_up_pipe",
            "fs_kawase_upsample",
            wgpu::TextureFormat::Rgba16Float,
        );
        let agx_pipe = mk_fs_pipe("sag_agx_tonemap_pipe", "fs_agx_tonemap", out_format);

        let post_line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sag_post_line_bgl"),
            entries: &[ub_entry(0, vs_fs)],
        });
        let post_line_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sag_post_line_pl"),
            bind_group_layouts: &[&post_line_bgl],
            push_constant_ranges: &[],
        });
        let post_line_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PostTonemapLineVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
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
            ],
        };
        let post_line_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_post_tonemap_line_pipe"),
            layout: Some(&post_line_pl),
            vertex: wgpu::VertexState {
                module: &post_line_mod,
                entry_point: Some("vs_post_tonemap_line"),
                buffers: &[post_line_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_line_mod,
                entry_point: Some("fs_post_tonemap_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: out_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let ui_vtx_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UiPrimitiveGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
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
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 2,
                },
            ],
        };
        let sag_ui_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sag_ui_srgb_pipe"),
            layout: Some(&post_pl),
            vertex: wgpu::VertexState {
                module: &post_mod,
                entry_point: Some("vs_sag_ui"),
                buffers: &[ui_vtx_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_mod,
                entry_point: Some("fs_sag_ui"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: out_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache,
        });

        let (rg_init, rg_handles) = build_phase3_viewport_render_graph(w, h, out_format, false);
        let compiled_rg = rg_init.compile();
        let mut transient_heap = TransientTextureHeap::default();
        transient_heap.sync_slots(device, &compiled_rg);
        let (hiz_seed_bg, hiz_mip_bgs) = build_hiz_bind_groups(
            device,
            &hiz_seed_bgl,
            &hiz_bgl,
            &depth_rev_z_view,
            &hiz_mip_read_views,
            &hiz_mip_storage_views,
            hiz_mips,
        );

        Self {
            width: w,
            height: h,
            out_format,
            capability_tier,
            pos_uv_mega,
            shading_mega,
            index_mega,
            mega_vtx_used: 0,
            mega_idx_used: 0,
            registered_meshes: Vec::new(),
            materials_cpu: Vec::new(),
            materials_buf,
            mesh_lods_cpu: Vec::new(),
            mesh_lods_buf,
            _mat_bindless_textures: mat_bindless_textures,
            mat_bindless_views,
            mat_portable_array_tex,
            _mat_portable_array_view: mat_portable_array_view,
            mat_tex_used: 3,
            mat_repeat_sampler,
            mat_tex_bgl,
            mat_tex_bg,
            brick_templates_cpu: vista_bricks,
            brick_templates_buf,
            species_cpu: init_species,
            species_buf,
            vista_brick_range: [0, vista_count],
            first_dag_uploaded: false,
            hero_tree_mesh_idx: None,
            species_hero_meshes: vec![None],
            terrain_u_buf,
            terrain_rings_buf,
            terrain_tile_metas_buf,
            terrain_tile_samples_buf,
            terrain_palette_buf,
            terrain_tile_count: 0,
            objects_buf,
            objects_cap: init_obj_cap,
            visible_remap_buf,
            visible_remap_p2_buf,
            phase1_rejected_buf,
            indirect_batches_buf,
            indirect_batches_p2_buf,
            indirect_batches_cap: init_batch_cap,
            trees_buf,
            trees_cap: init_tree_cap,
            tree_phase1_rejected_buf,
            visible_bricks_buf,
            visible_bricks_p2_buf,
            visible_bricks_cap: init_vis_brick_cap,
            vnanite_draw_args_buf,
            vnanite_draw_args_p2_buf,
            band0_hero_indices_buf,
            band0_hero_indices_p2_buf,
            band0_draw_args_buf,
            band0_draw_args_p2_buf,
            lights_buf,
            froxel_headers_buf,
            froxel_indices_buf,
            vfx_buf,
            vfx_cap,
            bones_buf,
            bones_cap,
            post_line_buf,
            post_line_cap,
            ui_buf,
            ui_cap,
            cull_u_buf,
            cull_p2_u_buf,
            vcull_u_buf,
            vcull_p2_u_buf,
            frox_u_buf,
            scene_u_buf,
            post_u_buf,
            post_noknee_u_buf,
            csm_cascade_bgs,
            depth_rev_z_tex,
            depth_rev_z_view,
            hiz_tex,
            hiz_full_view,
            hiz_mip_read_views,
            hiz_mip_storage_views,
            hiz_mips,
            taa_history_textures,
            taa_history_views,
            taa_frame_idx: 0,
            has_valid_taa_history: false,
            _shadow_atlas_tex: shadow_atlas_tex,
            shadow_atlas_view,
            shadow_cmp_sampler,
            linear_sampler,
            headless_out_tex,
            headless_out_view,
            transient_heap,
            compiled_rg,
            rg_handles,
            hiz_seed_bg,
            hiz_mip_bgs,
            cull_bgl,
            cull_pipe,
            hiz_seed_bgl,
            hiz_seed_pipe,
            hiz_bgl,
            hiz_pipe,
            vcull_bgl,
            vcull_pipe,
            vmerge_bgl,
            vmerge_copy_pipe,
            vmerge_fin_pipe,
            omerge_bgl,
            omerge_pipe,
            frox_bgl,
            frox_pipe,
            depth_only_bgl,
            pbr_bgl,
            depth_prepass_pipe,
            shadow_csm_pipe,
            pbr_color_pipe,
            vnanite_shadow_bgl,
            vnanite_bgl,
            vnanite_depth_pipe,
            vnanite_shadow_pipe,
            vnanite_sggx_pipe,
            band0_depth_bgl,
            band0_pbr_bgl,
            band0_depth_pipe,
            band0_shadow_pipe,
            band0_pbr_pipe,
            terrain_depth_bgl,
            terrain_pbr_bgl,
            terrain_depth_pipe,
            terrain_pbr_pipe,
            vfx_bgl,
            vfx_pipe,
            gtao_bgl,
            gtao_pipe,
            taa_bgl,
            taa_ao_pipe,
            post_bgl,
            sky_pipe,
            kawase_pipe,
            kawase_up_pipe,
            agx_pipe,
            post_line_bgl,
            post_line_pipe,
            sag_ui_pipe,
            has_valid_prev_hiz: false,
            prev_view_mat: Mat4::IDENTITY,
            prev_proj_rev_z: Mat4::IDENTITY,
            prev_view_proj_rev_z: Mat4::IDENTITY,
            prev_cam_world_pos: Vec3::ZERO,
            mesh_id_lookup: BTreeMap::new(),
            tex_id_lookup: BTreeMap::new(),
            persistent_obj_count: 0,
            persistent_obj_anchor: Vec3::ZERO,
            persistent_batch_template: Vec::new(),
            persistent_tree_count: 0,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.out_format
    }

    #[inline]
    pub fn headless_output_texture(&self) -> &wgpu::Texture {
        &self.headless_out_tex
    }

    #[inline]
    pub fn visible_bricks_capacity(&self) -> usize {
        self.visible_bricks_cap
    }

    /// Registers a custom RGBA8 PBR material texture (`albedo`, `normal`, or `ORM`) into the
    /// active Bindless (`binding_array<texture_2d<f32>, 64>`) OR Portable (`texture_2d_array<f32>`) table!
    pub fn register_rgba8_material_texture(
        &mut self,
        ctx: &SharedGpuContext,
        width: u32,
        height: u32,
        rgba8: &[u8],
        is_srgb: bool,
    ) -> Option<u32> {
        if self.mat_tex_used >= MAT_TEXTURE_SLOTS {
            return None;
        }
        let w = width.max(1);
        let h = height.max(1);
        if rgba8.len() < (w as usize) * (h as usize) * 4 {
            return None;
        }
        let slot = self.mat_tex_used;
        self.mat_tex_used += 1;

        match self.capability_tier {
            GpuCapabilityTier::BindlessIndirect => {
                let fmt = if is_srgb {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                };
                let tex = ctx.device.create_texture_with_data(
                    &ctx.queue,
                    &wgpu::TextureDescriptor {
                        label: Some("sag_bindless_mat_tex"),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: fmt,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &rgba8[..(w as usize) * (h as usize) * 4],
                );
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                self._mat_bindless_textures.push(tex);
                self.mat_bindless_views[slot] = view;
                let refs: Vec<&wgpu::TextureView> = self.mat_bindless_views.iter().collect();
                self.mat_tex_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sag_mat_bindless_bg"),
                    layout: &self.mat_tex_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureViewArray(&refs),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.mat_repeat_sampler),
                        },
                    ],
                });
            }
            GpuCapabilityTier::PortableArrayIndirect => {
                let layer_rgba = resample_rgba8_to_portable_layer(w, h, rgba8, is_srgb);
                ctx.queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &self.mat_portable_array_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: slot as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &layer_rgba,
                    wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(MAT_PORTABLE_DIM * 4),
                        rows_per_image: Some(MAT_PORTABLE_DIM),
                    },
                    wgpu::Extent3d {
                        width: MAT_PORTABLE_DIM,
                        height: MAT_PORTABLE_DIM,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        Some(slot as u32)
    }

    /// Uploads a [`CookedTexture`] (including its full hardware mip pyramid on Tier-1 Bindless GPUs)
    /// into the 64-slot PBR texture table, deduplicating by `AssetId` across shared materials & splats.
    pub fn register_cooked_texture(
        &mut self,
        ctx: &SharedGpuContext,
        cooked: &CookedTexture,
    ) -> Option<u32> {
        if let Some(&existing) = self.tex_id_lookup.get(&cooked.asset_id) {
            return Some(existing);
        }
        let first_mip = cooked.mips.first()?;
        let is_srgb = matches!(cooked.format, TexPixelFormat::Rgba8Srgb);

        let slot_idx = match self.capability_tier {
            GpuCapabilityTier::BindlessIndirect => {
                if self.mat_tex_used >= MAT_TEXTURE_SLOTS {
                    return None;
                }
                let w = cooked.width.max(1);
                let h = cooked.height.max(1);
                let mip_count = (cooked.mips.len() as u32).max(1);
                let fmt = if is_srgb {
                    wgpu::TextureFormat::Rgba8UnormSrgb
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                };
                let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("sag_bindless_cooked_tex"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: mip_count,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                for (mi, mip) in cooked.mips.iter().enumerate() {
                    let mw = mip.width.max(1);
                    let mh = mip.height.max(1);
                    let need = (mw as usize) * (mh as usize) * 4;
                    if mip.bytes.len() >= need {
                        ctx.queue.write_texture(
                            wgpu::ImageCopyTexture {
                                texture: &tex,
                                mip_level: mi as u32,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &mip.bytes[..need],
                            wgpu::ImageDataLayout {
                                offset: 0,
                                bytes_per_row: Some(mw * 4),
                                rows_per_image: Some(mh),
                            },
                            wgpu::Extent3d {
                                width: mw,
                                height: mh,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                let slot = self.mat_tex_used;
                self.mat_tex_used += 1;
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                self._mat_bindless_textures.push(tex);
                self.mat_bindless_views[slot] = view;
                let refs: Vec<&wgpu::TextureView> = self.mat_bindless_views.iter().collect();
                self.mat_tex_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sag_mat_bindless_bg"),
                    layout: &self.mat_tex_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureViewArray(&refs),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.mat_repeat_sampler),
                        },
                    ],
                });
                slot as u32
            }
            GpuCapabilityTier::PortableArrayIndirect => self.register_rgba8_material_texture(
                ctx,
                first_mip.width,
                first_mip.height,
                &first_mip.bytes,
                is_srgb,
            )?,
        };

        self.tex_id_lookup.insert(cooked.asset_id, slot_idx);
        Some(slot_idx)
    }

    /// Resolves and uploads PBR `MaterialSlot` factors + cooked `(albedo, normal, ORM)` textures
    /// from [`AssetRegistry`] onto `mesh_batch_idx` (`0` = fallback white albedo, `1` = flat normal, `2` = neutral ORM).
    pub fn upload_material_slot_textures(
        &mut self,
        ctx: &SharedGpuContext,
        assets: &AssetRegistry,
        slot_id: &str,
        mesh_batch_idx: u32,
    ) {
        let Some((mat_slot, base_h, norm_h, orm_h)) =
            assets.resolve_primary_material_textures(slot_id)
        else {
            return;
        };
        let albedo_slot = base_h
            .and_then(|h| self.register_cooked_texture(ctx, h))
            .unwrap_or(0);
        let normal_slot = norm_h
            .and_then(|h| self.register_cooked_texture(ctx, h))
            .unwrap_or(1);
        let orm_slot = orm_h
            .and_then(|h| self.register_cooked_texture(ctx, h))
            .unwrap_or(2);
        let uv_scale = mat_slot.uv_scale_offset[0]
            .max(mat_slot.uv_scale_offset[1])
            .max(0.01);

        let Some(mesh) = self.registered_meshes.get(mesh_batch_idx as usize) else {
            return;
        };
        let mat_id = mesh.material_id as usize;
        if let Some(mat) = self.materials_cpu.get_mut(mat_id) {
            mat.base_color = mat_slot.factors.base_color;
            mat.mr_emissive_proxy = [
                mat_slot.factors.metallic,
                mat_slot.factors.roughness,
                mat_slot.factors.emissive,
                0.0,
            ];
            mat.tex_indices = [
                albedo_slot,
                normal_slot,
                orm_slot,
                (uv_scale * 1000.0).round() as u32,
            ];
            ctx.queue
                .write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(&self.materials_cpu));
        }
    }

    /// Assigns PBR texture slots (`albedo`, `normal`, `ORM`) and UV tiling scale to a registered MegaMesh.
    pub fn set_mesh_material_textures(
        &mut self,
        ctx: &SharedGpuContext,
        mesh_batch_idx: u32,
        albedo_slot: u32,
        normal_slot: u32,
        orm_slot: u32,
        uv_scale: f32,
    ) {
        let Some(mesh) = self.registered_meshes.get(mesh_batch_idx as usize) else {
            return;
        };
        let mat_id = mesh.material_id as usize;
        if let Some(mat) = self.materials_cpu.get_mut(mat_id) {
            mat.tex_indices = [
                albedo_slot,
                normal_slot,
                orm_slot,
                (uv_scale.max(0.01) * 1000.0).round() as u32,
            ];
            ctx.queue
                .write_buffer(&self.materials_buf, 0, bytemuck::cast_slice(&self.materials_cpu));
        }
    }

    /// Uploads a [`CookedMesh`] (`28 B/vtx` de-interleaved + 4 `meshopt` LODs) into the persistent MegaBuffers!
    pub fn register_cooked_mesh(
        &mut self,
        ctx: &SharedGpuContext,
        cooked: &CookedMesh,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
    ) -> Option<u32> {
        if let Some(&existing) = self.mesh_id_lookup.get(&cooked.asset_id) {
            return Some(existing);
        }
        let v_cnt = cooked.pos_uv_stream.len() as u32;
        let i_cnt = cooked.indices.len() as u32;
        if v_cnt == 0
            || i_cnt == 0
            || self.mega_vtx_used + v_cnt > Self::MEGA_MAX_VERTICES
            || self.mega_idx_used + i_cnt > Self::MEGA_MAX_INDICES
        {
            return None;
        }

        let base_vtx = self.mega_vtx_used;
        let first_idx = self.mega_idx_used;
        ctx.queue.write_buffer(
            &self.pos_uv_mega,
            (base_vtx as u64) * 16,
            bytemuck::cast_slice(&cooked.pos_uv_stream),
        );
        ctx.queue.write_buffer(
            &self.shading_mega,
            (base_vtx as u64) * 12,
            bytemuck::cast_slice(&cooked.shading_stream),
        );
        ctx.queue.write_buffer(
            &self.index_mega,
            (first_idx as u64) * 4,
            bytemuck::cast_slice(&cooked.indices),
        );
        self.mega_vtx_used += v_cnt;
        self.mega_idx_used += i_cnt;

        let bmin = Vec3::from(cooked.bounds.min);
        let bmax = Vec3::from(cooked.bounds.max);
        let span = (bmax - bmin).max(Vec3::splat(1e-4));
        let local_center = (bmin + bmax) * 0.5;
        let local_radius = (span * 0.5).length().max(0.05);

        let mat_id = self.materials_cpu.len() as u32;
        self.materials_cpu.push(GpuMaterialRecord {
            base_color,
            mr_emissive_proxy: [metallic, roughness, 0.0, 0.0],
            mesh_aabb_min: [bmin.x, bmin.y, bmin.z, 0.0],
            mesh_aabb_span: [span.x, span.y, span.z, 0.0],
            tex_indices: [0, 1, 2, 1000],
        });
        self.materials_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_materials_storage"),
            contents: bytemuck::cast_slice(&self.materials_cpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let lod0_ic = cooked.lods[0].index_count;
        let lod0_fi = first_idx + cooked.lods[0].index_offset;
        let pack_lod = |li: usize| -> [u32; 4] {
            let s = cooked.lods[li];
            let ic = if s.index_count > 0 { s.index_count } else { lod0_ic };
            let fi = if s.index_count > 0 {
                first_idx + s.index_offset
            } else {
                lod0_fi
            };
            [ic, fi, base_vtx, (s.max_error * 1000.0) as u32]
        };
        let l0 = pack_lod(0);
        let l1 = pack_lod(1);
        let l2 = pack_lod(2);
        let l3 = pack_lod(3);
        self.mesh_lods_cpu.push(GpuMeshLodTable {
            lod0: l0,
            lod1: l1,
            lod2: l2,
            lod3: l3,
        });
        self.mesh_lods_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sag_mesh_lods_storage"),
            contents: bytemuck::cast_slice(&self.mesh_lods_cpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let batch_id = self.registered_meshes.len() as u32;
        self.registered_meshes.push(RegisteredMegaMesh {
            lods: [(l0[0], l0[1]), (l1[0], l1[1]), (l2[0], l2[1]), (l3[0], l3[1])],
            base_vertex: base_vtx as i32,
            local_center,
            local_radius,
            material_id: mat_id,
        });
        self.mesh_id_lookup.insert(cooked.asset_id, batch_id);
        Some(batch_id)
    }

    /// Uploads a cooked [`VoxelNaniteClusterDag`]'s Level-1 Fine Crown Sub-Assembly Bricks and Level-2
    /// Coarse Macro-Bricks into the multi-species GPU Voxel-Nanite template table (`AlpineSpruce`,
    /// `HighlandPine`, `BroadleafOak`, etc. coexist simultaneously!).
    pub fn upload_voxel_nanite_dag(
        &mut self,
        ctx: &SharedGpuContext,
        dag: &VoxelNaniteClusterDag,
    ) -> Option<u32> {
        let hero_id = self.register_cooked_mesh(
            ctx,
            &dag.cooked_hero_mesh,
            [1.0, 1.0, 1.0, 1.0],
            0.02,
            0.82,
        );
        let fine_start = self.brick_templates_cpu.len() as u32;
        let fine_count = dag.fine_bricks.len() as u32;
        self.brick_templates_cpu.extend_from_slice(&dag.fine_bricks);
        let coarse_start = self.brick_templates_cpu.len() as u32;
        let coarse_count = dag.coarse_bricks.len() as u32;
        self.brick_templates_cpu
            .extend_from_slice(&dag.coarse_bricks);

        let fine_err_m = dag
            .fine_bricks
            .iter()
            .map(|b| b.errors_wind_level[0])
            .fold(0.08f32, f32::max);
        let coarse_err_m = dag
            .coarse_bricks
            .iter()
            .map(|b| b.errors_wind_level[0])
            .fold(0.36f32, f32::max);
        let span = Vec3::from(dag.bounds.max) - Vec3::from(dag.bounds.min);
        let bound_r = (span * 0.5).length().max(2.0);
        let hero_mat_id = hero_id
            .and_then(|id| self.registered_meshes.get(id as usize))
            .map(|m| m.material_id)
            .unwrap_or(0);
        let sp_entry = VNaniteSpeciesGpu {
            brick_ranges: [fine_start, fine_count, coarse_start, coarse_count],
            errors_and_radius: [fine_err_m, coarse_err_m, bound_r, hero_mat_id as f32],
        };
        if !self.first_dag_uploaded {
            self.species_cpu[0] = sp_entry;
            self.species_hero_meshes[0] = hero_id;
            self.first_dag_uploaded = true;
            self.hero_tree_mesh_idx = hero_id;
        } else {
            self.species_cpu.push(sp_entry);
            self.species_hero_meshes.push(hero_id);
            if self.hero_tree_mesh_idx.is_none() {
                self.hero_tree_mesh_idx = hero_id;
            }
        }

        self.brick_templates_buf =
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sag_vnanite_brick_templates"),
                    contents: bytemuck::cast_slice(&self.brick_templates_cpu),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
        self.species_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sag_vnanite_species_table"),
                contents: bytemuck::cast_slice(&self.species_cpu),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        hero_id
    }

    /// Uploads a [`TerrainWorld`]'s `257x257` heightgrids and 8-layer PBR splatmaps into an O(1)
    /// open-addressed spatial hash GPU table for zero-CPU-stitching GPU Clipmap Terrain rendering!
    pub fn upload_terrain_world(&mut self, ctx: &SharedGpuContext, terrain: &TerrainWorld) {
        self.upload_terrain_world_with_assets(ctx, terrain, None);
    }

    /// Uploads a [`TerrainWorld`] plus any optional CC0 PBR splat textures declared in `splat_palette[i].albedo_tex`!
    pub fn upload_terrain_world_with_assets(
        &mut self,
        ctx: &SharedGpuContext,
        terrain: &TerrainWorld,
        mut assets: Option<&mut AssetRegistry>,
    ) {
        let mut hash_table = vec![TerrainTileMetaGpu::default(); TERRAIN_HASH_CAP];
        let mut samples = Vec::new();
        let mut inserted = 0u32;

        for (&cell_xz, tile) in terrain.tiles() {
            if (inserted as usize) >= TERRAIN_HASH_CAP - 32 {
                break;
            }
            let base = samples.len() as i32;
            let h0 = (((cell_xz[0] as u32).wrapping_mul(73856093))
                ^ ((cell_xz[1] as u32).wrapping_mul(19349663))) as usize
                & (TERRAIN_HASH_CAP - 1);
            let mut placed = false;
            for probe in 0..32usize {
                let slot = (h0 + probe) & (TERRAIN_HASH_CAP - 1);
                if hash_table[slot].cell_and_base[3] == 0 {
                    hash_table[slot] = TerrainTileMetaGpu {
                        cell_and_base: [cell_xz[0], cell_xz[1], base, 1],
                    };
                    placed = true;
                    break;
                }
            }
            if placed {
                inserted += 1;
                for idx in 0..tile.heights_m.len() {
                    let s8 = tile.splats[idx].0;
                    let lo = u32::from_le_bytes([s8[0], s8[1], s8[2], s8[3]]);
                    let hi = u32::from_le_bytes([s8[4], s8[5], s8[6], s8[7]]);
                    samples.push(TerrainSampleGpu {
                        height_m: tile.heights_m[idx],
                        splat_lo: lo,
                        splat_hi: hi,
                        pad: tile.exclusion_mask_u8[idx] as u32,
                    });
                }
            }
        }
        self.terrain_tile_count = inserted;
        if samples.is_empty() {
            samples.push(TerrainSampleGpu::default());
        }
        self.terrain_tile_metas_buf =
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sag_terrain_tile_metas"),
                    contents: bytemuck::cast_slice(&hash_table),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
        self.terrain_tile_samples_buf =
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("sag_terrain_tile_samples"),
                    contents: bytemuck::cast_slice(&samples),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
        let mut pal = [TerrainSplatLayerGpu::default(); 8];
        for (i, p) in terrain.splat_palette.iter().enumerate() {
            let mut tex_flag = 0.0f32;
            if let (Some(rel), Some(reg)) = (p.albedo_tex.as_deref(), assets.as_deref_mut()) {
                if let Some(th) = reg.load_or_cook_project_texture(rel, true) {
                    let cooked: CookedTexture = (**th).clone();
                    if let Some(slot) = self.register_cooked_texture(ctx, &cooked) {
                        tex_flag = (slot + 1) as f32;
                    }
                }
            }
            pal[i] = TerrainSplatLayerGpu {
                albedo_rough: [
                    p.base_color_rgb[0],
                    p.base_color_rgb[1],
                    p.base_color_rgb[2],
                    p.roughness,
                ],
                metal_scale_hbias: [p.metallic, p.uv_scale_per_m, p.intrinsic_height_bias, tex_flag],
            };
        }
        ctx.queue
            .write_buffer(&self.terrain_palette_buf, 0, bytemuck::cast_slice(&pal));
    }

    /// Synchronously reads back the rendered `headless_out_tex` (`Rgba8UnormSrgb`) as tightly packed RGBA8 bytes.
    pub fn readback_headless_rgba8(&self, ctx: &SharedGpuContext) -> Result<Vec<u8>, RenderError> {
        let w = self.width.max(1);
        let h = self.height.max(1);
        let unpadded_bpr = w * 4;
        let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_phase3_headless_readback"),
            size: (padded_bpr * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sag_phase3_headless_copy_enc"),
            });
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.headless_out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit(std::iter::once(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((unpadded_bpr * h) as usize);
        for row in 0..(h as usize) {
            let start = row * (padded_bpr as usize);
            out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Saves the last rendered Phase 3 headless frame directly to a `.png` file on disk.
    pub fn save_headless_png(
        &self,
        ctx: &SharedGpuContext,
        path: &std::path::Path,
    ) -> Result<(), RenderError> {
        let rgba = self.readback_headless_rgba8(ctx)?;
        let img = image::RgbaImage::from_raw(self.width.max(1), self.height.max(1), rgba)
            .ok_or_else(|| {
                RenderError::Backend("failed to construct Phase 3 RgbaImage".to_string())
            })?;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        img.save(path)?;
        Ok(())
    }

    /// Reads back `(band0_hero_instances, band1_and_band2_visible_bricks)` written by GPU `cs_cull_vnanite_trees`!
    pub fn readback_vnanite_cull_counts(&self, ctx: &SharedGpuContext) -> (u32, u32) {
        let b0_bytes = (MAX_VNANITE_SPECIES * 20) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_vnanite_counts_readback"),
            size: b0_bytes + 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.band0_draw_args_buf, 0, &staging, 0, b0_bytes);
        enc.copy_buffer_to_buffer(&self.vnanite_draw_args_buf, 0, &staging, b0_bytes, 16);
        ctx.queue.submit(std::iter::once(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let mut band0 = 0u32;
        for s in 0..MAX_VNANITE_SPECIES {
            band0 = band0.saturating_add(words[s * 5 + 1]);
        }
        let band1 = words[MAX_VNANITE_SPECIES * 5 + 1];
        drop(mapped);
        staging.unmap();
        (band0, band1)
    }

    fn ensure_opaque_buffers(&mut self, device: &wgpu::Device, obj_count: usize, lod_batch_count: usize) {
        if obj_count > self.objects_cap {
            self.objects_cap = obj_count.next_power_of_two().max(4096);
            self.objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_gpu_object_records"),
                size: (self.objects_cap * std::mem::size_of::<GpuObjectRecord>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.visible_remap_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_visible_remap_p1"),
                size: (self.objects_cap * 4 * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.visible_remap_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_visible_remap_p2"),
                size: (self.objects_cap * 4 * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.phase1_rejected_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_phase1_rejected"),
                size: (self.objects_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if lod_batch_count > self.indirect_batches_cap {
            self.indirect_batches_cap = lod_batch_count.next_power_of_two().max(64);
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            self.indirect_batches_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_indirect_batches_p1"),
                size: (self.indirect_batches_cap * 20) as u64,
                usage,
                mapped_at_creation: false,
            });
            self.indirect_batches_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_indirect_batches_p2"),
                size: (self.indirect_batches_cap * 20) as u64,
                usage,
                mapped_at_creation: false,
            });
        }
    }

    fn build_lod_batch_template(&self, per_mesh_totals: &[u32]) -> Vec<DrawIndexedIndirectPod> {
        let mut out = Vec::with_capacity(per_mesh_totals.len() * 4);
        let mut running_first = 0u32;
        for (mi, &cnt) in per_mesh_totals.iter().enumerate() {
            let (lods, bv) = self
                .registered_meshes
                .get(mi)
                .map(|m| (m.lods, m.base_vertex))
                .unwrap_or(([(0, 0); 4], 0));
            for &(ic, fi) in &lods {
                out.push(DrawIndexedIndirectPod {
                    index_count: ic,
                    instance_count: 0,
                    first_index: fi,
                    base_vertex: bv,
                    first_instance: running_first,
                });
                running_first += cnt;
            }
        }
        out
    }

    /// Uploads `250,000+` persistent GPUScene [`GpuObjectRecord`] instances once into GPU VRAM
    /// (`0` CPU loops and `0` PCIe instance re-uploads per frame when `input.opaque_instances` is empty!).
    pub fn upload_persistent_opaque_instances(
        &mut self,
        ctx: &SharedGpuContext,
        instances: &[(u32, Mat4, u32)],
        anchor_world_pos: Vec3,
    ) {
        let mesh_count = self.registered_meshes.len().max(1);
        let lod_batch_count = mesh_count * 4;
        let obj_count = instances.len();
        self.ensure_opaque_buffers(&ctx.device, obj_count, lod_batch_count);

        let mut per_mesh_totals = vec![0u32; mesh_count];
        let mut gpu_objs = Vec::with_capacity(obj_count);
        for &(batch_id, world_model, hl) in instances {
            let m_idx = (batch_id as usize).min(mesh_count - 1);
            per_mesh_totals[m_idx] += 1;
            let (meta_c, meta_r, mat_id) = self
                .registered_meshes
                .get(m_idx)
                .map(|m| (m.local_center, m.local_radius, m.material_id))
                .unwrap_or((Vec3::ZERO, 1.0, 0));
            let mut cols = world_model.to_cols_array_2d();
            cols[3][0] -= anchor_world_pos.x;
            cols[3][1] -= anchor_world_pos.y;
            cols[3][2] -= anchor_world_pos.z;
            let rel_mat = Mat4::from_cols_array_2d(&cols);
            let max_scale = Vec3::new(
                rel_mat.col(0).truncate().length(),
                rel_mat.col(1).truncate().length(),
                rel_mat.col(2).truncate().length(),
            )
            .max_element()
            .max(0.01);
            let sph_c = rel_mat.transform_point3(meta_c);
            gpu_objs.push(GpuObjectRecord {
                model_col0: cols[0],
                model_col1: cols[1],
                model_col2: cols[2],
                model_col3: cols[3],
                sphere_bounds: [sph_c.x, sph_c.y, sph_c.z, meta_r * max_scale],
                ids_and_flags: [m_idx as u32, mat_id, hl >> 16, hl & 0xFFFF],
            });
        }
        if !gpu_objs.is_empty() {
            ctx.queue
                .write_buffer(&self.objects_buf, 0, bytemuck::cast_slice(&gpu_objs));
        }

        self.persistent_batch_template = self.build_lod_batch_template(&per_mesh_totals);
        self.persistent_obj_count = obj_count;
        self.persistent_obj_anchor = anchor_world_pos;
    }

    /// Uploads `100,000+` persistent Voxel-Nanite forest trees once into GPU VRAM (`0` PCIe tree re-uploads/frame!).
    pub fn upload_persistent_vnanite_trees(
        &mut self,
        ctx: &SharedGpuContext,
        trees: &[ScatteredFoliageInstanceGpu],
    ) {
        let device = &ctx.device;
        let tree_count = trees.len();
        if tree_count > self.trees_cap {
            self.trees_cap = tree_count.next_power_of_two().max(4096);
            self.trees_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_trees"),
                size: (self.trees_cap * 48) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.tree_phase1_rejected_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_tree_p1_rejected"),
                size: (self.trees_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let b0_stride = self.trees_cap.div_ceil(4).max(1024);
            self.band0_hero_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_band0_hero_p1"),
                size: (MAX_VNANITE_SPECIES * b0_stride * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.band0_hero_indices_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_band0_hero_p2"),
                size: (MAX_VNANITE_SPECIES * b0_stride * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let desired_vis_bricks = (tree_count.saturating_mul(6)).clamp(32_768, 524_288);
        if desired_vis_bricks > self.visible_bricks_cap {
            self.visible_bricks_cap = desired_vis_bricks.next_power_of_two().min(524_288);
            self.visible_bricks_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_visible_bricks"),
                size: (self.visible_bricks_cap * 64) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if tree_count > 0 {
            ctx.queue
                .write_buffer(&self.trees_buf, 0, bytemuck::cast_slice(trees));
        }
        self.persistent_tree_count = tree_count;
    }

    /// Reads back surviving opaque `instance_count` per `meshopt` LOD (`[LOD0, LOD1, LOD2, LOD3]`)
    /// after 2-Phase Hi-Z culling (Phase-2 disoccluded instances are merged into `indirect_batches_buf`)!
    pub fn readback_opaque_lod_counts(&self, ctx: &SharedGpuContext) -> [u32; 4] {
        let lod_batches = self.registered_meshes.len().max(1) * 4;
        let single_bytes = (lod_batches * 20) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sag_opaque_cull_readback"),
            size: single_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.indirect_batches_buf, 0, &staging, 0, single_bytes);
        ctx.queue.submit(std::iter::once(enc.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        ctx.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let args: &[DrawIndexedIndirectPod] = bytemuck::cast_slice(&mapped);
        let mut sums = [0u32; 4];
        for (i, a) in args.iter().enumerate() {
            sums[i & 3] += a.instance_count;
        }
        drop(mapped);
        staging.unmap();
        sums
    }

    /// Reads back total surviving opaque `instance_count` across all GPU indirect batches after 2-Phase Hi-Z culling!
    pub fn readback_opaque_indirect_counts(&self, ctx: &SharedGpuContext) -> u32 {
        self.readback_opaque_lod_counts(ctx).into_iter().sum()
    }

    /// Executes the full Phase 3 GPU-Driven RenderGraph into `target_srgb_view` (`None` uses `headless_out_view`).
    pub fn render_frame_phase3(
        &mut self,
        ctx: &SharedGpuContext,
        input: &Phase3SceneInput<'_>,
        target_srgb_view: Option<&wgpu::TextureView>,
    ) -> Phase3FrameTelemetry {
        self.render_frame_phase3_with_overlay(ctx, input, target_srgb_view, |_, _, _, _| {})
    }

    /// Executes the full Phase 3 GPU-Driven RenderGraph and invokes `overlay_fn` (e.g. `EguiOverlayRenderer`)
    /// on the exact same `wgpu::CommandEncoder` prior to submission!
    pub fn render_frame_phase3_with_overlay<F>(
        &mut self,
        ctx: &SharedGpuContext,
        input: &Phase3SceneInput<'_>,
        target_srgb_view: Option<&wgpu::TextureView>,
        overlay_fn: F,
    ) -> Phase3FrameTelemetry
    where
        F: FnOnce(&wgpu::Device, &wgpu::Queue, &mut wgpu::CommandEncoder, &wgpu::TextureView),
    {
        let t_start = std::time::Instant::now();
        let device = &ctx.device;
        let queue = &ctx.queue;
        let rg_handles = self.rg_handles;

        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let (fov_deg, near_z, far_z) = match input.camera.mode {
            CameraMode::Perspective3D {
                fov_y_deg,
                near,
                far,
            } => (fov_y_deg, near.max(0.05), far.max(near + 10.0)),
            CameraMode::Orthographic2D { near, far, .. } => {
                (60.0, near.max(0.05), far.max(near + 10.0))
            }
        };

        // Camera-Relative (RTE) View Matrix: camera stands at `(0, 0, 0)`!
        let cam_world_pos = input.camera.position;
        let mut cam_fwd = input.camera.target - input.camera.position;
        if cam_fwd.length_squared() < 1e-8 {
            cam_fwd = Vec3::NEG_Z;
        } else {
            cam_fwd = cam_fwd.normalize();
        }
        let rte_cam = CameraUniformData {
            position: Vec3::ZERO,
            target: cam_fwd,
            up: input.camera.up,
            mode: CameraMode::Perspective3D {
                fov_y_deg: fov_deg,
                near: near_z,
                far: far_z,
            },
        };
        let view_mat = rte_cam.view();
        let proj_rev_z = compute_infinite_reverse_z_proj(fov_deg, aspect, near_z);
        let view_proj_rev_z = proj_rev_z * view_mat;
        let inv_view_proj_rev_z = view_proj_rev_z.inverse();
        let frustum_planes = extract_frustum_planes(rte_cam.view_proj(aspect));

        let sun_dir = Vec3::from(input.sun.direction).normalize_or_zero();
        let (csm_mats, csm_splits) =
            compute_stabilized_csm_cascades(sun_dir, cam_world_pos, cam_fwd, far_z.min(480.0));

        // 2. Resolve Persistent GPUScene OR Dynamic Per-Frame GpuObjectRecords (`250,000+` capable!)
        let mesh_count = self.registered_meshes.len().max(1);
        let lod_batch_count = mesh_count * 4;
        let use_persistent_objs = input.opaque_instances.is_empty() && self.persistent_obj_count > 0;
        let obj_count = if use_persistent_objs {
            self.persistent_obj_count
        } else {
            input.opaque_instances.len()
        };
        let obj_cam_delta = if use_persistent_objs {
            cam_world_pos - self.persistent_obj_anchor
        } else {
            Vec3::ZERO
        };

        if use_persistent_objs {
            let tpl_bytes = bytemuck::cast_slice(&self.persistent_batch_template);
            queue.write_buffer(&self.indirect_batches_buf, 0, tpl_bytes);
            if self.has_valid_prev_hiz {
                queue.write_buffer(&self.indirect_batches_p2_buf, 0, tpl_bytes);
            }
        } else {
            self.ensure_opaque_buffers(device, obj_count, lod_batch_count);
            let mut per_mesh_totals = vec![0u32; mesh_count];
            let mut gpu_objs = Vec::with_capacity(obj_count);
            for &(batch_id, world_model, hl) in input.opaque_instances {
                let m_idx = (batch_id as usize).min(mesh_count - 1);
                per_mesh_totals[m_idx] += 1;
                let (meta_c, meta_r, mat_id) = self
                    .registered_meshes
                    .get(m_idx)
                    .map(|m| (m.local_center, m.local_radius, m.material_id))
                    .unwrap_or((Vec3::ZERO, 1.0, 0));

                let mut cols = world_model.to_cols_array_2d();
                cols[3][0] -= cam_world_pos.x;
                cols[3][1] -= cam_world_pos.y;
                cols[3][2] -= cam_world_pos.z;
                let rte_mat = Mat4::from_cols_array_2d(&cols);
                let max_scale = Vec3::new(
                    rte_mat.col(0).truncate().length(),
                    rte_mat.col(1).truncate().length(),
                    rte_mat.col(2).truncate().length(),
                )
                .max_element()
                .max(0.01);
                let sph_c = rte_mat.transform_point3(meta_c);

                gpu_objs.push(GpuObjectRecord {
                    model_col0: cols[0],
                    model_col1: cols[1],
                    model_col2: cols[2],
                    model_col3: cols[3],
                    sphere_bounds: [sph_c.x, sph_c.y, sph_c.z, meta_r * max_scale],
                    ids_and_flags: [m_idx as u32, mat_id, hl >> 16, hl & 0xFFFF],
                });
            }
            if !gpu_objs.is_empty() {
                queue.write_buffer(&self.objects_buf, 0, bytemuck::cast_slice(&gpu_objs));
            }
            let batch_args = self.build_lod_batch_template(&per_mesh_totals);
            let batch_bytes = bytemuck::cast_slice(&batch_args);
            queue.write_buffer(&self.indirect_batches_buf, 0, batch_bytes);
            queue.write_buffer(&self.indirect_batches_p2_buf, 0, batch_bytes);
        }

        // 3. Resolve Persistent Voxel-Nanite Forest (`100,000+` capable!) OR Dynamic Trees + Band-2 Horizon Cell HLODs!
        let use_persistent_trees = input.vnanite_trees.is_empty() && self.persistent_tree_count > 0;
        let base_tree_len = if use_persistent_trees {
            self.persistent_tree_count
        } else {
            input.vnanite_trees.len()
        };
        let vista_extra = input.horizon_vista_cells.len();
        let tree_count = base_tree_len + vista_extra;
        if tree_count > self.trees_cap {
            self.trees_cap = tree_count.next_power_of_two().max(4096);
            let new_trees_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_trees"),
                size: (self.trees_cap * 48) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if use_persistent_trees && base_tree_len > 0 {
                let mut cp = device.create_command_encoder(&Default::default());
                cp.copy_buffer_to_buffer(
                    &self.trees_buf,
                    0,
                    &new_trees_buf,
                    0,
                    (base_tree_len * 48) as u64,
                );
                queue.submit(std::iter::once(cp.finish()));
            }
            self.trees_buf = new_trees_buf;
            self.tree_phase1_rejected_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_tree_p1_rejected"),
                size: (self.trees_cap * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let b0_stride = self.trees_cap.div_ceil(4).max(1024);
            self.band0_hero_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_band0_hero_p1"),
                size: (MAX_VNANITE_SPECIES * b0_stride * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.band0_hero_indices_p2_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_band0_hero_p2"),
                size: (MAX_VNANITE_SPECIES * b0_stride * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        let desired_vis_bricks = (tree_count.saturating_mul(6) + vista_extra.saturating_mul(16))
            .clamp(32_768, 524_288);
        if desired_vis_bricks > self.visible_bricks_cap {
            self.visible_bricks_cap = desired_vis_bricks.next_power_of_two().min(524_288);
            self.visible_bricks_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vnanite_visible_bricks"),
                size: (self.visible_bricks_cap * 64) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !use_persistent_trees && !input.vnanite_trees.is_empty() {
            queue.write_buffer(
                &self.trees_buf,
                0,
                bytemuck::cast_slice(input.vnanite_trees),
            );
        }
        if vista_extra > 0 {
            let vista_proxies: Vec<ScatteredFoliageInstanceGpu> = input
                .horizon_vista_cells
                .iter()
                .map(|vc| ScatteredFoliageInstanceGpu {
                    pos_scale: [
                        (vc.cell_xz[0] as f32) * 256.0,
                        vc.base_elevation_m,
                        (vc.cell_xz[1] as f32) * 256.0,
                        vc.canopy_density.clamp(0.4, 2.5),
                    ],
                    rot_quat: [0.0, 0.0, 0.0, 1.0],
                    meta_u32: [
                        0,
                        0x3000_2000,
                        (vc.cell_xz[0] as u32).wrapping_mul(73856093)
                            ^ (vc.cell_xz[1] as u32).wrapping_mul(19349663),
                        2,
                    ],
                })
                .collect();
            queue.write_buffer(
                &self.trees_buf,
                (base_tree_len * 48) as u64,
                bytemuck::cast_slice(&vista_proxies),
            );
        }
        let zero_vbrick_args = DrawIndirectPod {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(
            &self.vnanite_draw_args_buf,
            0,
            bytemuck::bytes_of(&zero_vbrick_args),
        );
        if self.has_valid_prev_hiz && tree_count > 0 {
            queue.write_buffer(
                &self.vnanite_draw_args_p2_buf,
                0,
                bytemuck::bytes_of(&zero_vbrick_args),
            );
        }
        let b0_stride = self.trees_cap.div_ceil(4).max(1024) as u32;
        let active_b0_draws = self.species_cpu.len().clamp(1, MAX_VNANITE_SPECIES);
        let mut any_band0_mesh = false;
        let zero_band0_args: [DrawIndexedIndirectPod; MAX_VNANITE_SPECIES] =
            std::array::from_fn(|s| {
                let mesh_opt = self
                    .species_hero_meshes
                    .get(s)
                    .copied()
                    .flatten()
                    .or(if s == 0 { self.hero_tree_mesh_idx } else { None });
                let (ic, fi, bv) = mesh_opt
                    .and_then(|id| self.registered_meshes.get(id as usize))
                    .map(|m| (m.lods[0].0, m.lods[0].1, m.base_vertex))
                    .unwrap_or((0, 0, 0));
                if ic > 0 {
                    any_band0_mesh = true;
                }
                DrawIndexedIndirectPod {
                    index_count: ic,
                    instance_count: 0,
                    first_index: fi,
                    base_vertex: bv,
                    first_instance: (s as u32) * b0_stride,
                }
            });
        queue.write_buffer(
            &self.band0_draw_args_buf,
            0,
            bytemuck::cast_slice(&zero_band0_args),
        );
        if self.has_valid_prev_hiz && tree_count > 0 {
            queue.write_buffer(
                &self.band0_draw_args_p2_buf,
                0,
                bytemuck::cast_slice(&zero_band0_args),
            );
        }

        // 4. Upload `1,024–4,096` Dynamic Point & Spot Lights for `16x9x24` 3D Froxel Culling!
        let mut gpu_lights = Vec::with_capacity(
            (input.point_lights.len() + input.spot_lights.len()).min(MAX_CLUSTERED_LIGHTS),
        );
        for pl in input.point_lights.iter().take(MAX_CLUSTERED_LIGHTS) {
            gpu_lights.push(GpuClusteredLight {
                pos_radius: [
                    pl.position[0] - cam_world_pos.x,
                    pl.position[1] - cam_world_pos.y,
                    pl.position[2] - cam_world_pos.z,
                    pl.radius.max(0.05),
                ],
                color_spot_outer: [
                    pl.color[0] * pl.intensity,
                    pl.color[1] * pl.intensity,
                    pl.color[2] * pl.intensity,
                    -2.0,
                ],
                spot_dir_inner: [0.0, -1.0, 0.0, -2.0],
            });
        }
        for sl in input.spot_lights {
            if gpu_lights.len() >= MAX_CLUSTERED_LIGHTS {
                break;
            }
            let cos_in = sl.inner_cone_deg.clamp(1.0, 89.0).to_radians().cos();
            let cos_out = sl
                .outer_cone_deg
                .clamp(sl.inner_cone_deg + 0.5, 89.5)
                .to_radians()
                .cos();
            let d = Vec3::from(sl.direction).normalize_or_zero();
            gpu_lights.push(GpuClusteredLight {
                pos_radius: [
                    sl.position[0] - cam_world_pos.x,
                    sl.position[1] - cam_world_pos.y,
                    sl.position[2] - cam_world_pos.z,
                    sl.radius.max(0.05),
                ],
                color_spot_outer: [
                    sl.color[0] * sl.intensity,
                    sl.color[1] * sl.intensity,
                    sl.color[2] * sl.intensity,
                    cos_out,
                ],
                spot_dir_inner: [d.x, d.y, d.z, cos_in],
            });
        }
        if !gpu_lights.is_empty() {
            queue.write_buffer(&self.lights_buf, 0, bytemuck::cast_slice(&gpu_lights));
        }

        // 5. Upload Camera-Relative VFX Particles, Skinning Palettes, Clipmap Rings, & Post-Tonemap Primitives
        let vfx_count = input.vfx_particles.len();
        if vfx_count > self.vfx_cap {
            self.vfx_cap = vfx_count.next_power_of_two();
            self.vfx_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_vfx_particles"),
                size: (self.vfx_cap * 64) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if vfx_count > 0 {
            let rte_vfx: Vec<GpuVfxParticle> = input
                .vfx_particles
                .iter()
                .map(|p| {
                    let mut c = *p;
                    c.pos_size[0] -= cam_world_pos.x;
                    c.pos_size[1] -= cam_world_pos.y;
                    c.pos_size[2] -= cam_world_pos.z;
                    c
                })
                .collect();
            queue.write_buffer(&self.vfx_buf, 0, bytemuck::cast_slice(&rte_vfx));
        }

        if !input.bone_palettes_3x4.is_empty() {
            if input.bone_palettes_3x4.len() > self.bones_cap {
                self.bones_cap = input.bone_palettes_3x4.len().next_power_of_two();
                self.bones_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sag_skin_bones_3x4"),
                    size: (self.bones_cap * 48) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(
                &self.bones_buf,
                0,
                bytemuck::cast_slice(input.bone_palettes_3x4),
            );
        }

        let post_line_count = input.post_tonemap_lines.len();
        if post_line_count > self.post_line_cap {
            self.post_line_cap = post_line_count.next_power_of_two();
            self.post_line_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_post_tonemap_lines"),
                size: (self.post_line_cap * std::mem::size_of::<PostTonemapLineVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if post_line_count > 0 {
            queue.write_buffer(
                &self.post_line_buf,
                0,
                bytemuck::cast_slice(input.post_tonemap_lines),
            );
        }

        let clipmap_ring_count = input.terrain_clipmap_rings.len().min(8);
        let mut clipmap_verts_per_ring = 0u32;
        if clipmap_ring_count > 0 && self.terrain_tile_count > 0 {
            let mut ring_arr = [TerrainClipmapRingGpu::default(); 8];
            for (ri, r) in input.terrain_clipmap_rings.iter().take(8).enumerate() {
                ring_arr[ri] = *r;
                let vs_side = (r.morph_and_grid[3].round() as u32).max(2);
                let qs_side = vs_side - 1;
                clipmap_verts_per_ring = clipmap_verts_per_ring.max(qs_side * qs_side * 6);
            }
            queue.write_buffer(&self.terrain_rings_buf, 0, bytemuck::cast_slice(&ring_arr));
            queue.write_buffer(
                &self.terrain_u_buf,
                0,
                bytemuck::bytes_of(&TerrainGlobalsGpu {
                    cam_world_and_tiles: [
                        cam_world_pos.x,
                        cam_world_pos.y,
                        cam_world_pos.z,
                        self.terrain_tile_count as f32,
                    ],
                }),
            );
        }

        let ui_count = input.hud_primitives.len();
        if ui_count > self.ui_cap {
            self.ui_cap = ui_count.next_power_of_two();
            self.ui_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sag_ui_primitives"),
                size: (self.ui_cap * 48) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if ui_count > 0 {
            queue.write_buffer(&self.ui_buf, 0, bytemuck::cast_slice(input.hud_primitives));
        }

        // 6. Write Uniform Buffers (Reprojected Phase-1 Hi-Z + Current-Frame Phase-2 & VNanite Hi-Z!)
        let proj_scale_px =
            (self.height as f32 * 0.5) / (fov_deg.to_radians() * 0.5).tan().max(1e-4);
        let run_two_phase = self.has_valid_prev_hiz;
        let hiz_enable_p1 = if run_two_phase { 1.0 } else { 0.0 };
        let hiz_shift_p1 = if run_two_phase {
            cam_world_pos - self.prev_cam_world_pos
        } else {
            Vec3::ZERO
        };
        let p1_view = if run_two_phase {
            self.prev_view_mat
        } else {
            view_mat
        };
        let p1_proj = if run_two_phase {
            self.prev_proj_rev_z
        } else {
            proj_rev_z
        };

        queue.write_buffer(
            &self.cull_u_buf,
            0,
            bytemuck::bytes_of(&CullUniformsGpu {
                hiz_view_mat: p1_view.to_cols_array_2d(),
                hiz_proj_rev_z: p1_proj.to_cols_array_2d(),
                frustum_planes,
                counts_and_hiz: [obj_count as u32, self.width, self.height, self.hiz_mips],
                params: [proj_scale_px, near_z, 1.0, hiz_enable_p1],
                cam_delta: [obj_cam_delta.x, obj_cam_delta.y, obj_cam_delta.z, 0.0],
                hiz_cam_shift: [hiz_shift_p1.x, hiz_shift_p1.y, hiz_shift_p1.z, 0.0],
            }),
        );
        queue.write_buffer(
            &self.cull_p2_u_buf,
            0,
            bytemuck::bytes_of(&CullUniformsGpu {
                hiz_view_mat: view_mat.to_cols_array_2d(),
                hiz_proj_rev_z: proj_rev_z.to_cols_array_2d(),
                frustum_planes,
                counts_and_hiz: [obj_count as u32, self.width, self.height, self.hiz_mips],
                params: [proj_scale_px, near_z, 2.0, 1.0],
                cam_delta: [obj_cam_delta.x, obj_cam_delta.y, obj_cam_delta.z, 0.0],
                hiz_cam_shift: [0.0; 4],
            }),
        );

        let vcfg = input.voxel_distance_cfg.sanitized();
        let has_opaque_or_terrain_occluders =
            (clipmap_verts_per_ring > 0) || (obj_count > 0 && !self.registered_meshes.is_empty());
        let vcull_p1 = VNaniteCullUniformsGpu {
            view_mat: p1_view.to_cols_array_2d(),
            proj_rev_z: p1_proj.to_cols_array_2d(),
            frustum_planes,
            band_distances: [
                vcfg.transition_start_m,
                vcfg.near_mesh_end_m,
                vcfg.coarse_brick_start_m,
                vcfg.horizon_hlod_start_m,
            ],
            cam_origin_and_scale: [
                cam_world_pos.x,
                cam_world_pos.y,
                cam_world_pos.z,
                proj_scale_px,
            ],
            counts: [
                tree_count as u32,
                self.visible_bricks_cap as u32,
                self.width,
                self.height,
            ],
            hiz_and_sse: [
                near_z,
                self.hiz_mips as f32,
                if run_two_phase || has_opaque_or_terrain_occluders {
                    1.0
                } else {
                    0.0
                },
                vcfg.sse_threshold_px,
            ],
            vista_and_species: [
                self.vista_brick_range[0],
                self.vista_brick_range[1],
                self.species_cpu.len() as u32,
                b0_stride,
            ],
            hiz_cam_shift_and_phase: [hiz_shift_p1.x, hiz_shift_p1.y, hiz_shift_p1.z, 1.0],
        };
        queue.write_buffer(&self.vcull_u_buf, 0, bytemuck::bytes_of(&vcull_p1));
        if run_two_phase && tree_count > 0 {
            let mut vcull_p2 = vcull_p1;
            vcull_p2.view_mat = view_mat.to_cols_array_2d();
            vcull_p2.proj_rev_z = proj_rev_z.to_cols_array_2d();
            vcull_p2.counts[1] = VNANITE_P2_BRICK_CAP as u32;
            vcull_p2.hiz_and_sse[2] = 1.0;
            vcull_p2.hiz_cam_shift_and_phase = [0.0, 0.0, 0.0, 2.0];
            queue.write_buffer(&self.vcull_p2_u_buf, 0, bytemuck::bytes_of(&vcull_p2));
        }

        let tan_half_y = (fov_deg.to_radians() * 0.5).tan();
        let tan_half_x = tan_half_y * aspect;
        queue.write_buffer(
            &self.frox_u_buf,
            0,
            bytemuck::bytes_of(&FroxelUniformsGpu {
                view_mat: view_mat.to_cols_array_2d(),
                inv_proj_std: rte_cam.proj(aspect).inverse().to_cols_array_2d(),
                z_and_proj: [near_z, far_z, (far_z / near_z).ln(), aspect],
                fov_and_count: [tan_half_x, tan_half_y, gpu_lights.len() as f32, 0.0],
            }),
        );

        let wn = Vec3::new(input.wind_dir_xz[0], 0.0, input.wind_dir_xz[1]).normalize_or_zero();
        let out_is_srgb_f = if self.out_format.is_srgb() { 1.0 } else { 0.0 };
        queue.write_buffer(
            &self.scene_u_buf,
            0,
            bytemuck::bytes_of(&ScenePhase3UniformsGpu {
                view_mat: view_mat.to_cols_array_2d(),
                proj_rev_z: proj_rev_z.to_cols_array_2d(),
                view_proj_rev_z: view_proj_rev_z.to_cols_array_2d(),
                inv_view_proj_rev_z: inv_view_proj_rev_z.to_cols_array_2d(),
                csm_view_proj: csm_mats,
                csm_splits_view_z: csm_splits,
                sun_dir_intensity: [
                    sun_dir.x,
                    sun_dir.y,
                    sun_dir.z,
                    input.sun.intensity.max(0.0),
                ],
                sun_color_time: [
                    input.sun.color[0],
                    input.sun.color[1],
                    input.sun.color[2],
                    input.time_sec,
                ],
                fog_color_density: [
                    input.fog_color[0],
                    input.fog_color[1],
                    input.fog_color[2],
                    input.fog_density.max(0.0),
                ],
                viewport_and_z: [self.width as f32, self.height as f32, near_z, far_z],
                wind_params: [wn.x, wn.z, input.wind_speed, vcfg.flutter_atten_px],
                ibl_ambient: [0.38, 0.50, 0.68, 0.42],
                obj_cam_delta: [obj_cam_delta.x, obj_cam_delta.y, obj_cam_delta.z, out_is_srgb_f],
            }),
        );

        let cam_delta_taa = if self.has_valid_taa_history {
            cam_world_pos - self.prev_cam_world_pos
        } else {
            Vec3::ZERO
        };
        let post_base = PostUniformsGpu {
            inv_view_proj_rev_z: inv_view_proj_rev_z.to_cols_array_2d(),
            prev_view_proj_rev_z: self.prev_view_proj_rev_z.to_cols_array_2d(),
            sun_dir_intensity: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                input.sun.intensity.max(0.0),
            ],
            sun_color_time: [
                input.sun.color[0],
                input.sun.color[1],
                input.sun.color[2],
                input.time_sec,
            ],
            viewport_bloom_taa: [
                self.width as f32,
                self.height as f32,
                input.bloom_intensity.clamp(0.0, 1.5),
                0.86,
            ],
            exposure_ao_fog: [
                input.exposure.clamp(0.1, 8.0),
                0.85,
                input.fog_density,
                if self.has_valid_taa_history { 1.0 } else { 0.0 },
            ],
            fog_color_srgb: [
                input.fog_color[0],
                input.fog_color[1],
                input.fog_color[2],
                out_is_srgb_f,
            ],
            cam_delta_taa: [cam_delta_taa.x, cam_delta_taa.y, cam_delta_taa.z, 1.0],
        };
        queue.write_buffer(&self.post_u_buf, 0, bytemuck::bytes_of(&post_base));
        let mut post_noknee = post_base;
        post_noknee.cam_delta_taa[3] = 0.0;
        queue.write_buffer(&self.post_noknee_u_buf, 0, bytemuck::bytes_of(&post_noknee));

        // 7. Create Bind Groups & Encode Complete GPU Frame!
        let mk_cull_bg =
            |ubuf: &wgpu::Buffer, batches: &wgpu::Buffer, remap: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sag_cull_bg"),
                    layout: &self.cull_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.objects_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.mesh_lods_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: batches.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: remap.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.phase1_rejected_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&self.hiz_full_view),
                        },
                    ],
                })
            };
        let cull_bg_p1 = mk_cull_bg(
            &self.cull_u_buf,
            &self.indirect_batches_buf,
            &self.visible_remap_buf,
        );
        let cull_bg_p2 = mk_cull_bg(
            &self.cull_p2_u_buf,
            &self.indirect_batches_p2_buf,
            &self.visible_remap_p2_buf,
        );

        let mk_vcull_bg = |ubuf: &wgpu::Buffer,
                           vbricks: &wgpu::Buffer,
                           vargs: &wgpu::Buffer,
                           b0_idx: &wgpu::Buffer,
                           b0_args: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_vcull_bg"),
                layout: &self.vcull_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.trees_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: vbricks.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: vargs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: b0_idx.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: b0_args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.species_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&self.hiz_full_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.tree_phase1_rejected_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let vcull_bg_p1 = mk_vcull_bg(
            &self.vcull_u_buf,
            &self.visible_bricks_buf,
            &self.vnanite_draw_args_buf,
            &self.band0_hero_indices_buf,
            &self.band0_draw_args_buf,
        );
        let vcull_bg_p2 = mk_vcull_bg(
            &self.vcull_p2_u_buf,
            &self.visible_bricks_p2_buf,
            &self.vnanite_draw_args_p2_buf,
            &self.band0_hero_indices_p2_buf,
            &self.band0_draw_args_p2_buf,
        );
        let vmerge_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_vmerge_bg"),
            layout: &self.vmerge_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.visible_bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.visible_bricks_p2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.vnanite_draw_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.vnanite_draw_args_p2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.band0_hero_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.band0_hero_indices_p2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.band0_draw_args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.band0_draw_args_p2_buf.as_entire_binding(),
                },
            ],
        });
        let omerge_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_omerge_bg"),
            layout: &self.omerge_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.indirect_batches_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.indirect_batches_p2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.visible_remap_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.visible_remap_p2_buf.as_entire_binding(),
                },
            ],
        });

        let frox_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_frox_bg"),
            layout: &self.frox_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.frox_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.froxel_headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.froxel_indices_buf.as_entire_binding(),
                },
            ],
        });

        let mk_depth_bg = |remap: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_depth_only_bg"),
                layout: &self.depth_only_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.scene_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.objects_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: remap.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.materials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.bones_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let depth_only_bg_p1 = mk_depth_bg(&self.visible_remap_buf);
        let depth_only_bg_p2 = mk_depth_bg(&self.visible_remap_p2_buf);

        let mk_pbr_bg = |remap: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_pbr_p3_bg"),
                layout: &self.pbr_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.scene_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.objects_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: remap.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.materials_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.bones_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.froxel_headers_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: self.froxel_indices_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let pbr_bg_p1 = mk_pbr_bg(&self.visible_remap_buf);

        let vnanite_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_vnanite_shadow_bg_p1"),
            layout: &self.vnanite_shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.brick_templates_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.visible_bricks_buf.as_entire_binding(),
                },
            ],
        });
        let vnanite_shadow_bg_p2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_vnanite_shadow_bg_p2"),
            layout: &self.vnanite_shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.brick_templates_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.visible_bricks_p2_buf.as_entire_binding(),
                },
            ],
        });

        let band0_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_band0_depth_bg_p1"),
            layout: &self.band0_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.vcull_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.trees_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.band0_hero_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.species_buf.as_entire_binding(),
                },
            ],
        });
        let band0_depth_bg_p2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_band0_depth_bg_p2"),
            layout: &self.band0_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.vcull_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.trees_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.band0_hero_indices_p2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.species_buf.as_entire_binding(),
                },
            ],
        });
        let band0_pbr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_band0_pbr_bg"),
            layout: &self.band0_pbr_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.vcull_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.trees_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.band0_hero_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.materials_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.species_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.froxel_headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.froxel_indices_buf.as_entire_binding(),
                },
            ],
        });

        let terrain_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_terrain_depth_bg"),
            layout: &self.terrain_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.terrain_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.terrain_rings_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.terrain_tile_metas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.terrain_tile_samples_buf.as_entire_binding(),
                },
            ],
        });
        let terrain_pbr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_terrain_pbr_bg"),
            layout: &self.terrain_pbr_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.terrain_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.terrain_rings_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.terrain_tile_metas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.terrain_tile_samples_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.terrain_palette_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.froxel_headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: self.froxel_indices_buf.as_entire_binding(),
                },
            ],
        });

        let vnanite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_vnanite_bg"),
            layout: &self.vnanite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.brick_templates_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.visible_bricks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.froxel_headers_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.froxel_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_mip_read_views[0]),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sag_phase3_render_graph_encoder"),
        });
        let mut indirect_draws = 0u32;
        let can_mdi = device.features().contains(wgpu::Features::MULTI_DRAW_INDIRECT);
        let active_lod_batches = self.registered_meshes.len() * 4;

        let encode_hiz_build = |enc: &mut wgpu::CommandEncoder| {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sag_hiz_pyramid_build"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hiz_seed_pipe);
            cpass.set_bind_group(0, &self.hiz_seed_bg, &[]);
            cpass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);

            if self.hiz_mips > 1 {
                cpass.set_pipeline(&self.hiz_pipe);
                for mip in 1..self.hiz_mips {
                    let mw = (self.width >> mip).max(1);
                    let mh = (self.height >> mip).max(1);
                    cpass.set_bind_group(0, &self.hiz_mip_bgs[(mip - 1) as usize], &[]);
                    cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
                }
            }
        };

        // Pass 1a: Phase-1 Reprojected GPU Frustum + `2x2` Hi-Z Culling (Opaque + VNanite Canopy!) + `16x9x24` Froxels
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sag_p3_cull_phase1_and_froxels"),
                timestamp_writes: None,
            });
            if obj_count > 0 {
                cpass.set_pipeline(&self.cull_pipe);
                cpass.set_bind_group(0, &cull_bg_p1, &[]);
                cpass.dispatch_workgroups((obj_count as u32).div_ceil(64), 1, 1);
            }
            if run_two_phase && tree_count > 0 {
                cpass.set_pipeline(&self.vcull_pipe);
                cpass.set_bind_group(0, &vcull_bg_p1, &[]);
                cpass.dispatch_workgroups((tree_count as u32).div_ceil(64), 1, 1);
            }
            cpass.set_pipeline(&self.frox_pipe);
            cpass.set_bind_group(0, &frox_bg, &[]);
            cpass.dispatch_workgroups(4, 3, 6);
        }

        // Pass 1b: Infinite Reverse-Z Depth Prepass (Terrain + Phase-1 Opaque + Phase-1 VNanite Canopy!)
        {
            let mut dpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_rev_z_depth_prepass_p1"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_rev_z_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if clipmap_verts_per_ring > 0 {
                dpass.set_pipeline(&self.terrain_depth_pipe);
                dpass.set_bind_group(0, &terrain_depth_bg, &[]);
                dpass.draw(0..clipmap_verts_per_ring, 0..(clipmap_ring_count as u32));
            }
            if obj_count > 0 && active_lod_batches > 0 {
                dpass.set_pipeline(&self.depth_prepass_pipe);
                dpass.set_bind_group(0, &depth_only_bg_p1, &[]);
                dpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                dpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                if can_mdi {
                    dpass.multi_draw_indexed_indirect(
                        &self.indirect_batches_buf,
                        0,
                        active_lod_batches as u32,
                    );
                    indirect_draws += 1;
                } else {
                    for bi in 0..active_lod_batches {
                        dpass.draw_indexed_indirect(&self.indirect_batches_buf, (bi * 20) as u64);
                        indirect_draws += 1;
                    }
                }
            }
            if run_two_phase && tree_count > 0 {
                if any_band0_mesh {
                    dpass.set_pipeline(&self.band0_depth_pipe);
                    dpass.set_bind_group(0, &band0_depth_bg, &[]);
                    dpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                    dpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                    if can_mdi {
                        dpass.multi_draw_indexed_indirect(
                            &self.band0_draw_args_buf,
                            0,
                            active_b0_draws as u32,
                        );
                        indirect_draws += 1;
                    } else {
                        for s in 0..active_b0_draws {
                            dpass.draw_indexed_indirect(
                                &self.band0_draw_args_buf,
                                (s * 20) as u64,
                            );
                            indirect_draws += 1;
                        }
                    }
                }
                dpass.set_pipeline(&self.vnanite_depth_pipe);
                dpass.set_bind_group(0, &vnanite_shadow_bg, &[]);
                dpass.draw_indirect(&self.vnanite_draw_args_buf, 0);
                indirect_draws += 1;
            }
        }

        // Pass 1c: Build Conservative Reverse-Z Hi-Z Pyramid (`1x` in steady state!)
        encode_hiz_build(&mut encoder);

        // Pass 1d: Phase-2 Disocclusion Culling + Depth + GPU Merge (when `run_two_phase`) OR Frame-1 VNanite!
        if run_two_phase {
            if (obj_count > 0 && active_lod_batches > 0) || tree_count > 0 {
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sag_p3_cull_phase2_disocclusion"),
                        timestamp_writes: None,
                    });
                    if obj_count > 0 && active_lod_batches > 0 {
                        cpass.set_pipeline(&self.cull_pipe);
                        cpass.set_bind_group(0, &cull_bg_p2, &[]);
                        cpass.dispatch_workgroups((obj_count as u32).div_ceil(64), 1, 1);
                    }
                    if tree_count > 0 {
                        cpass.set_pipeline(&self.vcull_pipe);
                        cpass.set_bind_group(0, &vcull_bg_p2, &[]);
                        cpass.dispatch_workgroups((tree_count as u32).div_ceil(64), 1, 1);
                    }
                }
                {
                    let mut dpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sag_p3_rev_z_depth_prepass_p2"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_rev_z_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    if obj_count > 0 && active_lod_batches > 0 {
                        dpass.set_pipeline(&self.depth_prepass_pipe);
                        dpass.set_bind_group(0, &depth_only_bg_p2, &[]);
                        dpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                        dpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                        if can_mdi {
                            dpass.multi_draw_indexed_indirect(
                                &self.indirect_batches_p2_buf,
                                0,
                                active_lod_batches as u32,
                            );
                            indirect_draws += 1;
                        } else {
                            for bi in 0..active_lod_batches {
                                dpass.draw_indexed_indirect(
                                    &self.indirect_batches_p2_buf,
                                    (bi * 20) as u64,
                                );
                                indirect_draws += 1;
                            }
                        }
                    }
                    if tree_count > 0 {
                        if any_band0_mesh {
                            dpass.set_pipeline(&self.band0_depth_pipe);
                            dpass.set_bind_group(0, &band0_depth_bg_p2, &[]);
                            dpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                            dpass.set_index_buffer(
                                self.index_mega.slice(..),
                                wgpu::IndexFormat::Uint32,
                            );
                            if can_mdi {
                                dpass.multi_draw_indexed_indirect(
                                    &self.band0_draw_args_p2_buf,
                                    0,
                                    active_b0_draws as u32,
                                );
                            } else {
                                for s in 0..active_b0_draws {
                                    dpass.draw_indexed_indirect(
                                        &self.band0_draw_args_p2_buf,
                                        (s * 20) as u64,
                                    );
                                }
                            }
                        }
                        dpass.set_pipeline(&self.vnanite_depth_pipe);
                        dpass.set_bind_group(0, &vnanite_shadow_bg_p2, &[]);
                        dpass.draw_indirect(&self.vnanite_draw_args_p2_buf, 0);
                        indirect_draws += 1;
                    }
                }
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("sag_p3_merge_p2_and_seed_hiz0"),
                        timestamp_writes: None,
                    });
                    if obj_count > 0 && active_lod_batches > 0 {
                        cpass.set_pipeline(&self.omerge_pipe);
                        cpass.set_bind_group(0, &omerge_bg, &[]);
                        cpass.dispatch_workgroups(active_lod_batches as u32, 1, 1);
                    }
                    if tree_count > 0 {
                        cpass.set_pipeline(&self.vmerge_copy_pipe);
                        cpass.set_bind_group(0, &vmerge_bg, &[]);
                        cpass.dispatch_workgroups(
                            (VNANITE_P2_BRICK_CAP as u32).div_ceil(64),
                            1,
                            1,
                        );
                        cpass.set_pipeline(&self.vmerge_fin_pipe);
                        cpass.set_bind_group(0, &vmerge_bg, &[]);
                        cpass.dispatch_workgroups(1, 1, 1);
                    }
                    // Refresh `hiz_mip 0` for GTAO, TAA depth reprojection, & VFX soft-depth!
                    cpass.set_pipeline(&self.hiz_seed_pipe);
                    cpass.set_bind_group(0, &self.hiz_seed_bg, &[]);
                    cpass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
                }
            }
        } else if tree_count > 0 {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sag_p3_vnanite_cull_frame0"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.vcull_pipe);
                cpass.set_bind_group(0, &vcull_bg_p1, &[]);
                cpass.dispatch_workgroups((tree_count as u32).div_ceil(64), 1, 1);
            }
            {
                let mut dpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sag_p3_vnanite_depth_frame0"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_rev_z_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if any_band0_mesh {
                    dpass.set_pipeline(&self.band0_depth_pipe);
                    dpass.set_bind_group(0, &band0_depth_bg, &[]);
                    dpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                    dpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                    if can_mdi {
                        dpass.multi_draw_indexed_indirect(
                            &self.band0_draw_args_buf,
                            0,
                            active_b0_draws as u32,
                        );
                        indirect_draws += 1;
                    } else {
                        for s in 0..active_b0_draws {
                            dpass.draw_indexed_indirect(
                                &self.band0_draw_args_buf,
                                (s * 20) as u64,
                            );
                            indirect_draws += 1;
                        }
                    }
                }
                dpass.set_pipeline(&self.vnanite_depth_pipe);
                dpass.set_bind_group(0, &vnanite_shadow_bg, &[]);
                dpass.draw_indirect(&self.vnanite_draw_args_buf, 0);
                indirect_draws += 1;
            }
            encode_hiz_build(&mut encoder);
        }

        // Pass 2: `4096^2` 4-Cascade Shadow Atlas (`p2` already merged into `p1` -> 1x draw per cascade!)
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_shadow_atlas_4csm"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_atlas_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let qd = SHADOW_CASCADE_DIM as f32;
            for c in 0..4usize {
                let vx = ((c & 1) as f32) * qd;
                let vy = ((c >> 1) as f32) * qd;
                spass.set_viewport(vx, vy, qd, qd, 0.0, 1.0);
                if obj_count > 0 && active_lod_batches > 0 {
                    spass.set_pipeline(&self.shadow_csm_pipe);
                    spass.set_bind_group(0, &depth_only_bg_p1, &[]);
                    spass.set_bind_group(1, &self.csm_cascade_bgs[c], &[]);
                    spass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                    spass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                    if can_mdi {
                        spass.multi_draw_indexed_indirect(
                            &self.indirect_batches_buf,
                            0,
                            active_lod_batches as u32,
                        );
                    } else {
                        for bi in 0..active_lod_batches {
                            spass.draw_indexed_indirect(&self.indirect_batches_buf, (bi * 20) as u64);
                        }
                    }
                }
                if tree_count > 0 {
                    if any_band0_mesh && c < 2 {
                        spass.set_pipeline(&self.band0_shadow_pipe);
                        spass.set_bind_group(0, &band0_depth_bg, &[]);
                        spass.set_bind_group(1, &self.csm_cascade_bgs[c], &[]);
                        spass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                        spass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                        if can_mdi {
                            spass.multi_draw_indexed_indirect(
                                &self.band0_draw_args_buf,
                                0,
                                active_b0_draws as u32,
                            );
                        } else {
                            for s in 0..active_b0_draws {
                                spass.draw_indexed_indirect(
                                    &self.band0_draw_args_buf,
                                    (s * 20) as u64,
                                );
                            }
                        }
                    }
                    if c >= 1 {
                        spass.set_pipeline(&self.vnanite_shadow_pipe);
                        spass.set_bind_group(0, &vnanite_shadow_bg, &[]);
                        spass.set_bind_group(1, &self.csm_cascade_bgs[c], &[]);
                        spass.draw_indirect(&self.vnanite_draw_args_buf, 0);
                    }
                }
            }
        }

        // Resolve aliased transient views from RenderGraph!
        let compiled_rg = &self.compiled_rg;
        let hdr_scene_view = self
            .transient_heap
            .view_for_virtual(compiled_rg, rg_handles.hdr_scene)
            .expect("hdr_scene transient view");
        let gtao_view = self
            .transient_heap
            .view_for_virtual(compiled_rg, rg_handles.gtao_ao)
            .expect("gtao transient view");
        let bloom_down_a_view = self
            .transient_heap
            .view_for_virtual(compiled_rg, rg_handles.bloom_down_a)
            .expect("bloom_down_a transient view");
        let bloom_blur_b_view = self
            .transient_heap
            .view_for_virtual(compiled_rg, rg_handles.bloom_blur_b)
            .expect("bloom_blur_b transient view");
        let bloom_up_half_view = self
            .transient_heap
            .view_for_virtual(compiled_rg, rg_handles.bloom_up_half)
            .expect("bloom_up_half transient view");
        let final_srgb_view = target_srgb_view.unwrap_or(&self.headless_out_view);

        let mk_post_bg =
            |ubuf: &wgpu::Buffer, a: &wgpu::TextureView, b: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sag_post_step_bg"),
                    layout: &self.post_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(a),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(b),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                    ],
                })
            };

        // Pass 3: Hillaire Sky + Clustered Forward+ HDR + Voxel-Nanite u64 SGGX (`1x` shade/pixel!) + Froxel/Soft-Depth VFX
        let sky_dummy_bg = mk_post_bg(&self.post_u_buf, gtao_view, gtao_view);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_sky_hdr_init"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.sky_pipe);
            rpass.set_bind_group(0, &sky_dummy_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_clustered_forward_and_vnanite_sggx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr_scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_rev_z_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if clipmap_verts_per_ring > 0 {
                rpass.set_pipeline(&self.terrain_pbr_pipe);
                rpass.set_bind_group(0, &terrain_pbr_bg, &[]);
                rpass.set_bind_group(1, &self.mat_tex_bg, &[]);
                rpass.draw(0..clipmap_verts_per_ring, 0..(clipmap_ring_count as u32));
            }
            if obj_count > 0 && active_lod_batches > 0 {
                rpass.set_pipeline(&self.pbr_color_pipe);
                rpass.set_bind_group(0, &pbr_bg_p1, &[]);
                rpass.set_bind_group(1, &self.mat_tex_bg, &[]);
                rpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                rpass.set_vertex_buffer(1, self.shading_mega.slice(..));
                rpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                if can_mdi {
                    rpass.multi_draw_indexed_indirect(
                        &self.indirect_batches_buf,
                        0,
                        active_lod_batches as u32,
                    );
                    indirect_draws += 1;
                } else {
                    for bi in 0..active_lod_batches {
                        rpass.draw_indexed_indirect(&self.indirect_batches_buf, (bi * 20) as u64);
                        indirect_draws += 1;
                    }
                }
            }
            if tree_count > 0 {
                if any_band0_mesh {
                    rpass.set_pipeline(&self.band0_pbr_pipe);
                    rpass.set_bind_group(0, &band0_pbr_bg, &[]);
                    rpass.set_vertex_buffer(0, self.pos_uv_mega.slice(..));
                    rpass.set_vertex_buffer(1, self.shading_mega.slice(..));
                    rpass.set_index_buffer(self.index_mega.slice(..), wgpu::IndexFormat::Uint32);
                    if can_mdi {
                        rpass.multi_draw_indexed_indirect(
                            &self.band0_draw_args_buf,
                            0,
                            active_b0_draws as u32,
                        );
                        indirect_draws += 1;
                    } else {
                        for s in 0..active_b0_draws {
                            rpass.draw_indexed_indirect(
                                &self.band0_draw_args_buf,
                                (s * 20) as u64,
                            );
                            indirect_draws += 1;
                        }
                    }
                }
                rpass.set_pipeline(&self.vnanite_sggx_pipe);
                rpass.set_bind_group(0, &vnanite_bg, &[]);
                rpass.draw_indirect(&self.vnanite_draw_args_buf, 0);
                indirect_draws += 1;
            }
            if vfx_count > 0 {
                let vfx_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sag_vfx_bg"),
                    layout: &self.vfx_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.scene_u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.vfx_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &self.hiz_mip_read_views[0],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.lights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.froxel_headers_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: self.froxel_indices_buf.as_entire_binding(),
                        },
                    ],
                });
                rpass.set_pipeline(&self.vfx_pipe);
                rpass.set_bind_group(0, &vfx_bg, &[]);
                rpass.draw(0..6, 0..(vfx_count as u32));
            }
        }

        // Pass 4: GTAO (reads `hiz_mip_read_views[0]` `R32Float`)
        let gtao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_gtao_step_bg"),
            layout: &self.gtao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.post_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_mip_read_views[0]),
                },
            ],
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_gtao"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: gtao_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.gtao_pipe);
            rpass.set_bind_group(0, &gtao_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 5: Ping-Pong YCoCg `3x3` Variance-Clipped TAA + Reverse-Z Reprojection + GTAO Composite!
        let prev_taa_idx = self.taa_frame_idx ^ 1;
        let curr_taa_idx = self.taa_frame_idx;
        let taa_prev_view = &self.taa_history_views[prev_taa_idx];
        let taa_next_view = &self.taa_history_views[curr_taa_idx];
        let taa_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_taa_ycocg_bg"),
            layout: &self.taa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.post_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(taa_prev_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(gtao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_mip_read_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_taa_ycocg_resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: taa_next_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.taa_ao_pipe);
            rpass.set_bind_group(0, &taa_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 6a -> 6b -> 6c: 3-Pass Dual-Kawase Downsample/Upsample Bloom (`full -> 1/2 -> 1/4 -> 1/2` tent!)
        let bloom_6a_bg = mk_post_bg(&self.post_u_buf, taa_next_view, taa_next_view);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_bloom_6a_down_half"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_down_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.kawase_pipe);
            rpass.set_bind_group(0, &bloom_6a_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        let bloom_6b_bg = mk_post_bg(&self.post_noknee_u_buf, bloom_down_a_view, bloom_down_a_view);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_bloom_6b_down_quarter"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_blur_b_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.kawase_pipe);
            rpass.set_bind_group(0, &bloom_6b_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        let bloom_6c_bg = mk_post_bg(&self.post_noknee_u_buf, bloom_blur_b_view, bloom_blur_b_view);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_bloom_6c_up_half_tent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: bloom_up_half_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.kawase_up_pipe);
            rpass.set_bind_group(0, &bloom_6c_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Pass 7: AgX Punchy Tonemap + Post-Tonemap sRGB 3D Gizmos/Oriented Volumes + `sag-ui` HUD!
        let agx_bg = mk_post_bg(&self.post_u_buf, taa_next_view, bloom_up_half_view);
        let post_line_bg = if post_line_count >= 2 {
            Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_post_line_bg"),
                layout: &self.post_line_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_u_buf.as_entire_binding(),
                }],
            }))
        } else {
            None
        };
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sag_p3_agx_tonemap_gizmos_and_ui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: final_srgb_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.agx_pipe);
            rpass.set_bind_group(0, &agx_bg, &[]);
            rpass.draw(0..3, 0..1);

            if let Some(ref lbg) = post_line_bg {
                rpass.set_pipeline(&self.post_line_pipe);
                rpass.set_bind_group(0, lbg, &[]);
                rpass.set_vertex_buffer(0, self.post_line_buf.slice(..));
                rpass.draw(0..(post_line_count as u32), 0..1);
            }

            if ui_count > 0 {
                rpass.set_pipeline(&self.sag_ui_pipe);
                rpass.set_bind_group(0, &agx_bg, &[]);
                rpass.set_vertex_buffer(0, self.ui_buf.slice(..));
                rpass.draw(0..6, 0..(ui_count as u32));
            }
        }

        // Optional Studio / Egui overlay pass on the same CommandEncoder!
        overlay_fn(device, queue, &mut encoder, final_srgb_view);

        queue.submit(std::iter::once(encoder.finish()));

        // Advance temporal Hi-Z & Ping-Pong TAA state!
        self.prev_view_mat = view_mat;
        self.prev_proj_rev_z = proj_rev_z;
        self.prev_view_proj_rev_z = view_proj_rev_z;
        self.prev_cam_world_pos = cam_world_pos;
        self.has_valid_prev_hiz = true;
        self.has_valid_taa_history = true;
        self.taa_frame_idx ^= 1;

        Phase3FrameTelemetry {
            capability_tier: self.capability_tier,
            submitted_pbr_instances: obj_count as u32,
            submitted_vnanite_trees: tree_count as u32,
            submitted_dynamic_lights: gpu_lights.len() as u32,
            active_render_graph_passes: compiled_rg.active_pass_indices.len(),
            culled_dead_passes: compiled_rg.culled_pass_names.len(),
            unaliased_transient_bytes: compiled_rg.unaliased_transient_bytes,
            aliased_transient_bytes: compiled_rg.aliased_physical_bytes,
            indirect_draw_calls_issued: indirect_draws,
            encode_and_submit_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        }
    }

    pub fn resize(&mut self, ctx: &SharedGpuContext, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        let (d_t, d_v, h_t, h_fv, h_rv, h_sv, mips, taa_t, taa_v, o_t, o_v) =
            create_viewport_depth_hiz_taa_and_out(&ctx.device, w, h, self.out_format);
        self.depth_rev_z_tex = d_t;
        self.depth_rev_z_view = d_v;
        self.hiz_tex = h_t;
        self.hiz_full_view = h_fv;
        self.hiz_mip_read_views = h_rv;
        self.hiz_mip_storage_views = h_sv;
        self.hiz_mips = mips;
        self.taa_history_textures = taa_t;
        self.taa_history_views = taa_v;
        self.taa_frame_idx = 0;
        self.has_valid_taa_history = false;
        self.headless_out_tex = o_t;
        self.headless_out_view = o_v;
        let (rg_new, handles_new) =
            build_phase3_viewport_render_graph(w, h, self.out_format, false);
        self.compiled_rg = rg_new.compile();
        self.rg_handles = handles_new;
        self.transient_heap.sync_slots(&ctx.device, &self.compiled_rg);
        let (seed_bg, mip_bgs) = build_hiz_bind_groups(
            &ctx.device,
            &self.hiz_seed_bgl,
            &self.hiz_bgl,
            &self.depth_rev_z_view,
            &self.hiz_mip_read_views,
            &self.hiz_mip_storage_views,
            self.hiz_mips,
        );
        self.hiz_seed_bg = seed_bg;
        self.hiz_mip_bgs = mip_bgs;
        self.has_valid_prev_hiz = false;
    }
}

fn srgb_u8_to_linear_u8(v: u8) -> u8 {
    let s = (v as f32) / 255.0;
    let lin = if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    };
    (lin.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn resample_rgba8_to_portable_layer(w: u32, h: u32, rgba8: &[u8], is_srgb: bool) -> Vec<u8> {
    let dst = MAT_PORTABLE_DIM as usize;
    let mut out = vec![255u8; dst * dst * 4];
    for dy in 0..dst {
        let sy = ((dy * (h as usize)) / dst).min((h as usize).saturating_sub(1));
        for dx in 0..dst {
            let sx = ((dx * (w as usize)) / dst).min((w as usize).saturating_sub(1));
            let s_off = (sy * (w as usize) + sx) * 4;
            let d_off = (dy * dst + dx) * 4;
            if is_srgb {
                out[d_off] = srgb_u8_to_linear_u8(rgba8[s_off]);
                out[d_off + 1] = srgb_u8_to_linear_u8(rgba8[s_off + 1]);
                out[d_off + 2] = srgb_u8_to_linear_u8(rgba8[s_off + 2]);
            } else {
                out[d_off] = rgba8[s_off];
                out[d_off + 1] = rgba8[s_off + 1];
                out[d_off + 2] = rgba8[s_off + 2];
            }
            out[d_off + 3] = rgba8[s_off + 3];
        }
    }
    out
}

#[allow(clippy::type_complexity)]
fn init_material_texture_table(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tier: GpuCapabilityTier,
    sampler: &wgpu::Sampler,
) -> (
    Vec<wgpu::Texture>,
    Vec<wgpu::TextureView>,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::BindGroupLayout,
    wgpu::BindGroup,
) {
    let mk_const_tex = |lbl: &str, px: [u8; 4], fmt: wgpu::TextureFormat| {
        let mut data = Vec::with_capacity(16 * 4);
        for _ in 0..16 {
            data.extend_from_slice(&px);
        }
        device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some(lbl),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &data,
        )
    };
    let t_white = mk_const_tex(
        "sag_mat_default_albedo",
        [255, 255, 255, 255],
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let t_flat_n = mk_const_tex(
        "sag_mat_default_normal",
        [128, 128, 255, 255],
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let t_orm = mk_const_tex(
        "sag_mat_default_orm",
        [255, 255, 255, 255],
        wgpu::TextureFormat::Rgba8Unorm,
    );

    let mut bindless_views = Vec::with_capacity(MAT_TEXTURE_SLOTS);
    bindless_views.push(t_white.create_view(&Default::default()));
    bindless_views.push(t_flat_n.create_view(&Default::default()));
    bindless_views.push(t_orm.create_view(&Default::default()));
    for _ in 3..MAT_TEXTURE_SLOTS {
        bindless_views.push(t_white.create_view(&Default::default()));
    }
    let bindless_textures = vec![t_white, t_flat_n, t_orm];

    // Also initialize Portable 64-layer `D2Array` texture (`[0]=white`, `[1]=flat_normal`, `[2]=orm`)!
    let portable_array_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sag_mat_portable_d2array"),
        size: wgpu::Extent3d {
            width: MAT_PORTABLE_DIM,
            height: MAT_PORTABLE_DIM,
            depth_or_array_layers: MAT_TEXTURE_SLOTS as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, px) in [
        (0u32, [255u8, 255, 255, 255]),
        (1u32, [128u8, 128, 255, 255]),
        (2u32, [255u8, 255, 255, 255]),
    ] {
        let mut layer_bytes = Vec::with_capacity((MAT_PORTABLE_DIM * MAT_PORTABLE_DIM * 4) as usize);
        for _ in 0..(MAT_PORTABLE_DIM * MAT_PORTABLE_DIM) {
            layer_bytes.extend_from_slice(&px);
        }
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &portable_array_tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &layer_bytes,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(MAT_PORTABLE_DIM * 4),
                rows_per_image: Some(MAT_PORTABLE_DIM),
            },
            wgpu::Extent3d {
                width: MAT_PORTABLE_DIM,
                height: MAT_PORTABLE_DIM,
                depth_or_array_layers: 1,
            },
        );
    }
    let portable_array_view = portable_array_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("sag_mat_portable_d2array_view"),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });

    let fs = wgpu::ShaderStages::FRAGMENT;
    let (bgl, bg) = match tier {
        GpuCapabilityTier::BindlessIndirect => {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sag_mat_bindless_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: fs,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: NonZeroU32::new(MAT_TEXTURE_SLOTS as u32),
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: fs,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let refs: Vec<&wgpu::TextureView> = bindless_views.iter().collect();
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_mat_bindless_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureViewArray(&refs),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            });
            (bgl, bg)
        }
        GpuCapabilityTier::PortableArrayIndirect => {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sag_mat_portable_array_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: fs,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: fs,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sag_mat_portable_array_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&portable_array_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            });
            (bgl, bg)
        }
    };

    (
        bindless_textures,
        bindless_views,
        portable_array_tex,
        portable_array_view,
        bgl,
        bg,
    )
}

fn build_hiz_bind_groups(
    device: &wgpu::Device,
    hiz_seed_bgl: &wgpu::BindGroupLayout,
    hiz_bgl: &wgpu::BindGroupLayout,
    depth_rev_z_view: &wgpu::TextureView,
    hiz_mip_read_views: &[wgpu::TextureView],
    hiz_mip_storage_views: &[wgpu::TextureView],
    hiz_mips: u32,
) -> (wgpu::BindGroup, Vec<wgpu::BindGroup>) {
    let seed_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sag_hiz_seed_bg"),
        layout: hiz_seed_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(depth_rev_z_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hiz_mip_storage_views[0]),
            },
        ],
    });
    let mut mip_bgs = Vec::with_capacity(hiz_mips.saturating_sub(1) as usize);
    for mip in 1..hiz_mips {
        mip_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sag_hiz_mip_bg"),
            layout: hiz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &hiz_mip_read_views[(mip - 1) as usize],
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &hiz_mip_storage_views[mip as usize],
                    ),
                },
            ],
        }));
    }
    (seed_bg, mip_bgs)
}

#[allow(clippy::type_complexity)]
fn create_viewport_depth_hiz_taa_and_out(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    out_format: wgpu::TextureFormat,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    Vec<wgpu::TextureView>,
    Vec<wgpu::TextureView>,
    u32,
    [wgpu::Texture; 2],
    [wgpu::TextureView; 2],
    wgpu::Texture,
    wgpu::TextureView,
) {
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sag_depth32_reverse_z"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mips = (w.max(h) as f32).log2().floor() as u32 + 1;
    let mips = mips.clamp(1, 11);
    let hiz_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sag_hiz_pyramid_r32f"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let hiz_full_view = hiz_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut read_views = Vec::with_capacity(mips as usize);
    let mut storage_views = Vec::with_capacity(mips as usize);
    for m in 0..mips {
        let desc = wgpu::TextureViewDescriptor {
            label: Some("sag_hiz_mip_view"),
            base_mip_level: m,
            mip_level_count: Some(1),
            ..Default::default()
        };
        read_views.push(hiz_tex.create_view(&desc));
        storage_views.push(hiz_tex.create_view(&desc));
    }

    let mk_taa = |lbl: &'static str| {
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(lbl),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let v = t.create_view(&wgpu::TextureViewDescriptor::default());
        (t, v)
    };
    let (taa0_t, taa0_v) = mk_taa("sag_taa_history_0");
    let (taa1_t, taa1_v) = mk_taa("sag_taa_history_1");

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sag_phase3_headless_srgb"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: out_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    (
        depth_tex,
        depth_view,
        hiz_tex,
        hiz_full_view,
        read_views,
        storage_views,
        mips,
        [taa0_t, taa1_t],
        [taa0_v, taa1_v],
        out_tex,
        out_view,
    )
}
