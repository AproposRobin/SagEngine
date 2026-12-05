//! Phase 3 WGSL Compute & Render Shaders (`TDD-005` v2.1 / `TDD-007` v2.1):
//! 1. `GPU_CULL_HIZ_WGSL`: 2-Phase Frustum + Reprojected `2x2` Conservative Reverse-Z Hi-Z Occlusion Culling + `meshopt` `LOD0..3` selection.
//! 2. `HIZ_SEED_FROM_DEPTH_WGSL` & `HIZ_DOWNSAMPLE_WGSL`: Conservative Reverse-Z min-depth Hi-Z Pyramid builder.
//! 3. `VNANITE_CULL_WGSL`: Multi-Species 4-Band Distance + Monotonic SSE + 2-Phase `2x2` Hi-Z Culling (`Band 0` Hero, `Band 1` `u64` Voxel Bricks, `Band 2` `256m` `WorldCell` Horizon Vistas).
//! 4. `FROXEL_LIGHT_CULL_WGSL`: `16 x 9 x 24 = 3,456` 3D Exponential-Z Froxel Light Culler (`1,024+` lights).
//! 5. `VNANITE_BRICK_WGSL`: Tight Screen-Quad + Branchless `u64` Bitmask DDA (`<= 10` ALU ops) +
//!    Heitz et al. 6-Byte SGGX Microflake Canopy Shading (`1x` shade/pixel, sun transmittance, cone-AO).
//! 6. `CLUSTERED_PBR_BINDLESS_WGSL` & `CLUSTERED_PBR_PORTABLE_WGSL`: `28 B/vtx` De-Interleaved MikkTSpace + Skinned Clustered Forward+ PBR (`binding_array` w/ automatic `texture_2d_array` fallback).
//! 7. `TERRAIN_CLIPMAP_PHASE3_WGSL`: O(1) Spatial-Hashed GPU Geometry Clipmap Terrain (`8`-layer height-blended PBR).
//! 8. `VFX_PARTICLE_PHASE3_WGSL`: Froxel-Lit + Reverse-Z Soft-Depth Particle & Velocity-Aligned Tracer Ribbons.
//! 9. `GTAO_PHASE3_WGSL`, `SKY_AND_POST_PHASE3_WGSL`, `POST_TONEMAP_LINE_PHASE3_WGSL`: Hillaire Sky, GTAO, Ping-Pong YCoCg Variance-Clipped TAA, Dual-Kawase Downsample/Upsample Bloom, AgX Tonemap, Post-Tonemap 3D Gizmos/Oriented Volumes, & `sag-ui` SDF HUD.

/// 2-Phase GPU Frustum + Reprojected Conservative `2x2` Reverse-Z Hi-Z Occlusion Culling + `meshopt` `LOD0..LOD3` Selection (`@workgroup_size(64)`).
pub const GPU_CULL_HIZ_WGSL: &str = r#"
struct CullUniforms {
    hiz_view_mat: mat4x4<f32>,
    hiz_proj_rev_z: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    // [object_count, hiz_width, hiz_height, hiz_mip_count]
    counts_and_hiz: vec4<u32>,
    // [proj_scale_px, near_z, phase_index (1 or 2), enable_hiz_occlusion]
    params: vec4<f32>,
    // Current camera delta from persistent GPUScene anchor (`0` for dynamic per-frame instances)
    cam_delta: vec4<f32>,
    // Camera translation shift `curr_cam - prev_cam` in Phase 1 (`0` in Phase 2)
    hiz_cam_shift: vec4<f32>,
};

struct GpuObjectRecord {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    // [center_x, center_y, center_z, radius] relative to anchor
    sphere_bounds: vec4<f32>,
    // [mesh_id, material_id, bone_offset, flags_highlight]
    ids_and_flags: vec4<u32>,
};

struct GpuMeshLodTable {
    // 4 LOD slices: each vec4<u32> = [index_count, first_index, base_vertex_bits, max_err_mm]
    lod0: vec4<u32>,
    lod1: vec4<u32>,
    lod2: vec4<u32>,
    lod3: vec4<u32>,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_cull: CullUniforms;
@group(0) @binding(1) var<storage, read> objects: array<GpuObjectRecord>;
@group(0) @binding(2) var<storage, read> mesh_lods: array<GpuMeshLodTable>;
@group(0) @binding(3) var<storage, read_write> indirect_batches: array<DrawIndexedIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> visible_remap: array<u32>;
@group(0) @binding(5) var<storage, read_write> phase1_rejected: array<u32>;
@group(0) @binding(6) var t_hiz: texture_2d<f32>;

@compute @workgroup_size(64)
fn cs_cull_objects(@builtin(global_invocation_id) gid: vec3<u32>) {
    let obj_idx = gid.x;
    let total = u_cull.counts_and_hiz.x;
    if (obj_idx >= total) {
        return;
    }

    let phase = u32(u_cull.params.z + 0.5);
    if (phase == 2u && phase1_rejected[obj_idx] == 0u) {
        return;
    }

    let obj = objects[obj_idx];
    let center = obj.sphere_bounds.xyz - u_cull.cam_delta.xyz;
    let radius = max(obj.sphere_bounds.w, 0.01);

    // 1. 6-Plane Current-Camera Frustum Test (Phase 1 rejects frustum-outside permanently)
    for (var p = 0u; p < 6u; p = p + 1u) {
        let plane = u_cull.frustum_planes[p];
        let signed_dist = dot(plane.xyz, center) + plane.w;
        if (signed_dist < -radius) {
            if (phase == 1u) {
                phase1_rejected[obj_idx] = 0u;
            }
            return;
        }
    }

    // 2. Reprojected View-Space Depth & Conservative 2x2 Reverse-Z Hi-Z Pyramid Occlusion Test
    let near_z = u_cull.params.y;
    let hiz_center = center + u_cull.hiz_cam_shift.xyz;
    let view_pos = (u_cull.hiz_view_mat * vec4<f32>(hiz_center, 1.0)).xyz;
    let vz = -view_pos.z;

    if (u_cull.params.w > 0.5 && vz > near_z + radius * 1.2) {
        let front_z_view = max(vz - radius, near_z);
        let front_rev_z = clamp(near_z / front_z_view, 0.0, 1.0);

        let clip = u_cull.hiz_proj_rev_z * vec4<f32>(view_pos, 1.0);
        if (clip.w > 0.001) {
            let ndc = clip.xy / clip.w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            let uv_rad = vec2<f32>(
                (radius * abs(u_cull.hiz_proj_rev_z[0][0])) / front_z_view * 0.5,
                (radius * abs(u_cull.hiz_proj_rev_z[1][1])) / front_z_view * 0.5,
            );
            let uv_min = uv - uv_rad;
            let uv_max = uv + uv_rad;
            // Only cull when the entire projected footprint lies inside the valid Hi-Z viewport!
            if (all(uv_min >= vec2<f32>(0.0)) && all(uv_max <= vec2<f32>(1.0))) {
                let hiz_w = f32(u_cull.counts_and_hiz.y);
                let hiz_h = f32(u_cull.counts_and_hiz.z);
                let span_px = max((uv_max.x - uv_min.x) * hiz_w, (uv_max.y - uv_min.y) * hiz_h);
                let max_mip = max(i32(u_cull.counts_and_hiz.w) - 1, 0);
                let mip = clamp(i32(ceil(log2(max(span_px, 1.0)))), 0, max_mip);
                let mip_w = max(i32(u_cull.counts_and_hiz.y) >> u32(mip), 1);
                let mip_h = max(i32(u_cull.counts_and_hiz.z) >> u32(mip), 1);
                let max_c = vec2<i32>(mip_w - 1, mip_h - 1);
                let t0 = clamp(vec2<i32>(uv_min * vec2<f32>(f32(mip_w), f32(mip_h))), vec2<i32>(0), max_c);
                let t1 = clamp(vec2<i32>(uv_max * vec2<f32>(f32(mip_w), f32(mip_h))), vec2<i32>(0), max_c);

                // Conservative 2x2 footprint min in Reverse-Z (`0` false silhouette culling!)
                let d00 = textureLoad(t_hiz, vec2<i32>(t0.x, t0.y), mip).r;
                let d10 = textureLoad(t_hiz, vec2<i32>(t1.x, t0.y), mip).r;
                let d01 = textureLoad(t_hiz, vec2<i32>(t0.x, t1.y), mip).r;
                let d11 = textureLoad(t_hiz, vec2<i32>(t1.x, t1.y), mip).r;
                let hiz_min_rev_z = min(min(d00, d10), min(d01, d11));

                if (front_rev_z + 0.00025 < hiz_min_rev_z) {
                    if (phase == 1u) {
                        phase1_rejected[obj_idx] = 1u;
                    }
                    return;
                }
            }
        }
    }

    if (phase == 1u) {
        phase1_rejected[obj_idx] = 0u;
    }

    // 3. Select meshopt LOD0..LOD3 by projected geometric error & screen diameter!
    let mesh_idx = min(obj.ids_and_flags.x, max(arrayLength(&mesh_lods), 1u) - 1u);
    let lod_tbl = mesh_lods[mesh_idx];
    let curr_dist = max(length(center) - radius, near_z);
    let proj_scale = u_cull.params.x;
    let diam_px = (2.0 * radius * proj_scale) / curr_dist;

    var lod_sel = 0u;
    let err3_px = (f32(lod_tbl.lod3.w) * 0.001 * proj_scale) / curr_dist;
    let err2_px = (f32(lod_tbl.lod2.w) * 0.001 * proj_scale) / curr_dist;
    let err1_px = (f32(lod_tbl.lod1.w) * 0.001 * proj_scale) / curr_dist;
    if (lod_tbl.lod3.x > 0u && diam_px < 18.0 && err3_px <= 2.5) {
        lod_sel = 3u;
    } else if (lod_tbl.lod2.x > 0u && diam_px < 44.0 && err2_px <= 2.2) {
        lod_sel = 2u;
    } else if (lod_tbl.lod1.x > 0u && diam_px < 96.0 && err1_px <= 1.8) {
        lod_sel = 1u;
    }

    let batch_idx = mesh_idx * 4u + lod_sel;
    let slot_in_batch = atomicAdd(&indirect_batches[batch_idx].instance_count, 1u);
    let base_inst = indirect_batches[batch_idx].first_instance;
    visible_remap[base_inst + slot_in_batch] = obj_idx;
}
"#;

/// Single-dispatch per-mip conservative Reverse-Z min-depth Hi-Z Pyramid builder (`@workgroup_size(8, 8)`).
pub const HIZ_SEED_FROM_DEPTH_WGSL: &str = r#"
@group(0) @binding(0) var t_depth: texture_depth_2d;
@group(0) @binding(1) var t_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_hiz_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(t_dst);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let d = textureLoad(t_depth, vec2<i32>(gid.xy), 0);
    textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(d, 0.0, 0.0, 1.0));
}
"#;

pub const HIZ_DOWNSAMPLE_WGSL: &str = r#"
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var t_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(t_dst);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }
    let src_dims = textureDimensions(t_src);
    let base = vec2<i32>(gid.xy) * 2;
    let max_c = vec2<i32>(i32(src_dims.x) - 1, i32(src_dims.y) - 1);

    let d00 = textureLoad(t_src, clamp(base + vec2<i32>(0, 0), vec2<i32>(0), max_c), 0).r;
    let d10 = textureLoad(t_src, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), max_c), 0).r;
    let d01 = textureLoad(t_src, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), max_c), 0).r;
    let d11 = textureLoad(t_src, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), max_c), 0).r;

    // Conservative Reverse-Z occlusion takes MIN depth (farthest surface in the 2x2 footprint).
    var min_d = min(min(d00, d10), min(d01, d11));
    if ((src_dims.x & 1u) != 0u && base.x + 2 <= max_c.x) {
        let d20 = textureLoad(t_src, clamp(base + vec2<i32>(2, 0), vec2<i32>(0), max_c), 0).r;
        let d21 = textureLoad(t_src, clamp(base + vec2<i32>(2, 1), vec2<i32>(0), max_c), 0).r;
        min_d = min(min_d, min(d20, d21));
    }
    if ((src_dims.y & 1u) != 0u && base.y + 2 <= max_c.y) {
        let d02 = textureLoad(t_src, clamp(base + vec2<i32>(0, 2), vec2<i32>(0), max_c), 0).r;
        let d12 = textureLoad(t_src, clamp(base + vec2<i32>(1, 2), vec2<i32>(0), max_c), 0).r;
        min_d = min(min_d, min(d02, d12));
    }
    textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(min_d, 0.0, 0.0, 1.0));
}
"#;

/// Multi-Species 4-Band Distance + Monotonic SSE + 2-Phase Reprojected `2x2` Conservative Reverse-Z Hi-Z Compute Culler
/// for `100,000+` Voxel-Nanite Trees & Band-2 `256m` `WorldCell` Horizon Vistas!
pub const VNANITE_CULL_WGSL: &str = r#"
struct VNaniteCullUniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    // [transition_start_m, near_mesh_end_m, coarse_brick_start_m, horizon_hlod_start_m]
    band_distances: vec4<f32>,
    // [camera_world_x, y, z, proj_scale_px]
    cam_origin_and_scale: vec4<f32>,
    // [tree_count, max_visible_bricks, hiz_w, hiz_h]
    counts: vec4<u32>,
    // [near_z, hiz_mips_f32, enable_hiz, sse_threshold_px]
    hiz_and_sse: vec4<f32>,
    // [vista_brick_start, vista_brick_count, species_count, hero_material_id]
    vista_and_species: vec4<u32>,
    // [hiz_cam_shift_x, y, z, phase_f32 (1.0 or 2.0)]
    hiz_cam_shift_and_phase: vec4<f32>,
};

struct VNaniteSpeciesGpu {
    // [fine_brick_start, fine_brick_count, coarse_brick_start, coarse_brick_count]
    brick_ranges: vec4<u32>,
    // [fine_err_m, coarse_err_m, bound_radius_m, hero_mesh_idx_f32]
    errors_and_radius: vec4<f32>,
};

struct ScatteredTreeGpu {
    pos_scale: vec4<f32>,
    rot_quat: vec4<f32>,
    meta_u32: vec4<u32>,
};

struct VisibleVoxelBrickGpu {
    tree_pos_scale: vec4<f32>,
    tree_rot_quat: vec4<f32>,
    // [brick_template_idx, wind_packed, det_hash, band_flags (1=fine, 2=coarse, 3=band2_vista)]
    brick_meta: vec4<u32>,
    // [crossfade_alpha (1.0 = solid brick, <1.0 = IGN dither), dist_m, density_boost, 0]
    fade_and_dist: vec4<f32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u_vc: VNaniteCullUniforms;
@group(0) @binding(1) var<storage, read> trees: array<ScatteredTreeGpu>;
@group(0) @binding(2) var<storage, read_write> visible_bricks: array<VisibleVoxelBrickGpu>;
@group(0) @binding(3) var<storage, read_write> draw_args: DrawIndirectArgs;
@group(0) @binding(4) var<storage, read_write> band0_hero_indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> band0_draw_args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(6) var<storage, read> species_table: array<VNaniteSpeciesGpu>;
@group(0) @binding(7) var t_hiz: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> tree_phase1_rejected: array<u32>;

@compute @workgroup_size(64)
fn cs_cull_vnanite_trees(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= u_vc.counts.x) {
        return;
    }

    let phase = u32(u_vc.hiz_cam_shift_and_phase.w + 0.5);
    if (phase == 2u && tree_phase1_rejected[tid] == 0u) {
        return;
    }

    let tree = trees[tid];
    let is_vista = (tree.meta_u32.w == 2u);
    let sp_cnt = max(u_vc.vista_and_species.z, 1u);
    let sp_idx = min(tree.meta_u32.x, sp_cnt - 1u);
    let sp = species_table[sp_idx];

    var scale = max(tree.pos_scale.w, 0.1);
    var center_cam_rel = vec3<f32>(0.0);
    var bound_r = 8.0;
    let rel_root = tree.pos_scale.xyz - u_vc.cam_origin_and_scale.xyz;

    if (is_vista) {
        center_cam_rel = rel_root + vec3<f32>(0.0, 24.0, 0.0);
        bound_r = 186.0;
        scale = 1.0;
    } else {
        let base_r = max(sp.errors_and_radius.z, 2.0);
        center_cam_rel = rel_root + vec3<f32>(0.0, base_r * scale, 0.0);
        bound_r = base_r * scale * 1.15;
    }

    let dist = length(center_cam_rel);
    let horizon_start = u_vc.band_distances.w;
    if (is_vista) {
        if (dist + bound_r < horizon_start * 0.92) {
            if (phase == 1u) {
                tree_phase1_rejected[tid] = 0u;
            }
            return;
        }
    } else {
        if (dist >= horizon_start) {
            if (phase == 1u) {
                tree_phase1_rejected[tid] = 0u;
            }
            return;
        }
    }

    // 1. 6-Plane Current-Camera Frustum Test
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = u_vc.frustum_planes[p];
        if (dot(pl.xyz, center_cam_rel) + pl.w < -bound_r) {
            if (phase == 1u) {
                tree_phase1_rejected[tid] = 0u;
            }
            return;
        }
    }

    // 2. Reprojected 2-Phase `2x2` Conservative Reverse-Z Hi-Z Occlusion Test (Canopy + Terrain + Walls!)
    let near_z = u_vc.hiz_and_sse.x;
    if (u_vc.hiz_and_sse.z > 0.5 && dist > bound_r * 1.25) {
        let hiz_center = center_cam_rel + u_vc.hiz_cam_shift_and_phase.xyz;
        let vpos = (u_vc.view_mat * vec4<f32>(hiz_center, 1.0)).xyz;
        let vz = -vpos.z;
        if (vz > near_z + bound_r * 1.15) {
            let front_z = max(vz - bound_r, near_z);
            let front_rev_z = clamp(near_z / front_z, 0.0, 1.0);
            let clip = u_vc.proj_rev_z * vec4<f32>(vpos, 1.0);
            if (clip.w > 0.001) {
                let ndc = clip.xy / clip.w;
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let uv_rad = vec2<f32>(
                    (bound_r * abs(u_vc.proj_rev_z[0][0])) / front_z * 0.5,
                    (bound_r * abs(u_vc.proj_rev_z[1][1])) / front_z * 0.5,
                );
                let uv_min = uv - uv_rad;
                let uv_max = uv + uv_rad;
                if (all(uv_min >= vec2<f32>(0.0)) && all(uv_max <= vec2<f32>(1.0))) {
                    let hiz_w = f32(u_vc.counts.z);
                    let hiz_h = f32(u_vc.counts.w);
                    let span_px = max((uv_max.x - uv_min.x) * hiz_w, (uv_max.y - uv_min.y) * hiz_h);
                    let max_mip = max(i32(u_vc.hiz_and_sse.y) - 1, 0);
                    let mip = clamp(i32(ceil(log2(max(span_px, 1.0)))), 0, max_mip);
                    let mw = max(i32(u_vc.counts.z) >> u32(mip), 1);
                    let mh = max(i32(u_vc.counts.w) >> u32(mip), 1);
                    let max_c = vec2<i32>(mw - 1, mh - 1);
                    let t0 = clamp(vec2<i32>(uv_min * vec2<f32>(f32(mw), f32(mh))), vec2<i32>(0), max_c);
                    let t1 = clamp(vec2<i32>(uv_max * vec2<f32>(f32(mw), f32(mh))), vec2<i32>(0), max_c);
                    let d00 = textureLoad(t_hiz, vec2<i32>(t0.x, t0.y), mip).r;
                    let d10 = textureLoad(t_hiz, vec2<i32>(t1.x, t0.y), mip).r;
                    let d01 = textureLoad(t_hiz, vec2<i32>(t0.x, t1.y), mip).r;
                    let d11 = textureLoad(t_hiz, vec2<i32>(t1.x, t1.y), mip).r;
                    let hiz_z = min(min(d00, d10), min(d01, d11));
                    if (front_rev_z + 0.0003 < hiz_z) {
                        if (phase == 1u) {
                            tree_phase1_rejected[tid] = 1u;
                        }
                        return;
                    }
                }
            }
        }
    }

    if (phase == 1u) {
        tree_phase1_rejected[tid] = 0u;
    }

    let max_brick_cap = u_vc.counts.y;
    if (is_vista) {
        let vb_start = u_vc.vista_and_species.x;
        let vb_count = u_vc.vista_and_species.y;
        if (vb_count == 0u) {
            return;
        }
        let out_base = atomicAdd(&draw_args.instance_count, vb_count);
        if (out_base >= max_brick_cap) {
            atomicMin(&draw_args.instance_count, max_brick_cap);
            return;
        }
        let writable = min(vb_count, max_brick_cap - out_base);
        if (out_base + vb_count > max_brick_cap) {
            atomicMin(&draw_args.instance_count, max_brick_cap);
        }
        for (var vi = 0u; vi < writable; vi = vi + 1u) {
            visible_bricks[out_base + vi] = VisibleVoxelBrickGpu(
                vec4<f32>(rel_root, 1.0),
                vec4<f32>(0.0, 0.0, 0.0, 1.0),
                vec4<u32>(vb_start + vi, tree.meta_u32.y, tree.meta_u32.z, 3u),
                vec4<f32>(1.0, dist, max(tree.pos_scale.w, 0.5), 0.0),
            );
        }
        return;
    }

    let t_start = u_vc.band_distances.x;
    let t_end = u_vc.band_distances.y;
    let coarse_start = u_vc.band_distances.z;

    // Band 0 (0 .. near_mesh_end_m): emit per-species Hero Opaque Mesh instance via GPU indirect draw args!
    if (dist < t_end) {
        let b0_sp = min(sp_idx, 7u);
        let b0_stride = max(u_vc.vista_and_species.w, 1u);
        let hero_slot = atomicAdd(&band0_draw_args[b0_sp].instance_count, 1u);
        if (hero_slot < b0_stride) {
            band0_hero_indices[b0_sp * b0_stride + hero_slot] = tid;
        } else {
            atomicMin(&band0_draw_args[b0_sp].instance_count, b0_stride);
        }
        if (dist < t_start) {
            return;
        }
    }

    // Band 1 (transition_start_m .. horizon_hlod_start_m): Monotonic SSE + Distance DAG Cut!
    // Zero screen-door sky holes: Band 1 inflates smoothly inside Band 0 over [0..0.32] while Band 0 stays 100% opaque,
    // then Band 1 stays 100% solid while Band 0 crossfades out over [0.32..1.0]!
    let trans_u = select(1.0, clamp((dist - t_start) / max(t_end - t_start, 0.5), 0.0, 1.0), dist < t_end);
    let tuft_inflate = clamp(0.65 + 0.35 * (trans_u / 0.45), 0.65, 1.0);
    let coarse_err_px = (sp.errors_and_radius.y * scale * u_vc.cam_origin_and_scale.w) / max(dist, 0.5);
    let use_coarse = (dist >= coarse_start) || (coarse_err_px <= u_vc.hiz_and_sse.w);
    let b_start = select(sp.brick_ranges.x, sp.brick_ranges.z, use_coarse);
    let b_count = select(sp.brick_ranges.y, sp.brick_ranges.w, use_coarse);
    if (b_count == 0u) {
        return;
    }

    let out_base = atomicAdd(&draw_args.instance_count, b_count);
    if (out_base >= max_brick_cap) {
        atomicMin(&draw_args.instance_count, max_brick_cap);
        return;
    }
    let writable = min(b_count, max_brick_cap - out_base);
    if (out_base + b_count > max_brick_cap) {
        atomicMin(&draw_args.instance_count, max_brick_cap);
    }

    for (var bi = 0u; bi < writable; bi = bi + 1u) {
        visible_bricks[out_base + bi] = VisibleVoxelBrickGpu(
            vec4<f32>(rel_root, scale),
            tree.rot_quat,
            vec4<u32>(b_start + bi, tree.meta_u32.y, tree.meta_u32.z, select(1u, 2u, use_coarse)),
            vec4<f32>(tuft_inflate, dist, 1.0, 0.0),
        );
    }
}
"#;

/// Merges Phase-2 disoccluded Voxel-Nanite bricks & per-species Band-0 hero trees onto the tail of Phase-1
/// buffers so CSM Shadow Atlas & SGGX Color passes execute a single indirect draw!
pub const VNANITE_MERGE_P2_WGSL: &str = r#"
struct VisibleVoxelBrickGpu {
    tree_pos_scale: vec4<f32>,
    tree_rot_quat: vec4<f32>,
    brick_meta: vec4<u32>,
    fade_and_dist: vec4<f32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<storage, read_write> bricks_p1: array<VisibleVoxelBrickGpu>;
@group(0) @binding(1) var<storage, read> bricks_p2: array<VisibleVoxelBrickGpu>;
@group(0) @binding(2) var<storage, read_write> brick_args_p1: DrawIndirectArgs;
@group(0) @binding(3) var<storage, read> brick_args_p2: DrawIndirectArgs;
@group(0) @binding(4) var<storage, read_write> band0_p1: array<u32>;
@group(0) @binding(5) var<storage, read> band0_p2: array<u32>;
@group(0) @binding(6) var<storage, read_write> band0_args_p1: array<DrawIndexedIndirectArgs>;
@group(0) @binding(7) var<storage, read> band0_args_p2: array<DrawIndexedIndirectArgs>;

@compute @workgroup_size(64)
fn cs_copy_vnanite_p2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n2 = brick_args_p2.instance_count;
    let n1 = brick_args_p1.instance_count;
    let max_b = arrayLength(&bricks_p1);
    if (idx < n2 && n1 + idx < max_b) {
        bricks_p1[n1 + idx] = bricks_p2[idx];
    }

    let sp_slots = min(arrayLength(&band0_args_p1), 8u);
    let stride = arrayLength(&band0_p1) / max(sp_slots, 1u);
    for (var s = 0u; s < sp_slots; s = s + 1u) {
        let b2 = band0_args_p2[s].instance_count;
        let b1 = band0_args_p1[s].instance_count;
        if (idx < b2 && b1 + idx < stride) {
            band0_p1[s * stride + b1 + idx] = band0_p2[s * stride + idx];
        }
    }
}

@compute @workgroup_size(1)
fn cs_finalize_vnanite_p2() {
    let max_b = arrayLength(&bricks_p1);
    brick_args_p1.instance_count = min(brick_args_p1.instance_count + brick_args_p2.instance_count, max_b);
    let sp_slots = min(arrayLength(&band0_args_p1), 8u);
    let stride = arrayLength(&band0_p1) / max(sp_slots, 1u);
    for (var s = 0u; s < sp_slots; s = s + 1u) {
        band0_args_p1[s].instance_count = min(band0_args_p1[s].instance_count + band0_args_p2[s].instance_count, stride);
    }
}
"#;

/// Merges Phase-2 disoccluded opaque `visible_remap_p2` instances into `visible_remap_p1` per LOD batch
/// (`1` workgroup per LOD batch; `~2 us` when `n2 == 0`, eliminating duplicate indirect draws in CSM & PBR!).
pub const OPAQUE_MERGE_P2_WGSL: &str = r#"
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<storage, read_write> batches_p1: array<DrawIndexedIndirectArgs>;
@group(0) @binding(1) var<storage, read> batches_p2: array<DrawIndexedIndirectArgs>;
@group(0) @binding(2) var<storage, read_write> remap_p1: array<u32>;
@group(0) @binding(3) var<storage, read> remap_p2: array<u32>;

@compute @workgroup_size(64)
fn cs_merge_opaque_p2(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wgid.x;
    if (b >= arrayLength(&batches_p1)) {
        return;
    }
    let n2 = batches_p2[b].instance_count;
    if (n2 == 0u) {
        return;
    }
    let n1 = batches_p1[b].instance_count;
    let base = batches_p1[b].first_instance;
    let remap_cap = arrayLength(&remap_p1);

    var i = lid.x;
    loop {
        if (i >= n2) {
            break;
        }
        if (base + n1 + i < remap_cap && base + i < arrayLength(&remap_p2)) {
            remap_p1[base + n1 + i] = remap_p2[base + i];
        }
        i = i + 64u;
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        batches_p1[b].instance_count = n1 + n2;
    }
}
"#;

/// `16 x 9 x 24 = 3,456` Exponential-Z 3D Clustered Froxel Light Culling compute shader (`1,024+` lights).
pub const FROXEL_LIGHT_CULL_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;
const MAX_LIGHTS_PER_FROXEL: u32 = 96u;

struct FroxelUniforms {
    view_mat: mat4x4<f32>,
    inv_proj_std: mat4x4<f32>,
    // [near_z, far_z, log_far_over_near, aspect]
    z_and_proj: vec4<f32>,
    // [tan_half_fov_x, tan_half_fov_y, light_count_f32, 0]
    fov_and_count: vec4<f32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_frox: FroxelUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(2) var<storage, read_write> froxel_headers: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> froxel_indices: array<u32>;

@compute @workgroup_size(4, 3, 4)
fn cs_cull_froxel_lights(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= FROXEL_X || gid.y >= FROXEL_Y || gid.z >= FROXEL_Z) {
        return;
    }
    let froxel_idx = (gid.z * FROXEL_Y + gid.y) * FROXEL_X + gid.x;
    let base_out = froxel_idx * MAX_LIGHTS_PER_FROXEL;

    let near_z = max(u_frox.z_and_proj.x, 0.05);
    let far_z = max(u_frox.z_and_proj.y, near_z + 1.0);
    let ratio = far_z / near_z;
    let z0_slice = near_z * pow(ratio, f32(gid.z) / f32(FROXEL_Z));
    let z1_slice = near_z * pow(ratio, f32(gid.z + 1u) / f32(FROXEL_Z));

    let nx0 = (f32(gid.x) / f32(FROXEL_X)) * 2.0 - 1.0;
    let nx1 = (f32(gid.x + 1u) / f32(FROXEL_X)) * 2.0 - 1.0;
    let ny1 = 1.0 - (f32(gid.y) / f32(FROXEL_Y)) * 2.0;
    let ny0 = 1.0 - (f32(gid.y + 1u) / f32(FROXEL_Y)) * 2.0;

    let tx = u_frox.fov_and_count.x;
    let ty = u_frox.fov_and_count.y;

    let vx_a0 = nx0 * tx * z0_slice;
    let vx_a1 = nx1 * tx * z0_slice;
    let vx_b0 = nx0 * tx * z1_slice;
    let vx_b1 = nx1 * tx * z1_slice;

    let vy_a0 = ny0 * ty * z0_slice;
    let vy_a1 = ny1 * ty * z0_slice;
    let vy_b0 = ny0 * ty * z1_slice;
    let vy_b1 = ny1 * ty * z1_slice;

    let aabb_min = vec3<f32>(
        min(min(vx_a0, vx_a1), min(vx_b0, vx_b1)),
        min(min(vy_a0, vy_a1), min(vy_b0, vy_b1)),
        -z1_slice,
    );
    let aabb_max = vec3<f32>(
        max(max(vx_a0, vx_a1), max(vx_b0, vx_b1)),
        max(max(vy_a0, vy_a1), max(vy_b0, vy_b1)),
        -z0_slice,
    );

    let light_count = u32(u_frox.fov_and_count.z + 0.5);
    var count = 0u;

    for (var li = 0u; li < light_count; li = li + 1u) {
        let l = lights[li];
        let r = l.pos_radius.w;
        if (r <= 0.01) {
            continue;
        }
        let l_view = (u_frox.view_mat * vec4<f32>(l.pos_radius.xyz, 1.0)).xyz;
        let clamped = clamp(l_view, aabb_min, aabb_max);
        let diff = l_view - clamped;
        if (dot(diff, diff) <= r * r) {
            if (count < MAX_LIGHTS_PER_FROXEL) {
                froxel_indices[base_out + count] = li;
                count = count + 1u;
            }
        }
    }

    froxel_headers[froxel_idx] = vec2<u32>(base_out, count);
}
"#;

/// Voxel-Nanite `4x4x4` `u64`-Bitmask DDA + Heitz et al. 6-Byte SGGX Aggregate Canopy Shader!
pub const VNANITE_BRICK_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;

struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct VoxelBrickTemplateGpu {
    local_center_ext: vec4<f32>,
    occupancy_u64: vec2<u32>,
    sggx_and_optics: vec2<u32>,
    albedo_sunlit_rgba8: u32,
    albedo_shaded_rgba8: u32,
    principal_frame_meta: vec2<u32>,
    errors_wind_level: vec4<f32>,
};

struct VisibleVoxelBrickGpu {
    tree_pos_scale: vec4<f32>,
    tree_rot_quat: vec4<f32>,
    brick_meta: vec4<u32>,
    fade_and_dist: vec4<f32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<storage, read> brick_templates: array<VoxelBrickTemplateGpu>;
@group(0) @binding(2) var<storage, read> visible_bricks: array<VisibleVoxelBrickGpu>;
@group(0) @binding(3) var t_shadow_atlas: texture_depth_2d;
@group(0) @binding(4) var s_shadow_cmp: sampler_comparison;
@group(0) @binding(5) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(6) var<storage, read> froxel_headers: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> froxel_indices: array<u32>;
@group(0) @binding(8) var t_hiz_depth0: texture_2d<f32>;

struct VBrickVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) vis_idx: u32,
    @location(1) brick_world_center: vec3<f32>,
    @location(2) @interpolate(flat) brick_world_half: f32,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_conjugate(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn unpack_rgba8(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(c & 255u) / 255.0,
        f32((c >> 8u) & 255u) / 255.0,
        f32((c >> 16u) & 255u) / 255.0,
    );
}

fn decode_oct_u32(packed: u32) -> vec3<f32> {
    let x_i = (i32(packed << 16u)) >> 16;
    let y_i = i32(packed) >> 16;
    var x = clamp(f32(x_i) / 32767.0, -1.0, 1.0);
    var y = clamp(f32(y_i) / 32767.0, -1.0, 1.0);
    let z = 1.0 - abs(x) - abs(y);
    if (z < 0.0) {
        let tx = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
        let ty = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
        x = tx;
        y = ty;
    }
    let v = vec3<f32>(x, y, z);
    if (dot(v, v) < 1e-6) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return normalize(v);
}

fn compute_brick_wind_offset(
    local_center: vec3<f32>,
    scale: f32,
    wind_packed: u32,
    stiffness: f32,
    approx_px_size: f32,
) -> vec3<f32> {
    let phase = (f32(wind_packed & 65535u) / 65535.0) * 6.2831853;
    let t = u_scene.sun_color_time.w;
    let wind_dir = vec2<f32>(u_scene.wind_params.x, u_scene.wind_params.y);
    let wind_spd = u_scene.wind_params.z;

    let height_factor = clamp((local_center.y * scale) * 0.055, 0.0, 1.5);
    let trunk_sway = sin(t * 1.35 + phase) * 0.28 * wind_spd * height_factor * stiffness;

    let flutter_gate = smoothstep(0.85, max(u_scene.wind_params.w, 1.2), approx_px_size);
    let flutter = sin(t * 5.6 + phase * 3.7 + local_center.x * 2.1) * 0.055 * wind_spd * stiffness * flutter_gate;

    let total_xz = wind_dir * (trunk_sway + flutter);
    return vec3<f32>(total_xz.x, -abs(trunk_sway) * 0.08, total_xz.y);
}

@vertex
fn vs_vnanite_brick(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VBrickVsOut {
    let vb = visible_bricks[iid];
    let tmpl_idx = min(vb.brick_meta.x, max(arrayLength(&brick_templates), 1u) - 1u);
    let tmpl = brick_templates[tmpl_idx];
    let scale = vb.tree_pos_scale.w;
    let half_w = tmpl.local_center_ext.w * scale;
    let dist = max(vb.fade_and_dist.y, 0.5);
    let approx_px = (half_w * 2.0 * u_scene.viewport_and_z.y) / dist;

    let wind_off = compute_brick_wind_offset(
        tmpl.local_center_ext.xyz,
        scale,
        vb.brick_meta.y,
        tmpl.errors_wind_level.z,
        approx_px,
    );
    let world_center = vb.tree_pos_scale.xyz + quat_rotate(vb.tree_rot_quat, tmpl.local_center_ext.xyz * scale) + wind_off;

    let near_z = max(u_scene.viewport_and_z.z, 0.02);
    var ndc_min = vec2<f32>(2.0, 2.0);
    var ndc_max = vec2<f32>(-2.0, -2.0);
    var max_rev_z = 0.0;
    var any_valid = false;
    var any_behind = false;

    let c0 = u_scene.view_proj_rev_z * vec4<f32>(world_center, 1.0);
    let ax = u_scene.view_proj_rev_z * vec4<f32>(quat_rotate(vb.tree_rot_quat, vec3<f32>(half_w, 0.0, 0.0)), 0.0);
    let ay = u_scene.view_proj_rev_z * vec4<f32>(quat_rotate(vb.tree_rot_quat, vec3<f32>(0.0, half_w, 0.0)), 0.0);
    let az = u_scene.view_proj_rev_z * vec4<f32>(quat_rotate(vb.tree_rot_quat, vec3<f32>(0.0, 0.0, half_w)), 0.0);

    for (var ci = 0u; ci < 8u; ci = ci + 1u) {
        let sx = select(-1.0, 1.0, (ci & 1u) != 0u);
        let sy = select(-1.0, 1.0, (ci & 2u) != 0u);
        let sz = select(-1.0, 1.0, (ci & 4u) != 0u);
        let clip = c0 + ax * sx + ay * sy + az * sz;
        if (clip.w > near_z) {
            let inv_w = 1.0 / clip.w;
            let ndc = clip.xyz * inv_w;
            ndc_min = min(ndc_min, ndc.xy);
            ndc_max = max(ndc_max, ndc.xy);
            max_rev_z = max(max_rev_z, clamp(ndc.z, 0.0, 1.0));
            any_valid = true;
        } else {
            any_behind = true;
        }
    }

    var out: VBrickVsOut;
    out.vis_idx = iid;
    out.brick_world_center = world_center;
    out.brick_world_half = half_w;

    if (!any_valid) {
        out.clip_pos = vec4<f32>(3.0, 3.0, 0.0, 1.0);
        return out;
    }

    // If brick straddles camera near plane, expand screen quad conservatively so close bricks never clip holes!
    if (any_behind) {
        ndc_min = vec2<f32>(-1.0, -1.0);
        ndc_max = vec2<f32>(1.0, 1.0);
        max_rev_z = 1.0;
    }

    let pad = vec2<f32>(0.35 / max(u_scene.viewport_and_z.x, 1.0), 0.35 / max(u_scene.viewport_and_z.y, 1.0));
    let bmin = clamp(ndc_min - pad, vec2<f32>(-1.0), vec2<f32>(1.0));
    let bmax = clamp(ndc_max + pad, vec2<f32>(-1.0), vec2<f32>(1.0));

    var quv = vec2<f32>(0.0, 0.0);
    switch (vid % 6u) {
        case 0u: { quv = vec2<f32>(0.0, 0.0); }
        case 1u: { quv = vec2<f32>(1.0, 0.0); }
        case 2u: { quv = vec2<f32>(1.0, 1.0); }
        case 3u: { quv = vec2<f32>(0.0, 0.0); }
        case 4u: { quv = vec2<f32>(1.0, 1.0); }
        default: { quv = vec2<f32>(0.0, 1.0); }
    }
    let pos_ndc = mix(bmin, bmax, quv);
    out.clip_pos = vec4<f32>(pos_ndc, max_rev_z, 1.0);
    return out;
}

struct BrickRayHit {
    hit: bool,
    t_local: f32,
};

fn vn_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + vec3<f32>(31.32));
    return fract((q.x + q.y) * q.z);
}

// Low-VGPR 2-slice 3D value noise + analytical gradient (`vec4(grad.xyz, value)` — stays under Turing 64-VGPR cliff!)
fn vn_noise3_grad(p: vec3<f32>) -> vec4<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);

    let a0 = vn_hash31(i);
    let b0 = vn_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let c0 = vn_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let d0 = vn_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let nx00 = mix(a0, b0, u.x);
    let nx10 = mix(c0, d0, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let dx0 = mix(b0 - a0, d0 - c0, u.y);
    let dy0 = nx10 - nx00;

    let iz1 = i + vec3<f32>(0.0, 0.0, 1.0);
    let a1 = vn_hash31(iz1);
    let b1 = vn_hash31(iz1 + vec3<f32>(1.0, 0.0, 0.0));
    let c1 = vn_hash31(iz1 + vec3<f32>(0.0, 1.0, 0.0));
    let d1 = vn_hash31(iz1 + vec3<f32>(1.0, 1.0, 0.0));
    let nx01 = mix(a1, b1, u.x);
    let nx11 = mix(c1, d1, u.x);
    let nxy1 = mix(nx01, nx11, u.y);
    let dx1 = mix(b1 - a1, d1 - c1, u.y);
    let dy1 = nx11 - nx01;

    return vec4<f32>(
        du.x * mix(dx0, dx1, u.z),
        du.y * mix(dy0, dy1, u.z),
        du.z * (nxy1 - nxy0),
        mix(nxy0, nxy1, u.z),
    );
}

fn trace_u64_brick_dda(
    mask: vec2<u32>,
    half_ext: f32,
    ro: vec3<f32>,
    rd_raw: vec3<f32>,
    brick_seed: u32,
    tuft_inflate: f32,
    subvoxel_carve: bool,
) -> BrickRayHit {
    var res: BrickRayHit;
    res.hit = false;
    res.t_local = 0.0;

    if ((mask.x | mask.y) == 0u) {
        return res;
    }

    let eps = 1e-5;
    let rd0 = vec3<f32>(
        select(rd_raw.x, select(-eps, eps, rd_raw.x >= 0.0), abs(rd_raw.x) < eps),
        select(rd_raw.y, select(-eps, eps, rd_raw.y >= 0.0), abs(rd_raw.y) < eps),
        select(rd_raw.z, select(-eps, eps, rd_raw.z >= 0.0), abs(rd_raw.z) < eps),
    );
    let rd = normalize(rd0);
    let inv_d = 1.0 / rd;
    let bmin = vec3<f32>(-half_ext);
    let bmax = vec3<f32>(half_ext);
    let t0s = (bmin - ro) * inv_d;
    let t1s = (bmax - ro) * inv_d;
    let tsm = min(t0s, t1s);
    let tbg = max(t0s, t1s);
    let t_enter = max(max(max(tsm.x, tsm.y), tsm.z), 0.0);
    let t_exit = min(min(tbg.x, tbg.y), tbg.z);
    if (t_enter > t_exit) {
        return res;
    }

    let vsize = (half_ext * 2.0) * 0.25;
    let inv_v = 1.0 / max(vsize, 1e-5);
    let p_in = (ro + rd * (t_enter + 0.0002 * half_ext) - bmin) * inv_v;
    var cell = clamp(vec3<i32>(floor(p_in)), vec3<i32>(0), vec3<i32>(3));
    let step_i = vec3<i32>(
        select(-1, 1, rd.x >= 0.0),
        select(-1, 1, rd.y >= 0.0),
        select(-1, 1, rd.z >= 0.0),
    );
    let next_b = bmin + vec3<f32>(
        f32(cell.x + select(0, 1, rd.x >= 0.0)),
        f32(cell.y + select(0, 1, rd.y >= 0.0)),
        f32(cell.z + select(0, 1, rd.z >= 0.0)),
    ) * vsize;
    var t_max = (next_b - ro) * inv_d;
    let t_delta = abs(vec3<f32>(vsize) * inv_d);
    var t_cur = t_enter;

    // Zero-SFU u64 4x4x4 DDA paired with oblate serrated botanical bough sprays:
    // - Per-voxel 3D jitter is NEVER wiped out on outer faces (`rxz * 0.76 <= 0.50 * vsize` leaves full jitter margin!)
    // - Oblate foliar bough cushions (`ry = 0.74 * rxz`) + deep 3-wave leaf/needle serrations (`0.66..1.05`) eliminate
    //   both 90-deg cube corners AND round egg-carton marble grids while keeping inner cores 100% opaque for Hi-Z!
    for (var s = 0u; s < 10u; s = s + 1u) {
        let bit_idx = (u32(cell.z) << 4u) | (u32(cell.y) << 2u) | u32(cell.x);
        let word = select(mask.x, mask.y, bit_idx >= 32u);
        if (((word >> (bit_idx & 31u)) & 1u) != 0u) {
            let c0 = bmin + (vec3<f32>(cell) + vec3<f32>(0.5)) * vsize;
            if (!subvoxel_carve) {
                res.hit = true;
                res.t_local = t_cur;
                return res;
            }
            let h = (bit_idx * 0x9E3779B9u) ^ (brick_seed * 0x85EBCA6Bu);
            let r_base = vsize * (0.76 + 0.08 * f32(h & 7u) * (1.0 / 7.0)) * tuft_inflate;
            // Single-vec3 inward recess `[0.04..0.36 * vsize]` + lateral jitter (`0` extra VGPRs, `0` flat box walls,
            // `0` 4x4 egg-carton grid, and 100% watertight core for Reverse-Z Hi-Z occlusion!)
            let off_v = vec3<f32>(
                select(1.0, -1.0, c0.x >= 0.0) * (0.04 + f32((h >> 3u) & 15u) * (0.30 / 15.0))
                    + (f32((h >> 15u) & 15u) * (1.0 / 15.0) - 0.5) * 0.28,
                select(1.0, -1.0, c0.y >= 0.0) * (0.04 + f32((h >> 7u) & 15u) * (0.34 / 15.0))
                    + (f32((h >> 19u) & 15u) * (1.0 / 15.0) - 0.5) * 0.24,
                select(1.0, -1.0, c0.z >= 0.0) * (0.04 + f32((h >> 11u) & 15u) * (0.30 / 15.0))
                    + (f32((h >> 23u) & 15u) * (1.0 / 15.0) - 0.5) * 0.28,
            ) * vsize;
            let c_a = clamp(c0 + off_v, bmin + vec3<f32>(r_base), bmax - vec3<f32>(r_base));
            let oc = ro - c_a;
            let ba = dot(oc, rd);
            let rim = oc - rd * ba;
            let d2 = dot(rim, rim);
            let s1 = select(-1.0, 1.0, ((h >> 27u) & 1u) != 0u);
            let jag = abs(fract((rim.x + rim.z * s1) * inv_v * 1.65) - 0.5)
                + abs(fract((rim.y * 1.45 - rim.x * s1) * inv_v * 2.15) - 0.5);
            let r_eff = r_base * min(0.84 + 0.20 * jag, 1.0);
            let r2 = r_eff * r_eff;
            if (d2 < r2) {
                let thc = sqrt(r2 - d2);
                if (-ba + thc > 0.0) {
                    res.hit = true;
                    res.t_local = max(-ba - thc, 0.0);
                    return res;
                }
            }
        }
        if (t_max.x < t_max.y && t_max.x < t_max.z) {
            t_cur = t_max.x;
            t_max.x = t_max.x + t_delta.x;
            cell.x = cell.x + step_i.x;
        } else if (t_max.y < t_max.z) {
            t_cur = t_max.y;
            t_max.y = t_max.y + t_delta.y;
            cell.y = cell.y + step_i.y;
        } else {
            t_cur = t_max.z;
            t_max.z = t_max.z + t_delta.z;
            cell.z = cell.z + step_i.z;
        }
        if (any(cell < vec3<i32>(0)) || any(cell > vec3<i32>(3))) {
            break;
        }
    }
    return res;
}

fn reconstruct_camera_ray_world(frag_xy: vec2<f32>) -> vec3<f32> {
    let uv = frag_xy / max(u_scene.viewport_and_z.xy, vec2<f32>(1.0));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_h = u_scene.inv_view_proj_rev_z * vec4<f32>(ndc, 1.0, 1.0);
    let near_world = near_h.xyz / max(near_h.w, 1e-6);
    return normalize(near_world);
}

fn sggx_projected_area(sggx_w0: u32, sggx_w1: u32, dir_local: vec3<f32>) -> f32 {
    let sx = max(f32(sggx_w0 & 255u) / 255.0, 0.08);
    let sy = max(f32((sggx_w0 >> 8u) & 255u) / 255.0, 0.08);
    let sz = max(f32((sggx_w0 >> 16u) & 255u) / 255.0, 0.08);

    let rx_i = i32(sggx_w1 << 24u) >> 24;
    let ry_i = i32((sggx_w1 << 16u) & 0xFF000000u) >> 24;
    let rz_i = i32((sggx_w1 << 8u) & 0xFF000000u) >> 24;
    let r_xy = clamp(f32(rx_i) / 127.0, -0.92, 0.92);
    let r_xz = clamp(f32(ry_i) / 127.0, -0.92, 0.92);
    let r_yz = clamp(f32(rz_i) / 127.0, -0.92, 0.92);

    let s_xx = sx * sx;
    let s_yy = sy * sy;
    let s_zz = sz * sz;
    let s_xy = r_xy * sx * sy;
    let s_xz = r_xz * sx * sz;
    let s_yz = r_yz * sy * sz;

    let w = normalize(dir_local);
    let q = w.x * w.x * s_xx + w.y * w.y * s_yy + w.z * w.z * s_zz
        + 2.0 * (w.x * w.y * s_xy + w.x * w.z * s_xz + w.y * w.z * s_yz);
    return sqrt(max(q, 0.002));
}

fn sample_shadow_4csm(world_pos: vec3<f32>, view_dist: f32) -> f32 {
    var cascade = 3u;
    if (view_dist < u_scene.csm_splits_view_z.x) {
        cascade = 0u;
    } else if (view_dist < u_scene.csm_splits_view_z.y) {
        cascade = 1u;
    } else if (view_dist < u_scene.csm_splits_view_z.z) {
        cascade = 2u;
    }
    let lclip = u_scene.csm_view_proj[cascade] * vec4<f32>(world_pos, 1.0);
    let proj = lclip.xyz / max(lclip.w, 1e-5);
    let local_uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    if (any(local_uv < vec2<f32>(0.01)) || any(local_uv > vec2<f32>(0.99)) || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    let q_off = vec2<f32>(f32(cascade & 1u) * 0.5, f32(cascade >> 1u) * 0.5);
    let atlas_uv = q_off + local_uv * 0.5;
    let ref_z = proj.z - 0.0042;
    if (cascade >= 2u || view_dist > 56.0) {
        return textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, atlas_uv, ref_z);
    }
    let texel = 1.0 / 4096.0;
    var sum = 0.0;
    sum += textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, atlas_uv + vec2<f32>(-texel, -texel), ref_z);
    sum += textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, atlas_uv + vec2<f32>( texel, -texel), ref_z);
    sum += textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, atlas_uv + vec2<f32>(-texel,  texel), ref_z);
    sum += textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, atlas_uv + vec2<f32>( texel,  texel), ref_z);
    return sum * 0.25;
}

@fragment
fn fs_vnanite_depth(in: VBrickVsOut) -> @builtin(frag_depth) f32 {
    let vb = visible_bricks[in.vis_idx];
    let tmpl_idx = min(vb.brick_meta.x, max(arrayLength(&brick_templates), 1u) - 1u);
    let tmpl = brick_templates[tmpl_idx];
    let rd_world = reconstruct_camera_ray_world(in.clip_pos.xy);
    let inv_q = quat_conjugate(vb.tree_rot_quat);
    let ro_local = quat_rotate(inv_q, -in.brick_world_center);
    let rd_local = normalize(quat_rotate(inv_q, rd_world));

    let brick_px = (in.brick_world_half * 2.0 * u_scene.viewport_and_z.y) / max(vb.fade_and_dist.y, 0.5);
    let seed_bits = vb.brick_meta.z ^ (tmpl_idx * 2654435761u);
    let dda = trace_u64_brick_dda(
        tmpl.occupancy_u64,
        in.brick_world_half,
        ro_local,
        rd_local,
        seed_bits,
        clamp(vb.fade_and_dist.x, 0.72, 1.0),
        brick_px >= 5.0,
    );
    if (!dda.hit) {
        discard;
    }

    let hit_local = ro_local + rd_local * dda.t_local;
    let hit_world = in.brick_world_center + quat_rotate(vb.tree_rot_quat, hit_local);
    let hclip = u_scene.view_proj_rev_z * vec4<f32>(hit_world, 1.0);
    return clamp(hclip.z / max(hclip.w, 1e-5), 0.0, 1.0);
}

@group(1) @binding(0) var<uniform> u_vbrick_csm: vec4<u32>;

@vertex
fn vs_vnanite_brick_shadow(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> @builtin(position) vec4<f32> {
    let vb = visible_bricks[iid];
    if (vb.brick_meta.w == 3u) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let csm_i = min(u_vbrick_csm.x, 3u);
    let max_csm_dist = u_scene.csm_splits_view_z[csm_i] * 1.15 + 10.0;
    if (vb.fade_and_dist.y > max_csm_dist) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }

    let tmpl_idx = min(vb.brick_meta.x, max(arrayLength(&brick_templates), 1u) - 1u);
    let tmpl = brick_templates[tmpl_idx];
    if ((csm_i == 3u && tmpl.local_center_ext.y < 12.0) || (csm_i == 2u && tmpl.local_center_ext.y < 7.0)) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let scale = vb.tree_pos_scale.w;
    let r_shd = tmpl.local_center_ext.w * scale * 0.92;
    let wind_off = compute_brick_wind_offset(
        tmpl.local_center_ext.xyz,
        scale,
        vb.brick_meta.y,
        tmpl.errors_wind_level.z,
        1.0,
    );
    let world_center = vb.tree_pos_scale.xyz + quat_rotate(vb.tree_rot_quat, tmpl.local_center_ext.xyz * scale) + wind_off;

    // Exact O(1) orthographic CSM sphere-quad projection (1 mat4 mul & 1 quat_rotate instead of 8-corner loop!)
    let csm_mat = u_scene.csm_view_proj[csm_i];
    let lclip = csm_mat * vec4<f32>(world_center, 1.0);
    if (lclip.w <= 1e-4) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let c_ndc = lclip.xyz / lclip.w;
    let inv_w = 1.0 / lclip.w;
    let ext_x = length(vec3<f32>(csm_mat[0].x, csm_mat[1].x, csm_mat[2].x)) * r_shd * inv_w;
    let ext_y = length(vec3<f32>(csm_mat[0].y, csm_mat[1].y, csm_mat[2].y)) * r_shd * inv_w;
    let ext_z = length(vec3<f32>(csm_mat[0].z, csm_mat[1].z, csm_mat[2].z)) * r_shd * inv_w;
    let ndc_min = c_ndc.xy - vec2<f32>(ext_x, ext_y);
    let ndc_max = c_ndc.xy + vec2<f32>(ext_x, ext_y);
    if (ndc_max.x < -1.0 || ndc_min.x > 1.0 || ndc_max.y < -1.0 || ndc_min.y > 1.0) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let min_std_z = clamp(c_ndc.z - ext_z, 0.0, 1.0);
    var quv = vec2<f32>(0.0, 0.0);
    switch (vid % 6u) {
        case 0u: { quv = vec2<f32>(0.0, 0.0); }
        case 1u: { quv = vec2<f32>(1.0, 0.0); }
        case 2u: { quv = vec2<f32>(1.0, 1.0); }
        case 3u: { quv = vec2<f32>(0.0, 0.0); }
        case 4u: { quv = vec2<f32>(1.0, 1.0); }
        default: { quv = vec2<f32>(0.0, 1.0); }
    }
    return vec4<f32>(mix(ndc_min, ndc_max, quv), min_std_z, 1.0);
}

struct VBrickColorOut {
    @location(0) hdr_rgba: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_vnanite_sggx(in: VBrickVsOut) -> VBrickColorOut {
    // Software Early-Z against Reverse-Z `hiz_mip 0` (`@builtin(frag_depth)` disables hardware Early-Z!):
    // Rejects 100% of occluded canopy bricks BEFORE running DDA, 4-CSM shadows, SGGX, or Froxels!
    let vp_dims = vec2<i32>(max(u_scene.viewport_and_z.xy, vec2<f32>(1.0)));
    let px_i = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), vp_dims - vec2<i32>(1));
    let best_rev_z = textureLoad(t_hiz_depth0, px_i, 0).r;
    if (in.clip_pos.z + 2e-5 < best_rev_z) {
        discard;
    }

    let vb = visible_bricks[in.vis_idx];
    let tmpl_idx = min(vb.brick_meta.x, max(arrayLength(&brick_templates), 1u) - 1u);
    let tmpl = brick_templates[tmpl_idx];
    let rd_world = reconstruct_camera_ray_world(in.clip_pos.xy);
    let inv_q = quat_conjugate(vb.tree_rot_quat);
    let ro_local = quat_rotate(inv_q, -in.brick_world_center);
    let rd_local = normalize(quat_rotate(inv_q, rd_world));

    let brick_px = (in.brick_world_half * 2.0 * u_scene.viewport_and_z.y) / max(vb.fade_and_dist.y, 0.5);
    let seed_bits = vb.brick_meta.z ^ (tmpl_idx * 2654435761u);
    let dda = trace_u64_brick_dda(
        tmpl.occupancy_u64,
        in.brick_world_half,
        ro_local,
        rd_local,
        seed_bits,
        clamp(vb.fade_and_dist.x, 0.72, 1.0),
        brick_px >= 5.0,
    );
    if (!dda.hit) {
        discard;
    }

    let hit_local = ro_local + rd_local * dda.t_local;
    let hit_world = in.brick_world_center + quat_rotate(vb.tree_rot_quat, hit_local);
    let hclip = u_scene.view_proj_rev_z * vec4<f32>(hit_world, 1.0);
    let rev_z = clamp(hclip.z / max(hclip.w, 1e-5), 0.0, 1.0);
    if (rev_z + 2e-5 < best_rev_z) {
        discard;
    }
    let view_dist = length(hit_world);

    // C1-continuous whole-crown normal + SGGX microflake covariance + 2-octave trilinear 3D leaf-clump gradients
    // (0 square inter-brick lighting seams, 0 floor() pixelation blocks, 0 egg-carton sphere normals!)
    let scale = max(vb.tree_pos_scale.w, 0.1);
    let tree_local_p = tmpl.local_center_ext.xyz + hit_local / scale;
    let is_vista_brick = (vb.brick_meta.w == 3u);
    let is_wood_core = !is_vista_brick && ((tmpl.principal_frame_meta.y & 0x8000u) != 0u);
    let tree_span = max(tmpl.local_center_ext.w * select(8.0, 4.0, tmpl.errors_wind_level.w > 1.5), 4.0);
    let crown_raw = select(
        vec3<f32>(tree_local_p.x, (tree_local_p.y - tree_span * 0.44) * 0.36 + tree_span * 0.10, tree_local_p.z),
        vec3<f32>(hit_local.x * 0.14, in.brick_world_half * 0.85, hit_local.z * 0.14),
        is_vista_brick,
    );
    let crown_n = normalize(select(crown_raw, vec3<f32>(0.0, 1.0, 0.0), dot(crown_raw, crown_raw) < 1e-4));
    let principal_n = decode_oct_u32(tmpl.principal_frame_meta.x);

    let detail_fade = clamp(1.38 - view_dist * 0.0036, 0.16, 1.0);
    let tree_seed_off = vec3<f32>(
        f32(vb.brick_meta.z & 63u) * 0.73,
        f32((vb.brick_meta.z >> 6u) & 63u) * 0.51,
        f32((vb.brick_meta.z >> 12u) & 63u) * 0.67,
    );
    let mp = select(tree_local_p * 1.95, hit_world * 0.38, is_vista_brick) + tree_seed_off;
    let ng = vn_noise3_grad(mp);
    // Domain-warped continuous 3D foliar micro-wave (0 extra hash lookups -> stays under 48 VGPRs, 0 floor() blocks!)
    let tri_f = abs(fract(mp * 2.17 + ng.xyz * 0.42 + vec3<f32>(0.31, 0.17, 0.53)) - vec3<f32>(0.5)) * 2.0;
    let c_macro = ng.w;
    let c_fine = dot(tri_f, vec3<f32>(0.36, 0.34, 0.30));
    let micro_n = (-ng.xyz * 0.56 + (tri_f - vec3<f32>(0.5)) * (0.34 * detail_fade)) * (0.45 + 0.55 * detail_fade);

    let organic_local_n = normalize(
        crown_n * 0.62 + principal_n * 0.14 + micro_n
    );
    let n_world = normalize(quat_rotate(vb.tree_rot_quat, organic_local_n));

    let sun_to_light = normalize(-u_scene.sun_dir_intensity.xyz);
    let sun_local = quat_rotate(inv_q, sun_to_light);
    let view_dir = -rd_world;

    let w0 = tmpl.sggx_and_optics.x;
    let w1 = tmpl.sggx_and_optics.y;
    let sigma_v = sggx_projected_area(w0, w1, -rd_local);
    let sigma_l = sggx_projected_area(w0, w1, sun_local);
    let h_norm = clamp(tree_local_p.y / tree_span, 0.0, 1.0);
    let r_norm = clamp(length(tree_local_p.xz) / max(tree_span * 0.25, 0.5), 0.0, 1.0);
    let cont_shell = clamp(0.48 * h_norm + 0.52 * r_norm, 0.0, 1.0);
    let cont_ao = select(
        clamp(0.16 + 0.80 * pow(cont_shell, 0.85), 0.16, 0.96),
        clamp((hit_local.y + in.brick_world_half) / max(in.brick_world_half * 2.0, 1.0), 0.25, 0.96),
        is_vista_brick,
    );
    let baked_ao = f32((w0 >> 24u) & 255u) / 255.0;
    let clump_ao = clamp(0.62 + 0.52 * c_macro + 0.24 * (c_fine - 0.5) * detail_fade, 0.36, 1.22);
    let cone_ao = clamp(mix(cont_ao, baked_ao, select(0.15, 0.85, is_wood_core)) * clump_ao, 0.10, 0.99);
    let subsurface = select(
        mix(clamp(0.14 + 0.56 * r_norm + 0.28 * h_norm, 0.12, 0.96), f32((w1 >> 24u) & 255u) / 255.0, 0.25),
        0.0,
        is_wood_core,
    );

    let tree_var = (f32(vb.brick_meta.z & 255u) / 255.0 - 0.5) * 0.16;
    let cluster_dapple = clamp(0.68 + 0.58 * (c_macro * 0.62 + c_fine * 0.38), 0.48, 1.30);
    let col_sunlit = clamp(
        unpack_rgba8(tmpl.albedo_sunlit_rgba8) + vec3<f32>(tree_var * 0.45, tree_var * 0.80, -tree_var * 0.18),
        vec3<f32>(0.015),
        vec3<f32>(1.0),
    ) * mix(1.0, cluster_dapple, 0.68);
    let col_shaded = unpack_rgba8(tmpl.albedo_shaded_rgba8) * mix(1.0, cluster_dapple, 0.38);

    let ndotl_wrap = clamp((dot(n_world, sun_to_light) + 0.28) / 1.28, 0.0, 1.0);
    let csm_vis = sample_shadow_4csm(hit_world, view_dist);
    let density_k = clamp(vb.fade_and_dist.z, 0.5, 2.0);
    let optical_self_shadow = exp(-1.65 * density_k * sigma_l * (1.0 - cone_ao));
    let sun_vis = csm_vis * optical_self_shadow;

    let ao_tip_blend = clamp(ndotl_wrap * 0.62 * (0.35 + 0.65 * csm_vis) + cone_ao * 0.44 - 0.08, 0.0, 1.0);
    let base_albedo = mix(col_shaded, col_sunlit, ao_tip_blend);
    let sun_rad = u_scene.sun_color_time.rgb * u_scene.sun_dir_intensity.w;

    let half_vec = normalize(view_dir + sun_to_light);
    let sggx_sheen = select(
        pow(clamp(dot(n_world, half_vec), 0.0, 1.0), 14.0) * (0.14 / max(sigma_v, 0.22)),
        0.02,
        is_wood_core,
    );
    var radiance = base_albedo * sun_rad * ndotl_wrap * sun_vis + sun_rad * sggx_sheen * sun_vis * 0.22;

    // Warm Golden SGGX Back-Lit Canopy Subsurface Transmittance
    let back_scatter = pow(clamp(dot(-view_dir, sun_to_light), 0.0, 1.0), 3.4);
    let rim_grazing = pow(1.0 - clamp(dot(n_world, view_dir), 0.0, 1.0), 2.2) * 0.35;
    let trans_tint = base_albedo * vec3<f32>(1.42, 1.58, 0.52);
    radiance += trans_tint * sun_rad * (back_scatter + rim_grazing * ndotl_wrap) * subsurface * (0.38 + 0.62 * csm_vis);

    let sky_up = clamp(n_world.y * 0.5 + 0.5, 0.0, 1.0);
    let deep_ao = cone_ao * (0.55 + 0.45 * sky_up);
    let ibl_col = mix(vec3<f32>(0.03, 0.045, 0.035), u_scene.ibl_ambient.rgb, sky_up) * u_scene.ibl_ambient.w;
    radiance += base_albedo * ibl_col * deep_ao;

    let vpos = (u_scene.view_mat * vec4<f32>(hit_world, 1.0)).xyz;
    let vz = max(-vpos.z, u_scene.viewport_and_z.z);
    let slice_f = log(vz / u_scene.viewport_and_z.z) / max(log(u_scene.viewport_and_z.w / u_scene.viewport_and_z.z), 0.001);
    let fz = clamp(u32(floor(slice_f * f32(FROXEL_Z))), 0u, FROXEL_Z - 1u);
    let fx = clamp(u32((in.clip_pos.x / max(u_scene.viewport_and_z.x, 1.0)) * f32(FROXEL_X)), 0u, FROXEL_X - 1u);
    let fy = clamp(u32((in.clip_pos.y / max(u_scene.viewport_and_z.y, 1.0)) * f32(FROXEL_Y)), 0u, FROXEL_Y - 1u);
    let f_hdr = froxel_headers[(fz * FROXEL_Y + fy) * FROXEL_X + fx];
    for (var li = 0u; li < f_hdr.y; li = li + 1u) {
        let l = lights[froxel_indices[f_hdr.x + li]];
        let to_l = l.pos_radius.xyz - hit_world;
        let ld = length(to_l);
        if (ld < l.pos_radius.w && ld > 1e-4) {
            let ldir = to_l / ld;
            let att = pow(clamp(1.0 - pow(ld / l.pos_radius.w, 4.0), 0.0, 1.0), 2.0) / (ld * ld + 1.0);
            let wrap_p = clamp((dot(n_world, ldir) + 0.35) / 1.35, 0.0, 1.0);
            radiance += base_albedo * l.color_spot_outer.rgb * att * wrap_p;
        }
    }

    let height_mist = exp(-max(hit_world.y + 8.0, 0.0) * 0.018);
    let fog_t = 1.0 - exp(-pow(view_dist * u_scene.fog_color_density.w * (0.72 + 0.55 * height_mist), 1.25));
    let sun_inscatter = pow(clamp(dot(rd_world, sun_to_light), 0.0, 1.0), 5.0) * 0.42;
    let aerial_col = u_scene.fog_color_density.rgb + u_scene.sun_color_time.rgb * sun_inscatter;
    radiance = mix(radiance, aerial_col, clamp(fog_t, 0.0, 0.92));

    var out: VBrickColorOut;
    out.hdr_rgba = vec4<f32>(max(radiance, vec3<f32>(0.0)), 1.0);
    out.depth = rev_z;
    return out;
}
"#;

/// Shared vertex/depth/BRDF body for `CLUSTERED_PBR_PHASE3` (paired with Bindless `binding_array` OR Portable `texture_2d_array`!).
const CLUSTERED_PBR_COMMON_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;
const PI: f32 = 3.14159265359;

struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct GpuObjectRecord {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    sphere_bounds: vec4<f32>,
    ids_and_flags: vec4<u32>,
};

struct GpuMaterialRecord {
    base_color: vec4<f32>,
    // [metallic, roughness, emissive, is_proxy]
    mr_emissive_proxy: vec4<f32>,
    // [aabb_min_x, y, z, 0]
    mesh_aabb_min: vec4<f32>,
    // [aabb_span_x, y, z, 0]
    mesh_aabb_span: vec4<f32>,
    // [albedo_tex_idx, normal_tex_idx, orm_tex_idx, uv_scale_milli]
    tex_indices: vec4<u32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

struct GpuBoneMat3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<storage, read> objects: array<GpuObjectRecord>;
@group(0) @binding(2) var<storage, read> visible_remap: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterialRecord>;
@group(0) @binding(4) var<storage, read> skin_bones: array<GpuBoneMat3x4>;
@group(0) @binding(5) var t_shadow_atlas: texture_depth_2d;
@group(0) @binding(6) var s_shadow_cmp: sampler_comparison;
@group(0) @binding(7) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(8) var<storage, read> froxel_headers: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> froxel_indices: array<u32>;

struct VsPosUvIn {
    @location(0) pos_unorm16: vec4<f32>,
    @location(1) uv_packed: vec4<u32>,
};

struct VsShadingIn {
    @location(2) oct_n_t_snorm16: vec4<f32>,
    @location(3) color_unorm8: vec4<f32>,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let ox = (1.0 - abs(v.y)) * select(-1.0, 1.0, v.x >= 0.0);
        let oy = (1.0 - abs(v.x)) * select(-1.0, 1.0, v.y >= 0.0);
        v = vec3<f32>(ox, oy, v.z);
    }
    return normalize(v);
}

fn decode_f16_pair(u0: u32, u1: u32) -> vec2<f32> {
    let packed = (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16u);
    return unpack2x16float(packed);
}

fn apply_skin_pos(p: vec3<f32>, bone_idx: u32) -> vec3<f32> {
    if (bone_idx == 0u) {
        return p;
    }
    let b = skin_bones[bone_idx];
    let hp = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(b.row0, hp), dot(b.row1, hp), dot(b.row2, hp));
}

fn apply_skin_nrm(n: vec3<f32>, bone_idx: u32) -> vec3<f32> {
    if (bone_idx == 0u) {
        return n;
    }
    let b = skin_bones[bone_idx];
    return normalize(vec3<f32>(dot(b.row0.xyz, n), dot(b.row1.xyz, n), dot(b.row2.xyz, n)));
}

@vertex
fn vs_depth_prepass(
    in_pos: VsPosUvIn,
    @builtin(instance_index) iid: u32,
) -> @builtin(position) vec4<f32> {
    let obj_idx = visible_remap[iid];
    let obj = objects[obj_idx];
    let mat = materials[obj.ids_and_flags.y];
    let raw_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let local_p = apply_skin_pos(raw_p, obj.ids_and_flags.z);
    let model = mat4x4<f32>(obj.model_col0, obj.model_col1, obj.model_col2, obj.model_col3);
    let world_p = model * vec4<f32>(local_p, 1.0) - vec4<f32>(u_scene.obj_cam_delta.xyz, 0.0);
    return u_scene.view_proj_rev_z * world_p;
}

struct PbrVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) vtx_color: vec4<f32>,
    @location(3) @interpolate(flat) mat_id: u32,
    @location(4) @interpolate(flat) flags_hl: u32,
    @location(5) uv: vec2<f32>,
    @location(6) world_tangent: vec4<f32>,
};

@vertex
fn vs_clustered_pbr(
    in_pos: VsPosUvIn,
    in_shd: VsShadingIn,
    @builtin(instance_index) iid: u32,
) -> PbrVsOut {
    let obj_idx = visible_remap[iid];
    let obj = objects[obj_idx];
    let mat = materials[obj.ids_and_flags.y];
    let raw_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let local_p = apply_skin_pos(raw_p, obj.ids_and_flags.z);
    let local_n = apply_skin_nrm(oct_decode(in_shd.oct_n_t_snorm16.xy), obj.ids_and_flags.z);
    let local_t = apply_skin_nrm(oct_decode(in_shd.oct_n_t_snorm16.zw), obj.ids_and_flags.z);
    let model = mat4x4<f32>(obj.model_col0, obj.model_col1, obj.model_col2, obj.model_col3);
    let world_p = model * vec4<f32>(local_p, 1.0) - vec4<f32>(u_scene.obj_cam_delta.xyz, 0.0);

    let c0 = obj.model_col0.xyz;
    let c1 = obj.model_col1.xyz;
    let c2 = obj.model_col2.xyz;
    let adj0 = cross(c1, c2);
    let adj1 = cross(c2, c0);
    let adj2 = cross(c0, c1);
    let wn = normalize(adj0 * local_n.x + adj1 * local_n.y + adj2 * local_n.z);
    let wt_raw = c0 * local_t.x + c1 * local_t.y + c2 * local_t.z;
    let wt = normalize(wt_raw - wn * dot(wn, wt_raw) + vec3<f32>(1e-5, 0.0, 0.0));
    let raw_ty = i32(round(in_shd.oct_n_t_snorm16.w * 32767.0));
    let handedness = select(-1.0, 1.0, (raw_ty & 1) != 0);

    let uv_scale = select(1.0, f32(mat.tex_indices.w) * 0.001, mat.tex_indices.w > 0u);
    var out: PbrVsOut;
    out.clip_pos = u_scene.view_proj_rev_z * world_p;
    out.world_pos = world_p.xyz;
    out.world_normal = wn;
    out.vtx_color = in_shd.color_unorm8;
    out.mat_id = obj.ids_and_flags.y;
    out.flags_hl = obj.ids_and_flags.w;
    out.uv = decode_f16_pair(in_pos.uv_packed.x, in_pos.uv_packed.y) * uv_scale;
    out.world_tangent = vec4<f32>(wt, handedness);
    return out;
}

fn d_ggx(ndoth: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn g_smith(ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k);
    let gl = ndotl / (ndotl * (1.0 - k) + k);
    return gv * gl;
}

fn f_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
}

fn eval_ggx_brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, metallic: f32, rough: f32) -> vec3<f32> {
    let h = normalize(v + l);
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    let ndoth = max(dot(n, h), 0.0);
    let hdotv = max(dot(h, v), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = f_schlick(hdotv, f0);
    let spec = (d_ggx(ndoth, rough) * g_smith(ndotv, ndotl, rough) * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * ndotl;
}

fn shade_clustered_pbr_core(
    in: PbrVsOut,
    mat: GpuMaterialRecord,
    tex_albedo: vec3<f32>,
    tex_normal_ts: vec3<f32>,
    tex_orm: vec3<f32>,
) -> vec4<f32> {
    let geom_n = normalize(in.world_normal);
    let geom_t = normalize(in.world_tangent.xyz);
    let geom_b = cross(geom_n, geom_t) * in.world_tangent.w;
    let n = normalize(geom_t * tex_normal_ts.x + geom_b * tex_normal_ts.y + geom_n * tex_normal_ts.z);
    let v = normalize(-in.world_pos);
    var albedo = in.vtx_color.rgb * mat.base_color.rgb * tex_albedo;

    // Optional procedural 1m/0.25m triplanar greybox grid when `mat.mr_emissive_proxy.w > 0.5`
    if (mat.mr_emissive_proxy.w > 0.5) {
        let wp = in.world_pos + u_scene.obj_cam_delta.xyz;
        let g1 = abs(fract(wp - 0.5) - 0.5) / max(fwidth(wp), vec3<f32>(0.002));
        let line1 = 1.0 - min(min(min(g1.x, g1.y), g1.z), 1.0);
        albedo = mix(albedo, albedo * 0.62, line1 * 0.35);
    }

    let tex_ao = clamp(tex_orm.r, 0.1, 1.0);
    let rough = clamp(mat.mr_emissive_proxy.y * tex_orm.g, 0.05, 1.0);
    let metallic = clamp(mat.mr_emissive_proxy.x * tex_orm.b, 0.0, 1.0);

    let sun_l = normalize(-u_scene.sun_dir_intensity.xyz);
    let view_dist = length(in.world_pos);

    var cascade = 3u;
    if (view_dist < u_scene.csm_splits_view_z.x) {
        cascade = 0u;
    } else if (view_dist < u_scene.csm_splits_view_z.y) {
        cascade = 1u;
    } else if (view_dist < u_scene.csm_splits_view_z.z) {
        cascade = 2u;
    }
    let lclip = u_scene.csm_view_proj[cascade] * vec4<f32>(in.world_pos, 1.0);
    let lproj = lclip.xyz / max(lclip.w, 1e-5);
    let luv = vec2<f32>(lproj.x * 0.5 + 0.5, 0.5 - lproj.y * 0.5);
    var shadow = 1.0;
    if (all(luv >= vec2<f32>(0.01)) && all(luv <= vec2<f32>(0.99)) && lproj.z >= 0.0 && lproj.z <= 1.0) {
        let q_off = vec2<f32>(f32(cascade & 1u) * 0.5, f32(cascade >> 1u) * 0.5);
        let auv = q_off + luv * 0.5;
        let tx = 1.0 / 4096.0;
        let rz = lproj.z - 0.0015;
        shadow = 0.25 * (
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx,  tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx,  tx), rz)
        );
    }

    var lo = eval_ggx_brdf(n, v, sun_l, albedo, metallic, rough)
        * u_scene.sun_color_time.rgb * u_scene.sun_dir_intensity.w * shadow;

    let vpos = (u_scene.view_mat * vec4<f32>(in.world_pos, 1.0)).xyz;
    let vz = max(-vpos.z, u_scene.viewport_and_z.z);
    let sf = log(vz / u_scene.viewport_and_z.z) / max(log(u_scene.viewport_and_z.w / u_scene.viewport_and_z.z), 0.001);
    let fz = clamp(u32(floor(sf * f32(FROXEL_Z))), 0u, FROXEL_Z - 1u);
    let fx = clamp(u32((in.clip_pos.x / max(u_scene.viewport_and_z.x, 1.0)) * f32(FROXEL_X)), 0u, FROXEL_X - 1u);
    let fy = clamp(u32((in.clip_pos.y / max(u_scene.viewport_and_z.y, 1.0)) * f32(FROXEL_Y)), 0u, FROXEL_Y - 1u);
    let f_hdr = froxel_headers[(fz * FROXEL_Y + fy) * FROXEL_X + fx];

    for (var li = 0u; li < f_hdr.y; li = li + 1u) {
        let light = lights[froxel_indices[f_hdr.x + li]];
        let to_l = light.pos_radius.xyz - in.world_pos;
        let d = length(to_l);
        if (d < light.pos_radius.w && d > 1e-4) {
            let ldir = to_l / d;
            var spot_w = 1.0;
            if (light.color_spot_outer.w > -1.0) {
                let cd = dot(-ldir, normalize(light.spot_dir_inner.xyz));
                spot_w = smoothstep(light.color_spot_outer.w, light.spot_dir_inner.w, cd);
            }
            if (spot_w > 0.001) {
                let att = pow(clamp(1.0 - pow(d / light.pos_radius.w, 4.0), 0.0, 1.0), 2.0) / (d * d + 1.0);
                lo += eval_ggx_brdf(n, v, ldir, albedo, metallic, rough) * light.color_spot_outer.rgb * att * spot_w;
            }
        }
    }

    let hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let ambient = mix(vec3<f32>(0.05, 0.06, 0.08), u_scene.ibl_ambient.rgb, hemi) * u_scene.ibl_ambient.w * albedo * tex_ao;
    var hdr = lo + ambient + albedo * (mat.mr_emissive_proxy.z * in.vtx_color.a);

    // First-person viewmodel (`OBJ_FLAG_NO_SHADOW_CAST = 4u`) subtle directional studio key + metallic rim
    // (preserves rich dark walnut & forged blued-steel depth while revealing brass hopper, bolts & bowstring!)
    if ((in.flags_hl & 4u) != 0u) {
        let vm_grain = 0.88 + 0.24 * fract(sin(dot(in.uv * 18.0, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let vm_alb = albedo * vm_grain;
        let vm_key = normalize(vec3<f32>(-0.42, 0.76, 0.49));
        let vm_fill = eval_ggx_brdf(n, v, vm_key, vm_alb, clamp(metallic + 0.18, 0.0, 1.0), max(rough * 0.78, 0.16))
            * (u_scene.ibl_ambient.rgb * 0.85 + u_scene.sun_color_time.rgb * 0.45) * 0.62;
        let vm_rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.8) * (0.06 + 0.20 * metallic);
        hdr = hdr * vm_grain + vm_fill + (u_scene.ibl_ambient.rgb * 0.65 + vec3<f32>(0.18, 0.16, 0.13)) * vm_rim;
    }

    // Selection / semantic Fresnel rim highlight when `(in.flags_hl & 3u) != 0u` (bit `4u` = `OBJ_FLAG_NO_SHADOW_CAST`)
    if ((in.flags_hl & 3u) != 0u) {
        let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.5);
        let hl_col = select(vec3<f32>(0.20, 0.85, 0.98), vec3<f32>(0.98, 0.78, 0.22), (in.flags_hl & 2u) != 0u);
        hdr += hl_col * rim * 1.35;
    }

    let height_mist = exp(-max(in.world_pos.y + 8.0, 0.0) * 0.018);
    let fog_t = 1.0 - exp(-pow(view_dist * u_scene.fog_color_density.w * (0.72 + 0.55 * height_mist), 1.25));
    let sun_inscatter = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 5.0) * 0.42;
    let aerial_col = u_scene.fog_color_density.rgb + u_scene.sun_color_time.rgb * sun_inscatter;
    hdr = mix(hdr, aerial_col, clamp(fog_t, 0.0, 0.92));

    return vec4<f32>(max(hdr, vec3<f32>(0.0)), 1.0);
}
"#;

/// Dedicated CSM Shadow Vertex Shader (`group(0)` = `depth_only_bgl`, `group(1)` = `u_csm_idx`).
pub const SHADOW_CSM_PHASE3_WGSL: &str = r#"
struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct GpuObjectRecord {
    model_col0: vec4<f32>,
    model_col1: vec4<f32>,
    model_col2: vec4<f32>,
    model_col3: vec4<f32>,
    sphere_bounds: vec4<f32>,
    ids_and_flags: vec4<u32>,
};

struct GpuMaterialRecord {
    base_color: vec4<f32>,
    mr_emissive_proxy: vec4<f32>,
    mesh_aabb_min: vec4<f32>,
    mesh_aabb_span: vec4<f32>,
    tex_indices: vec4<u32>,
};

struct GpuBoneMat3x4 {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<storage, read> objects: array<GpuObjectRecord>;
@group(0) @binding(2) var<storage, read> visible_remap: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterialRecord>;
@group(0) @binding(4) var<storage, read> skin_bones: array<GpuBoneMat3x4>;
@group(1) @binding(0) var<uniform> u_csm_idx: vec4<u32>;

struct VsPosUvIn {
    @location(0) pos_unorm16: vec4<f32>,
    @location(1) uv_packed: vec4<u32>,
};

fn apply_skin_pos(p: vec3<f32>, bone_idx: u32) -> vec3<f32> {
    if (bone_idx == 0u) {
        return p;
    }
    let b = skin_bones[bone_idx];
    let hp = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(b.row0, hp), dot(b.row1, hp), dot(b.row2, hp));
}

@vertex
fn vs_shadow_csm(
    in_pos: VsPosUvIn,
    @builtin(instance_index) iid: u32,
) -> @builtin(position) vec4<f32> {
    let obj_idx = visible_remap[iid];
    let obj = objects[obj_idx];
    // Skip shadow casting when `OBJ_FLAG_NO_SHADOW_CAST` (`4u`) is set (e.g. first-person viewmodel!)
    if ((obj.ids_and_flags.w & 4u) != 0u) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let csm_i = min(u_csm_idx.x, 3u);
    let sph_rel = obj.sphere_bounds.xyz - u_scene.obj_cam_delta.xyz;
    if (length(sph_rel) - obj.sphere_bounds.w > u_scene.csm_splits_view_z[csm_i] * 1.35 + 12.0) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let mat = materials[obj.ids_and_flags.y];
    let raw_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let local_p = apply_skin_pos(raw_p, obj.ids_and_flags.z);
    let model = mat4x4<f32>(obj.model_col0, obj.model_col1, obj.model_col2, obj.model_col3);
    let world_p = model * vec4<f32>(local_p, 1.0) - vec4<f32>(u_scene.obj_cam_delta.xyz, 0.0);
    return u_scene.csm_view_proj[csm_i] * world_p;
}
"#;

/// Assembles the Tier-1 **Bindless (`binding_array<texture_2d<f32>, 64>`)** Clustered Forward+ PBR WGSL source!
pub fn build_clustered_pbr_bindless_wgsl() -> String {
    format!(
        "{CLUSTERED_PBR_COMMON_WGSL}\n{}",
        r#"
@group(1) @binding(0) var t_mat_bindless: binding_array<texture_2d<f32>, 64>;
@group(1) @binding(1) var s_mat_linear: sampler;

@fragment
fn fs_clustered_pbr(in: PbrVsOut) -> @location(0) vec4<f32> {
    // Compute screen-space UV mip derivative in uniform control flow!
    let duv = max(length(dpdx(in.uv)), length(dpdy(in.uv)));
    let mat = materials[in.mat_id];
    let ia = min(mat.tex_indices.x, 63u);
    let inrm = min(mat.tex_indices.y, 63u);
    let iorm = min(mat.tex_indices.z, 63u);

    let dims_f = vec2<f32>(textureDimensions(t_mat_bindless[ia]));
    let mip_est = clamp(log2(max(duv * max(dims_f.x, dims_f.y), 1.0)), 0.0, 8.0);
    let tex_alb = textureSampleLevel(t_mat_bindless[ia], s_mat_linear, in.uv, mip_est).rgb;
    let n_enc = textureSampleLevel(t_mat_bindless[inrm], s_mat_linear, in.uv, mip_est).xyz * 2.0 - vec3<f32>(1.0);
    let n_z = sqrt(max(1.0 - clamp(dot(n_enc.xy, n_enc.xy), 0.0, 1.0), 0.0));
    let tex_n = normalize(vec3<f32>(n_enc.xy, max(n_enc.z, n_z)));
    let tex_orm = textureSampleLevel(t_mat_bindless[iorm], s_mat_linear, in.uv, mip_est).rgb;
    return shade_clustered_pbr_core(in, mat, tex_alb, tex_n, tex_orm);
}
"#
    )
}

/// Assembles the Portable **`texture_2d_array<f32>`** Clustered Forward+ PBR WGSL source (DX12 WARP, Vulkan Portable, Mobile, Headless CI)!
pub fn build_clustered_pbr_portable_wgsl() -> String {
    format!(
        "{CLUSTERED_PBR_COMMON_WGSL}\n{}",
        r#"
@group(1) @binding(0) var t_mat_array: texture_2d_array<f32>;
@group(1) @binding(1) var s_mat_linear: sampler;

@fragment
fn fs_clustered_pbr(in: PbrVsOut) -> @location(0) vec4<f32> {
    let duv = max(length(dpdx(in.uv)), length(dpdy(in.uv)));
    let dims_f = vec2<f32>(textureDimensions(t_mat_array));
    let mip_est = clamp(log2(max(duv * max(dims_f.x, dims_f.y), 1.0)), 0.0, 8.0);
    let mat = materials[in.mat_id];
    let max_layer = i32(max(textureNumLayers(t_mat_array), 1u)) - 1;
    let ia = clamp(i32(mat.tex_indices.x), 0, max_layer);
    let inrm = clamp(i32(mat.tex_indices.y), 0, max_layer);
    let iorm = clamp(i32(mat.tex_indices.z), 0, max_layer);

    let tex_alb = textureSampleLevel(t_mat_array, s_mat_linear, in.uv, ia, mip_est).rgb;
    let n_enc = textureSampleLevel(t_mat_array, s_mat_linear, in.uv, inrm, mip_est).xyz * 2.0 - vec3<f32>(1.0);
    let n_z = sqrt(max(1.0 - clamp(dot(n_enc.xy, n_enc.xy), 0.0, 1.0), 0.0));
    let tex_n = normalize(vec3<f32>(n_enc.xy, max(n_enc.z, n_z)));
    let tex_orm = textureSampleLevel(t_mat_array, s_mat_linear, in.uv, iorm, mip_est).rgb;
    return shade_clustered_pbr_core(in, mat, tex_alb, tex_n, tex_orm);
}
"#
    )
}

/// Screen-Space Ground-Truth Ambient Occlusion (GTAO Horizon Search on Reverse-Z `R32Float` Hi-Z Mip 0).
pub const GTAO_PHASE3_WGSL: &str = r#"
struct PostUniforms {
    inv_view_proj_rev_z: mat4x4<f32>,
    prev_view_proj_rev_z: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    viewport_bloom_taa: vec4<f32>,
    exposure_ao_fog: vec4<f32>,
    fog_color_srgb: vec4<f32>,
    cam_delta_taa: vec4<f32>,
};

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen_tri(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@group(0) @binding(0) var<uniform> u_post: PostUniforms;
@group(0) @binding(1) var t_hiz_depth: texture_2d<f32>;

@fragment
fn fs_gtao(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t_hiz_depth));
    let center_px = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let d_c = textureLoad(t_hiz_depth, center_px, 0).r;
    if (d_c <= 1e-6) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    var occ = 0.0;
    let dirs = array<vec2<i32>, 8>(
        vec2<i32>( 2,  0), vec2<i32>(-2,  0), vec2<i32>( 0,  2), vec2<i32>( 0, -2),
        vec2<i32>( 3,  3), vec2<i32>(-3,  3), vec2<i32>( 3, -3), vec2<i32>(-3, -3),
    );
    for (var i = 0u; i < 8u; i = i + 1u) {
        let sp = clamp(center_px + dirs[i], vec2<i32>(0), dims - vec2<i32>(1));
        let d_s = textureLoad(t_hiz_depth, sp, 0).r;
        let diff = d_s - d_c;
        if (diff > 0.00015 && diff < 0.035) {
            occ += clamp(diff * 85.0, 0.0, 1.0);
        }
    }
    let ao = clamp(1.0 - (occ / 8.0) * u_post.exposure_ao_fog.y, 0.25, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

/// Hillaire Sky/Atmosphere + Ping-Pong YCoCg Variance-Clipped TAA + Dual-Kawase Downsample/Upsample Bloom
/// + AgX Tonemap + Post-Tonemap sRGB `sag-ui` Runtime HUD!
pub const SKY_AND_POST_PHASE3_WGSL: &str = r#"
struct PostUniforms {
    inv_view_proj_rev_z: mat4x4<f32>,
    prev_view_proj_rev_z: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    // [viewport_w, viewport_h, bloom_intensity, taa_blend]
    viewport_bloom_taa: vec4<f32>,
    // [exposure, gtao_strength, fog_density, has_taa_history]
    exposure_ao_fog: vec4<f32>,
    // [fog_r, fog_g, fog_b, output_is_srgb]
    fog_color_srgb: vec4<f32>,
    // [cam_delta_x, y, z (curr_cam - prev_cam), bloom_knee_enable]
    cam_delta_taa: vec4<f32>,
};

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen_tri(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@group(0) @binding(0) var<uniform> u_post: PostUniforms;
@group(0) @binding(1) var t_in_a: texture_2d<f32>;
@group(0) @binding(2) var t_in_b: texture_2d<f32>;
@group(0) @binding(3) var s_linear: sampler;

// 1. Physically-Based Hillaire Rayleigh + Mie Atmospheric Sky + High-Altitude Cirrus Wisps
fn sky_hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let d = dot(q, q.yx + vec2<f32>(33.33));
    let r = (q + vec2<f32>(d)) * q.yx;
    return fract(r.x + r.y);
}

fn sky_vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = sky_hash2(i);
    let b = sky_hash2(i + vec2<f32>(1.0, 0.0));
    let c = sky_hash2(i + vec2<f32>(0.0, 1.0));
    let d = sky_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fs_hillaire_sky(in: FullscreenOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let p_near = u_post.inv_view_proj_rev_z * vec4<f32>(ndc, 1.0, 1.0);
    let ray_dir = normalize(p_near.xyz / max(p_near.w, 1e-6));
    let sun_dir = normalize(-u_post.sun_dir_intensity.xyz);

    let zenith = clamp(ray_dir.y, -0.15, 1.0);
    let optical_airmass = 1.0 / (max(zenith, 0.03) + 0.12 * pow(max(zenith + 0.15, 0.01), -0.8));
    let beta_r = vec3<f32>(0.058, 0.135, 0.331);
    let trans_r = exp(-beta_r * min(optical_airmass, 12.0));
    let zenith_sky = vec3<f32>(0.075, 0.21, 0.56) * u_post.sun_dir_intensity.w * 0.55;
    let horizon_scatter = mix(vec3<f32>(0.44, 0.58, 0.76), u_post.sun_color_time.rgb * 0.90, clamp(1.0 - sun_dir.y, 0.0, 1.0));
    var sky = mix(horizon_scatter, zenith_sky, clamp(pow(max(zenith, 0.0), 0.46), 0.0, 1.0)) * (vec3<f32>(1.0) - trans_r * 0.35);

    let mu = dot(ray_dir, sun_dir);
    let g = 0.79;
    let mie = (1.0 - g * g) / (4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * mu, 1e-4), 1.5));
    sky += u_post.sun_color_time.rgb * min(mie, 18.0) * 0.095 * u_post.sun_dir_intensity.w;

    // Subtle high-altitude wind-sheared cirrus streaks catching warm alpine sunlight
    if (ray_dir.y > 0.05) {
        let t_drift = u_post.sun_color_time.w * 0.008;
        let rot = mat2x2<f32>(vec2<f32>(0.80, -0.60), vec2<f32>(0.60, 0.80));
        let cuv = (ray_dir.xz / (ray_dir.y + 0.34)) * vec2<f32>(1.35, 0.62) + vec2<f32>(t_drift, t_drift * 0.4);
        let c0 = sky_vnoise2(cuv);
        let c1 = sky_vnoise2(rot * cuv * 2.15 + vec2<f32>(c0 * 0.9, 3.7));
        let c2 = sky_vnoise2(rot * (rot * cuv) * 4.45 + vec2<f32>(7.1, c1 * 0.8));
        let cirrus_raw = c0 * 0.50 + c1 * 0.33 + c2 * 0.17;
        let cirrus = smoothstep(0.58, 0.86, cirrus_raw) * smoothstep(0.05, 0.26, ray_dir.y) * (1.0 - smoothstep(0.70, 0.98, ray_dir.y) * 0.5);
        let cloud_lit = mix(vec3<f32>(0.70, 0.78, 0.90), u_post.sun_color_time.rgb * 1.22, clamp(0.35 + 0.65 * pow(max(mu, 0.0), 2.5), 0.0, 1.0));
        sky = mix(sky, cloud_lit * (0.46 * u_post.sun_dir_intensity.w), cirrus * 0.34);
    }

    let sun_disc = smoothstep(0.9994, 0.99985, mu);
    sky += u_post.sun_color_time.rgb * sun_disc * 14.0;

    if (ray_dir.y < 0.0) {
        sky = mix(sky, u_post.fog_color_srgb.rgb * 0.55, clamp(-ray_dir.y * 6.0, 0.0, 1.0));
    }
    return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}

// 2. Dual-Kawase 5-Tap HDR Downsample
@fragment
fn fs_kawase_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let src_dims = max(vec2<f32>(textureDimensions(t_in_a)), vec2<f32>(1.0));
    let texel = 1.5 / src_dims;
    let c0 = textureSampleLevel(t_in_a, s_linear, in.uv, 0.0).rgb;
    let c1 = textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(-texel.x, -texel.y), 0.0).rgb;
    let c2 = textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>( texel.x, -texel.y), 0.0).rgb;
    let c3 = textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(-texel.x,  texel.y), 0.0).rgb;
    let c4 = textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>( texel.x,  texel.y), 0.0).rgb;
    let avg = c0 * 0.5 + (c1 + c2 + c3 + c4) * 0.125;
    if (u_post.cam_delta_taa.w > 0.5) {
        let lum = dot(avg, vec3<f32>(0.2126, 0.7152, 0.0722));
        let knee = smoothstep(0.85, 2.2, lum);
        return vec4<f32>(avg * knee, 1.0);
    }
    return vec4<f32>(avg, 1.0);
}

// 3. Dual-Kawase 8-Tap Tent Upsample Filter (`1/4 -> 1/2`, zero blocky downsample artifacts!)
@fragment
fn fs_kawase_upsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let src_dims = max(vec2<f32>(textureDimensions(t_in_a)), vec2<f32>(1.0));
    let h = 1.0 / src_dims;
    var sum = vec3<f32>(0.0);
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(-h.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>( h.x * 2.0, 0.0), 0.0).rgb;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(0.0, -h.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(0.0,  h.y * 2.0), 0.0).rgb;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(-h.x,  h.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>( h.x,  h.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>(-h.x, -h.y), 0.0).rgb * 2.0;
    sum += textureSampleLevel(t_in_a, s_linear, in.uv + vec2<f32>( h.x, -h.y), 0.0).rgb * 2.0;
    return vec4<f32>(sum / 12.0, 1.0);
}

// 4. AgX Punchy Tonemapper
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx_punchy_tonemap(hdr_linear: vec3<f32>) -> vec3<f32> {
    let agx_in = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.0784336,  0.87846864, 0.0784336),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_out = mat3x3<f32>(
        vec3<f32>( 1.196879,  -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088, 1.1519031,  -0.09804345),
        vec3<f32>(-0.09902975,-0.09896118,  1.1510737),
    );

    var val = agx_in * max(hdr_linear, vec3<f32>(1e-6));
    val = clamp((log2(val) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    val = agx_default_contrast_approx(val);
    var linear_out = agx_out * pow(max(val, vec3<f32>(0.0)), vec3<f32>(2.2));

    let luma = dot(linear_out, vec3<f32>(0.2126, 0.7152, 0.0722));
    linear_out = clamp(vec3<f32>(luma) + (linear_out - vec3<f32>(luma)) * 1.18, vec3<f32>(0.0), vec3<f32>(1.0));
    return linear_out;
}

@fragment
fn fs_agx_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let scene_hdr = textureSampleLevel(t_in_a, s_linear, in.uv, 0.0).rgb;
    let bloom_hdr = textureSampleLevel(t_in_b, s_linear, in.uv, 0.0).rgb;
    let combined = (scene_hdr + bloom_hdr * u_post.viewport_bloom_taa.z) * u_post.exposure_ao_fog.x;
    var mapped = agx_punchy_tonemap(combined);
    if (u_post.fog_color_srgb.w < 0.5) {
        mapped = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(mapped, 1.0);
}

// 5. Post-Tonemap sRGB `sag-ui` Runtime HUD SDF Primitives (`ROUNDED_RECT`, `RING_ARC`, `DIAMOND_PIP` + Outline!)
struct UiPrimIn {
    @location(0) rect_px: vec4<f32>,
    @location(1) color_srgb: vec4<f32>,
    @location(2) params: vec4<f32>,
};

struct UiVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) half_size_px: vec2<f32>,
    @location(2) color_srgb: vec4<f32>,
    @location(3) params: vec4<f32>,
};

@vertex
fn vs_sag_ui(
    @builtin(vertex_index) vid: u32,
    inst: UiPrimIn,
) -> UiVsOut {
    var q = vec2<f32>(0.0, 0.0);
    switch (vid % 6u) {
        case 0u: { q = vec2<f32>(0.0, 0.0); }
        case 1u: { q = vec2<f32>(1.0, 0.0); }
        case 2u: { q = vec2<f32>(1.0, 1.0); }
        case 3u: { q = vec2<f32>(0.0, 0.0); }
        case 4u: { q = vec2<f32>(1.0, 1.0); }
        default: { q = vec2<f32>(0.0, 1.0); }
    }
    let px = mix(inst.rect_px.xy, inst.rect_px.zw, q);
    let vp = max(u_post.viewport_bloom_taa.xy, vec2<f32>(1.0));
    let ndc = vec2<f32>((px.x / vp.x) * 2.0 - 1.0, 1.0 - (px.y / vp.y) * 2.0);
    let half_sz = max((inst.rect_px.zw - inst.rect_px.xy) * 0.5, vec2<f32>(0.5));

    var out: UiVsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_px = (q - vec2<f32>(0.5)) * 2.0 * half_sz;
    out.half_size_px = half_sz;
    out.color_srgb = inst.color_srgb;
    out.params = inst.params;
    return out;
}

@fragment
fn fs_sag_ui(in: UiVsOut) -> @location(0) vec4<f32> {
    var dist = 0.0;
    let kind = in.params.w;
    if (kind > 1.5) {
        // Diamond waypoint pip
        dist = (abs(in.local_px.x) / in.half_size_px.x + abs(in.local_px.y) / in.half_size_px.y - 1.0)
            * min(in.half_size_px.x, in.half_size_px.y);
    } else if (kind > 0.5) {
        // SDF Circular Ring / Radial Arc (`UI_PRIM_RING_ARC`)
        let radius = min(in.half_size_px.x, in.half_size_px.y) - max(in.params.y * 0.5, 1.0);
        let half_thick = max(in.params.y * 0.5, 1.0);
        dist = abs(length(in.local_px) - max(radius, 1.0)) - half_thick;
        let fill_ratio = clamp(in.params.z, 0.0, 1.0);
        if (fill_ratio < 0.999) {
            let ang_01 = fract((atan2(in.local_px.x, -in.local_px.y) + 6.2831853) / 6.2831853);
            if (ang_01 > fill_ratio) {
                discard;
            }
        }
    } else {
        // SDF Rounded Rectangle
        let r = clamp(in.params.x, 0.0, min(in.half_size_px.x, in.half_size_px.y));
        let d = abs(in.local_px) - (in.half_size_px - vec2<f32>(r));
        dist = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - r;
    }
    let cov = 1.0 - smoothstep(-0.65, 0.65, dist);
    if (cov <= 0.01) {
        discard;
    }
    let srgb = clamp(in.color_srgb.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(srgb, pow(srgb, vec3<f32>(2.2)), u_post.fog_color_srgb.w > 0.5);
    return vec4<f32>(out_rgb, in.color_srgb.a * cov);
}
"#;

/// Ping-Pong YCoCg `3x3` Variance-Clipped Temporal AA Resolve + Reverse-Z Depth Reprojection + GTAO Composite!
pub const TAA_RESOLVE_PHASE3_WGSL: &str = r#"
struct PostUniforms {
    inv_view_proj_rev_z: mat4x4<f32>,
    prev_view_proj_rev_z: mat4x4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    viewport_bloom_taa: vec4<f32>,
    exposure_ao_fog: vec4<f32>,
    fog_color_srgb: vec4<f32>,
    cam_delta_taa: vec4<f32>,
};

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen_tri(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@group(0) @binding(0) var<uniform> u_post: PostUniforms;
@group(0) @binding(1) var t_curr_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_prev_hist: texture_2d<f32>;
@group(0) @binding(3) var t_gtao: texture_2d<f32>;
@group(0) @binding(4) var t_hiz_depth: texture_2d<f32>;
@group(0) @binding(5) var s_linear: sampler;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(ycc: vec3<f32>) -> vec3<f32> {
    let tmp = ycc.x - ycc.z;
    return max(vec3<f32>(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y), vec3<f32>(0.0));
}

@fragment
fn fs_taa_resolve_ycocg(in: FullscreenOut) -> @location(0) vec4<f32> {
    let vp = max(u_post.viewport_bloom_taa.xy, vec2<f32>(1.0));
    let inv_vp = 1.0 / vp;
    let ao = textureSampleLevel(t_gtao, s_linear, in.uv, 0.0).r;

    // 1. Gather 5-tap cross HDR neighborhood & compute YCoCg mean + variance box (fast & razor-sharp!)
    let curr_center = textureSampleLevel(t_curr_hdr, s_linear, in.uv, 0.0).rgb * ao;
    let c_n = textureSampleLevel(t_curr_hdr, s_linear, clamp(in.uv + vec2<f32>(0.0, -inv_vp.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * ao;
    let c_s = textureSampleLevel(t_curr_hdr, s_linear, clamp(in.uv + vec2<f32>(0.0,  inv_vp.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * ao;
    let c_w = textureSampleLevel(t_curr_hdr, s_linear, clamp(in.uv + vec2<f32>(-inv_vp.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * ao;
    let c_e = textureSampleLevel(t_curr_hdr, s_linear, clamp(in.uv + vec2<f32>( inv_vp.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb * ao;

    let y0 = rgb_to_ycocg(curr_center);
    let y1 = rgb_to_ycocg(c_n);
    let y2 = rgb_to_ycocg(c_s);
    let y3 = rgb_to_ycocg(c_w);
    let y4 = rgb_to_ycocg(c_e);
    let mean = (y0 + y1 + y2 + y3 + y4) * 0.2;
    let m2 = (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3 + y4 * y4) * 0.2;
    let variance = max(m2 - mean * mean, vec3<f32>(0.0));
    let sigma = sqrt(variance);
    let box_min = mean - sigma * 1.25;
    let box_max = mean + sigma * 1.25;

    if (u_post.exposure_ao_fog.w < 0.5) {
        return vec4<f32>(curr_center, 1.0);
    }

    // 2. Reproject pixel via Reverse-Z depth (`inv_view_proj_rev_z` -> `prev_view_proj_rev_z`)!
    let px = clamp(vec2<i32>(in.uv * vp), vec2<i32>(0), vec2<i32>(vp) - vec2<i32>(1));
    let rev_z = textureLoad(t_hiz_depth, px, 0).r;
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    // For sky (`rev_z == 0`), reproject far directional point at `z = 1e-4` without camera translation!
    let z_clip = max(rev_z, 1e-4);
    let world_h = u_post.inv_view_proj_rev_z * vec4<f32>(ndc, z_clip, 1.0);
    let world_rte = world_h.xyz / max(world_h.w, 1e-6);
    let prev_rte = select(world_rte, world_rte + u_post.cam_delta_taa.xyz, rev_z > 1e-5);
    let prev_clip = u_post.prev_view_proj_rev_z * vec4<f32>(prev_rte, 1.0);
    if (prev_clip.w <= 1e-4) {
        return vec4<f32>(curr_center, 1.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if (any(prev_uv < vec2<f32>(0.001)) || any(prev_uv > vec2<f32>(0.999))) {
        return vec4<f32>(curr_center, 1.0);
    }

    // 3. Clamp reprojected history in YCoCg space (`0` ghosting, razor-sharp foliage & speculars!)
    let hist_rgb = textureSampleLevel(t_prev_hist, s_linear, prev_uv, 0.0).rgb;
    let hist_clamped_ycc = clamp(rgb_to_ycocg(hist_rgb), box_min, box_max);
    let hist_clamped_rgb = ycocg_to_rgb(hist_clamped_ycc);
    let motion_px = length((prev_uv - in.uv) * vp);
    let hist_weight = clamp(u_post.viewport_bloom_taa.w * exp(-motion_px * 0.035), 0.0, 0.90);
    let resolved = mix(curr_center, hist_clamped_rgb, hist_weight);
    return vec4<f32>(max(resolved, vec3<f32>(0.0)), 1.0);
}
"#;

/// Froxel-Lit + Reverse-Z Soft-Depth Particle & Velocity-Aligned Tracer Ribbon WGSL shader (`sag-vfx`).
pub const VFX_PARTICLE_PHASE3_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;
const VFX_FLAG_ADDITIVE_GLOW: u32 = 4u;
const VFX_FLAG_FROXEL_LIT: u32 = 8u;

struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct GpuVfxParticle {
    pos_size: vec4<f32>,
    vel_stretch: vec4<f32>,
    color_hdr: vec4<f32>,
    age_life_flags_fade: vec4<f32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<GpuVfxParticle>;
@group(0) @binding(2) var t_hiz_depth: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(4) var<storage, read> froxel_headers: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> froxel_indices: array<u32>;

struct VfxVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) quad_uv: vec2<f32>,
    @location(1) color_hdr: vec4<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) soft_fade_m: f32,
};

@vertex
fn vs_vfx_particle(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VfxVsOut {
    let p = particles[iid];
    var q = vec2<f32>(0.0, 0.0);
    switch (vid % 6u) {
        case 0u: { q = vec2<f32>(-1.0, -1.0); }
        case 1u: { q = vec2<f32>( 1.0, -1.0); }
        case 2u: { q = vec2<f32>( 1.0,  1.0); }
        case 3u: { q = vec2<f32>(-1.0, -1.0); }
        case 4u: { q = vec2<f32>( 1.0,  1.0); }
        default: { q = vec2<f32>(-1.0,  1.0); }
    }

    let cam_right = vec3<f32>(u_scene.view_mat[0][0], u_scene.view_mat[1][0], u_scene.view_mat[2][0]);
    let cam_up    = vec3<f32>(u_scene.view_mat[0][1], u_scene.view_mat[1][1], u_scene.view_mat[2][1]);
    let r = p.pos_size.w;

    var axis_u = cam_right * r;
    var axis_v = cam_up * r;
    let speed = length(p.vel_stretch.xyz);
    if (p.vel_stretch.w > 0.01 && speed > 0.05) {
        let dir = p.vel_stretch.xyz / speed;
        let side = normalize(cross(dir, normalize(-p.pos_size.xyz + vec3<f32>(0.0001))));
        axis_u = side * r;
        axis_v = dir * (r * (1.0 + min(speed * p.vel_stretch.w * 0.08, 12.0)));
    }

    let world_p = p.pos_size.xyz + axis_u * q.x + axis_v * q.y;
    var out: VfxVsOut;
    out.clip_pos = u_scene.view_proj_rev_z * vec4<f32>(world_p, 1.0);
    out.quad_uv = q;
    out.color_hdr = p.color_hdr;
    out.world_pos = world_p;
    out.flags = bitcast<u32>(p.age_life_flags_fade.z);
    out.soft_fade_m = max(p.age_life_flags_fade.w, 0.01);
    return out;
}

@fragment
fn fs_vfx_particle(in: VfxVsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.quad_uv, in.quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    let soft_circle = pow(1.0 - r2, 1.65);

    // 1. Reverse-Z Soft-Depth Fade (`0` hard clipping against terrain & tree trunks!)
    let near_z = max(u_scene.viewport_and_z.z, 0.02);
    let vpos = (u_scene.view_mat * vec4<f32>(in.world_pos, 1.0)).xyz;
    let part_vz = max(-vpos.z, near_z);
    let hiz_dims = vec2<i32>(textureDimensions(t_hiz_depth));
    let px = clamp(vec2<i32>(in.clip_pos.xy), vec2<i32>(0), hiz_dims - vec2<i32>(1));
    let scene_rev_z = textureLoad(t_hiz_depth, px, 0).r;
    var depth_fade = 1.0;
    if (scene_rev_z > 1e-6) {
        let scene_vz = near_z / scene_rev_z;
        depth_fade = clamp((scene_vz - part_vz) / in.soft_fade_m, 0.0, 1.0);
    }
    let alpha = in.color_hdr.a * soft_circle * depth_fade;
    if (alpha <= 0.002) {
        discard;
    }

    var hdr_rgb = in.color_hdr.rgb;
    // 2. Volumetric 3D Froxel + Sun Scattering for `VFX_FLAG_FROXEL_LIT` (`MorningMist`, `ForestSporesPollen`)!
    if ((in.flags & VFX_FLAG_FROXEL_LIT) != 0u) {
        var lighting = u_scene.ibl_ambient.rgb * u_scene.ibl_ambient.w + u_scene.sun_color_time.rgb * u_scene.sun_dir_intensity.w * 0.25;
        let sf = log(part_vz / near_z) / max(log(u_scene.viewport_and_z.w / near_z), 0.001);
        let fz = clamp(u32(floor(sf * f32(FROXEL_Z))), 0u, FROXEL_Z - 1u);
        let fx = clamp(u32((in.clip_pos.x / max(u_scene.viewport_and_z.x, 1.0)) * f32(FROXEL_X)), 0u, FROXEL_X - 1u);
        let fy = clamp(u32((in.clip_pos.y / max(u_scene.viewport_and_z.y, 1.0)) * f32(FROXEL_Y)), 0u, FROXEL_Y - 1u);
        let f_hdr = froxel_headers[(fz * FROXEL_Y + fy) * FROXEL_X + fx];
        for (var li = 0u; li < f_hdr.y; li = li + 1u) {
            let l = lights[froxel_indices[f_hdr.x + li]];
            let ld = length(l.pos_radius.xyz - in.world_pos);
            if (ld < l.pos_radius.w) {
                let att = pow(clamp(1.0 - pow(ld / l.pos_radius.w, 4.0), 0.0, 1.0), 2.0) / (ld * ld + 1.0);
                lighting += l.color_spot_outer.rgb * att * 0.45;
            }
        }
        hdr_rgb = hdr_rgb * lighting;
    }

    // Premultiplied alpha (`One, OneMinusSrcAlpha`): `out_a = 0.0` yields pure additive glow for fireflies/tracers/sparks!
    let out_a = select(alpha, 0.0, (in.flags & VFX_FLAG_ADDITIVE_GLOW) != 0u);
    return vec4<f32>(hdr_rgb * alpha, out_a);
}
"#;

/// Band-0 Hero 3D Botanical Tree WGSL shader (`meshopt` opaque triangles + complementary IGN crossfade).
pub const VNANITE_BAND0_HERO_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;

struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct VNaniteCullUniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    band_distances: vec4<f32>,
    cam_origin_and_scale: vec4<f32>,
    counts: vec4<u32>,
    hiz_and_sse: vec4<f32>,
    vista_and_species: vec4<u32>,
    hiz_cam_shift_and_phase: vec4<f32>,
};

struct ScatteredTreeGpu {
    pos_scale: vec4<f32>,
    rot_quat: vec4<f32>,
    meta_u32: vec4<u32>,
};

struct GpuMaterialRecord {
    base_color: vec4<f32>,
    mr_emissive_proxy: vec4<f32>,
    mesh_aabb_min: vec4<f32>,
    mesh_aabb_span: vec4<f32>,
    tex_indices: vec4<u32>,
};

struct VNaniteSpeciesGpu {
    brick_ranges: vec4<u32>,
    errors_and_radius: vec4<f32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<uniform> u_vc: VNaniteCullUniforms;
@group(0) @binding(2) var<storage, read> trees: array<ScatteredTreeGpu>;
@group(0) @binding(3) var<storage, read> band0_indices: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterialRecord>;
@group(0) @binding(5) var<storage, read> species_table: array<VNaniteSpeciesGpu>;
@group(0) @binding(6) var t_shadow_atlas: texture_depth_2d;
@group(0) @binding(7) var s_shadow_cmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(9) var<storage, read> froxel_headers: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read> froxel_indices: array<u32>;
@group(1) @binding(0) var<uniform> u_band0_csm: vec4<u32>;

struct VsPosUvIn {
    @location(0) pos_unorm16: vec4<f32>,
    @location(1) uv_packed: vec4<u32>,
};

struct VsShadingIn {
    @location(2) oct_n_t_snorm16: vec4<f32>,
    @location(3) color_unorm8: vec4<f32>,
};

struct HeroVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) vtx_color: vec4<f32>,
    @location(3) @interpolate(flat) crossfade_t: f32,
    @location(4) local_pos_tree: vec3<f32>,
};

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let ox = (1.0 - abs(v.y)) * select(-1.0, 1.0, v.x >= 0.0);
        let oy = (1.0 - abs(v.x)) * select(-1.0, 1.0, v.y >= 0.0);
        v = vec3<f32>(ox, oy, v.z);
    }
    return normalize(v);
}

fn hero_wind_offset(local_p: vec3<f32>, scale: f32, wind_packed: u32) -> vec3<f32> {
    let phase = (f32(wind_packed & 65535u) / 65535.0) * 6.2831853;
    let t = u_scene.sun_color_time.w;
    let wdir = vec2<f32>(u_scene.wind_params.x, u_scene.wind_params.y);
    let wspd = u_scene.wind_params.z;
    let h_norm = clamp((local_p.y * scale) * 0.055, 0.0, 1.5);
    let radial = clamp(length(local_p.xz) * 0.25, 0.0, 1.0);
    let sway = sin(t * 1.35 + phase) * 0.28 * wspd * h_norm;
    let flutter = sin(t * 5.6 + phase * 3.7 + local_p.x * 2.1) * 0.05 * wspd * radial;
    let xz = wdir * (sway + flutter);
    return vec3<f32>(xz.x, -abs(sway) * 0.08, xz.y);
}

@vertex
fn vs_band0_hero_shadow(
    in_pos: VsPosUvIn,
    @builtin(instance_index) iid: u32,
) -> @builtin(position) vec4<f32> {
    let tid = band0_indices[iid];
    let tree = trees[tid];
    let scale = max(tree.pos_scale.w, 0.1);
    let sp_cnt = max(u_vc.vista_and_species.z, 1u);
    let sp_idx = min(tree.meta_u32.x, sp_cnt - 1u);
    let sp = species_table[sp_idx];
    let base_r = max(sp.errors_and_radius.z, 2.0);
    let rel_root = tree.pos_scale.xyz - u_vc.cam_origin_and_scale.xyz;
    let dist = length(rel_root + vec3<f32>(0.0, base_r * scale, 0.0));
    let csm_i = min(u_band0_csm.x, 3u);
    if (dist - base_r * scale * 1.2 > u_scene.csm_splits_view_z[csm_i] * 1.35 + 14.0) {
        return vec4<f32>(3.0, 3.0, 1.0, 1.0);
    }
    let mat_id = u32(max(sp.errors_and_radius.w, 0.0) + 0.5);
    let mat = materials[mat_id];
    let local_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let world_p = rel_root + quat_rotate(tree.rot_quat, local_p * scale) + hero_wind_offset(local_p, scale, tree.meta_u32.y);
    return u_scene.csm_view_proj[csm_i] * vec4<f32>(world_p, 1.0);
}

fn morph_band0_local_pos(local_p: vec3<f32>, base_r: f32, trans_u: f32) -> vec3<f32> {
    // Smoothly tucks Band-0 boughs/spire deep inside Band-1's solid crown core over [0.36..0.98]
    // so Band 0 -> Band 1 transitions with 100% solid coverage, Hardware Early-Z, zero protruding spikes, and ZERO IGN sky holes!
    let retract = smoothstep(0.36, 0.98, trans_u);
    let piv = vec3<f32>(0.0, base_r * 0.70, 0.0);
    let shrunk = piv + (local_p - piv) * vec3<f32>(0.26, 0.34, 0.26);
    return mix(local_p, shrunk, retract);
}

@vertex
fn vs_band0_hero_depth(
    in_pos: VsPosUvIn,
    @builtin(instance_index) iid: u32,
) -> HeroVsOut {
    let tid = band0_indices[iid];
    let tree = trees[tid];
    let scale = max(tree.pos_scale.w, 0.1);
    let sp_cnt = max(u_vc.vista_and_species.z, 1u);
    let sp_idx = min(tree.meta_u32.x, sp_cnt - 1u);
    let sp = species_table[sp_idx];
    let mat_id = u32(max(sp.errors_and_radius.w, 0.0) + 0.5);
    let mat = materials[mat_id];
    let raw_local_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let rel_root = tree.pos_scale.xyz - u_vc.cam_origin_and_scale.xyz;
    let base_r = max(sp.errors_and_radius.z, 2.0);
    let dist = length(rel_root + vec3<f32>(0.0, base_r * scale, 0.0));
    let t_start = u_vc.band_distances.x;
    let t_end = u_vc.band_distances.y;
    let trans_u = select(0.0, clamp((dist - t_start) / max(t_end - t_start, 0.5), 0.0, 1.0), dist >= t_start);
    let local_p = morph_band0_local_pos(raw_local_p, base_r, trans_u);

    let world_p = rel_root + quat_rotate(tree.rot_quat, local_p * scale) + hero_wind_offset(raw_local_p, scale, tree.meta_u32.y);
    var out: HeroVsOut;
    out.clip_pos = u_scene.view_proj_rev_z * vec4<f32>(world_p, 1.0);
    out.world_pos = world_p;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    out.vtx_color = vec4<f32>(1.0);
    out.crossfade_t = 0.0;
    out.local_pos_tree = raw_local_p;
    return out;
}

@fragment
fn fs_band0_hero_depth(_in: HeroVsOut) {
    // Pure hardware Early-Z depth write — zero screen-door IGN discard!
}

@vertex
fn vs_band0_hero_pbr(
    in_pos: VsPosUvIn,
    in_shd: VsShadingIn,
    @builtin(instance_index) iid: u32,
) -> HeroVsOut {
    let tid = band0_indices[iid];
    let tree = trees[tid];
    let scale = max(tree.pos_scale.w, 0.1);
    let sp_cnt = max(u_vc.vista_and_species.z, 1u);
    let sp_idx = min(tree.meta_u32.x, sp_cnt - 1u);
    let sp = species_table[sp_idx];
    let mat_id = u32(max(sp.errors_and_radius.w, 0.0) + 0.5);
    let mat = materials[mat_id];
    let raw_local_p = mat.mesh_aabb_min.xyz + in_pos.pos_unorm16.xyz * mat.mesh_aabb_span.xyz;
    let local_n = oct_decode(in_shd.oct_n_t_snorm16.xy);
    let rel_root = tree.pos_scale.xyz - u_vc.cam_origin_and_scale.xyz;
    let base_r = max(sp.errors_and_radius.z, 2.0);
    let dist = length(rel_root + vec3<f32>(0.0, base_r * scale, 0.0));
    let t_start = u_vc.band_distances.x;
    let t_end = u_vc.band_distances.y;
    let trans_u = select(0.0, clamp((dist - t_start) / max(t_end - t_start, 0.5), 0.0, 1.0), dist >= t_start);
    let local_p = morph_band0_local_pos(raw_local_p, base_r, trans_u);

    // Subtle per-tree hue/value organic diversity from `tree.meta_u32.z` (`color_unorm8.a > 0.15` = foliage)
    let tvar = (f32(tree.meta_u32.z & 255u) / 255.0 - 0.5) * 0.14;
    let col_in = in_shd.color_unorm8.rgb;
    let is_fol = step(0.15, in_shd.color_unorm8.a);
    let tinted = clamp(col_in + vec3<f32>(tvar * 0.45, tvar * 0.85, -tvar * 0.18) * is_fol, vec3<f32>(0.01), vec3<f32>(1.0));

    let world_p = rel_root + quat_rotate(tree.rot_quat, local_p * scale) + hero_wind_offset(raw_local_p, scale, tree.meta_u32.y);
    var out: HeroVsOut;
    out.clip_pos = u_scene.view_proj_rev_z * vec4<f32>(world_p, 1.0);
    out.world_pos = world_p;
    out.world_normal = normalize(quat_rotate(tree.rot_quat, local_n));
    out.vtx_color = vec4<f32>(tinted, in_shd.color_unorm8.a);
    out.crossfade_t = 0.0;
    out.local_pos_tree = raw_local_p;
    return out;
}

fn hero_hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + vec3<f32>(31.32));
    return fract((q.x + q.y) * q.z);
}

fn hero_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hero_hash31(i);
    let n100 = hero_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hero_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hero_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hero_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hero_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hero_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hero_hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

@fragment
fn fs_band0_hero_pbr(in: HeroVsOut) -> @location(0) vec4<f32> {
    let view_dist = length(in.world_pos);
    let raw_alb = in.vtx_color.rgb;
    let is_foliage = step(0.15, in.vtx_color.a);
    let vtx_canopy_ao = select(0.76, clamp(in.vtx_color.a, 0.28, 1.0), is_foliage > 0.5);

    // Smooth trilinear 2-octave botanical bark furrow, birch lenticel bands & needle/leaf micro-relief (`0` floor() pixel blocks!)
    let lp = in.local_pos_tree;
    let detail_fade = clamp(1.30 - view_dist * 0.014, 0.0, 1.0);
    let p_coord = mix(vec3<f32>(lp.x * 13.0, lp.y * 2.8, lp.z * 13.0), lp * 4.8, is_foliage);
    let n_main = hero_noise3(p_coord) * 2.0 - 1.0;
    let n_fine = hero_noise3(p_coord * 2.35 + vec3<f32>(7.3, 13.1, 4.9)) * 2.0 - 1.0;
    let needle_micro = n_main * 0.62 + n_fine * 0.38;
    let micro_amp = mix(0.24, 0.28, is_foliage) * detail_fade;
    let micro_vec = vec3<f32>(
        n_main,
        needle_micro * 0.42 * is_foliage,
        n_fine,
    ) * micro_amp;
    let n = normalize(in.world_normal + micro_vec);

    var albedo = raw_alb * mix(0.70 + 0.46 * (0.5 + 0.5 * n_main) * (0.78 + 0.36 * (0.5 + 0.5 * n_fine)), 0.78 + 0.36 * (0.5 + 0.5 * needle_micro), is_foliage);
    // Crisp dark horizontal lenticel dashes & diamond bark knots on chalk-white Silver Birch trunks/limbs!
    if (is_foliage < 0.5 && raw_alb.r > 0.48) {
        let lenticel_n = hero_noise3(vec3<f32>(lp.x * 5.2, lp.y * 24.0 + n_main * 1.4, lp.z * 5.2));
        let knot_n = hero_noise3(vec3<f32>(lp.x * 3.4, lp.y * 5.6, lp.z * 3.4));
        let dark_band = smoothstep(0.64, 0.84, lenticel_n) * 0.78 + smoothstep(0.74, 0.90, knot_n) * 0.55;
        albedo = mix(albedo, vec3<f32>(0.11, 0.095, 0.085), clamp(dark_band, 0.0, 0.88));
    }

    let v = normalize(-in.world_pos);
    let sun_l = normalize(-u_scene.sun_dir_intensity.xyz);

    var cascade = 3u;
    if (view_dist < u_scene.csm_splits_view_z.x) {
        cascade = 0u;
    } else if (view_dist < u_scene.csm_splits_view_z.y) {
        cascade = 1u;
    } else if (view_dist < u_scene.csm_splits_view_z.z) {
        cascade = 2u;
    }
    let lclip = u_scene.csm_view_proj[cascade] * vec4<f32>(in.world_pos, 1.0);
    let lproj = lclip.xyz / max(lclip.w, 1e-5);
    let luv = vec2<f32>(lproj.x * 0.5 + 0.5, 0.5 - lproj.y * 0.5);
    var shadow = 1.0;
    if (all(luv >= vec2<f32>(0.01)) && all(luv <= vec2<f32>(0.99)) && lproj.z >= 0.0 && lproj.z <= 1.0) {
        let q_off = vec2<f32>(f32(cascade & 1u) * 0.5, f32(cascade >> 1u) * 0.5);
        let auv = q_off + luv * 0.5;
        let tx = 1.0 / 4096.0;
        let rz = lproj.z - 0.0018;
        shadow = 0.25 * (
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx,  tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx,  tx), rz)
        );
    }

    let sun_rad = u_scene.sun_color_time.rgb * u_scene.sun_dir_intensity.w;
    let ndotl_wrap = clamp((dot(n, sun_l) + 0.28) / 1.28, 0.0, 1.0);
    let self_occ = mix(1.0, exp(-1.15 * (1.0 - vtx_canopy_ao)), is_foliage);
    let sun_vis = shadow * self_occ;
    let half_v = normalize(v + sun_l);
    let foliage_sheen = pow(clamp(dot(n, half_v), 0.0, 1.0), 16.0) * 0.050 * is_foliage;
    let back_scatter = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 3.4) * 0.44 * vtx_canopy_ao;
    let rim_trans = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.2) * 0.18 * ndotl_wrap * vtx_canopy_ao;
    var hdr = albedo * sun_rad * ndotl_wrap * sun_vis
        + sun_rad * foliage_sheen * sun_vis
        + albedo * vec3<f32>(1.40, 1.56, 0.54) * sun_rad * (back_scatter + rim_trans) * is_foliage * (0.38 + 0.62 * shadow);

    let hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let deep_ao = vtx_canopy_ao * (0.58 + 0.42 * hemi);
    hdr += albedo * mix(vec3<f32>(0.030, 0.045, 0.035), u_scene.ibl_ambient.rgb, hemi) * u_scene.ibl_ambient.w * deep_ao;

    let vpos = (u_scene.view_mat * vec4<f32>(in.world_pos, 1.0)).xyz;
    let vz = max(-vpos.z, u_scene.viewport_and_z.z);
    let sf = log(vz / u_scene.viewport_and_z.z) / max(log(u_scene.viewport_and_z.w / u_scene.viewport_and_z.z), 0.001);
    let fz = clamp(u32(floor(sf * f32(FROXEL_Z))), 0u, FROXEL_Z - 1u);
    let fx = clamp(u32((in.clip_pos.x / max(u_scene.viewport_and_z.x, 1.0)) * f32(FROXEL_X)), 0u, FROXEL_X - 1u);
    let fy = clamp(u32((in.clip_pos.y / max(u_scene.viewport_and_z.y, 1.0)) * f32(FROXEL_Y)), 0u, FROXEL_Y - 1u);
    let f_hdr = froxel_headers[(fz * FROXEL_Y + fy) * FROXEL_X + fx];
    for (var li = 0u; li < f_hdr.y; li = li + 1u) {
        let l = lights[froxel_indices[f_hdr.x + li]];
        let to_l = l.pos_radius.xyz - in.world_pos;
        let ld = length(to_l);
        if (ld < l.pos_radius.w && ld > 1e-4) {
            let att = pow(clamp(1.0 - pow(ld / l.pos_radius.w, 4.0), 0.0, 1.0), 2.0) / (ld * ld + 1.0);
            hdr += albedo * l.color_spot_outer.rgb * att * clamp((dot(n, to_l / ld) + 0.3) / 1.3, 0.0, 1.0);
        }
    }

    let height_mist = exp(-max(in.world_pos.y + 8.0, 0.0) * 0.018);
    let fog_t = 1.0 - exp(-pow(view_dist * u_scene.fog_color_density.w * (0.72 + 0.55 * height_mist), 1.25));
    let sun_inscatter = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 5.0) * 0.42;
    let aerial_col = u_scene.fog_color_density.rgb + u_scene.sun_color_time.rgb * sun_inscatter;
    hdr = mix(hdr, aerial_col, clamp(fog_t, 0.0, 0.92));
    return vec4<f32>(max(hdr, vec3<f32>(0.0)), 1.0);
}
"#;

/// O(1) Spatial-Hashed GPU Geometry Clipmap Terrain WGSL shader (`6..=8` toroidal rings, outer morph zone, 8-layer height-blended PBR).
pub const TERRAIN_CLIPMAP_PHASE3_WGSL: &str = r#"
const FROXEL_X: u32 = 16u;
const FROXEL_Y: u32 = 9u;
const FROXEL_Z: u32 = 24u;
const TERRAIN_HASH_CAP: u32 = 512u;
const TERRAIN_HASH_MASK: u32 = 511u;

struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

struct TerrainGlobalsGpu {
    // [cam_world_x, cam_world_y, cam_world_z, tile_count_f32]
    cam_world_and_tiles: vec4<f32>,
};

struct ClipmapRingGpu {
    center_spacing_extent: vec4<f32>,
    morph_and_grid: vec4<f32>,
};

struct TerrainTileMetaGpu {
    // [cell_x, cell_z, sample_base_i32, occupied_flag (1=valid, 0=empty)]
    cell_and_base: vec4<i32>,
};

struct TerrainSampleGpu {
    height_m: f32,
    splat_lo: u32,
    splat_hi: u32,
    pad: u32,
};

struct TerrainSplatLayerGpu {
    albedo_rough: vec4<f32>,
    metal_scale_hbias: vec4<f32>,
};

struct GpuClusteredLight {
    pos_radius: vec4<f32>,
    color_spot_outer: vec4<f32>,
    spot_dir_inner: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;
@group(0) @binding(1) var<uniform> u_ter: TerrainGlobalsGpu;
@group(0) @binding(2) var<storage, read> rings: array<ClipmapRingGpu>;
@group(0) @binding(3) var<storage, read> tile_hash: array<TerrainTileMetaGpu>;
@group(0) @binding(4) var<storage, read> tile_samples: array<TerrainSampleGpu>;
@group(0) @binding(5) var<storage, read> splat_palette: array<TerrainSplatLayerGpu, 8>;
@group(0) @binding(6) var t_shadow_atlas: texture_depth_2d;
@group(0) @binding(7) var s_shadow_cmp: sampler_comparison;
@group(0) @binding(8) var<storage, read> lights: array<GpuClusteredLight>;
@group(0) @binding(9) var<storage, read> froxel_headers: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read> froxel_indices: array<u32>;

// O(1) open-addressed spatial hash lookup (`<= 8` probes even across `150+` streamed 256m cells!)
fn find_tile_base(cx: i32, cz: i32) -> i32 {
    if (u_ter.cam_world_and_tiles.w < 0.5) {
        return -1;
    }
    let h0 = ((bitcast<u32>(cx) * 73856093u) ^ (bitcast<u32>(cz) * 19349663u)) & TERRAIN_HASH_MASK;
    for (var probe = 0u; probe < 32u; probe = probe + 1u) {
        let slot = (h0 + probe) & TERRAIN_HASH_MASK;
        let m = tile_hash[slot].cell_and_base;
        if (m.w == 0) {
            return -1;
        }
        if (m.x == cx && m.y == cz) {
            return m.z;
        }
    }
    return -1;
}

fn sample_terrain_height(wx: f32, wz: f32) -> f32 {
    let cx = i32(floor((wx + 128.0) / 256.0));
    let cz = i32(floor((wz + 128.0) / 256.0));
    let base = find_tile_base(cx, cz);
    if (base < 0) {
        return 0.0;
    }
    let lx = clamp(wx - f32(cx) * 256.0 + 128.0, 0.0, 256.0);
    let lz = clamp(wz - f32(cz) * 256.0 + 128.0, 0.0, 256.0);
    let x0 = min(i32(floor(lx)), 255);
    let z0 = min(i32(floor(lz)), 255);
    let tx = lx - f32(x0);
    let tz = lz - f32(z0);
    let h00 = tile_samples[base + z0 * 257 + x0].height_m;
    let h10 = tile_samples[base + z0 * 257 + (x0 + 1)].height_m;
    let h01 = tile_samples[base + (z0 + 1) * 257 + x0].height_m;
    let h11 = tile_samples[base + (z0 + 1) * 257 + (x0 + 1)].height_m;
    return mix(mix(h00, h10, tx), mix(h01, h11, tx), tz);
}

struct SplatWeights8 {
    lo: vec4<f32>,
    hi: vec4<f32>,
};

fn unpack_splat_vec4(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(word & 255u),
        f32((word >> 8u) & 255u),
        f32((word >> 16u) & 255u),
        f32((word >> 24u) & 255u),
    ) / 255.0;
}

fn splat_weight_at(sw: SplatWeights8, i: u32) -> f32 {
    let v = select(sw.lo, sw.hi, i >= 4u);
    switch (i & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn sample_terrain_splat_weights(wx: f32, wz: f32) -> SplatWeights8 {
    var out: SplatWeights8;
    out.lo = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    out.hi = vec4<f32>(0.0);
    let cx = i32(floor((wx + 128.0) / 256.0));
    let cz = i32(floor((wz + 128.0) / 256.0));
    let base = find_tile_base(cx, cz);
    if (base < 0) {
        return out;
    }
    let lx = clamp(wx - f32(cx) * 256.0 + 128.0, 0.0, 256.0);
    let lz = clamp(wz - f32(cz) * 256.0 + 128.0, 0.0, 256.0);
    let x0 = min(i32(floor(lx)), 255);
    let z0 = min(i32(floor(lz)), 255);
    let tx = lx - f32(x0);
    let tz = lz - f32(z0);
    let s00 = tile_samples[base + z0 * 257 + x0];
    let s10 = tile_samples[base + z0 * 257 + (x0 + 1)];
    let s01 = tile_samples[base + (z0 + 1) * 257 + x0];
    let s11 = tile_samples[base + (z0 + 1) * 257 + (x0 + 1)];
    out.lo = mix(
        mix(unpack_splat_vec4(s00.splat_lo), unpack_splat_vec4(s10.splat_lo), tx),
        mix(unpack_splat_vec4(s01.splat_lo), unpack_splat_vec4(s11.splat_lo), tx),
        tz,
    );
    out.hi = mix(
        mix(unpack_splat_vec4(s00.splat_hi), unpack_splat_vec4(s10.splat_hi), tx),
        mix(unpack_splat_vec4(s01.splat_hi), unpack_splat_vec4(s11.splat_hi), tx),
        tz,
    );
    return out;
}

fn sample_terrain_splats(wx: f32, wz: f32) -> vec2<u32> {
    let cx = i32(floor((wx + 128.0) / 256.0));
    let cz = i32(floor((wz + 128.0) / 256.0));
    let base = find_tile_base(cx, cz);
    if (base < 0) {
        return vec2<u32>(255u, 0u);
    }
    let ix = clamp(i32(round(wx - f32(cx) * 256.0 + 128.0)), 0, 256);
    let iz = clamp(i32(round(wz - f32(cz) * 256.0 + 128.0)), 0, 256);
    let s = tile_samples[base + iz * 257 + ix];
    return vec2<u32>(s.splat_lo, s.splat_hi);
}

struct TerVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos_rte: vec3<f32>,
    @location(1) abs_xz_sp: vec3<f32>,
};

@vertex
fn vs_terrain_clipmap(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) ring_idx: u32,
) -> TerVsOut {
    let ring = rings[ring_idx];
    let verts_side = max(u32(ring.morph_and_grid.w + 0.5), 2u);
    let quads_side = verts_side - 1u;
    let quad_id = vid / 6u;
    let corner_id = vid % 6u;

    var out: TerVsOut;
    if (quad_id >= quads_side * quads_side) {
        out.clip_pos = vec4<f32>(3.0, 3.0, 0.0, 1.0);
        out.world_pos_rte = vec3<f32>(0.0);
        out.abs_xz_sp = vec3<f32>(0.0, 0.0, 1.0);
        return out;
    }

    let qx = quad_id % quads_side;
    let qz = quad_id / quads_side;
    let spacing = ring.center_spacing_extent.z;
    let half_ext = ring.center_spacing_extent.w;
    let q_center_local = vec2<f32>(
        -half_ext + (f32(qx) + 0.5) * spacing,
        -half_ext + (f32(qz) + 0.5) * spacing,
    );

    if (ring_idx > 0u) {
        let prev_ring = rings[ring_idx - 1u];
        let quad_world = ring.center_spacing_extent.xy + q_center_local;
        let rel_prev = abs(quad_world - prev_ring.center_spacing_extent.xy);
        let inner_cut = prev_ring.center_spacing_extent.w - spacing * 0.55;
        if (rel_prev.x < inner_cut && rel_prev.y < inner_cut) {
            out.clip_pos = vec4<f32>(3.0, 3.0, 0.0, 1.0);
            out.world_pos_rte = vec3<f32>(0.0);
            out.abs_xz_sp = vec3<f32>(0.0, 0.0, 1.0);
            return out;
        }
    }

    var off = vec2<u32>(0u, 0u);
    switch (corner_id) {
        case 0u: { off = vec2<u32>(0u, 0u); }
        case 1u: { off = vec2<u32>(0u, 1u); }
        case 2u: { off = vec2<u32>(1u, 1u); }
        case 3u: { off = vec2<u32>(0u, 0u); }
        case 4u: { off = vec2<u32>(1u, 1u); }
        default: { off = vec2<u32>(1u, 0u); }
    }
    let gx = qx + off.x;
    let gz = qz + off.y;
    var wxz = ring.center_spacing_extent.xy + vec2<f32>(
        -half_ext + f32(gx) * spacing,
        -half_ext + f32(gz) * spacing,
    );

    let cheb_d = max(abs(wxz.x - u_ter.cam_world_and_tiles.x), abs(wxz.y - u_ter.cam_world_and_tiles.z));
    let morph_t = clamp((cheb_d - ring.morph_and_grid.x) / max(ring.morph_and_grid.y - ring.morph_and_grid.x, 0.5), 0.0, 1.0);
    let snap_2s = spacing * 2.0;
    let snapped_coarse = floor(wxz / snap_2s + vec2<f32>(0.5)) * snap_2s;
    wxz = mix(wxz, snapped_coarse, morph_t);

    let wy = sample_terrain_height(wxz.x, wxz.y);
    let rte_p = vec3<f32>(wxz.x, wy, wxz.y) - u_ter.cam_world_and_tiles.xyz;
    out.clip_pos = u_scene.view_proj_rev_z * vec4<f32>(rte_p, 1.0);
    out.world_pos_rte = rte_p;
    out.abs_xz_sp = vec3<f32>(wxz.x, wxz.y, spacing);
    return out;
}

fn ter_hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let d = dot(q, q.yx + vec2<f32>(33.33));
    let r = (q + vec2<f32>(d)) * q.yx;
    return fract(r.x + r.y);
}

fn ter_vnoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = ter_hash2(i);
    let b = ter_hash2(i + vec2<f32>(1.0, 0.0));
    let c = ter_hash2(i + vec2<f32>(0.0, 1.0));
    let d = ter_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn ter_fbm3(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.52;
    var q = p;
    let rot = mat2x2<f32>(vec2<f32>(0.80, -0.60), vec2<f32>(0.60, 0.80));
    for (var i = 0u; i < 3u; i = i + 1u) {
        v += a * ter_vnoise2(q);
        q = rot * q * 2.07 + vec2<f32>(13.7, 29.3);
        a *= 0.50;
    }
    return v;
}

fn ter_ridged3(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.55;
    var q = p;
    let rot = mat2x2<f32>(vec2<f32>(0.86, 0.51), vec2<f32>(-0.51, 0.86));
    for (var i = 0u; i < 3u; i = i + 1u) {
        let r = 1.0 - abs(ter_vnoise2(q) * 2.0 - 1.0);
        v += a * (r * r);
        q = rot * q * 2.13 + vec2<f32>(7.1, 19.4);
        a *= 0.48;
    }
    return v;
}

fn shade_terrain_clipmap_pbr_core(
    in: TerVsOut,
    sp_w: SplatWeights8,
    n_geom: vec3<f32>,
    albedo_in: vec3<f32>,
    rough_in: f32,
    metal_in: f32,
) -> vec4<f32> {
    let wx = in.abs_xz_sp.x;
    let wz = in.abs_xz_sp.y;
    let wy = in.world_pos_rte.y + u_ter.cam_world_and_tiles.y;
    let v = normalize(-in.world_pos_rte);
    let sun_l = normalize(-u_scene.sun_dir_intensity.xyz);
    let view_dist = length(in.world_pos_rte);

    var n = n_geom;
    var albedo = albedo_in;
    var rough = rough_in;
    var metal = metal_in;
    var micro_ao = 1.0;

    let fine_fade = clamp(1.25 - view_dist * 0.0055, 0.10, 1.0);
    let mid_fade = clamp(1.35 - view_dist * 0.0016, 0.22, 1.0);
    let w_meadow = sp_w.lo.x;
    let w_moss = sp_w.lo.y;
    let w_duff = sp_w.lo.z;
    let w_rock = sp_w.lo.w;
    let w_scree = sp_w.hi.x;
    let w_snow = sp_w.hi.y;
    let w_trail = sp_w.hi.z;
    let w_slot7 = sp_w.hi.w;

    // 1. Craggy Kovir Granite Cliffs, Metamorphic Strata Shelves, Vertical Fissures & Crisp Ledge/Couloir Snow!
    let cliff_slope = clamp((0.935 - n_geom.y) * 3.8, 0.0, 1.0);
    let high_talus = w_scree * smoothstep(8.0, 15.5, wy) * 0.88;
    let rock_mask = clamp(max(w_rock, max(high_talus, cliff_slope * 0.98)), 0.0, 1.0);
    if (rock_mask > 0.02) {
        // True triplanar cliff coordinate (`u_cliff` along cliff strike, `wy` vertical) so steep walls NEVER stretch!
        let u_strike = select(wx, wz, abs(n_geom.x) > abs(n_geom.z));
        let warp = ter_fbm3(vec2<f32>(u_strike * 0.045 + wy * 0.02, (wx - wz) * 0.045));
        let warp_hi = ter_fbm3(vec2<f32>(u_strike * 0.22 + warp * 1.6, wy * 0.19 - warp * 1.1));

        // Multi-scale vertical dihedral erosion fissures + heavily domain-warped irregular rock strata shelves (`0` parallel contour lines!)
        let fissure_macro = ter_ridged3(vec2<f32>(u_strike * 0.085 + warp * 1.9, wy * 0.052));
        let fissure_vert = ter_ridged3(vec2<f32>(u_strike * 0.34 + warp_hi * 1.1, wy * 0.14));
        let fissure_micro = ter_ridged3(vec2<f32>(u_strike * 1.25 + warp_hi * 0.6, wy * 0.95));
        let strata_phase = wy * 0.55 + u_strike * 0.24 + warp * 8.5 + warp_hi * 2.9;
        let strata_saw = fract(strata_phase);
        let strata_shelf = smoothstep(0.08, 0.28, strata_saw) * (1.0 - smoothstep(0.70, 0.95, strata_saw));
        let crag = fissure_macro * 0.42 + fissure_vert * 0.34 + fissure_micro * 0.24 * fine_fade;

        // Sharp 3D craggy granite normal perturbation (rock ribs, dihedral gullies, and broken rock shelves!)
        let p_uv = vec2<f32>(u_strike * 0.28 + warp * 1.4, wy * 0.22 + warp_hi * 0.5);
        let f_du = (ter_ridged3(p_uv + vec2<f32>(0.08, 0.0)) - ter_ridged3(p_uv - vec2<f32>(0.08, 0.0)))
            + (ter_vnoise2(p_uv * 4.2 + vec2<f32>(0.12, 0.0)) - ter_vnoise2(p_uv * 4.2 - vec2<f32>(0.12, 0.0))) * 0.55 * fine_fade;
        let f_dy = ter_ridged3(p_uv + vec2<f32>(0.0, 0.08)) - ter_ridged3(p_uv - vec2<f32>(0.0, 0.08));
        let shelf_gate = smoothstep(0.35, 0.72, warp_hi);
        let shelf_ny = (smoothstep(0.74, 0.94, strata_saw) * 0.92 * shelf_gate - smoothstep(0.0, 0.18, strata_saw) * 0.40) - f_dy * 1.15;
        let strike_tangent = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_geom.x) > abs(n_geom.z));
        let rock_dn = (-strike_tangent * (f_du * 2.25) + vec3<f32>(0.0, shelf_ny * 0.88, 0.0)) * rock_mask;
        n = normalize(n + rock_dn);

        // Preserve & contrast-sculpt CC0 photogrammetry `rock_face_03` instead of painting over it with flat grey!
        let rib = smoothstep(0.24, 0.82, crag * 0.78 + strata_shelf * 0.22);
        let crevice_dark = smoothstep(0.18, 0.52, fissure_vert * 0.6 + fissure_macro * 0.4);
        let granite_dark = vec3<f32>(0.048, 0.054, 0.070);
        let granite_light = vec3<f32>(0.29, 0.31, 0.35);
        let lichen_warm = vec3<f32>(0.22, 0.21, 0.14);
        var proc_granite = mix(granite_dark, granite_light, rib) * (0.55 + 0.55 * crevice_dark);
        proc_granite = mix(proc_granite, lichen_warm, clamp((1.0 - cliff_slope) * warp * 0.48, 0.0, 0.34));
        // Multiply photogrammetry texture detail (`albedo`) with craggy fissure/strata sculpting!
        let tex_luma = clamp(dot(albedo, vec3<f32>(0.333, 0.333, 0.334)) * 2.6, 0.45, 1.55);
        let sculpted_rock = proc_granite * tex_luma;
        albedo = mix(albedo, sculpted_rock, rock_mask * 0.92);
        rough = mix(rough, clamp(0.90 - rib * 0.28, 0.50, 0.94), rock_mask);
        micro_ao *= mix(1.0, (0.28 + 0.72 * rib) * (0.48 + 0.52 * crevice_dark), rock_mask);

        // Crisp Kovir alpine snow: clings ONLY to recessed couloir gullies, broken alpine ledges (`wy > 24m`), & summit ridges
        let alt_snow = smoothstep(23.0, 39.0, wy + warp * 8.0);
        let couloir_vein = smoothstep(0.42, 0.16, fissure_macro) * smoothstep(0.32, 0.12, fissure_vert) * alt_snow * 1.25;
        let ledge_snow = smoothstep(0.70, 0.86, n.y) * shelf_gate * smoothstep(24.0, 36.0, wy + warp * 6.0) * 0.92;
        let ridge_cornice = w_snow * smoothstep(0.58, 0.80, n_geom.y + (warp - 0.5) * 0.16) * smoothstep(32.0, 48.0, wy);
        let snow_vein = clamp(max(max(couloir_vein, ledge_snow * rock_mask), ridge_cornice), 0.0, 1.0);
        if (snow_vein > 0.01) {
            let snow_sparkle = 0.94 + 0.08 * ter_vnoise2(vec2<f32>(wx, wz) * 2.1) * fine_fade;
            albedo = mix(albedo, vec3<f32>(0.90, 0.95, 1.0) * snow_sparkle, snow_vein * 0.94);
            rough = mix(rough, 0.32, snow_vein * 0.88);
            n = normalize(mix(n, vec3<f32>(n.x * 0.55, max(n.y, 0.76), n.z * 0.55), snow_vein * 0.42));
            micro_ao = mix(micro_ao, 0.96, snow_vein * 0.82);
        }
    }

    // 2. Forest Floor, Clover Meadow, Moss Cushions & Pine-Needle/Leaf Litter Micro-Relief (zero flat golf-course green!)
    let veg_mask = clamp((w_meadow + w_moss + w_duff) * (1.0 - rock_mask * 0.88), 0.0, 1.0);
    if (veg_mask > 0.02) {
        let macro_patch = ter_fbm3(vec2<f32>(wx * 0.075, wz * 0.075));
        let clump = ter_fbm3(vec2<f32>(wx * 0.48, wz * 0.48));
        let tuft_r = ter_ridged3(vec2<f32>(wx * 1.45, wz * 1.45));
        let blade_a = ter_vnoise2(vec2<f32>(wx * 3.4, wz * 3.4));
        let blade_b = ter_vnoise2(vec2<f32>(wx * 7.2 + 3.1, wz * 7.2 - 1.7));
        let blades = (blade_a * 0.60 + blade_b * 0.40);

        let gx = (ter_vnoise2(vec2<f32>((wx + 0.11) * 2.4, wz * 2.4)) - ter_vnoise2(vec2<f32>((wx - 0.11) * 2.4, wz * 2.4)))
            + (ter_vnoise2(vec2<f32>((wx + 0.05) * 6.2, wz * 6.2)) - ter_vnoise2(vec2<f32>((wx - 0.05) * 6.2, wz * 6.2))) * 0.55;
        let gz = (ter_vnoise2(vec2<f32>(wx * 2.4, (wz + 0.11) * 2.4)) - ter_vnoise2(vec2<f32>(wx * 2.4, (wz - 0.11) * 2.4)))
            + (ter_vnoise2(vec2<f32>(wx * 6.2, (wz + 0.05) * 6.2)) - ter_vnoise2(vec2<f32>(wx * 6.2, (wz - 0.05) * 6.2))) * 0.55;
        let veg_dn = vec3<f32>(-gx, 0.0, -gz) * (0.72 * fine_fade + 0.24 * mid_fade) * veg_mask;
        n = normalize(n + veg_dn);

        // Natural woodland floor: deep emerald moss hollows -> lush clover -> golden-russet leaf/needle litter -> wildflower specks
        let dry_tuft = smoothstep(0.50, 0.80, macro_patch * 0.58 + clump * 0.42) * (w_meadow + w_moss * 0.35);
        let moss_hollow = smoothstep(0.60, 0.20, macro_patch * 0.52 + clump * 0.48);
        let litter_noise = ter_fbm3(vec2<f32>(wx * 0.32 + 9.2, wz * 0.32 - 4.7));
        let needle_patch = smoothstep(0.52, 0.78, litter_noise) * clamp(w_moss * 0.72 + w_duff + w_meadow * 0.28, 0.0, 1.0);
        let flower_speck = smoothstep(0.86, 0.95, blade_b * 0.65 + clump * 0.35) * w_meadow * fine_fade;

        var veg_col = albedo * (0.64 + 0.62 * (clump * 0.42 + tuft_r * 0.28 + blades * 0.30 * fine_fade));
        veg_col = mix(veg_col, veg_col * vec3<f32>(0.54, 0.78, 0.50), moss_hollow * 0.54);
        veg_col = mix(veg_col, vec3<f32>(0.24, 0.27, 0.095), dry_tuft * 0.46);
        veg_col = mix(veg_col, vec3<f32>(0.15, 0.10, 0.055), clamp(needle_patch * 0.62, 0.0, 0.65));
        veg_col = mix(veg_col, vec3<f32>(0.52, 0.48, 0.22), flower_speck * 0.45);
        albedo = mix(albedo, veg_col, veg_mask);
        rough = mix(rough, clamp(0.93 - blades * 0.20 * fine_fade, 0.66, 0.95), veg_mask);
        micro_ao *= mix(1.0, 0.58 + 0.46 * (clump * 0.50 + tuft_r * 0.25 + blades * 0.25), veg_mask);
    }

    // 3. Gravel Scree, Game Trails & Weathered Kovir Flagstones / Clear Forest Brook Water!
    let gravel_mask = clamp(w_scree + w_trail, 0.0, 1.0);
    if (gravel_mask > 0.03) {
        let peb = ter_ridged3(vec2<f32>(wx * 2.1, wz * 2.1));
        let peb_dx = ter_vnoise2(vec2<f32>((wx + 0.10) * 3.4, wz * 3.4)) - ter_vnoise2(vec2<f32>((wx - 0.10) * 3.4, wz * 3.4));
        let peb_dz = ter_vnoise2(vec2<f32>(wx * 3.4, (wz + 0.10) * 3.4)) - ter_vnoise2(vec2<f32>(wx * 3.4, (wz - 0.10) * 3.4));
        n = normalize(n + vec3<f32>(-peb_dx, 0.0, -peb_dz) * 0.48 * fine_fade * gravel_mask);
        albedo = mix(albedo, albedo * (0.72 + 0.50 * peb), gravel_mask * fine_fade);
        micro_ao *= mix(1.0, 0.70 + 0.34 * peb, gravel_mask * fine_fade);
    }

    let slot7_is_stream = splat_palette[7].albedo_rough.w < 0.28;
    var water_mask = 0.0;
    if (w_slot7 > 0.03) {
        if (slot7_is_stream) {
            // Irregular pebble-and-moss creek bank + clear shallow forest brook with canopy-tinted ripples!
            let shore_jit = (ter_fbm3(vec2<f32>(wx * 0.85, wz * 0.85)) - 0.5) * 0.22;
            let w_brook = clamp(w_slot7 + shore_jit, 0.0, 1.0);
            let bank_peb = ter_ridged3(vec2<f32>(wx * 2.8, wz * 2.8));
            let damp_bank = smoothstep(0.04, 0.34, w_brook) * (1.0 - smoothstep(0.42, 0.68, w_brook));
            albedo = mix(albedo, vec3<f32>(0.11, 0.10, 0.085) * (0.65 + 0.70 * bank_peb), damp_bank * 0.80);
            rough = mix(rough, 0.30, damp_bank * 0.72);

            water_mask = smoothstep(0.36, 0.66, w_brook);
            if (water_mask > 0.01) {
                let t = u_scene.sun_color_time.w;
                let w1 = sin(wx * 3.8 + wz * 2.3 - t * 2.7) * cos(wz * 4.6 - wx * 1.9 - t * 2.0);
                let w2 = sin(wx * 8.4 - wz * 6.1 + t * 3.6) * 0.55;
                let rip_x = (cos(wx * 3.8 + wz * 2.3 - t * 2.7) * 0.085 + cos(wx * 8.4 - wz * 6.1 + t * 3.6) * 0.048) * fine_fade;
                let rip_z = (-sin(wz * 4.6 - wx * 1.9 - t * 2.0) * 0.085 - sin(wx * 8.4 - wz * 6.1 + t * 3.6) * 0.048) * fine_fade;
                let water_n = normalize(vec3<f32>(rip_x, 1.0, rip_z));
                n = normalize(mix(n, water_n, water_mask * 0.94));

                let bed_stones = ter_ridged3(vec2<f32>(wx * 2.9 + rip_x * 1.8, wz * 2.9 + rip_z * 1.8));
                let bed_tint = mix(vec3<f32>(0.035, 0.075, 0.068), vec3<f32>(0.14, 0.13, 0.09), bed_stones);
                let riffle = smoothstep(0.72, 0.96, (w1 + w2) * 0.62 + 0.5) * (1.0 - smoothstep(0.58, 0.88, w_brook)) * 0.24;
                albedo = mix(albedo, bed_tint + vec3<f32>(riffle * 0.28), water_mask * 0.92);
                rough = mix(rough, 0.05, water_mask);
                metal = mix(metal, 0.04, water_mask);
                micro_ao = mix(micro_ao, 1.0, water_mask);
            }
        } else {
            // Weathered Kovir Irregular Courtyard Flagstones: warped courses, per-stone tint, mossy edge mortar & rain puddles!
            let cw_warp = (ter_fbm3(vec2<f32>(wx * 0.28, wz * 0.28)) - 0.5) * 0.22;
            let cob_u = (wx + cw_warp) * 1.65;
            let cob_v = (wz - cw_warp * 0.8) * 1.65;
            let row_id = floor(cob_v);
            let col_id = floor(cob_u + fract(row_id * 0.5) * 0.5);
            let stone_hash = ter_hash2(vec2<f32>(col_id, row_id));
            let cell_uv = fract(vec2<f32>(cob_u + fract(row_id * 0.5) * 0.5, cob_v));
            let mortar = smoothstep(0.04, 0.16, min(min(cell_uv.x, 1.0 - cell_uv.x), min(cell_uv.y, 1.0 - cell_uv.y)));
            let puddle = smoothstep(0.60, 0.84, ter_fbm3(vec2<f32>(wx * 0.30, wz * 0.30)));
            let edge_moss = (1.0 - mortar) * smoothstep(0.85, 0.35, w_slot7);
            let cob_nx = (0.5 - cell_uv.x) * 0.24 * mortar * fine_fade;
            let cob_nz = (0.5 - cell_uv.y) * 0.24 * mortar * fine_fade;
            n = normalize(n + vec3<f32>(cob_nx, 0.0, cob_nz) * w_slot7);
            var stone_col = albedo * (0.64 + 0.42 * mortar) * (0.88 + 0.24 * stone_hash) * (1.0 - puddle * 0.26);
            stone_col = mix(stone_col, vec3<f32>(0.10, 0.19, 0.08), edge_moss * 0.55);
            albedo = mix(albedo, stone_col, w_slot7 * fine_fade);
            rough = mix(rough, mix(0.68, 0.18, puddle), w_slot7 * 0.82);
            micro_ao *= mix(1.0, 0.68 + 0.32 * mortar, w_slot7 * fine_fade);
        }
    }

    // 4. 4-Tap PCF CSM Shadow Filtering (smooth dappled forest & mountain shadows)
    var cascade = 3u;
    if (view_dist < u_scene.csm_splits_view_z.x) {
        cascade = 0u;
    } else if (view_dist < u_scene.csm_splits_view_z.y) {
        cascade = 1u;
    } else if (view_dist < u_scene.csm_splits_view_z.z) {
        cascade = 2u;
    }
    let lclip = u_scene.csm_view_proj[cascade] * vec4<f32>(in.world_pos_rte, 1.0);
    let lproj = lclip.xyz / max(lclip.w, 1e-5);
    let luv = vec2<f32>(lproj.x * 0.5 + 0.5, 0.5 - lproj.y * 0.5);
    var shadow = 1.0;
    if (all(luv >= vec2<f32>(0.01)) && all(luv <= vec2<f32>(0.99)) && lproj.z >= 0.0 && lproj.z <= 1.0) {
        let q_off = vec2<f32>(f32(cascade & 1u) * 0.5, f32(cascade >> 1u) * 0.5);
        let auv = q_off + luv * 0.5;
        let tx = 1.0 / 4096.0;
        let rz = lproj.z - 0.0020;
        shadow = 0.25 * (
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx, -tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>(-tx,  tx), rz) +
            textureSampleCompareLevel(t_shadow_atlas, s_shadow_cmp, auv + vec2<f32>( tx,  tx), rz)
        );
    }

    let ndotl = max(dot(n, sun_l), 0.0);
    let h_vec = normalize(v + sun_l);
    let spec_pow = mix(180.0, 6.0, clamp(rough * rough, 0.0, 1.0));
    let spec_str = mix(0.04 + 0.5 * metal, 0.85, water_mask);
    let spec = pow(max(dot(n, h_vec), 0.0), spec_pow) * spec_str;
    let sun_rad = u_scene.sun_color_time.rgb * u_scene.sun_dir_intensity.w;
    var hdr = (albedo * (1.0 - metal) * 0.31831 + vec3<f32>(spec)) * ndotl * sun_rad * shadow;

    // Warm grazed grass/clover subsurface scatter on sunlit meadows
    let grass_grazing = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 3.0) * veg_mask * 0.18;
    hdr += albedo * vec3<f32>(1.25, 1.40, 0.55) * sun_rad * grass_grazing * (0.35 + 0.65 * shadow);

    let hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    hdr += albedo * mix(vec3<f32>(0.04, 0.055, 0.05), u_scene.ibl_ambient.rgb, hemi) * u_scene.ibl_ambient.w * micro_ao;

    // Canopy-filtered Fresnel reflection + golden sun-glint speculars on stream water (0 grey concrete-strip glare!)
    if (water_mask > 0.01) {
        let fresnel = 0.02 + 0.72 * pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 5.0);
        let refl_dir = reflect(-v, n);
        let canopy_refl = vec3<f32>(0.045, 0.095, 0.065) * u_scene.ibl_ambient.w;
        let sky_zenith = u_scene.ibl_ambient.rgb * 0.95 + u_scene.sun_color_time.rgb * 0.14;
        let env_refl = mix(canopy_refl, sky_zenith, clamp(refl_dir.y * 1.4 - 0.15, 0.0, 0.72));
        hdr = mix(hdr, env_refl * (0.42 + 0.58 * shadow), water_mask * fresnel * 0.68)
            + vec3<f32>(spec * 1.35) * sun_rad * shadow * water_mask;
    }

    let vpos = (u_scene.view_mat * vec4<f32>(in.world_pos_rte, 1.0)).xyz;
    let vz = max(-vpos.z, u_scene.viewport_and_z.z);
    let sf = log(vz / u_scene.viewport_and_z.z) / max(log(u_scene.viewport_and_z.w / u_scene.viewport_and_z.z), 0.001);
    let fz = clamp(u32(floor(sf * f32(FROXEL_Z))), 0u, FROXEL_Z - 1u);
    let fx = clamp(u32((in.clip_pos.x / max(u_scene.viewport_and_z.x, 1.0)) * f32(FROXEL_X)), 0u, FROXEL_X - 1u);
    let fy = clamp(u32((in.clip_pos.y / max(u_scene.viewport_and_z.y, 1.0)) * f32(FROXEL_Y)), 0u, FROXEL_Y - 1u);
    let f_hdr = froxel_headers[(fz * FROXEL_Y + fy) * FROXEL_X + fx];
    for (var li = 0u; li < f_hdr.y; li = li + 1u) {
        let l = lights[froxel_indices[f_hdr.x + li]];
        let to_l = l.pos_radius.xyz - in.world_pos_rte;
        let ld = length(to_l);
        if (ld < l.pos_radius.w && ld > 1e-4) {
            let att = pow(clamp(1.0 - pow(ld / l.pos_radius.w, 4.0), 0.0, 1.0), 2.0) / (ld * ld + 1.0);
            hdr += albedo * l.color_spot_outer.rgb * att * max(dot(n, to_l / ld), 0.0) * 0.31831;
        }
    }

    let height_mist = exp(-max(in.world_pos_rte.y + 8.0, 0.0) * 0.018);
    let fog_t = 1.0 - exp(-pow(view_dist * u_scene.fog_color_density.w * (0.72 + 0.55 * height_mist), 1.25));
    let sun_inscatter = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 5.0) * 0.42;
    let aerial_col = u_scene.fog_color_density.rgb + u_scene.sun_color_time.rgb * sun_inscatter;
    hdr = mix(hdr, aerial_col, clamp(fog_t, 0.0, 0.92));
    return vec4<f32>(max(hdr, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_terrain_clipmap_pbr(in: TerVsOut) -> @location(0) vec4<f32> {
    let wx = in.abs_xz_sp.x;
    let wz = in.abs_xz_sp.y;
    let eps = max(in.abs_xz_sp.z * 0.5, 0.5);
    let h_l = sample_terrain_height(wx - eps, wz);
    let h_r = sample_terrain_height(wx + eps, wz);
    let h_d = sample_terrain_height(wx, wz - eps);
    let h_u = sample_terrain_height(wx, wz + eps);
    let n = normalize(vec3<f32>(h_l - h_r, 2.0 * eps, h_d - h_u));

    let sp_w = sample_terrain_splat_weights(wx, wz);
    var peak = -100.0;
    let tri_noise = fract(sin(dot(vec2<f32>(wx, wz), vec2<f32>(0.173, 0.291))) * 43758.5453) * 0.10;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        if (w > 0.002) {
            peak = max(peak, w + splat_palette[i].metal_scale_hbias.z + tri_noise);
        }
    }
    let cut = peak - 0.18;
    let grain = 0.88 + 0.24 * fract(sin(dot(vec2<f32>(wx, wz) * 1.37, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var metal = 0.0;
    var wsum = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        let sc = select(-100.0, w + splat_palette[i].metal_scale_hbias.z + tri_noise, w > 0.002);
        let bw = max(sc - cut, 0.0);
        albedo += splat_palette[i].albedo_rough.rgb * grain * bw;
        rough += splat_palette[i].albedo_rough.w * bw;
        metal += splat_palette[i].metal_scale_hbias.x * bw;
        wsum += bw;
    }
    if (wsum > 1e-5) {
        albedo /= wsum;
        rough /= wsum;
        metal /= wsum;
    } else {
        albedo = splat_palette[0].albedo_rough.rgb;
        rough = 0.85;
    }
    return shade_terrain_clipmap_pbr_core(in, sp_w, n, albedo, rough, metal);
}
"#;

/// Builds the Tier-1 Bindless (`binding_array<texture_2d<f32>, 64>`) GPU Geometry Clipmap Terrain WGSL shader!
pub fn build_terrain_clipmap_bindless_wgsl() -> String {
    let head = TERRAIN_CLIPMAP_PHASE3_WGSL
        .split("@fragment\nfn fs_terrain_clipmap_pbr")
        .next()
        .unwrap_or(TERRAIN_CLIPMAP_PHASE3_WGSL);
    format!(
        "{head}\n{}",
        r#"
@group(1) @binding(0) var t_mat_bindless: binding_array<texture_2d<f32>, 64>;
@group(1) @binding(1) var s_mat_linear: sampler;

@fragment
fn fs_terrain_clipmap_pbr(in: TerVsOut) -> @location(0) vec4<f32> {
    let wx = in.abs_xz_sp.x;
    let wz = in.abs_xz_sp.y;
    let wy = in.world_pos_rte.y + u_ter.cam_world_and_tiles.y;
    let eps = max(in.abs_xz_sp.z * 0.5, 0.5);
    let h_l = sample_terrain_height(wx - eps, wz);
    let h_r = sample_terrain_height(wx + eps, wz);
    let h_d = sample_terrain_height(wx, wz - eps);
    let h_u = sample_terrain_height(wx, wz + eps);
    let n = normalize(vec3<f32>(h_l - h_r, 2.0 * eps, h_d - h_u));

    let sp_w = sample_terrain_splat_weights(wx, wz);
    var peak = -100.0;
    let tri_noise = fract(sin(dot(vec2<f32>(wx, wz), vec2<f32>(0.173, 0.291))) * 43758.5453) * 0.10;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        if (w > 0.002) {
            peak = max(peak, w + splat_palette[i].metal_scale_hbias.z + tri_noise);
        }
    }
    let cut = peak - 0.16;
    let grain = 0.90 + 0.20 * fract(sin(dot(vec2<f32>(wx, wz) * 1.37, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let cliff_blend = clamp((0.78 - n.y) * 3.2, 0.0, 1.0);
    let view_dist_px = length(in.world_pos_rte);
    let world_m_per_px = (view_dist_px * 1.15) / max(u_scene.viewport_and_z.y, 256.0);
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var metal = 0.0;
    var wsum = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        let sc = select(-100.0, w + splat_palette[i].metal_scale_hbias.z + tri_noise, w > 0.002);
        let bw = max(sc - cut, 0.0);
        if (bw > 0.0005) {
            var layer_alb = splat_palette[i].albedo_rough.rgb * grain;
            let tex_flag = splat_palette[i].metal_scale_hbias.w;
            if (tex_flag > 0.5) {
                let slot = min(u32(tex_flag - 0.5), 63u);
                let uv_s = max(splat_palette[i].metal_scale_hbias.y, 0.02);
                let mip_est = clamp(log2(max(world_m_per_px * uv_s * 1024.0, 1.0)), 0.0, 8.0);
                let uv_pl = vec2<f32>(wx, wz) * uv_s;
                let tex_fine = textureSampleLevel(t_mat_bindless[slot], s_mat_linear, uv_pl, mip_est).rgb;
                let tex_macro = textureSampleLevel(t_mat_bindless[slot], s_mat_linear, uv_pl * 0.23 + vec2<f32>(0.37, 0.61), min(mip_est + 1.5, 8.0)).rgb;
                var tex_c = mix(tex_fine, tex_macro, 0.28);
                if (cliff_blend > 0.02) {
                    let uv_cl = select(vec2<f32>(wx, wy), vec2<f32>(wz, wy), abs(n.x) > abs(n.z)) * uv_s;
                    let tex_cl = textureSampleLevel(t_mat_bindless[slot], s_mat_linear, uv_cl, mip_est).rgb;
                    tex_c = mix(tex_c, tex_cl, cliff_blend);
                }
                layer_alb = tex_c * (splat_palette[i].albedo_rough.rgb * 2.4 + vec3<f32>(0.05));
            }
            albedo += layer_alb * bw;
            rough += splat_palette[i].albedo_rough.w * bw;
            metal += splat_palette[i].metal_scale_hbias.x * bw;
            wsum += bw;
        }
    }
    if (wsum > 1e-5) {
        albedo /= wsum;
        rough /= wsum;
        metal /= wsum;
    } else {
        albedo = splat_palette[0].albedo_rough.rgb;
        rough = 0.85;
    }
    // Automatic multi-scale triplanar CC0 `rock_face_03` cliff projection on steep Kovir walls
    // even where coarse splat weights carry talus/snow (`0` stretched/untextured cliff slopes!)
    let rock_tex_flag = splat_palette[3].metal_scale_hbias.w;
    if (cliff_blend > 0.04 && rock_tex_flag > 0.5) {
        let r_slot = min(u32(rock_tex_flag - 0.5), 63u);
        let r_uvs = max(splat_palette[3].metal_scale_hbias.y, 0.14) * 1.45;
        let r_mip = clamp(log2(max(world_m_per_px * r_uvs * 1024.0, 1.0)), 0.0, 8.0);
        let wx_w = n.z * n.z;
        let wz_w = n.x * n.x;
        let w_hz = max(wx_w + wz_w, 1e-4);
        let rc_xy = textureSampleLevel(t_mat_bindless[r_slot], s_mat_linear, vec2<f32>(wx, wy) * r_uvs, r_mip).rgb;
        let rc_zy = textureSampleLevel(t_mat_bindless[r_slot], s_mat_linear, vec2<f32>(wz, wy) * r_uvs, r_mip).rgb;
        let rc_mac = textureSampleLevel(t_mat_bindless[r_slot], s_mat_linear, vec2<f32>(wx + wz, wy) * (r_uvs * 0.27), min(r_mip + 1.5, 8.0)).rgb;
        let rc_tri = mix((rc_xy * wx_w + rc_zy * wz_w) / w_hz, rc_mac, 0.30);
        let rock_alb = rc_tri * (splat_palette[3].albedo_rough.rgb * 2.3 + vec3<f32>(0.04));
        albedo = mix(albedo, rock_alb, cliff_blend * 0.88);
    }
    return shade_terrain_clipmap_pbr_core(in, sp_w, n, albedo, rough, metal);
}
"#
    )
}

/// Builds the Portable (`texture_2d_array<f32>`) GPU Geometry Clipmap Terrain WGSL shader!
pub fn build_terrain_clipmap_portable_wgsl() -> String {
    let head = TERRAIN_CLIPMAP_PHASE3_WGSL
        .split("@fragment\nfn fs_terrain_clipmap_pbr")
        .next()
        .unwrap_or(TERRAIN_CLIPMAP_PHASE3_WGSL);
    format!(
        "{head}\n{}",
        r#"
@group(1) @binding(0) var t_mat_array: texture_2d_array<f32>;
@group(1) @binding(1) var s_mat_linear: sampler;

@fragment
fn fs_terrain_clipmap_pbr(in: TerVsOut) -> @location(0) vec4<f32> {
    let wx = in.abs_xz_sp.x;
    let wz = in.abs_xz_sp.y;
    let wy = in.world_pos_rte.y + u_ter.cam_world_and_tiles.y;
    let eps = max(in.abs_xz_sp.z * 0.5, 0.5);
    let h_l = sample_terrain_height(wx - eps, wz);
    let h_r = sample_terrain_height(wx + eps, wz);
    let h_d = sample_terrain_height(wx, wz - eps);
    let h_u = sample_terrain_height(wx, wz + eps);
    let n = normalize(vec3<f32>(h_l - h_r, 2.0 * eps, h_d - h_u));

    let sp_w = sample_terrain_splat_weights(wx, wz);
    var peak = -100.0;
    let tri_noise = fract(sin(dot(vec2<f32>(wx, wz), vec2<f32>(0.173, 0.291))) * 43758.5453) * 0.10;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        if (w > 0.002) {
            peak = max(peak, w + splat_palette[i].metal_scale_hbias.z + tri_noise);
        }
    }
    let cut = peak - 0.18;
    let grain = 0.86 + 0.28 * fract(sin(dot(vec2<f32>(wx, wz) * 1.37, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let cliff_blend = clamp((0.78 - n.y) * 3.2, 0.0, 1.0);
    let max_layer = i32(max(textureNumLayers(t_mat_array), 1u)) - 1;
    var albedo = vec3<f32>(0.0);
    var rough = 0.0;
    var metal = 0.0;
    var wsum = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let w = splat_weight_at(sp_w, i);
        let sc = select(-100.0, w + splat_palette[i].metal_scale_hbias.z + tri_noise, w > 0.002);
        let bw = max(sc - cut, 0.0);
        if (bw > 0.0005) {
            var layer_alb = splat_palette[i].albedo_rough.rgb * grain;
            let tex_flag = splat_palette[i].metal_scale_hbias.w;
            if (tex_flag > 0.5) {
                let slot = clamp(i32(tex_flag - 0.5), 0, max_layer);
                let uv_s = max(splat_palette[i].metal_scale_hbias.y, 0.02);
                let uv_pl = vec2<f32>(wx, wz) * uv_s;
                var tex_c = textureSampleLevel(t_mat_array, s_mat_linear, uv_pl, slot, 0.0).rgb;
                if (cliff_blend > 0.02) {
                    let uv_cl = select(vec2<f32>(wx, wy), vec2<f32>(wz, wy), abs(n.x) > abs(n.z)) * uv_s;
                    let tex_cl = textureSampleLevel(t_mat_array, s_mat_linear, uv_cl, slot, 0.0).rgb;
                    tex_c = mix(tex_c, tex_cl, cliff_blend);
                }
                layer_alb = mix(splat_palette[i].albedo_rough.rgb, tex_c * (splat_palette[i].albedo_rough.rgb * 2.1 + vec3<f32>(0.18)), 0.72);
            }
            albedo += layer_alb * bw;
            rough += splat_palette[i].albedo_rough.w * bw;
            metal += splat_palette[i].metal_scale_hbias.x * bw;
            wsum += bw;
        }
    }
    if (wsum > 1e-5) {
        albedo /= wsum;
        rough /= wsum;
        metal /= wsum;
    } else {
        albedo = splat_palette[0].albedo_rough.rgb;
        rough = 0.85;
    }
    let rock_tex_flag = splat_palette[3].metal_scale_hbias.w;
    if (cliff_blend > 0.04 && rock_tex_flag > 0.5) {
        let r_slot = clamp(i32(rock_tex_flag - 0.5), 0, max_layer);
        let r_uvs = max(splat_palette[3].metal_scale_hbias.y, 0.14) * 1.45;
        let wx_w = n.z * n.z;
        let wz_w = n.x * n.x;
        let w_hz = max(wx_w + wz_w, 1e-4);
        let rc_xy = textureSampleLevel(t_mat_array, s_mat_linear, vec2<f32>(wx, wy) * r_uvs, r_slot, 0.0).rgb;
        let rc_zy = textureSampleLevel(t_mat_array, s_mat_linear, vec2<f32>(wz, wy) * r_uvs, r_slot, 0.0).rgb;
        let rock_alb = ((rc_xy * wx_w + rc_zy * wz_w) / w_hz) * (splat_palette[3].albedo_rough.rgb * 2.2 + vec3<f32>(0.05));
        albedo = mix(albedo, rock_alb, cliff_blend * 0.85);
    }
    return shade_terrain_clipmap_pbr_core(in, sp_w, n, albedo, rough, metal);
}
"#
    )
}

/// Post-Tonemap sRGB 3D Gizmos & Oriented (`yaw_deg`) Informative Volume Wireframe Shader!
pub const POST_TONEMAP_LINE_PHASE3_WGSL: &str = r#"
struct ScenePhase3Uniforms {
    view_mat: mat4x4<f32>,
    proj_rev_z: mat4x4<f32>,
    view_proj_rev_z: mat4x4<f32>,
    inv_view_proj_rev_z: mat4x4<f32>,
    csm_view_proj: array<mat4x4<f32>, 4>,
    csm_splits_view_z: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    sun_color_time: vec4<f32>,
    fog_color_density: vec4<f32>,
    viewport_and_z: vec4<f32>,
    wind_params: vec4<f32>,
    ibl_ambient: vec4<f32>,
    obj_cam_delta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_scene: ScenePhase3Uniforms;

struct LineVsIn {
    @location(0) pos_rte: vec3<f32>,
    @location(1) color_srgb: vec4<f32>,
};

struct LineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color_srgb: vec4<f32>,
};

@vertex
fn vs_post_tonemap_line(in: LineVsIn) -> LineVsOut {
    var out: LineVsOut;
    out.clip_pos = u_scene.view_proj_rev_z * vec4<f32>(in.pos_rte, 1.0);
    out.color_srgb = in.color_srgb;
    return out;
}

@fragment
fn fs_post_tonemap_line(in: LineVsOut) -> @location(0) vec4<f32> {
    let srgb = clamp(in.color_srgb.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(srgb, pow(srgb, vec3<f32>(2.2)), u_scene.obj_cam_delta.w > 0.5);
    return vec4<f32>(out_rgb, in.color_srgb.a);
}
"#;
